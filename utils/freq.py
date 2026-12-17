"""Frequency-axis metrics over per-utterance WER alignments and training/corpus frequency tables.

Computes:
  - exact reference-token hit/miss attribution from `.wer.raw` rows via `utils.text_norm.prepare`
    and `jiwer.process_words` (matching `run_wer.py` / `tufte_common.py` token counts identically);
  - banded token accuracy with utterance-clustered bootstrap 95% CIs;
  - monotone logistic frontier thresholds `f50` / `f90` (corpus frequency) and `e50` / `e90`
    (training exposure count), explicitly flagging left/right censoring;
  - tail mass (error share in unseen / rare / sub-frontier bands and rare-tail contribution to WER);
  - frequency-order violation rate (Kendall's tau and non-monotone band pairs).
"""
from __future__ import annotations

import collections
import gzip
import json
import math
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from jiwer import process_words
from scipy.optimize import least_squares

from utils.nv_tags import NV_TAG_RE
from utils.per_uid import CI_SEED
from utils.text_norm import (
    CHAR_LANGS,
    _CJK_TOKEN_RE,
    expand_numbers,
    normalize_ortho,
)

_CHAR_LANG_SET = frozenset(CHAR_LANGS)
_HAS_DIGIT_RE = re.compile(r"\d")
_PUNCT_APOS_TABLE: dict[int, str | None] | None = None


def _get_punct_table() -> dict[int, str | None]:
    global _PUNCT_APOS_TABLE
    if _PUNCT_APOS_TABLE is None:
        tbl: dict[int, str | None] = {}
        for cp in range(sys.maxunicode + 1):
            if unicodedata.category(chr(cp)).startswith("P"):
                tbl[cp] = " "
        for ch in ("'", "\u2018", "\u2019", "\u02bc", "\u02b9", "\u2032", "`"):
            tbl[ord(ch)] = None
        _PUNCT_APOS_TABLE = tbl
    return _PUNCT_APOS_TABLE


def prepare_tokens_fast(text: str, base: str) -> list[str]:
    """Fast C-level `str.translate` equivalent of `utils.text_norm.prepare(text, base).split()`."""
    if not text:
        return []
    if "[" in text:
        text = NV_TAG_RE.sub(" ", text)
    if base in ("zh", "yue"):
        import zhconv
        text = zhconv.convert(text, "zh-cn")
    text = normalize_ortho(text, base)
    if _HAS_DIGIT_RE.search(text):
        text = expand_numbers(text, base)
    text = text.translate(_get_punct_table())
    if base in _CHAR_LANG_SET:
        return [t.lower() for t in _CJK_TOKEN_RE.findall(text)]
    return text.lower().split()

# Corpus frequency bands in log10(freq). Index 0 is always unseen (freq == 0).
CORPUS_BANDS = (
    {"key": "unseen", "label": "unseen", "lo": None, "hi": None},
    {"key": "<-7", "label": "<1e-7", "lo": -math.inf, "hi": -7.0},
    {"key": "-7..-6", "label": "1e-7–1e-6", "lo": -7.0, "hi": -6.0},
    {"key": "-6..-5", "label": "1e-6–1e-5", "lo": -6.0, "hi": -5.0},
    {"key": "-5..-4", "label": "1e-5–1e-4", "lo": -5.0, "hi": -4.0},
    {"key": "-4..-3", "label": "1e-4–1e-3", "lo": -4.0, "hi": -3.0},
    {"key": "-3..-2", "label": "1e-3–1e-2", "lo": -3.0, "hi": -2.0},
    {"key": ">=-2", "label": "≥1e-2", "lo": -2.0, "hi": math.inf},
)

# Training exposure bands in raw occurrence count E. Index 0 is always E == 0 (unseen).
EXPOSURE_BANDS = (
    {"key": "0", "label": "0", "lo": 0.0, "hi": 0.0},
    {"key": "1-9", "label": "1–9", "lo": 1.0, "hi": 10.0},
    {"key": "10-99", "label": "10–99", "lo": 10.0, "hi": 100.0},
    {"key": "100-999", "label": "100–999", "lo": 100.0, "hi": 1_000.0},
    {"key": "1k-10k", "label": "1k–10k", "lo": 1_000.0, "hi": 10_000.0},
    {"key": "10k-100k", "label": "10k–100k", "lo": 10_000.0, "hi": 100_000.0},
    {"key": "100k-1M", "label": "100k–1M", "lo": 100_000.0, "hi": 1_000_000.0},
    {"key": ">=1M", "label": "≥1M", "lo": 1_000_000.0, "hi": math.inf},
)

RARE_LOG10_CUTOFF = -6.0   # freq < 1e-6 (Zipf < 3)
MIN_BAND_TOKENS = 10       # minimum tokens in a band to enter curve fitting / order checks
DEFAULT_BOOT = 1000

# Map evaluation leaf language codes to canonical frequency-table codes.
EVAL_LANG_ALIAS = {"tl": "fil", "no": "nb"}


@dataclass
class FreqTable:
    """In-memory frequency lookup `{lang: {token: (freq_sub10, freq_full, count_sub10, est_full)}}`."""
    by_lang: dict[str, dict[str, tuple[float, float, float, float]]]
    meta: dict

    def has_lang(self, lang: str) -> bool:
        c = EVAL_LANG_ALIAS.get(lang, lang)
        return c in self.by_lang and len(self.by_lang[c]) > 0

    def lang_total_tokens(self, lang: str, mode: str = "sub10") -> float:
        c = EVAL_LANG_ALIAS.get(lang, lang)
        lm = (self.meta.get("langs") or {}).get(c) or {}
        if mode == "full_est":
            return float(lm.get("total_tokens_full_est") or lm.get("total_tokens_sub10") or 0.0)
        return float(lm.get("total_tokens_sub10") or lm.get("total_tokens") or 0.0)

    def lookup(self, lang: str, token: str) -> tuple[float, float, float, float]:
        c = EVAL_LANG_ALIAS.get(lang, lang)
        d = self.by_lang.get(c)
        if not d:
            return (0.0, 0.0, 0.0, 0.0)
        return d.get(token, (0.0, 0.0, 0.0, 0.0))


def _open_text(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, "r", encoding="utf-8")


def load_freq_table(path: str, langs: Iterable[str] | None = None) -> FreqTable:
    """Load a frequency table (TSV / TSV.gz / JSONL) plus optional sidecar `.meta.json`.

    Supports both:
      - corpus_10pct schema: `lang, token, count_sub10, doc_count_sub10, freq_sub10, est_full_count, freq_full`
      - generic schema:  `lang, token, corpus_freq[, train_count]`
    """
    keep_langs = None if langs is None else {EVAL_LANG_ALIAS.get(l, l) for l in langs}
    by_lang: dict[str, dict[str, tuple[float, float, float, float]]] = collections.defaultdict(dict)

    if path.endswith(".jsonl") or path.endswith(".jsonl.gz"):
        with _open_text(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                lang = EVAL_LANG_ALIAS.get(r["lang"], r["lang"])
                if keep_langs is not None and lang not in keep_langs:
                    continue
                tok = r["token"]
                f_sub = float(r.get("freq_sub10", r.get("corpus_freq", 0.0)) or 0.0)
                f_ful = float(r.get("freq_full", f_sub) or 0.0)
                c_sub = float(r.get("count_sub10", r.get("train_count", 0.0)) or 0.0)
                c_ful = float(r.get("est_full_count", c_sub) or 0.0)
                by_lang[lang][tok] = (f_sub, f_ful, c_sub, c_ful)
    else:
        with _open_text(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            col = {name: i for i, name in enumerate(header)}
            i_lang = col["lang"]
            i_tok = col["token"]
            i_fsub = col.get("freq_sub10", col.get("corpus_freq"))
            i_fful = col.get("freq_full", i_fsub)
            i_csub = col.get("count_sub10", col.get("train_count"))
            i_cful = col.get("est_full_count", i_csub)
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(i_lang, i_tok):
                    continue
                lang = EVAL_LANG_ALIAS.get(parts[i_lang], parts[i_lang])
                if keep_langs is not None and lang not in keep_langs:
                    continue
                tok = parts[i_tok]
                f_sub = float(parts[i_fsub]) if i_fsub is not None and parts[i_fsub] else 0.0
                f_ful = float(parts[i_fful]) if i_fful is not None and parts[i_fful] else f_sub
                c_sub = float(parts[i_csub]) if i_csub is not None and parts[i_csub] else 0.0
                c_ful = float(parts[i_cful]) if i_cful is not None and parts[i_cful] else c_sub
                by_lang[lang][tok] = (f_sub, f_ful, c_sub, c_ful)

    meta = {}
    for suf in (".tsv.gz", ".tsv", ".jsonl.gz", ".jsonl"):
        if path.endswith(suf):
            mpath = path[:-len(suf)] + ".meta.json"
            if os.path.isfile(mpath):
                with open(mpath, encoding="utf-8") as fh:
                    meta = json.load(fh)
            break
    if not meta:
        meta = {"source": os.path.basename(path), "langs": {l: {} for l in by_lang}}
    return FreqTable(dict(by_lang), meta)


def align_ref_tokens(ref_text: str, hyp_text: str, base: str) -> tuple[list[tuple[str, bool]], int]:
    """Align normalized reference and hypothesis tokens identically to `utils.text_norm.process_one`.

    Returns `(ref_outcomes, n_insertions)` where `ref_outcomes` is `[(token, hit_bool)]` over
    every token in `prepare(ref_text, base)` (`hit_bool` is True for `equal`, False for
    `substitute` or `delete`). Guarantee: `sum(not h) + n_insertions == total_edits`.
    """
    ref_toks = prepare_tokens_fast(ref_text or "", base)
    hyp_toks = prepare_tokens_fast(hyp_text or "", base)
    if not ref_toks:
        return [], len(hyp_toks)
    if not hyp_toks:
        return [(t, False) for t in ref_toks], 0
    if ref_toks == hyp_toks:
        return [(t, True) for t in ref_toks], 0
    out = process_words(" ".join(ref_toks), " ".join(hyp_toks))
    hits = [False] * len(ref_toks)
    n_ins = 0
    for ch in out.alignments[0]:
        if ch.type == "equal":
            for i in range(ch.ref_start_idx, ch.ref_end_idx):
                hits[i] = True
        elif ch.type == "insert":
            n_ins += ch.hyp_end_idx - ch.hyp_start_idx
    return list(zip(ref_toks, hits)), n_ins


def corpus_band_index(freq: float) -> int:
    if freq <= 0.0:
        return 0
    lf = math.log10(freq)
    if lf < -7.0:
        return 1
    if lf < -6.0:
        return 2
    if lf < -5.0:
        return 3
    if lf < -4.0:
        return 4
    if lf < -3.0:
        return 5
    if lf < -2.0:
        return 6
    return 7


def exposure_band_index(count: float) -> int:
    if count <= 0.0:
        return 0
    if count < 10.0:
        return 1
    if count < 100.0:
        return 2
    if count < 1_000.0:
        return 3
    if count < 10_000.0:
        return 4
    if count < 100_000.0:
        return 5
    if count < 1_000_000.0:
        return 6
    return 7


def _fit_logistic_params(xs: np.ndarray, ps: np.ndarray, ns: np.ndarray):
    """Fit monotone 2-parameter logistic `p(x) = 1 / (1 + exp(-a * (x - x50)))` (`a >= 0.05`).

    Returns `(x50, slope)` or `(None, None)` when fewer than 2 bands are usable.
    """
    if xs.size < 2:
        return None, None
    w = np.sqrt(np.maximum(ns, 1.0))
    p_clip = np.clip(ps, 1e-4, 1.0 - 1e-4)
    x_min, x_max = float(xs.min()), float(xs.max())
    span = max(x_max - x_min, 1.0)
    # Initial guess near where accuracy crosses 0.5, else left of min if all > 0.5.
    idx50 = int(np.argmin(np.abs(p_clip - 0.5)))
    x0_init = float(xs[idx50])
    if p_clip.min() > 0.55:
        x0_init = x_min - 1.0
    elif p_clip.max() < 0.45:
        x0_init = x_max + 1.0

    def res(theta):
        x50, slope = theta
        z = np.clip(slope * (xs - x50), -40.0, 40.0)
        pred = 1.0 / (1.0 + np.exp(-z))
        return w * (pred - p_clip)

    lo = [x_min - 4.0 * span, 0.05]
    hi = [x_max + 4.0 * span, 20.0]
    x0 = [min(max(x0_init, lo[0] + 1e-3), hi[0] - 1e-3), 1.0]
    try:
        sol = least_squares(res, x0, bounds=(lo, hi), max_nfev=200)
        return float(sol.x[0]), float(sol.x[1])
    except Exception:
        return None, None


def _fit_logistic_boot_vectorized(
    xs: np.ndarray,
    boot_hits: np.ndarray,
    boot_tot: np.ndarray,
    x50_init: float,
    slope_init: float,
    min_n: int,
    n_iter: int = 12,
):
    """Vectorized damped Gauss-Newton refit of `(x50, slope)` over `(M, B)` bootstrap draws,
    warm-started from the exact `scipy.optimize.least_squares` point estimate. 100x faster
    than calling `least_squares` M times in Python."""
    M, B = boot_tot.shape
    mask = boot_tot >= max(1, min_n // 2)
    valid_draw = mask.sum(axis=1) >= 2
    if not valid_draw.any():
        return np.array([]), np.array([])
    bh = boot_hits[valid_draw]
    bt = boot_tot[valid_draw]
    m = mask[valid_draw]
    w2 = np.where(m, bt, 0.0)  # squared weights (since residual uses sqrt(n))
    p_obs = np.where(m, np.clip(bh / np.maximum(bt, 1.0), 1e-4, 1.0 - 1e-4), 0.5)

    x_min, x_max = float(xs.min()), float(xs.max())
    span = max(x_max - x_min, 1.0)
    lo_x, hi_x = x_min - 4.0 * span, x_max + 4.0 * span
    lo_s, hi_s = 0.05, 20.0

    x50 = np.full(bh.shape[0], min(max(x50_init, lo_x), hi_x), dtype=np.float64)
    slope = np.full(bh.shape[0], min(max(slope_init, lo_s), hi_s), dtype=np.float64)
    x_row = xs[None, :]  # (1, B)

    for _ in range(n_iter):
        diff = x_row - x50[:, None]
        z = np.clip(slope[:, None] * diff, -40.0, 40.0)
        pred = 1.0 / (1.0 + np.exp(-z))
        r = pred - p_obs
        dp = pred * (1.0 - pred)
        # Jacobian wrt (x50, slope): J_x = -slope * dp, J_s = diff * dp
        jx = -slope[:, None] * dp
        js = diff * dp
        h_xx = (w2 * jx * jx).sum(axis=1) + 1e-6
        h_xs = (w2 * jx * js).sum(axis=1)
        h_ss = (w2 * js * js).sum(axis=1) + 1e-6
        g_x = (w2 * jx * r).sum(axis=1)
        g_s = (w2 * js * r).sum(axis=1)
        det = h_xx * h_ss - h_xs * h_xs
        ok = np.abs(det) > 1e-12
        dx = np.where(ok, (h_ss * g_x - h_xs * g_s) / np.where(ok, det, 1.0), 0.0)
        ds = np.where(ok, (h_xx * g_s - h_xs * g_x) / np.where(ok, det, 1.0), 0.0)
        # Damped step to stay well-behaved on flat/censored draws
        x50 = np.clip(x50 - np.clip(dx, -2.0, 2.0), lo_x, hi_x)
        slope = np.clip(slope - np.clip(ds, -2.0, 2.0), lo_s, hi_s)
    return x50, slope


def _threshold_from_params(x50: float, slope: float, target: float) -> float:
    """`x` where `sigmoid(slope * (x - x50)) == target` (e.g. 0.5 -> x50, 0.9 -> x90)."""
    logit = math.log(target / (1.0 - target))
    return x50 + logit / slope


def frequency_order_violations(band_rows: list[dict], min_n: int = MIN_BAND_TOKENS) -> dict:
    """Frequency-band monotonicity readouts over populated seen+unseen bands in ascending order."""
    pop = [b for b in band_rows if b["n_tok"] >= min_n and b["acc"] is not None]
    m = len(pop)
    if m < 2:
        return {"n_bands": m, "kendall_tau": None, "pair_viol_rate": None, "sig_viol_rate": None}
    concordant = 0
    discordant = 0
    sig_viol = 0
    total_pairs = 0
    for i in range(m):
        for j in range(i + 1, m):
            total_pairs += 1
            ai, aj = pop[i]["acc"], pop[j]["acc"]
            if aj > ai:
                concordant += 1
            elif ai > aj:
                discordant += 1
                ci_i, ci_j = pop[i].get("ci"), pop[j].get("ci")
                if ci_i and ci_j and ci_i[0] > ci_j[1]:
                    sig_viol += 1
    tau = (concordant - discordant) / total_pairs if total_pairs else None
    return {
        "n_bands": m,
        "kendall_tau": None if tau is None else round(float(tau), 4),
        "pair_viol_rate": round(100.0 * discordant / total_pairs, 2),
        "sig_viol_rate": round(100.0 * sig_viol / total_pairs, 2),
    }


def _r(v: float | None, nd: int = 3) -> float | None:
    if v is None or not math.isfinite(v):
        return None
    return round(float(v), nd)


def summarize_binned_axis(
    u_hits: np.ndarray,
    u_tot: np.ndarray,
    u_xsum: np.ndarray,
    bands: tuple[dict, ...],
    *,
    boot: int = DEFAULT_BOOT,
    seed: int = CI_SEED,
    min_band_n: int = MIN_BAND_TOKENS,
    fit_boot: int = 400,
) -> dict:
    """Summarize one frequency/exposure axis from per-utterance `(n_utts, n_bands)` arrays.

    Band index 0 is unseen (`x` undefined); seen bands `1..B-1` carry `u_xsum` (sum of log10 values)
    and enter the logistic `x50` / `x90` frontier fit. Utterances are resampled with replacement.
    """
    n_utts, n_bands = u_tot.shape
    tot_b = u_tot.sum(axis=0)
    hits_b = u_hits.sum(axis=0)
    xsum_b = u_xsum.sum(axis=0)

    rng = np.random.default_rng(seed)
    # Chunked utterance-clustered bootstrap for per-band accuracy CIs.
    # For large n_utts (> 2,000), Poisson(1) weights (`W @ M` via BLAS SGEMM) or chunked
    # multinomial-exact bincount is dramatically faster than 3D fancy indexing.
    boot_hits = np.zeros((boot, n_bands), dtype=np.float64)
    boot_tot = np.zeros((boot, n_bands), dtype=np.float64)
    if n_utts > 0 and boot > 0:
        M = np.hstack([u_hits, u_tot]).astype(np.float32)  # (n_utts, 2 * n_bands)
        if n_utts > 2000:
            # Exact multinomial bootstrap via fast vectorized bincount + BLAS matmul:
            # each row `w` of `W` is Multinomial(n_utts, 1/n_utts) -> `W @ M` is exact!
            probs_u = np.full(n_utts, 1.0 / n_utts, dtype=np.float64)
            chunk = max(1, min(boot, 64))
            for start in range(0, boot, chunk):
                k = min(chunk, boot - start)
                W = rng.multinomial(n_utts, probs_u, size=k).astype(np.float32)
                res = W @ M  # (k, 2 * n_bands)
                boot_hits[start:start + k] = res[:, :n_bands]
                boot_tot[start:start + k] = res[:, n_bands:]
        else:
            chunk = max(1, 2_000_000 // max(1, n_utts * 2 * n_bands))
            for start in range(0, boot, chunk):
                k = min(chunk, boot - start)
                idx = rng.integers(0, n_utts, size=(k, n_utts))
                res = M[idx].sum(axis=1)
                boot_hits[start:start + k] = res[:, :n_bands]
                boot_tot[start:start + k] = res[:, n_bands:]

    band_rows = []
    seen_xs, seen_ps, seen_ns, seen_cols = [], [], [], []
    for b in range(n_bands):
        nt = int(tot_b[b])
        nh = int(hits_b[b])
        ne = nt - nh
        acc = (100.0 * nh / nt) if nt > 0 else None
        ci = None
        if nt > 0 and boot > 0:
            bt = boot_tot[:, b]
            valid = bt > 0
            if valid.any():
                vals = 100.0 * boot_hits[valid, b] / bt[valid]
                ci = [_r(np.percentile(vals, 2.5), 2), _r(np.percentile(vals, 97.5), 2)]
        x_mean = float(xsum_b[b] / nt) if (b > 0 and nt > 0) else None
        band_rows.append({
            "band": bands[b]["key"],
            "label": bands[b]["label"],
            "acc": _r(acc, 2),
            "ci": ci,
            "n_tok": nt,
            "n_err": ne,
            "mean_log10": _r(x_mean, 3),
        })
        if b > 0 and nt >= min_band_n and x_mean is not None:
            seen_xs.append(x_mean)
            seen_ps.append(nh / nt)
            seen_ns.append(nt)
            seen_cols.append(b)

    def _fit_summary(target: float, x50_pt, slope_pt, boot_draws_50, boot_draws_s, xmin, xmax):
        if x50_pt is None or slope_pt is None:
            return None
        x_pt = _threshold_from_params(x50_pt, slope_pt, target)
        censored = "below" if x_pt < xmin else ("above" if x_pt > xmax else None)
        ci_log = None
        if boot_draws_50:
            xs_b = [_threshold_from_params(a, s, target) for a, s in zip(boot_draws_50, boot_draws_s)]
            ci_log = [_r(np.percentile(xs_b, 2.5), 3), _r(np.percentile(xs_b, 97.5), 3)]
        return {
            "log10": _r(x_pt, 3),
            "val": float(f"{10.0 ** max(-12.0, min(12.0, x_pt)):.4g}"),
            "ci_log10": ci_log,
            "slope": _r(slope_pt, 3),
            "censored": censored,
            "range_log10": [_r(xmin, 3), _r(xmax, 3)],
        }

    x50_obj, x90_obj = None, None
    if len(seen_xs) >= 2:
        xs_arr = np.asarray(seen_xs, dtype=np.float64)
        ps_arr = np.asarray(seen_ps, dtype=np.float64)
        ns_arr = np.asarray(seen_ns, dtype=np.float64)
        x50_pt, slope_pt = _fit_logistic_params(xs_arr, ps_arr, ns_arr)
        b50, bs = [], []
        if x50_pt is not None and boot > 0:
            n_fb = min(fit_boot, boot)
            b50_arr, bs_arr = _fit_logistic_boot_vectorized(
                xs_arr, boot_hits[:n_fb, seen_cols], boot_tot[:n_fb, seen_cols],
                x50_pt, slope_pt, min_band_n,
            )
            b50 = b50_arr.tolist()
            bs = bs_arr.tolist()
        xmin, xmax = float(xs_arr.min()), float(xs_arr.max())
        x50_obj = _fit_summary(0.5, x50_pt, slope_pt, b50, bs, xmin, xmax)
        x90_obj = _fit_summary(0.9, x50_pt, slope_pt, b50, bs, xmin, xmax)

    return {
        "bands": band_rows,
        "x50": x50_obj,
        "x90": x90_obj,
        "order_viol": frequency_order_violations(band_rows, min_n=min_band_n),
    }


def tail_mass_metrics(corpus_summary: dict, rare_cutoff_log10: float = RARE_LOG10_CUTOFF) -> dict:
    """Compute tail-mass error concentration from a corpus-frequency `summarize_binned_axis` dict."""
    bands = corpus_summary["bands"]
    tot_tok = sum(b["n_tok"] for b in bands)
    tot_err = sum(b["n_err"] for b in bands)
    if tot_tok == 0:
        return {
            "err_share_unseen": None, "err_share_rare": None,
            "err_share_below_f50": None, "rare_tok_share": None,
            "rare_err_pp": None, "unseen_tok_share": None,
        }
    unseen = bands[0]
    rare_tok = unseen["n_tok"]
    rare_err = unseen["n_err"]
    below_f50_err = unseen["n_err"]
    f50_log = (corpus_summary.get("x50") or {}).get("log10")
    for b, spec in zip(bands[1:], CORPUS_BANDS[1:]):
        hi = spec["hi"]
        if hi is not None and hi <= rare_cutoff_log10 + 1e-9:
            rare_tok += b["n_tok"]
            rare_err += b["n_err"]
        if f50_log is not None and b["mean_log10"] is not None and b["mean_log10"] <= f50_log:
            below_f50_err += b["n_err"]
    return {
        "unseen_tok_share": round(100.0 * unseen["n_tok"] / tot_tok, 2),
        "rare_tok_share": round(100.0 * rare_tok / tot_tok, 2),
        "err_share_unseen": round(100.0 * unseen["n_err"] / tot_err, 2) if tot_err else 0.0,
        "err_share_rare": round(100.0 * rare_err / tot_err, 2) if tot_err else 0.0,
        "err_share_below_f50": (round(100.0 * below_f50_err / tot_err, 2)
                                if (tot_err and f50_log is not None) else None),
        "rare_err_pp": round(100.0 * rare_err / tot_tok, 3),
    }


def accumulate_utterances(
    rows: list[tuple[list[tuple[str, bool]], str]],
    table: FreqTable,
    *,
    exposure_mode: str = "sub10",
    boot: int = DEFAULT_BOOT,
    seed: int = CI_SEED,
) -> dict:
    """Aggregate aligned `(tokens_with_hits, lang)` utterances into corpus-freq & exposure stats."""
    n_utts = len(rows)
    nb_c = len(CORPUS_BANDS)
    nb_e = len(EXPOSURE_BANDS)
    c_hits = np.zeros((n_utts, nb_c), dtype=np.int32)
    c_tot = np.zeros((n_utts, nb_c), dtype=np.int32)
    c_xsum = np.zeros((n_utts, nb_c), dtype=np.float64)
    e_hits = np.zeros((n_utts, nb_e), dtype=np.int32)
    e_tot = np.zeros((n_utts, nb_e), dtype=np.int32)
    e_xsum = np.zeros((n_utts, nb_e), dtype=np.float64)

    use_full = exposure_mode == "full_est"
    n_tok = 0
    n_err = 0
    n_unseen = 0
    for i, (toks, lang) in enumerate(rows):
        for tok, hit in toks:
            f_sub, f_ful, c_sub, c_ful = table.lookup(lang, tok)
            freq = f_ful if use_full else f_sub
            cnt = c_ful if use_full else c_sub
            n_tok += 1
            if not hit:
                n_err += 1
            if cnt <= 0.0:
                n_unseen += 1
            bc = corpus_band_index(freq)
            c_tot[i, bc] += 1
            if hit:
                c_hits[i, bc] += 1
            if bc > 0:
                c_xsum[i, bc] += math.log10(freq)
            be = exposure_band_index(cnt)
            e_tot[i, be] += 1
            if hit:
                e_hits[i, be] += 1
            if be > 0:
                e_xsum[i, be] += math.log10(cnt)

    corp = summarize_binned_axis(c_hits, c_tot, c_xsum, CORPUS_BANDS, boot=boot, seed=seed)
    exp = summarize_binned_axis(e_hits, e_tot, e_xsum, EXPOSURE_BANDS, boot=boot, seed=seed + 17)
    return {
        "n_utts": n_utts,
        "n_tokens": n_tok,
        "n_errors": n_err,
        "token_acc": round(100.0 * (n_tok - n_err) / n_tok, 2) if n_tok else None,
        "unseen_rate": round(100.0 * n_unseen / n_tok, 2) if n_tok else None,
        "f50": corp["x50"],
        "f90": corp["x90"],
        "e50": exp["x50"],
        "e90": exp["x90"],
        "tail_mass": tail_mass_metrics(corp),
        "order_viol": corp["order_viol"],
        "exposure_order_viol": exp["order_viol"],
        "by_corpus_band": corp["bands"],
        "by_exposure_band": exp["bands"],
    }
