#!/usr/bin/env python3
"""Build the explorer's reliability payload — the interactive twin of the
scripts/plots/tufte_* reliability plates.

The tufte_* plots (p99 CI, survival overlay, small multiples, slopegraph) all
derive from one thing: per-series arrays of integer edit counts reconstructed
from the GT `wav_res_ref_text.wer.raw` leaves (see scripts/plots/tufte_common.py,
which we import so the tokenisation — and thus the edit counts — match exactly).

This collapses those arrays into a compact, portable JSON the browser can render
without numpy: per (dataset, series) a survival curve P(edits >= k), the p99 with
a bootstrap 95% CI, the worst single utterance, n, and the slopegraph threshold
values. Datasets whose .raw inputs are absent are simply skipped (same guard as
run_reliability.sh). Besides the GT and TTS-system datasets, the condition cross
(data/<family>_<ref>/, results/<sys>/<set>/) gets one dataset whose
series are system · prompt condition.

    _cache/reliability.json   ->  published to explorer/snapshot/ (publish_snapshot.py)

Run from the pipeline (run.sh) or standalone:
    python scripts/results_doc/build_reliability.py
"""
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
CACHE_DIR = os.path.join(REPO, "scripts", "results_doc", "_cache")
OUT = os.path.join(CACHE_DIR, "reliability.json")

# tufte_common lives in scripts/plots/ — reuse its exact loader + tokenisation.
from scripts.plots import tufte_common as tc  # noqa: E402
from scripts.prep.build_eval_sets import CHAR_RATE  # noqa: E402
from scripts.results_doc.rd_common import is_reference, label as model_label, ordered_langs  # noqa: E402
from utils.atomic import write_json_atomic  # noqa: E402
from utils.benchmark import gt_wer_system, langs_for  # noqa: E402
from utils.freq import prepare_tokens_fast  # noqa: E402
from utils.per_uid import parse_tsv, parse_wer  # noqa: E402
from utils.runaway import REPORT as GEN_REPORT, text_units  # noqa: E402
from utils.text_norm import CHAR_LANGS, base_lang  # noqa: E402

KS = [1, 3, 5, 10]          # slopegraph severity thresholds (match tufte_slopegraph)
BOOT = 2000                 # bootstrap resamples for the p99 CI (match tufte_p99)
LEN_BOOT = 1000             # bootstrap resamples for duration/length-conditioned CIs

# Unconfounded length bins: expected speaking duration (s) and reference token count.
DURATION_BINS = (
    ("0-4s", 0.0, 4.0),
    ("4-8s", 4.0, 8.0),
    ("8-12s", 8.0, 12.0),
    ("12-16s", 12.0, 16.0),
    ("16-25s", 16.0, 25.0),
    ("25-60s", 25.0, 60.0),
    ("60s+", 60.0, math.inf),
)
TOKEN_BINS = (
    ("1-10", 1.0, 11.0),
    ("11-20", 11.0, 21.0),
    ("21-35", 21.0, 36.0),
    ("36-50", 36.0, 51.0),
    ("51-80", 51.0, 81.0),
    ("81+", 81.0, math.inf),
)
MIN_LEN_BIN_N = 10         # a length bin with fewer utterances is left out

# One entry per plate "set". `globs`/`label`/`rename` mirror run_reliability.sh.
# kind "gt": series are languages / backends of the ground-truth recordings.
DATASETS = [
    {
        "key": "clean", "kind": "gt",
        "label": "Real speech — Clean (FLEURS-R dev+test)",
        "globs": ["results/gt_clean_heldout/*/wav_res_ref_text.wer.raw"],
        "label_scheme": "lang", "rename": None,
    },
    {
        "key": "in-the-wild", "kind": "gt",
        "label": "Real speech — In-The-Wild (YODAS3)",
        "globs": ["results/gt_in-the-wild/*/wav_res_ref_text.wer.raw"],
        "label_scheme": "lang", "rename": None,
    },
    {
        "key": "backend", "kind": "gt",
        "label": "ASR backend — Real speech · Clean (FLEURS-R) · en",
        "globs": ["results/gt_clean/en/wav_res_ref_text.wer.raw",
                  "results/whisper_clean/en/wav_res_ref_text.wer.raw"],
        "label_scheme": "set",
        "rename": "gt_clean=Qwen3-ASR,whisper_clean=Whisper",
        # series name -> raw results/ id (the real-speech recordings either way)
        "models": {"Qwen3-ASR": "gt_clean", "Whisper": "whisper_clean"},
    },
]

# Model-wise reliability: one series per TTS system, from the model's own
# re-transcribed WER leaves (results/<engine>_<model>/clean/<lang>/...).
# A single "models" dataset with an all-languages picker:
#   "All N languages" (the default `series`) aggregates over the task's languages
#     that ≥2 systems produced (_model_basket) — restricted to systems covering all
#     of them, so the aggregate always mixes the identical languages (the coverage
#     confound).
#   each language slice (`bylang`) then holds every system that ran that language,
#     including partial runs (glm-tts, omnivoice-reftext, …) where they have data.
# Every view carries a ground-truth floor row (the ASR-reconstruction limit on
# the same languages) for reference.
MODEL_ENGINE_GLOBS = ["results/*"]
MODEL_MIN_N = 200           # drop smoke-test leaves (n≈3–8) — not measurements


def _has_inputs(globs):
    for g in globs:
        if glob.glob(g) or glob.glob(os.path.join(REPO, g)):
            return True
    return False


def series_payload(e, rng):
    """Compact per-series record from an int edit-count array `e`."""
    ks, s = tc.survxy(e)                                  # P(edits >= k) %, tail>0
    p99 = float(np.percentile(e, 99))
    bs = np.array([np.percentile(rng.choice(e, size=len(e), replace=True), 99)
                   for _ in range(BOOT)])
    slope = [round(float((e >= k).mean() * 100), 3) for k in KS]
    return {
        "n": int(e.size),
        "p99": round(p99, 1),
        "ci": [round(float(np.percentile(bs, 2.5)), 1),
               round(float(np.percentile(bs, 97.5)), 1)],
        "worst": int(e.max()) if e.size else 0,
        # survival curve as parallel arrays keeps the JSON small
        "k": [int(x) for x in ks],
        "s": [round(float(v), 3) for v in s],
        "slope": slope,
    }


def _assemble(key, label, kind, E, meta, rng):
    """Turn a {name: edit-array} mapping into a dataset dict, or None if empty."""
    if not E:
        return None
    series = []
    for name, e in E.items():
        rec = series_payload(e, rng)
        rec["name"] = name
        rec["langs"] = meta[name]["langs"]
        series.append(rec)
    # stable order: most reliable (lowest p99) first — the UI re-sorts per view
    series.sort(key=lambda r: r["p99"])
    total = sum(r["n"] for r in series)
    langs = sorted({l for r in series for l in r["langs"]})
    return {
        "key": key, "kind": kind, "label": label,
        "n_series": len(series), "n_utts": total, "n_langs": len(langs),
        "series": series,
    }


def _load_models(langs, require_full, task="clean"):
    """Per-model edit arrays over a fixed `langs` basket, for one generation task
    (`clean` = FLEURS-R read speech, `in-the-wild` = YODAS3).

    Returns (E, meta) keyed by a display name (engine prefix stripped), plus a
    ground-truth floor series ("ground truth") over the same languages. When
    `require_full`, models missing any basket language are dropped so the
    aggregate always mixes the identical set of languages."""
    m_globs = [f"{eng}/{task}/{l}/wav_res_ref_text.wer.raw"
               for eng in MODEL_ENGINE_GLOBS for l in langs]
    E, meta = ({}, {})
    if _has_inputs(m_globs):
        E, meta = tc.load_series(m_globs, "model", None, None, 0)
    want = set(langs)
    out_E, out_meta = {}, {}
    for name in E:
        if name.startswith("_") or is_reference(name):
            continue
        have = {tc.base_lang(l) for l in meta[name]["langs"]}
        if require_full and not want <= have:
            print(f"[reliability]   drop {name}: covers {sorted(have)} not {langs}",
                  file=sys.stderr)
            continue
        if E[name].size < MODEL_MIN_N:
            print(f"[reliability]   drop {name}: n={E[name].size} < {MODEL_MIN_N} "
                  "(smoke, not a run)", file=sys.stderr)
            continue
        # shared display-label map (common.py) — the old inline strip tested a
        # "zonos_" prefix that matched no results dir, so zonos2_* kept full names
        disp = model_label(name)
        out_E[disp], out_meta[disp] = E[name], meta[name]
        RAW_MODEL[disp] = name
    # ground-truth floor on the same basket (gt_<task>/<lang>, one level shallower)
    gt_sys = gt_wer_system(task)   # clean: the held-out dev+test floor
    gt_globs = [f"results/{gt_sys}/{l}/wav_res_ref_text.wer.raw" for l in langs]
    if _has_inputs(gt_globs):
        gE, gmeta = tc.load_series(gt_globs, "set", None,
                                   f"{gt_sys}=ground truth", 0)
        out_E.update(gE)
        out_meta.update(gmeta)
    return out_E, out_meta


def _all_model_langs(task="clean"):
    """Every language any model actually produced for `task`, in display order."""
    files = []
    for eng in MODEL_ENGINE_GLOBS:
        files += glob.glob(os.path.join(REPO, eng, task, "*",
                                        "wav_res_ref_text.wer.raw"))
    langs = {tc.base_lang(os.path.basename(os.path.dirname(f))) for f in files}
    return ordered_langs(langs)


def _model_basket(task):
    """The fair aggregate basket for `task`: the task's languages (utils.benchmark
    langs_for) that at least two systems produced. On a complete sweep this is the
    whole basket; on a partial run (e.g. an English-only smoke) it shrinks to what
    exists, so the aggregate never demands languages no system has."""
    per_model = {}
    for eng in MODEL_ENGINE_GLOBS:
        for f in glob.glob(os.path.join(REPO, eng, task, "*",
                                        "wav_res_ref_text.wer.raw")):
            # <engine>_<model>/<task>/<lang>/wav_res_ref_text.wer.raw
            model = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f))))
            if model.startswith("_") or is_reference(model):
                continue
            lang = tc.base_lang(os.path.basename(os.path.dirname(f)))
            per_model.setdefault(model, set()).add(lang)
    return ordered_langs(l for l in langs_for(task)
                         if sum(1 for s in per_model.values() if l in s) >= 2)


def _model_dataset(key, label, rng, task="clean"):
    """Model-wise dataset for one generation task: a fair cross-language aggregate
    plus every language.

    `series` is the "All languages" aggregate over the fair basket (the task's
    languages ≥2 systems produced), restricted to systems covering the
    whole basket so it always mixes the identical set of languages (the coverage
    confound). `bylang` then breaks the result out for *every* language any model
    produced — each slice holding every system that ran that language (smoke leaves
    excluded), not just the systems in the aggregate — so the picker shows
    partial-coverage systems where they have data. `langs_list` is the picker order."""
    agg_langs = _model_basket(task)
    if not agg_langs:
        return None
    E, meta = _load_models(agg_langs, require_full=True, task=task)
    ds = _assemble(key, label, "model", E, meta, rng)
    if ds is None:
        return None
    bylang, order = {}, []
    for l in _all_model_langs(task):
        El, _ = _load_models([l], require_full=False, task=task)
        if not El:
            continue
        recs = []
        for n, a in El.items():
            rec = series_payload(a, rng)
            rec["name"] = n
            rec["langs"] = [l]
            recs.append(rec)
        recs.sort(key=lambda r: r["p99"])
        bylang[l] = recs
        order.append(l)
    if len(order) > 1:
        ds["bylang"] = bylang
        ds["langs_list"] = order
    return ds


# Condition cross (data/<family>_<ref>/, scripts/prep/build_eval_sets.py): one series
# per (system, reference condition), one slice per (family,
# language). Every condition is generated from the identical items, so the
# pooled aggregate compares series on the same basket — the same fairness rule
# the model datasets enforce with require_full. Only families with readable
# sentence-length WER leaves are included: `vbsent` and `emotionx` (the prompt-
# robustness families, every condition) and `longform`, `names`, `homograph`
# (clean). `nsw`, `entityx` and the norm families are graded by match / span
# accuracy, and their WER compares spoken digits to written ones, which is
# formatting, not reliability (docs/norm_eval.md). `oration` is excluded: each
# utterance is a 4-5k-character window of a speech, so its per-utterance edit
# count measures the speech's length, not how often an utterance goes wrong.
CROSS_FAMILIES = ("vbsent", "longform", "names", "homograph", "emotionx")
from scripts.results_doc.build_conditions import REF_CONDS as CROSS_REFS  # noqa: E402
CROSS_LEAF = re.compile(
    r"results/(?P<sys>[^/]+)/(?P<fam>[a-z]+)_(?P<ref>[a-z]+)"
    r"/(?P<lang>[a-z]{2})/wav_res_ref_text\.wer\.raw$")


def _cross_dataset(rng):
    """Reliability of the condition cross: series = `<sys> · <ref>`,
    slices = `<family> · <lang>`, aggregate = all slices pooled per series."""
    slices = {}                                    # slice -> {series: edit array}
    langs_of = {}
    for path in sorted(glob.glob(os.path.join(REPO, "results", "*", "*", "*",
                                              "wav_res_ref_text.wer.raw"))):
        m = CROSS_LEAF.search(path.replace(os.sep, "/"))
        if not m or m["fam"] not in CROSS_FAMILIES or m["ref"] not in CROSS_REFS:
            continue
        E, _ = tc.load_series([path], "lang", None, None, 0)
        e = next(iter(E.values()))
        sl = f"{m['fam']} · {m['lang']}"
        name = f"{model_label(m['sys'])} · {m['ref']}"
        RAW_MODEL[name] = m["sys"]
        slices.setdefault(sl, {})[name] = e
        langs_of[sl] = m["lang"]
    if not slices:
        return None
    order = [f"{f} · {l}" for f in CROSS_FAMILIES
             for l in ordered_langs(set(langs_of.values()))
             if f"{f} · {l}" in slices]
    # Aggregate only over series present in every slice: identical basket.
    common = set.intersection(*(set(slices[s]) for s in order))
    E = {n: np.concatenate([slices[s][n] for s in order]) for n in sorted(common)}
    meta = {n: {"langs": sorted({langs_of[s] for s in order})} for n in E}
    ds = _assemble("cross", "Condition cross — reference condition",
                   "model", E, meta, rng)
    if ds is None:
        return None
    bylang = {}
    for s in order:
        recs = []
        for n, a in slices[s].items():
            rec = series_payload(a, rng)
            rec["name"] = n
            rec["langs"] = [langs_of[s]]
            recs.append(rec)
        recs.sort(key=lambda r: r["p99"])
        bylang[s] = recs
    ds["bylang"] = bylang
    ds["langs_list"] = order
    # Self-description for the generic reliability view.
    ds["unit"] = "condition"
    ds["all_label"] = "All sets pooled"
    ds["basis"] = ("per-condition re-transcribed WER, series named system · prompt "
                   "condition; entity excluded (graded by match, "
                   "not WER); oration excluded (each utterance is a multi-minute window "
                   "of a speech, so its per-utterance edit count is length, not "
                   "reliability); no ground-truth floor (no human recordings of these texts)")
    return ds


# --------------------------------------------------------------------------- #
# Length / duration-conditioned reliability (unconfounded by generated length)
# --------------------------------------------------------------------------- #
_GT_DUR_CACHE: dict[tuple[str, str], dict[str, float]] = {}
_REF_RATE_CACHE: dict[tuple[str, str], float] = {}


def _gt_durations(task: str, lang: str) -> dict[str, float]:
    """Per-uid GT Silero-trimmed speaking duration (s) for `(task, lang)`, cached."""
    key = (task, lang)
    if key in _GT_DUR_CACHE:
        return _GT_DUR_CACHE[key]
    p = os.path.join(REPO, "results", f"gt_{task}", lang, "speaking_rate_durations.tsv")
    out: dict[str, float] = {}
    if os.path.isfile(p):
        for name, row in parse_tsv(p, numeric=True).items():
            uid = os.path.splitext(name)[0]
            d = row.get("d_trim") if isinstance(row.get("d_trim"), (int, float)) else row.get("d_raw")
            if isinstance(d, (int, float)) and d > 0:
                out[uid] = float(d)
    _GT_DUR_CACHE[key] = out
    return out


def _ref_char_rate(task: str, lang: str) -> float:
    """Reference text-units/sec for `(task, lang)` so expected duration is shared across systems."""
    key = (task, lang)
    if key in _REF_RATE_CACHE:
        return _REF_RATE_CACHE[key]
    base = base_lang(lang)
    # Prefer empirical median text_units / d_trim on GT recordings when available.
    gt_durs = _gt_durations(task, lang)
    gt_raw = os.path.join(REPO, "results", f"gt_{task}", lang, "wav_res_ref_text.wer.raw")
    if gt_durs and os.path.isfile(gt_raw):
        rates = []
        for uid, d in parse_wer(gt_raw).items():
            dur = gt_durs.get(uid)
            nu = text_units(d.get("ref_text"))
            if dur and dur > 0.3 and nu > 0:
                rates.append(nu / dur)
        if len(rates) >= 20:
            rate = float(np.median(rates))
            _REF_RATE_CACHE[key] = rate
            return rate
    # Fall back to frozen FLEURS-R char rate (or script family default).
    rate = CHAR_RATE.get(base, 5.8 if base in CHAR_LANGS else 15.5)
    _REF_RATE_CACHE[key] = rate
    return rate


def _load_gen_report_flags(leaf_dir: str) -> dict[str, tuple[bool, bool]]:
    """`{uid: (runaway, truncated_at_cap)}` from `generation_report.json`, or `{}`."""
    p = os.path.join(leaf_dir, GEN_REPORT)
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            items = (json.load(fh) or {}).get("items") or {}
    except (OSError, ValueError):
        return {}
    return {
        uid: (bool(r.get("runaway")), bool(r.get("truncated_at_cap")))
        for uid, r in items.items()
    }


_LEAF_LEN_CACHE: dict[tuple[str, str | None, bool], dict] = {}


def _load_one_length_leaf(path: str, task: str | None, is_gt: bool) -> dict:
    key = (path, task, is_gt)
    hit = _LEAF_LEN_CACHE.get(key)
    if hit is not None:
        return hit
    exp_s, n_toks, edits, fails, tail50s, runaways = [], [], [], [], [], []
    leaf = os.path.dirname(path)
    lang = os.path.basename(leaf)
    base = base_lang(lang)
    t_key = task or os.path.basename(os.path.dirname(leaf))
    gt_durs = _gt_durations(t_key, lang) if t_key in ("clean", "in-the-wild") else {}
    rate = _ref_char_rate(t_key, lang)
    flags = {} if is_gt else _load_gen_report_flags(leaf)
    for uid, d in parse_wer(path).items():
        if d["sub"] is None:
            continue
        ref = d.get("ref_text") or ""
        hyp = d.get("hyp_text") or ""
        nt = max(len(prepare_tokens_fast(ref, base)), 1)
        e = round(d["sub"] * nt) + round(d["del"] * nt) + round(d["ins"] * nt)
        dur = gt_durs.get(uid)
        if dur is None:
            nu = text_units(ref)
            dur = (nu / rate) if nu > 0 else (nt / (2.5 if base not in CHAR_LANGS else 5.5))
        empty = (not hyp.strip()) or hyp.startswith("<UNSCOREABLE:")
        ra, trunc = flags.get(uid, (False, False))
        wer_v = d["wer"] if d["wer"] is not None else 1.0
        t50 = empty or (wer_v > 0.5)
        fl = t50 or ra or trunc
        exp_s.append(float(dur))
        n_toks.append(int(nt))
        edits.append(int(e))
        fails.append(1 if fl else 0)
        tail50s.append(1 if t50 else 0)
        runaways.append(1 if ra else 0)
    out = {
        "exp_s": np.asarray(exp_s, dtype=np.float64),
        "n_tok": np.asarray(n_toks, dtype=np.int32),
        "edits": np.asarray(edits, dtype=np.int32),
        "fail": np.asarray(fails, dtype=np.int8),
        "tail50": np.asarray(tail50s, dtype=np.int8),
        "runaway": np.asarray(runaways, dtype=np.int8),
        "has_runaway": bool(flags),
    }
    _LEAF_LEN_CACHE[key] = out
    return out


def load_length_records(raw_paths: list[str], task: str | None = None,
                        *, is_gt: bool = False) -> dict[str, np.ndarray]:
    """Extract per-utterance arrays `(exp_s, n_tok, edits, fail, tail50, runaway)` from `.wer.raw`,
    cached per leaf so aggregate and per-language slices parse each `.wer.raw` file once."""
    parts = [_load_one_length_leaf(p, task, is_gt) for p in raw_paths]
    if not parts:
        return {
            "exp_s": np.empty(0, dtype=np.float64), "n_tok": np.empty(0, dtype=np.int32),
            "edits": np.empty(0, dtype=np.int32), "fail": np.empty(0, dtype=np.int8),
            "tail50": np.empty(0, dtype=np.int8), "runaway": np.empty(0, dtype=np.int8),
            "has_runaway": False,
        }
    if len(parts) == 1:
        return parts[0]
    return {
        "exp_s": np.concatenate([p["exp_s"] for p in parts]),
        "n_tok": np.concatenate([p["n_tok"] for p in parts]),
        "edits": np.concatenate([p["edits"] for p in parts]),
        "fail": np.concatenate([p["fail"] for p in parts]),
        "tail50": np.concatenate([p["tail50"] for p in parts]),
        "runaway": np.concatenate([p["runaway"] for p in parts]),
        "has_runaway": any(p["has_runaway"] for p in parts),
    }


def summarize_by_length(rec: dict, axis: str, bins: tuple[tuple[str, float, float], ...],
                        rng: np.random.Generator, *, boot: int = LEN_BOOT) -> dict:
    """Aggregate failure & normalized edit rate across length/duration bins with bootstrap 95% CIs."""
    xs = rec[axis]
    n_tok = rec["n_tok"]
    edits = rec["edits"]
    fail = rec["fail"]
    tail50 = rec["tail50"]
    runaway = rec["runaway"]
    has_ra = bool(rec["has_runaway"])

    out_bins = []
    slope_xs, slope_ys, slope_ws = [], [], []
    short_rate, long_rate = None, None
    for b_label, lo, hi in bins:
        mask = (xs >= lo) & (xs < hi)
        n = int(mask.sum())
        if n < MIN_LEN_BIN_N:
            continue
        f_b = fail[mask].astype(np.float64)
        t_b = tail50[mask].astype(np.float64)
        e_b = edits[mask].astype(np.float64)
        nt_b = n_tok[mask].astype(np.float64)
        x_mean = float(xs[mask].mean())

        fail_pct = 100.0 * float(f_b.mean())
        t50_pct = 100.0 * float(t_b.mean())
        ra_pct = round(100.0 * float(runaway[mask].mean()), 2) if has_ra else None
        p_ge5 = 100.0 * float((e_b >= 5).mean())
        rate100 = 100.0 * float(e_b.sum()) / max(float(nt_b.sum()), 1.0)
        p99 = float(np.percentile(e_b, 99))

        # Exact O(1) binomial bootstrap for binary fail_pct, and exact multinomial bootstrap over
        # unique (edits, n_tok) integer pairs for rate100 (identical distribution, O(U) time).
        p_fail = float(f_b.mean())
        bf = 100.0 * rng.binomial(n, p_fail, size=boot) / float(n)
        pairs_arr = np.column_stack((edits[mask], n_tok[mask]))
        uniq, counts = np.unique(pairs_arr, axis=0, return_counts=True)
        w = rng.multinomial(n, counts / float(n), size=boot).astype(np.float64)
        u_vals = uniq.astype(np.float64)
        br = 100.0 * (w @ u_vals[:, 0]) / np.maximum(w @ u_vals[:, 1], 1.0)

        out_bins.append({
            "bin": b_label,
            "n": n,
            "mean_x": round(x_mean, 2),
            "fail_pct": round(fail_pct, 2),
            "fail_ci": [round(float(np.percentile(bf, 2.5)), 2),
                        round(float(np.percentile(bf, 97.5)), 2)],
            "tail50_pct": round(t50_pct, 2),
            "runaway_pct": ra_pct,
            "p_ge5": round(p_ge5, 2),
            "edits_per_100tok": round(rate100, 2),
            "rate_ci": [round(float(np.percentile(br, 2.5)), 2),
                        round(float(np.percentile(br, 97.5)), 2)],
            "p99": round(p99, 1),
        })
        if n >= 20:
            slope_xs.append(x_mean)
            slope_ys.append(fail_pct)
            slope_ws.append(float(n))
        if axis == "exp_s":
            if hi <= 8.0 and short_rate is None:
                short_rate = rate100
            if lo >= 12.0 and n >= 20:
                long_rate = rate100

    # Weighted linear slope of fail_pct per +10 units (+10s or +10 tokens).
    slope_per_10 = None
    if len(slope_xs) >= 2:
        sx = np.asarray(slope_xs, dtype=np.float64)
        sy = np.asarray(slope_ys, dtype=np.float64)
        sw = np.asarray(slope_ws, dtype=np.float64)
        xm = float(np.sum(sw * sx) / np.sum(sw))
        ym = float(np.sum(sw * sy) / np.sum(sw))
        denom = float(np.sum(sw * (sx - xm) ** 2))
        if denom > 1e-9:
            slope_per_10 = round(10.0 * float(np.sum(sw * (sx - xm) * (sy - ym)) / denom), 3)

    collapse_ratio = (round(long_rate / max(short_rate, 0.1), 2)
                      if (short_rate is not None and long_rate is not None) else None)
    return {
        "bins": out_bins,
        "fail_slope_per_10": slope_per_10,
        "collapse_ratio": collapse_ratio,
    }


def _attach_model_length_views(ds: dict, task: str, rng_len: np.random.Generator):
    """Attach `by_duration` and `by_tokens` to every series (aggregate and per-lang) of `ds`."""
    # Map display name -> results dir for this task
    name_to_dir: dict[str, str] = {}
    for eng in MODEL_ENGINE_GLOBS:
        for p in sorted(glob.glob(os.path.join(REPO, eng, task))):
            sdir = os.path.basename(os.path.dirname(p))
            if sdir.startswith("_") or is_reference(sdir):
                continue
            name_to_dir.setdefault(model_label(sdir), sdir)

    def _raw_paths_for(name: str, langs: list[str]) -> tuple[list[str], bool]:
        if name == "ground truth":
            return ([p for l in langs
                     if os.path.isfile(p := os.path.join(REPO, "results", f"gt_{task}", l,
                                                         "wav_res_ref_text.wer.raw"))], True)
        sdir = name_to_dir.get(name)
        if not sdir:
            return [], False
        return ([p for l in langs
                 if os.path.isfile(p := os.path.join(REPO, "results", sdir, task, l,
                                                     "wav_res_ref_text.wer.raw"))], False)

    for rec in ds["series"]:
        paths, is_gt = _raw_paths_for(rec["name"], rec["langs"])
        if not paths:
            continue
        lr = load_length_records(paths, task=task, is_gt=is_gt)
        rec["by_duration"] = summarize_by_length(lr, "exp_s", DURATION_BINS, rng_len)
        rec["by_tokens"] = summarize_by_length(lr, "n_tok", TOKEN_BINS, rng_len)

    for lang, recs in (ds.get("bylang") or {}).items():
        for rec in recs:
            paths, is_gt = _raw_paths_for(rec["name"], [lang])
            if not paths:
                continue
            lr = load_length_records(paths, task=task, is_gt=is_gt)
            rec["by_duration"] = summarize_by_length(lr, "exp_s", DURATION_BINS, rng_len)
            rec["by_tokens"] = summarize_by_length(lr, "n_tok", TOKEN_BINS, rng_len)


def _attach_gt_length_views(ds: dict, task: str, rng_len: np.random.Generator):
    """Attach `by_duration` and `by_tokens` to GT per-language datasets (`clean`, `in-the-wild`)."""
    for rec in ds["series"]:
        lang = rec["name"]
        p = os.path.join(REPO, "results", gt_wer_system(task), lang, "wav_res_ref_text.wer.raw")
        if not os.path.isfile(p):
            continue
        lr = load_length_records([p], task=task, is_gt=True)
        rec["by_duration"] = summarize_by_length(lr, "exp_s", DURATION_BINS, rng_len)
        rec["by_tokens"] = summarize_by_length(lr, "n_tok", TOKEN_BINS, rng_len)


def _duration_ladder_dataset(rng_len: np.random.Generator) -> dict | None:
    """Cross-family English duration ladder: `in-the-wild` + `longform_clean` (single request)
    plus `oration_clean` (sentence harness, explicitly marked)."""
    sys_dirs = sorted({
        sdir
        for p in glob.glob(os.path.join(REPO, "results", "*", "longform_clean", "en",
                                        "wav_res_ref_text.wer.raw"))
        if not ((sdir := Path(p).parts[-4]).startswith("_") or is_reference(sdir))
    })
    series = []
    for sdir in sys_dirs:
        p_itw = os.path.join(REPO, "results", sdir, "in-the-wild", "en", "wav_res_ref_text.wer.raw")
        p_vb = os.path.join(REPO, "results", sdir, "vbsent_clean", "en", "wav_res_ref_text.wer.raw")
        p_lf = os.path.join(REPO, "results", sdir, "longform_clean", "en", "wav_res_ref_text.wer.raw")
        p_or = os.path.join(REPO, "results", sdir, "oration_clean", "en", "wav_res_ref_text.wer.raw")
        if not os.path.isfile(p_lf):
            continue
        p_short = p_itw if os.path.isfile(p_itw) else (p_vb if os.path.isfile(p_vb) else None)
        short_task = "in-the-wild" if (p_short == p_itw) else "vbsent_clean"
        parts = []
        if p_short is not None:
            parts.append(load_length_records([p_short], task=short_task, is_gt=False))
        parts.append(load_length_records([p_lf], task="longform_clean", is_gt=False))
        if len(parts) == 1:
            lr = parts[0]
        else:
            lr = {
                "exp_s": np.concatenate([p["exp_s"] for p in parts]),
                "n_tok": np.concatenate([p["n_tok"] for p in parts]),
                "edits": np.concatenate([p["edits"] for p in parts]),
                "fail": np.concatenate([p["fail"] for p in parts]),
                "tail50": np.concatenate([p["tail50"] for p in parts]),
                "runaway": np.concatenate([p["runaway"] for p in parts]),
                "has_runaway": any(p["has_runaway"] for p in parts),
            }
        if lr["edits"].size == 0:
            continue
        base_rec = series_payload(lr["edits"], rng_len)
        base_rec["name"] = model_label(sdir)
        base_rec["model"] = sdir
        base_rec["langs"] = ["en"]
        base_rec["by_duration"] = summarize_by_length(lr, "exp_s", DURATION_BINS, rng_len)
        base_rec["by_tokens"] = summarize_by_length(lr, "n_tok", TOKEN_BINS, rng_len)
        if os.path.isfile(p_or):
            lr_or = load_length_records([p_or], task="oration_clean", is_gt=False)
            if lr_or["edits"].size > 0:
                or_sum = summarize_by_length(lr_or, "exp_s", (("4-6m (harness)", 60.0, math.inf),),
                                             rng_len)
                if or_sum["bins"]:
                    b = or_sum["bins"][0]
                    b["harness"] = True
                    base_rec["by_duration"]["bins"].append(b)
        series.append(base_rec)
    if not series:
        return None
    series.sort(key=lambda r: r["p99"])
    return {
        "key": "duration_ladder",
        "kind": "model",
        "label": "Duration ladder — English",
        "n_series": len(series),
        "n_utts": sum(r["n"] for r in series),
        "n_langs": 1,
        "series": series,
        "unit": "system",
        "basis": ("English utterances across single-request in-the-wild (2–25 s) and longform "
                  "(16–25 s), plus sentence-harnessed oration speeches (4–6 min, marked harness)"),
    }


# display series name -> raw results/ dir, filled while loading (series `name`s stay
# display labels; `model` carries the raw id the explorer names/colours from)
RAW_MODEL: dict[str, str | None] = {}
GT_TASK = {"models": "clean", "models_in-the-wild": "in-the-wild",
           "clean": "clean", "in-the-wild": "in-the-wild"}


def _tag_models(datasets):
    """Add the raw results/ id `model` to every series (labels/numbers untouched)."""
    backend = next(d for d in DATASETS if d["key"] == "backend")["models"]
    for ds in datasets:
        task = GT_TASK.get(ds["key"])
        recs = list(ds["series"]) + [r for rs in (ds.get("bylang") or {}).values() for r in rs]
        for r in recs:
            if "model" in r:
                continue
            if ds["kind"] == "gt":
                # GT sets: series are languages (or ASR backends) of the real recordings
                r["model"] = backend.get(r["name"]) if ds["key"] == "backend" else f"gt_{task}"
            elif r["name"] == "ground truth":
                r["model"] = f"gt_{task}"
            else:
                r["model"] = RAW_MODEL[r["name"]]


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    rng = np.random.default_rng(0)                        # seeded → reproducible CIs
    # The TTS-system datasets are listed first (the explorer's chip order, and it opens
    # on the first), but computed after the GT ones: they share one seeded rng, so the
    # computation order fixes every bootstrap CI and must not move.
    out = {
        "ks": KS,
        "duration_bins": [b[0] for b in DURATION_BINS],
        "token_bins": [b[0] for b in TOKEN_BINS],
        "datasets": [],
    }
    models = []
    for ds in DATASETS:
        if not _has_inputs(ds["globs"]):
            print(f"[reliability] {ds['key']}: no .raw inputs — skipped", file=sys.stderr)
            continue
        E, meta = tc.load_series(ds["globs"], ds["label_scheme"], None, ds["rename"], 0)
        d = _assemble(ds["key"], ds["label"], ds["kind"], E, meta, rng)
        if d is None:
            print(f"[reliability] {ds['key']}: loaded 0 series — skipped", file=sys.stderr)
            continue
        out["datasets"].append(d)
        print(f"[reliability] {ds['key']}: {d['n_series']} series · {d['n_utts']:,} utts")

    # model-wise datasets: one series per TTS system, with an all-languages picker.
    # One per generation task that has model outputs (read speech + in-the-wild).
    for key, label, task in [
        ("models", "Clean (FLEURS-R)", "clean"),
        ("models_in-the-wild", "In-The-Wild (YODAS3)", "in-the-wild"),
    ]:
        d = _model_dataset(key, label, rng, task=task)
        if d is None:
            print(f"[reliability] {key}: no model inputs — skipped", file=sys.stderr)
            continue
        models.append(d)
        nl = f" · per-lang {len(d['langs_list'])}" if d.get("langs_list") else ""
        print(f"[reliability] {key}: {d['n_series']} series · {d['n_utts']:,} utts{nl}")

    out["datasets"] = models + out["datasets"]

    d = _cross_dataset(rng)
    if d is None:
        print("[reliability] cross: no condition-cross leaves — skipped", file=sys.stderr)
    else:
        out["datasets"].append(d)
        print(f"[reliability] cross: {d['n_series']} series · {d['n_utts']:,} utts"
              f" · slices {len(d['langs_list'])}")

    # Attach length/duration conditioning using an independent RNG so existing p99 CIs stay exact.
    rng_len = np.random.default_rng(1)
    for ds in out["datasets"]:
        if ds["key"] == "models":
            _attach_model_length_views(ds, "clean", rng_len)
        elif ds["key"] == "models_in-the-wild":
            _attach_model_length_views(ds, "in-the-wild", rng_len)
        elif ds["key"] in ("clean", "in-the-wild"):
            _attach_gt_length_views(ds, ds["key"], rng_len)

    ladder = _duration_ladder_dataset(rng_len)
    if ladder is not None:
        # Place right after models_in-the-wild so it's easy to find in the dataset chips.
        pos = len(models)
        out["datasets"].insert(pos, ladder)
        print(f"[reliability] duration_ladder: {ladder['n_series']} series · {ladder['n_utts']:,} utts")

    _tag_models(out["datasets"])

    if not out["datasets"]:
        print("[reliability] no datasets had inputs — writing empty payload", file=sys.stderr)
    write_json_atomic(OUT, out, separators=(",", ":"))
    print(f"wrote {os.path.relpath(OUT, REPO)} "
          f"({os.path.getsize(OUT) / 1024:.0f} KB, {len(out['datasets'])} datasets)")


if __name__ == "__main__":
    main()
