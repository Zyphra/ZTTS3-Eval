#!/usr/bin/env python3
"""Build speaker-rarity stratified voice & WER readouts (`_cache/voice_rarity.json`).

Joins per-utterance `in-the-wild` scores (`spk_simi_scores.xutt.txt`,
`spk_simi_scores.txt`, `wav_res_ref_text.wer.raw`) against the prompt-speaker rarity
table produced by `scripts/prep/extract_speaker_rarity.py` (`_cache/speaker_rarity.tsv.gz`),
stratifying every system and the real-speech ground-truth ceiling across 5 rarity quintiles
(Q1 common -> Q5 rare) on three axes:
  - `train_q`: training-corpus MECT-B2 rarity (1 - top-50 cos to the corpus_10pct sample)
  - `knn_q`: within-language MECT-B2 k-NN rarity
  - `ac_q`: prompt acoustic extremity (F0 median, F0 IQR, speaking rate)

Bins are positional (Q1..Q5, labels once in `quintiles`). Seeded bootstrap CIs.

Usage:
    .venv/bin/python scripts/results_doc/build_voice_rarity.py
"""
from __future__ import annotations

import argparse
import collections
import datetime
import glob
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from scripts.results_doc.rd_common import is_reference, ordered_langs  # noqa: E402
from utils.atomic import write_json_atomic  # noqa: E402
from utils.benchmark import ITW_LANGS  # noqa: E402
from utils.per_uid import CI_SEED, parse_spk, parse_wer, wer_clip  # noqa: E402

CACHE_DIR = os.path.join(REPO, "scripts", "results_doc", "_cache")
DEFAULT_RARITY = os.path.join(CACHE_DIR, "speaker_rarity.tsv.gz")
OUT = os.path.join(CACHE_DIR, "voice_rarity.json")
# train-bank provenance that may ship (its store directory is a host path and stays out)
TRAIN_BANK_KEYS = ("available", "n_shards", "total_segments_in_store", "n_sampled", "dim")
MIN_LEAF_N = 200
BOOT = 1000

QUINTILE_LABELS = ["Q1 (common)", "Q2", "Q3", "Q4", "Q5 (rare)"]
AXES = (
    ("train_q", "train_rarity", "training rarity (corpus_10pct MECT-B2)"),
    ("knn_q", "knn_rarity", "within-lang k-NN rarity"),
    ("ac_q", "acoustic_ext", "acoustic extremity (F0 / pace)"),
)


def _r(v: float | None, nd: int = 2) -> float | None:
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), nd)


def load_rarity_table(path: str) -> tuple[dict[str, dict[str, dict]], dict]:
    """Load `speaker_rarity.tsv.gz` -> `{lang: {uid: {train_q, knn_q, ac_q, ...}}}`."""
    by_lang: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        idx = {k: i for i, k in enumerate(hdr)}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(hdr):
                continue
            lang = parts[idx["lang"]]
            uid = parts[idx["uid"]]

            def _flt(col: str) -> float | None:
                s = parts[idx[col]]
                return float(s) if s else None

            def _int(col: str) -> int:
                s = parts[idx[col]]
                return int(s) if s else 0

            by_lang[lang][uid] = {
                "train_rarity": _flt("train_rarity"),
                "knn_rarity": _flt("knn_rarity"),
                "acoustic_ext": _flt("acoustic_ext"),
                "train_q": _int("train_q"),
                "knn_q": _int("knn_q"),
                "ac_q": _int("ac_q"),
            }
    meta_p = path + ".meta.json"
    meta = {}
    if os.path.isfile(meta_p):
        with open(meta_p, encoding="utf-8") as fh:
            meta = json.load(fh)
    return dict(by_lang), meta


def _boot_mean_ci(vals: np.ndarray, rng: np.random.Generator, boot: int = BOOT) -> tuple[float | None, list[float] | None]:
    if vals.size == 0:
        return None, None
    mu = float(vals.mean())
    if vals.size < 4:
        return _r(mu), None
    # Exact analytical or chunked bootstrap for single-language slices (n <= 400 per quintile)
    idx = rng.integers(0, vals.size, size=(boot, vals.size))
    bm = vals[idx].mean(axis=1)
    return _r(mu), [_r(float(np.percentile(bm, 2.5))), _r(float(np.percentile(bm, 97.5)))]


def _summarize_leaf(
    rarity_lang: dict[str, dict],
    xutt_map: dict[str, float],
    spk_map: dict[str, float],
    wer_map: dict[str, dict],
    rng: np.random.Generator,
    *,
    is_gt: bool = False,
) -> dict:
    """Summarize one `(system, lang)` leaf across all 3 rarity axes and 5 quintiles."""
    out = {}
    for q_col, v_col, _label in AXES:
        bins = []
        for q in range(1, 6):
            xu_vals, sp_vals, gap_vals, wer_vals, rar_vals = [], [], [], [], []
            for uid, rinfo in rarity_lang.items():
                if rinfo[q_col] != q:
                    continue
                rv = rinfo[v_col]
                if rv is not None:
                    rar_vals.append(rv)
                if is_gt:
                    # For gt_in-the-wild, spk_simi_scores.txt IS two real recordings of the speaker.
                    v = spk_map.get(uid)
                    if v is not None:
                        xu_vals.append(v)
                else:
                    vx = xutt_map.get(uid)
                    vp = spk_map.get(uid)
                    if vx is not None:
                        xu_vals.append(vx)
                    if vp is not None:
                        sp_vals.append(vp)
                    if vx is not None and vp is not None:
                        gap_vals.append(vp - vx)
                wd = wer_map.get(uid)
                if wd and wd.get("wer") is not None:
                    wer_vals.append(wer_clip(wd["wer"]))

            xu_m, xu_ci = _boot_mean_ci(np.asarray(xu_vals, dtype=np.float64), rng)
            sp_m, sp_ci = _boot_mean_ci(np.asarray(sp_vals, dtype=np.float64), rng)
            gp_m, gp_ci = _boot_mean_ci(np.asarray(gap_vals, dtype=np.float64), rng)
            wr_m, wr_ci = _boot_mean_ci(np.asarray(wer_vals, dtype=np.float64), rng)
            bins.append({
                "n": max(len(xu_vals), len(wer_vals)),
                "mean_rarity": _r(float(np.mean(rar_vals)), 3) if rar_vals else None,
                "spk_xutt": xu_m,
                "spk_xutt_ci": xu_ci,
                "spk": sp_m,
                "spk_ci": sp_ci,
                "gap": gp_m,
                "gap_ci": gp_ci,
                "wer": wr_m,
                "wer_ci": wr_ci,
            })

        def _delta(k: str) -> float | None:
            a, b = bins[0].get(k), bins[4].get(k)
            return _r(b - a) if (a is not None and b is not None) else None

        out[q_col] = {
            "bins": bins,
            "delta_q5_q1": {
                "spk_xutt": _delta("spk_xutt"),
                "spk": _delta("spk"),
                "gap": _delta("gap"),
                "wer": _delta("wer"),
            },
        }
    return out


def _macro_aggregate(lang_records: list[dict], rng: np.random.Generator) -> dict:
    """Macro-average per-quintile metrics across languages with language-cluster bootstrap 95% CIs."""
    out = {}
    for q_col, _v_col, _label in AXES:
        bins = []
        for qi in range(5):
            row = {}
            ns = [lr[q_col]["bins"][qi]["n"] for lr in lang_records]
            row["n"] = int(sum(ns))
            rars = [lr[q_col]["bins"][qi]["mean_rarity"] for lr in lang_records
                    if lr[q_col]["bins"][qi]["mean_rarity"] is not None]
            row["mean_rarity"] = _r(float(np.mean(rars)), 3) if rars else None
            for metric in ("spk_xutt", "spk", "gap", "wer"):
                vals = np.asarray([
                    lr[q_col]["bins"][qi][metric]
                    for lr in lang_records
                    if lr[q_col]["bins"][qi][metric] is not None
                ], dtype=np.float64)
                mu, ci = _boot_mean_ci(vals, rng)
                row[metric] = mu
                row[f"{metric}_ci"] = ci
            bins.append(row)

        def _delta(k: str) -> float | None:
            a, b = bins[0].get(k), bins[4].get(k)
            return _r(b - a) if (a is not None and b is not None) else None

        out[q_col] = {
            "bins": bins,
            "delta_q5_q1": {
                "spk_xutt": _delta("spk_xutt"),
                "spk": _delta("spk"),
                "gap": _delta("gap"),
                "wer": _delta("wer"),
            },
        }
    return out


def build(rarity_path: str) -> dict:
    t0 = time.time()
    rarity_by_lang, meta = load_rarity_table(rarity_path)
    if not rarity_by_lang:
        raise RuntimeError(f"empty speaker rarity table: {rarity_path}")

    langs = ordered_langs(l for l in ITW_LANGS if l in rarity_by_lang)
    rng = np.random.default_rng(CI_SEED)

    # Discover all systems with in-the-wild speaker similarity scores
    sys_dirs = sorted({
        sdir
        for p in glob.glob(os.path.join(REPO, "results", "*", "in-the-wild", "*", "spk_simi_scores.xutt.txt"))
        if not ((sdir := Path(p).parts[-4]).startswith("_") or is_reference(sdir))
    })

    # Ground-truth real-speech ceiling per language
    gt_bylang: dict[str, dict] = {}
    for lang in langs:
        gdir = os.path.join(REPO, "results", "gt_in-the-wild", lang)
        spk_gt = parse_spk(os.path.join(gdir, "spk_simi_scores.txt"))
        wer_gt = parse_wer(os.path.join(gdir, "wav_res_ref_text.wer.raw"))
        if len(spk_gt) >= MIN_LEAF_N:
            gt_bylang[lang] = _summarize_leaf(rarity_by_lang[lang], {}, spk_gt, wer_gt, rng, is_gt=True)
    gt_all = _macro_aggregate(list(gt_bylang.values()), rng) if gt_bylang else None

    # Per-system per-language & macro aggregate
    bylang_rows: dict[str, list[dict]] = collections.defaultdict(list)
    sys_lang_axes: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    sys_lang_n: dict[str, dict[str, int]] = collections.defaultdict(dict)

    for sdir in sys_dirs:
        for lang in langs:
            ldir = os.path.join(REPO, "results", sdir, "in-the-wild", lang)
            xutt = parse_spk(os.path.join(ldir, "spk_simi_scores.xutt.txt"))
            spk = parse_spk(os.path.join(ldir, "spk_simi_scores.txt"))
            if len(xutt) < MIN_LEAF_N or len(spk) < MIN_LEAF_N:
                continue
            wer = parse_wer(os.path.join(ldir, "wav_res_ref_text.wer.raw"))
            axes_res = _summarize_leaf(rarity_by_lang[lang], xutt, spk, wer, rng, is_gt=False)
            n_leaf = len(xutt)
            sys_lang_axes[sdir][lang] = axes_res
            sys_lang_n[sdir][lang] = n_leaf
            bylang_rows[lang].append({
                "model": sdir,
                "n": n_leaf,
                "n_langs": 1,
                "axes": axes_res,
            })

    # Determine the shared macro basket (all ITW langs covered by >= 2 systems)
    full_basket = [l for l in langs if len(bylang_rows.get(l, [])) >= 2]
    agg_series = []
    for sdir in sys_dirs:
        cov = [l for l in full_basket if l in sys_lang_axes[sdir]]
        if len(cov) < len(full_basket):
            # Include partial systems only in per-lang views (same macro fairness rule as voice.js)
            continue
        axes_agg = _macro_aggregate([sys_lang_axes[sdir][l] for l in cov], rng)
        agg_series.append({
            "model": sdir,
            "n": int(sum(sys_lang_n[sdir][l] for l in cov)),
            "n_langs": len(cov),
            "axes": axes_agg,
        })

    def _sort_key(r: dict) -> tuple:
        q5 = r["axes"]["train_q"]["bins"][4].get("spk_xutt")
        q1 = r["axes"]["train_q"]["bins"][0].get("spk_xutt")
        v = q5 if q5 is not None else (q1 if q1 is not None else -1.0)
        return (-v, r["model"])

    agg_series.sort(key=_sort_key)
    for lang in bylang_rows:
        bylang_rows[lang].sort(key=_sort_key)

    avail_axes = [
        {"key": q_col, "metric": v_col, "label": label}
        for q_col, v_col, label in AXES
        if (q_col != "train_q" or (meta.get("train_bank") or {}).get("available", True))
    ]
    payload = {
        "generated": datetime.date.today().isoformat(),
        "task": "in-the-wild",
        "quintiles": QUINTILE_LABELS,
        "axes": avail_axes,
        "meta": {
            "n_langs": len(full_basket),
            "n_prompts": meta.get("n_prompts"),
            "checkpoint": meta.get("checkpoint", "mect_b2_vb2.pt"),
            "train_bank": {k: v for k, v in (meta.get("train_bank") or {}).items()
                           if k in TRAIN_BANK_KEYS},
        },
        "langs_list": [l for l in langs if l in bylang_rows],
        "gt": {"ALL": gt_all, **gt_bylang},
        "series": agg_series,
        "bylang": dict(bylang_rows),
    }
    print(f"[build_voice_rarity] {len(agg_series)} macro series ({len(full_basket)} langs), "
          f"{len(bylang_rows)} per-lang slices in {time.time() - t0:.1f}s")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rarity", default=DEFAULT_RARITY,
                    help="speaker rarity table from extract_speaker_rarity.py (default: %(default)s)")
    ap.add_argument("--out", default=OUT, help="output JSON path (default: %(default)s)")
    args = ap.parse_args()
    payload = build(args.rarity)
    write_json_atomic(args.out, payload, separators=(",", ":"))
    print(f"[build_voice_rarity] wrote {os.path.relpath(args.out, REPO)} "
          f"({os.path.getsize(args.out) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
