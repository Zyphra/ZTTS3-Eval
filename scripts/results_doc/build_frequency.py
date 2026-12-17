#!/usr/bin/env python3
"""Build the explorer's frequency-axis payload (`_cache/frequency.json`).

Measures token-level accuracy (and item-level reading-family accuracy for `homograph` and
`joyo`) as a function of training-corpus frequency (`f50`, `f90`) and training exposure count
(`e50`, `e90`), plus tail mass and frequency-order violations, against a token frequency
table extracted from the `corpus_10pct` training subsample (internal extractor
`scripts/prep/extract_corpus_10pct_freq.py`, not shipped) or any compatible TSV/JSONL table.

Reads:
  - `results/*/{in-the-wild,clean}/<lang>/wav_res_ref_text.wer.raw` (+ `gt_*` floors)
  - `results/*/{homograph_clean,joyo_clean}/<lang>/` (family item-frequency readouts)
  - the frequency table: `$ZTTS3_FREQ_TABLE`, default
    `assets/freq/corpus_10pct_eval_vocab.tsv.gz`, else `_cache/corpus_10pct_freq.tsv.gz`

Writes `scripts/results_doc/_cache/frequency.json` (published by `publish_snapshot.py`). The
payload holds aggregated band curves and fitted frontiers only, never per-token counts.

Usage:
    .venv/bin/python scripts/results_doc/build_frequency.py
    .venv/bin/python scripts/results_doc/build_frequency.py --freq-table path/to/freq.tsv.gz
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import glob
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from scripts.results_doc.build_conditions import Report  # noqa: E402
from scripts.results_doc.rd_common import is_reference, label as model_label, ordered_langs  # noqa: E402
from utils.atomic import write_json_atomic  # noqa: E402
from utils.benchmark import gt_wer_system, langs_for  # noqa: E402
from utils.freq import (  # noqa: E402
    CORPUS_BANDS,
    EXPOSURE_BANDS,
    RARE_LOG10_CUTOFF,
    FreqTable,
    _get_punct_table,
    align_ref_tokens,
    corpus_band_index,
    exposure_band_index,
    load_freq_table,
    prepare_tokens_fast,
    summarize_binned_axis,
    tail_mass_metrics,
)
from utils.per_uid import parse_wer  # noqa: E402
from utils.text_norm import base_lang  # noqa: E402

CACHE_DIR = os.path.join(REPO, "scripts", "results_doc", "_cache")
OUT = os.path.join(CACHE_DIR, "frequency.json")
FREQ_TABLE = (os.environ.get("ZTTS3_FREQ_TABLE")
              or os.path.join(REPO, "assets", "freq", "corpus_10pct_eval_vocab.tsv.gz"))
FULL_FREQ_TABLE = os.path.join(CACHE_DIR, "corpus_10pct_freq.tsv.gz")

MODEL_MIN_N = 200          # drop smoke leaves (matches build_reliability.py)
MIN_TRAIN_TOKENS = 10_000  # skip languages with negligible coverage in the frequency table
BOOT = 1000
FIT_BOOT = 300
SEED = 20260717
# One positional row per band in `by_corpus_band` / `by_exposure_band` (same order as the
# top-level `corpus_bands` / `exposure_bands`).
BAND_FIELDS = ("acc", "ci_lo", "ci_hi", "n_tok", "n_err")
GT_NAME = "ground truth"

# Shared copy-on-write across forked workers (zero pickling of the frequency table).
_TABLE: FreqTable | None = None
_LEAF_CACHE: dict[str, dict] = {}


def _summarize_job(args):
    tag, name, model, paths, boot = args
    mats = [_LEAF_CACHE[p] for p in paths]
    return tag, summarize_from_leaf_mats(name, model, mats, boot=boot)


def resolve_freq_table_path(explicit: str | None) -> str | None:
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    for cand in (FREQ_TABLE, FULL_FREQ_TABLE):
        if os.path.isfile(cand):
            return cand
    return None


def _compact_bands(bands: list[dict]) -> list[list]:
    """One `BAND_FIELDS` row per band; band keys and labels live once at the top level."""
    return [[b["acc"], *(b["ci"] or (None, None)), b["n_tok"], b["n_err"]] for b in bands]


def _threshold(th: dict | None) -> dict | None:
    if th is None:
        return None
    return {k: th[k] for k in ("log10", "val", "ci_log10", "censored", "range_log10")}


def _mode_record(corp: dict, exp: dict) -> dict:
    """The per-mode readouts the frequency view and `build_scaling.py` read."""
    tm = tail_mass_metrics(corp, RARE_LOG10_CUTOFF)
    return {
        "f50": _threshold(corp["x50"]), "f90": _threshold(corp["x90"]),
        "e50": _threshold(exp["x50"]), "e90": _threshold(exp["x90"]),
        "tail_mass": {k: tm[k] for k in ("err_share_unseen", "err_share_rare",
                                         "rare_tok_share", "rare_err_pp")},
        "order_viol": {k: corp["order_viol"][k] for k in ("kendall_tau", "pair_viol_rate")},
        "exposure_order_viol": {"kendall_tau": exp["order_viol"]["kendall_tau"]},
        "by_corpus_band": _compact_bands(corp["bands"]),
        "by_exposure_band": _compact_bands(exp["bands"]),
    }


def _reduce_leaf(args):
    """Worker: align one `.wer.raw` leaf and reduce straight to compact `(n_utts, 8)` band
    matrices for both `sub10` and `full_est` (avoids pickling millions of token strings)."""
    path, lang = args
    table = _TABLE
    base = base_lang(lang)
    nb_c, nb_e = len(CORPUS_BANDS), len(EXPOSURE_BANDS)

    raw = parse_wer(path)
    items = [(uid, d) for uid, d in raw.items() if d["sub"] is not None]
    n_max = len(items)
    if n_max == 0:
        return path, None

    # Preallocate compact matrices for both sub10 and full_est.
    ch_s = np.zeros((n_max, nb_c), dtype=np.int32)
    ct_s = np.zeros((n_max, nb_c), dtype=np.int32)
    cx_s = np.zeros((n_max, nb_c), dtype=np.float64)
    eh_s = np.zeros((n_max, nb_e), dtype=np.int32)
    et_s = np.zeros((n_max, nb_e), dtype=np.int32)
    ex_s = np.zeros((n_max, nb_e), dtype=np.float64)

    ch_f = np.zeros((n_max, nb_c), dtype=np.int32)
    ct_f = np.zeros((n_max, nb_c), dtype=np.int32)
    cx_f = np.zeros((n_max, nb_c), dtype=np.float64)
    eh_f = np.zeros((n_max, nb_e), dtype=np.int32)
    et_f = np.zeros((n_max, nb_e), dtype=np.int32)
    ex_f = np.zeros((n_max, nb_e), dtype=np.float64)

    n_utts = 0
    n_tok = 0
    n_err = 0
    n_unseen = 0
    lookup = table.lookup

    for _uid, d in items:
        toks, _n_ins = align_ref_tokens(d["ref_text"] or "", d["hyp_text"] or "", base)
        if not toks:
            continue
        i = n_utts
        n_utts += 1
        for tok, hit in toks:
            f_sub, f_ful, c_sub, c_ful = lookup(lang, tok)
            n_tok += 1
            if not hit:
                n_err += 1
            if c_sub <= 0.0:
                n_unseen += 1

            bc_s = corpus_band_index(f_sub)
            ct_s[i, bc_s] += 1
            if hit:
                ch_s[i, bc_s] += 1
            if bc_s > 0:
                cx_s[i, bc_s] += math.log10(f_sub)
            be_s = exposure_band_index(c_sub)
            et_s[i, be_s] += 1
            if hit:
                eh_s[i, be_s] += 1
            if be_s > 0:
                ex_s[i, be_s] += math.log10(c_sub)

            bc_f = corpus_band_index(f_ful)
            ct_f[i, bc_f] += 1
            if hit:
                ch_f[i, bc_f] += 1
            if bc_f > 0:
                cx_f[i, bc_f] += math.log10(f_ful)
            be_f = exposure_band_index(c_ful)
            et_f[i, be_f] += 1
            if hit:
                eh_f[i, be_f] += 1
            if be_f > 0:
                ex_f[i, be_f] += math.log10(c_ful)

    if n_utts == 0:
        return path, None
    return path, {
        "n_utts": n_utts, "n_tok": n_tok, "n_err": n_err, "n_unseen": n_unseen,
        "sub10": (ch_s[:n_utts], ct_s[:n_utts], cx_s[:n_utts],
                  eh_s[:n_utts], et_s[:n_utts], ex_s[:n_utts]),
        "full_est": (ch_f[:n_utts], ct_f[:n_utts], cx_f[:n_utts],
                     eh_f[:n_utts], et_f[:n_utts], ex_f[:n_utts]),
    }


def summarize_from_leaf_mats(
    name: str,
    model: str,
    leaf_mats: list[dict],
    *,
    boot: int = BOOT,
    seed: int = SEED,
) -> dict:
    """Summarize one or more concatenated leaf matrix bundles into a compact series record."""
    n_utts = sum(m["n_utts"] for m in leaf_mats)
    n_tok = sum(m["n_tok"] for m in leaf_mats)
    n_err = sum(m["n_err"] for m in leaf_mats)
    n_unseen = sum(m["n_unseen"] for m in leaf_mats)

    rec = {
        "name": name, "model": model,
        "n_utts": n_utts, "n_tokens": n_tok,
        "token_acc": round(100.0 * (n_tok - n_err) / n_tok, 2) if n_tok else None,
        "unseen_rate": round(100.0 * n_unseen / n_tok, 2) if n_tok else None,
        "modes": {},
    }
    for mode in ("sub10", "full_est"):
        if len(leaf_mats) == 1:
            ch, ct, cx, eh, et, ex = leaf_mats[0][mode]
        else:
            ch = np.vstack([m[mode][0] for m in leaf_mats])
            ct = np.vstack([m[mode][1] for m in leaf_mats])
            cx = np.vstack([m[mode][2] for m in leaf_mats])
            eh = np.vstack([m[mode][3] for m in leaf_mats])
            et = np.vstack([m[mode][4] for m in leaf_mats])
            ex = np.vstack([m[mode][5] for m in leaf_mats])
        corp = summarize_binned_axis(ch, ct, cx, CORPUS_BANDS, boot=boot, seed=seed, fit_boot=FIT_BOOT)
        exp = summarize_binned_axis(eh, et, ex, EXPOSURE_BANDS, boot=boot, seed=seed + 17, fit_boot=FIT_BOOT)
        rec["modes"][mode] = _mode_record(corp, exp)
    return rec


def _sort_series(series: list[dict]) -> list[dict]:
    def key(r):
        m = r["modes"]["sub10"]
        f90 = m.get("f90") or {}
        f50 = m.get("f50") or {}
        v = f90.get("log10") if f90.get("log10") is not None else f50.get("log10")
        return (v if v is not None else 99.0, -(r.get("token_acc") or 0.0), r["name"])
    return sorted(series, key=key)


def build_task_dataset(
    key: str,
    label: str,
    task: str,
    table: FreqTable,
    leaf_cache: dict[str, dict],
    *,
    boot: int = BOOT,
    workers: int = 32,
) -> dict | None:
    basket_all = langs_for(task)
    per_model: dict[str, dict[str, str]] = collections.defaultdict(dict)
    small: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(REPO, "results", "*", task, "*", "wav_res_ref_text.wer.raw"))):
        parts = Path(path).parts
        sys_dir, lang = parts[-4], parts[-2]
        if sys_dir.startswith("_") or is_reference(sys_dir):
            continue
        mat = leaf_cache.get(path)
        if not mat:
            continue
        if mat["n_utts"] < MODEL_MIN_N:
            small[sys_dir][lang] = mat["n_utts"]
            continue
        per_model[sys_dir][lang] = path

    freq_langs = {
        l for l in basket_all
        if table.has_lang(l) and (
            table.lang_total_tokens(l, "sub10") >= MIN_TRAIN_TOKENS
            or table.lang_total_tokens(l, "sub10") == 0
        )
    }
    if not freq_langs:
        return None

    agg_langs = ordered_langs(
        l for l in freq_langs if sum(1 for m in per_model.values() if l in m) >= 2
    )
    all_langs = ordered_langs(
        l for l in freq_langs if any(l in m for m in per_model.values())
    )
    if not all_langs:
        return None

    gt_model = gt_wer_system(task)   # clean: the held-out dev+test floor
    gt_paths = {
        l: p for l in all_langs
        if (p := os.path.join(REPO, "results", gt_model, l, "wav_res_ref_text.wer.raw")) in leaf_cache
    }

    jobs = []
    not_shown: dict[str, list[dict]] = collections.defaultdict(list)
    if agg_langs:
        for sys_dir, lang_map in sorted(per_model.items()):
            if not set(agg_langs) <= set(lang_map):
                have = sum(1 for l in agg_langs if l in lang_map)
                not_shown["ALL"].append({
                    "model": sys_dir,
                    "reason": f"covers {have}/{len(agg_langs)} languages — pick a language"})
                continue
            jobs.append((("agg", None), model_label(sys_dir), sys_dir,
                         [lang_map[l] for l in agg_langs], boot))
        if set(agg_langs) <= set(gt_paths):
            jobs.append((("agg", None), GT_NAME, gt_model,
                         [gt_paths[l] for l in agg_langs], boot))

    for l in all_langs:
        for sys_dir, lang_map in sorted(per_model.items()):
            if l in lang_map:
                jobs.append((("lang", l), model_label(sys_dir), sys_dir, [lang_map[l]], boot))
        for sys_dir in sorted(small):
            if l in small[sys_dir]:
                not_shown[l].append({
                    "model": sys_dir,
                    "reason": f"{small[sys_dir][l]} scored utterances (< {MODEL_MIN_N})"})
        if l in gt_paths:
            jobs.append((("lang", l), GT_NAME, gt_model, [gt_paths[l]], boot))

    global _LEAF_CACHE
    _LEAF_CACHE = leaf_cache
    agg_series = []
    bylang: dict[str, list[dict]] = collections.defaultdict(list)
    if workers > 1 and len(jobs) > 4:
        ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            results = list(ex.map(_summarize_job, jobs, chunksize=4))
    else:
        results = [_summarize_job(j) for j in jobs]
    for (kind_tag, lang_tag), rec in results:
        if kind_tag == "agg":
            agg_series.append(rec)
        else:
            bylang[lang_tag].append(rec)

    agg_series = _sort_series(agg_series)
    bylang_sorted = {l: _sort_series(bylang[l]) for l in all_langs if bylang.get(l)}

    return {
        "key": key,
        "kind": "board",
        "label": label,
        "n_langs": len(agg_langs),
        "langs_list": [l for l in all_langs if l in bylang_sorted],
        "skipped_langs": ordered_langs(l for l in basket_all if l not in freq_langs),
        "series": agg_series,
        "bylang": bylang_sorted,
        "not_shown": dict(not_shown),
    }


def _family_target_tokens(family: str, lang: str) -> dict[str, list[str]]:
    p = os.path.join(REPO, "data", f"{family}_clean", lang, "provenance.json")
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    items = data if isinstance(data, list) else data.get("items", [])
    base = base_lang(lang)
    out = {}
    for it in items:
        uid = it.get("uttid")
        if not uid:
            continue
        raw = (it.get("homograph") if family == "homograph" else it.get("kanji")) or it.get("category") or ""
        toks = prepare_tokens_fast(str(raw), base)
        if toks:
            out[uid] = toks
    return out


def _item_freq_from_tokens(toks: list[str], lang: str, table: FreqTable, use_full: bool) -> tuple[float, float]:
    vals = []
    for t in toks:
        f_sub, f_ful, c_sub, c_ful = table.lookup(lang, t)
        vals.append((f_ful if use_full else f_sub, c_ful if use_full else c_sub))
    if not vals:
        return 0.0, 0.0
    return min(v[0] for v in vals), min(v[1] for v in vals)


def build_family_frequency_dataset(
    family: str,
    label: str,
    table: FreqTable,
    *,
    boot: int = BOOT,
) -> dict | None:
    rep = Report(families=(family,))
    set_ = f"{family}_clean"
    langs = [l for l in ordered_langs(rep.langs(set_)) if table.has_lang(l)]
    if not langs:
        return None
    metric_key = "gop" if family == "homograph" else "joyo"

    bylang = {}
    not_shown: dict[str, list[dict]] = {}
    for lang in langs:
        targets = _family_target_tokens(family, lang)
        if not targets:
            continue
        recs = []
        missing = []
        U = rep.universe(set_, lang)
        for sys_dir in rep.systems:
            if not rep.supports(sys_dir, set_, lang):
                continue
            tr = rep.trials(sys_dir, set_, lang, metric_key)
            if tr is None or not tr.keys:
                missing.append({"model": sys_dir, "reason": "not scored"})
                continue
            if len(tr.keys) < 0.98 * len(U):
                missing.append({"model": sys_dir,
                                "reason": f"partly scored {len(tr.keys)}/{len(U)}"})
                continue
            item_p = tr.T.mean(axis=1)
            matched = [(tr.keys[i], float(item_p[i]), targets[tr.keys[i]])
                       for i in range(len(tr.keys)) if tr.keys[i] in targets]
            if not matched:
                continue
            n_it = len(matched)
            rec = {"name": model_label(sys_dir), "model": sys_dir,
                   "n_utts": n_it, "n_tokens": n_it,
                   "token_acc": round(100.0 * float(np.mean([p for _, p, _ in matched])), 2),
                   "modes": {}}
            for mode, use_full in (("sub10", False), ("full_est", True)):
                ch = np.zeros((n_it, len(CORPUS_BANDS)), dtype=np.float64)
                ct = np.zeros((n_it, len(CORPUS_BANDS)), dtype=np.float64)
                cx = np.zeros((n_it, len(CORPUS_BANDS)), dtype=np.float64)
                eh = np.zeros((n_it, len(EXPOSURE_BANDS)), dtype=np.float64)
                et = np.zeros((n_it, len(EXPOSURE_BANDS)), dtype=np.float64)
                ex = np.zeros((n_it, len(EXPOSURE_BANDS)), dtype=np.float64)
                n_unseen = 0
                for idx, (_uid, p_ok, toks) in enumerate(matched):
                    freq, cnt = _item_freq_from_tokens(toks, lang, table, use_full)
                    if cnt <= 0.0:
                        n_unseen += 1
                    bc = corpus_band_index(freq)
                    ct[idx, bc] = 1.0
                    ch[idx, bc] = p_ok
                    if bc > 0:
                        cx[idx, bc] = math.log10(freq)
                    be = exposure_band_index(cnt)
                    et[idx, be] = 1.0
                    eh[idx, be] = p_ok
                    if be > 0:
                        ex[idx, be] = math.log10(cnt)
                corp = summarize_binned_axis(ch, ct, cx, CORPUS_BANDS, boot=boot, seed=SEED, fit_boot=FIT_BOOT)
                exp = summarize_binned_axis(eh, et, ex, EXPOSURE_BANDS, boot=boot, seed=SEED + 17, fit_boot=FIT_BOOT)
                rec["modes"][mode] = _mode_record(corp, exp)
                if mode == "sub10":
                    rec["unseen_rate"] = round(100.0 * n_unseen / n_it, 2)
            recs.append(rec)
        if recs:
            bylang[lang] = _sort_series(recs)
            if missing:
                not_shown[lang] = missing

    if not bylang:
        return None
    langs_ok = [l for l in langs if l in bylang]
    return {
        "key": f"family_{family}",
        "kind": "family",
        "label": label,
        "n_langs": len(langs_ok),
        "langs_list": langs_ok,
        "bylang": bylang,
        "not_shown": not_shown,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--freq-table", default=None,
                    help="frequency TSV.gz/TSV/JSONL path (default: $ZTTS3_FREQ_TABLE, else "
                         "assets/freq/corpus_10pct_eval_vocab.tsv.gz, else _cache/corpus_10pct_freq.tsv.gz)")
    ap.add_argument("--out", default=OUT, help="output JSON path (default: %(default)s)")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    fpath = resolve_freq_table_path(args.freq_table)
    if fpath is None:
        print("[build_frequency] no frequency table found — set ZTTS3_FREQ_TABLE or pass --freq-table",
              file=sys.stderr)
        return 1

    print(f"[build_frequency] loading frequency table: {os.path.relpath(fpath, REPO)}", flush=True)
    table = load_freq_table(fpath)
    print(f"[build_frequency] loaded {len(table.by_lang)} langs "
          f"({sum(len(v) for v in table.by_lang.values()):,} entries) in {time.time() - t0:.1f}s", flush=True)

    global _TABLE
    _TABLE = table
    _get_punct_table()

    raw_jobs = []
    for task in ("in-the-wild", "clean"):
        for path in sorted(glob.glob(os.path.join(REPO, "results", "*", task, "*", "wav_res_ref_text.wer.raw"))):
            parts = Path(path).parts
            sys_dir, lang = parts[-4], parts[-2]
            if not (sys_dir.startswith("_") or is_reference(sys_dir)) and table.has_lang(lang):
                raw_jobs.append((path, lang))
        for path in sorted(glob.glob(os.path.join(REPO, "results", gt_wer_system(task), "*", "wav_res_ref_text.wer.raw"))):
            lang = Path(path).parts[-2]
            if table.has_lang(lang):
                raw_jobs.append((path, lang))

    print(f"[build_frequency] aligning & reducing {len(raw_jobs)} leaves ({args.workers} workers)...", flush=True)
    leaf_cache: dict[str, dict] = {}
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for path, mat in ex.map(_reduce_leaf, raw_jobs, chunksize=4):
            if mat is not None:
                leaf_cache[path] = mat
    print(f"[build_frequency] reduced {len(leaf_cache)} leaves in {time.time() - t0:.1f}s", flush=True)

    datasets = []
    for key, label, task in (
        ("models", "Clean (FLEURS-R)", "clean"),
        ("models_in-the-wild", "In-The-Wild (YODAS3)", "in-the-wild"),
    ):
        ds = build_task_dataset(key, label, task, table, leaf_cache,
                                boot=args.boot, workers=args.workers)
        if ds is not None:
            datasets.append(ds)
            print(f"[build_frequency] {key}: {len(ds['series'])} series · {ds['n_langs']} agg langs "
                  f"· {len(ds['langs_list'])} per-lang slices ({time.time() - t0:.1f}s)", flush=True)

    for fam, label in (
        ("homograph", "Homographs — target-word frequency"),
        ("joyo", "Jōyō kanji — kanji frequency"),
    ):
        ds = build_family_frequency_dataset(fam, label, table, boot=args.boot)
        if ds is not None:
            datasets.append(ds)
            print(f"[build_frequency] family_{fam}: {len(ds['langs_list'])} langs ({time.time() - t0:.1f}s)", flush=True)

    payload = {
        "generated": datetime.date.today().isoformat(),
        "default_exposure_mode": "sub10",
        "rare_cutoff_log10": RARE_LOG10_CUTOFF,
        "table_source": (table.meta or {}).get("source", os.path.basename(fpath)),
        "corpus_bands": [{"key": b["key"], "label": b["label"]} for b in CORPUS_BANDS],
        "exposure_bands": [{"key": b["key"], "label": b["label"]} for b in EXPOSURE_BANDS],
        "band_fields": list(BAND_FIELDS),
        "datasets": datasets,
    }
    write_json_atomic(args.out, payload, separators=(",", ":"))
    print(f"[build_frequency] wrote {os.path.relpath(args.out, REPO)} "
          f"({os.path.getsize(args.out) / 1024:.0f} KB, {len(datasets)} datasets) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
