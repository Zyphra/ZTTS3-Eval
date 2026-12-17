#!/usr/bin/env python
"""Aggregate the LACI ZONOS3 Mini study into report.md / report.json.

Reads, per leaf ``<root>/seed<s>/<arm>/<set>/<lang>``:

    wav_res_ref_text.wer.raw   per-utterance WER (required; a missing one exits 1)
    generation_report.json     n_runaway
    spk_simi_scores.txt        per-utterance speaker similarity (cosine x100)
    sota_mos_mean.txt          leaf MOS
    laci/<uid>.json            LACI driver record (arm zonos3_laci only)

Optional files that are absent show up as n/a. Skip / hallucination counts come
from utils.laci.failure_spans on utils.text_norm.prepare strings; rows whose
hypothesis is an ``<UNSCOREABLE:...>`` sentinel are counted as ``unscoreable`` and
excluded from span counts (they stay in WER_CLIP at 100, as the scorer imputed).

Run from the repo root with the repo ``.venv``:

    .venv/bin/python scripts/analysis/laci_report.py
"""
import argparse
import glob
import json
import os
import sys

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.per_uid import parse_spk, parse_wer, wer_clip  # noqa: E402

UNSCOREABLE_TAG = "<UNSCOREABLE"
LACI_ARM = "zonos3_laci"
WHOLE_ARM = "zonos3_whole"


def leaf_dir(root, seed, arm, set_, lang):
    return os.path.join(root, f"seed{seed}", arm, set_, lang)


def read_float(path):
    try:
        with open(path) as f:
            return float(f.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def load_leaf(path, lang):
    """One leaf -> dict of per-uid rows and leaf-level scalars."""
    from utils.laci import failure_spans  # lazy: keeps --help usable without it
    from utils.text_norm import prepare

    detail = parse_wer(os.path.join(path, "wav_res_ref_text.wer.raw"))
    spk = parse_spk(os.path.join(path, "spk_simi_scores.txt"))
    rows = {}
    for uid, d in detail.items():
        if d["wer"] is None:
            continue
        hyp = d["hyp_text"] or ""
        unscoreable = hyp.startswith(UNSCOREABLE_TAG)
        skips = halluc = None
        if not unscoreable:
            skips, halluc = failure_spans(prepare(d["ref_text"] or "", lang),
                                          prepare(hyp, lang), lang)
        rows[uid] = {"wer_clip": wer_clip(d["wer"]), "unscoreable": unscoreable,
                     "skips": skips, "halluc": halluc, "spk": spk.get(uid)}
    gen = read_json(os.path.join(path, "generation_report.json"))
    laci = {}
    for p in sorted(glob.glob(os.path.join(path, "laci", "*.json"))):
        rec = read_json(p)
        if rec is not None:
            laci[rec.get("uid", os.path.splitext(os.path.basename(p))[0])] = rec
    return {"rows": rows,
            "n_runaway": gen.get("n_runaway") if gen else None,
            "mos": read_float(os.path.join(path, "sota_mos_mean.txt")),
            "laci": laci}


def summarize_arm(arm, leaves):
    """leaves: {seed: leaf}. Pairs are (uid, seed)."""
    pairs = {(u, s): r for s, lf in leaves.items() for u, r in lf["rows"].items()}
    clips = [r["wer_clip"] for r in pairs.values()]
    by_item = {}
    for (u, s), r in pairs.items():
        by_item.setdefault(u, []).append(r["wer_clip"])
    scored = [r for r in pairs.values() if not r["unscoreable"]]
    spk = [r["spk"] for r in pairs.values() if r["spk"] is not None]
    runaways = [lf["n_runaway"] for lf in leaves.values() if lf["n_runaway"] is not None]
    mos = [lf["mos"] for lf in leaves.values() if lf["mos"] is not None]
    out = {
        "arm": arm,
        "n_pairs": len(pairs),
        "n_items": len(by_item),
        "wer_clip_mean": mean(clips),
        "wer_clip_worst_of_seeds": mean(max(v) for v in by_item.values()),
        "wer_clip_max": max(clips) if clips else None,
        "pairs_with_skip": sum(1 for r in scored if r["skips"] > 0),
        "pairs_with_halluc": sum(1 for r in scored if r["halluc"] > 0),
        "total_skips": sum(r["skips"] for r in scored),
        "total_halluc": sum(r["halluc"] for r in scored),
        "runaways": sum(runaways) if runaways else None,
        "unscoreable": sum(1 for r in pairs.values() if r["unscoreable"]),
        "spk_sim": mean(spk),
        "mos": mean(mos),
        "laci": None,
    }
    if arm == LACI_ARM:
        recs = [lf["laci"][u] for s, lf in leaves.items() for u in lf["rows"]
                if u in lf["laci"]]
        att = [r.get("attempts", 0) for r in recs]
        rows_final = sum(r.get("final_rows", 0) for r in recs)
        rows_gen = sum(r.get("generated_total", 0) for r in recs)
        out["laci"] = {
            "n_records": len(recs),
            "rollbacks_mean": mean(att),
            "rollbacks_max": max(att) if att else None,
            "capped_pairs": sum(1 for r in recs if r.get("capped")),
            "overhead": rows_gen / rows_final if rows_final else None,
            "generated_total": rows_gen,
            "final_rows": rows_final,
        }
    return out, pairs


def fmt(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_md(args, summaries, repaired, arms):
    L = [f"# LACI ZONOS3 Mini: {args.set}/{args.lang}", "",
         f"root `{args.root}`, seeds {' '.join(map(str, args.seeds))}. WER_CLIP in percent "
         "(per-utterance WER capped at 100). Skips/hallucinations are WER-alignment spans "
         + ("(>=15 deleted / >=30 inserted-or-substituted consecutive characters)."
            if args.lang in ("zh", "ja", "ko", "th") else
            "(>=10 deleted / >=20 inserted-or-substituted consecutive words)."), ""]
    hdr = ["arm", "pairs", "WER_CLIP mean", "worst-of-seeds", "WER_CLIP max",
           "pairs w/ skip", "pairs w/ halluc", "runaways", "unscoreable",
           "spk sim", "MOS"]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for s in summaries:
        L.append("| " + " | ".join([
            s["arm"], str(s["n_pairs"]), fmt(s["wer_clip_mean"]),
            fmt(s["wer_clip_worst_of_seeds"]), fmt(s["wer_clip_max"]),
            str(s["pairs_with_skip"]), str(s["pairs_with_halluc"]),
            fmt(s["runaways"]), str(s["unscoreable"]),
            fmt(s["spk_sim"]), fmt(s["mos"], 3)]) + " |")
    for s in summaries:
        if s["laci"]:
            c = s["laci"]
            L += ["", f"## LACI overhead ({s['arm']})", "",
                  "| records | rollbacks mean | rollbacks max | capped pairs | overhead (generated/final rows) |",
                  "|---|---|---|---|---|",
                  f"| {c['n_records']} | {fmt(c['rollbacks_mean'])} | {fmt(c['rollbacks_max'])} "
                  f"| {c['capped_pairs']} | {fmt(c['overhead'], 3)} |"]
    L += ["", f"## Pairs where {WHOLE_ARM} has a skip or hallucination", ""]
    if not repaired:
        L.append("None." if WHOLE_ARM in arms else f"`{WHOLE_ARM}` not among --arms.")
    else:
        hdr = ["uid", "seed", f"{WHOLE_ARM} skips", f"{WHOLE_ARM} halluc"] + \
              [f"WER_CLIP {a}" for a in arms]
        if LACI_ARM in arms:
            hdr.append("laci rollbacks")
        L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for r in repaired:
            cells = [r["uid"], str(r["seed"]), str(r["skips"]), str(r["halluc"])]
            cells += [fmt(r["wer_clip"].get(a)) for a in arms]
            if LACI_ARM in arms:
                cells.append(fmt(r.get("laci_rollbacks")))
            L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="results/_laci_zonos3")
    ap.add_argument("--set", default="oration_clean")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--arms", nargs="+", default=["zonos3", "zonos3_whole", "zonos3_laci"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/_laci_zonos3/report")
    args = ap.parse_args()

    missing = [leaf_dir(args.root, s, a, args.set, args.lang)
               for a in args.arms for s in args.seeds
               if not os.path.isfile(os.path.join(
                   leaf_dir(args.root, s, a, args.set, args.lang), "wav_res_ref_text.wer.raw"))]
    if missing:
        print("error: leaves lacking wav_res_ref_text.wer.raw:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 1

    summaries, all_pairs, laci_recs = [], {}, {}
    for arm in args.arms:
        leaves = {s: load_leaf(leaf_dir(args.root, s, arm, args.set, args.lang), args.lang)
                  for s in args.seeds}
        summary, pairs = summarize_arm(arm, leaves)
        summaries.append(summary)
        all_pairs[arm] = pairs
        if arm == LACI_ARM:
            laci_recs = {(u, s): lf["laci"][u] for s, lf in leaves.items()
                         for u in lf["rows"] if u in lf["laci"]}

    repaired = []
    for (u, s), r in sorted(all_pairs.get(WHOLE_ARM, {}).items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if r["unscoreable"] or not (r["skips"] or r["halluc"]):
            continue
        repaired.append({
            "uid": u, "seed": s, "skips": r["skips"], "halluc": r["halluc"],
            "wer_clip": {a: (all_pairs[a][(u, s)]["wer_clip"] if (u, s) in all_pairs[a] else None)
                         for a in args.arms},
            "laci_rollbacks": laci_recs[(u, s)].get("attempts") if (u, s) in laci_recs else None,
        })

    os.makedirs(args.out, exist_ok=True)
    md = render_md(args, summaries, repaired, args.arms)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({"root": args.root, "set": args.set, "lang": args.lang,
                   "seeds": args.seeds, "arms": summaries,
                   "whole_failure_pairs": repaired}, f, indent=2)
        f.write("\n")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
