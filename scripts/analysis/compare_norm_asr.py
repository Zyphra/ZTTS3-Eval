#!/usr/bin/env python3
"""Compare the two transcript channels of the norm families, unit by unit.

`norm_eval.json` grades the WER pass's transcript (Qwen3-ASR, written form);
`norm_eval.spoken.json` grades the spoken-form scorer's (Parakeet-CTC, words only;
scripts/score/score_norm.py --asr spoken). A unit the written-form ASR got right but wrote
as digits or an abbreviation ("$100", "No. 1", "St.") is *hidden*: its value is
graded, but not how it was read. This script reports, per leaf:

  written   span accuracy from the written-form transcript (the published number)
  spoken    span accuracy from the spoken-form transcript
  verified  a unit counts as correct only if the written-form ASR got it right AND
            either wrote it in words (its reading is then known) or the spoken-form
            ASR also got it right. The spoken channel is consulted only where the
            written one could not see the reading. `electronic` units are verified
            on the written channel alone (Parakeet drops "dot").
  hidden    units correct-but-hidden in the written channel, and how many of them
            the spoken channel grades as errors
  heard     units correct-in-words in the written channel, and how many the spoken
            channel disagrees on: an upper bound on the spoken channel's own error
            rate, since there the reading is already known

    python scripts/analysis/compare_norm_asr.py 'results/*/norm*_*/en' --examples 40
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils import norm_eval as N  # noqa: E402


def _items(path):
    with open(path, encoding="utf-8") as f:
        return {it["uttid"]: it for it in json.load(f)["items"]}


def compare_leaf(leaf):
    """`(units, regions)` of one leaf, or None. `units` are the paired unit records
    of the two channels (`N.verified_units`); `regions` pairs their regions, for
    examples."""
    a, b = Path(leaf) / "norm_eval.json", Path(leaf) / "norm_eval.spoken.json"
    if not (a.is_file() and b.is_file()):
        return None
    qa, qb = _items(a), _items(b)
    regions = []
    for u, it in qa.items():
        if u in qb:
            regions += zip(it["spans"], qb[u]["spans"])
    return N.verified_units(qa, qb), regions


def tally(units):
    c = Counter()
    for r in units:
        if r["artifact"]:
            continue
        q_ok, p_ok, hidden = r["written_ok"], r["spoken_ok"], r["hidden"]
        c["n"] += 1
        c["written"] += q_ok
        c["spoken"] += p_ok
        c["verified"] += r["verified_ok"]
        c["hidden"] += hidden
        c["hidden_spoken_err"] += hidden and not p_ok
        c["heard"] += q_ok and not hidden
        c["heard_spoken_err"] += q_ok and not hidden and not p_ok
        c["written_err_spoken_ok"] += (not q_ok) and p_ok
    return c


def _pct(k, n):
    return f"{100 * k / n:.1f}" if n else "-"


def row(name, c, ci=True):
    ver = _pct(c["verified"], c["n"])
    if ci:
        lo, hi = N.wilson(c["verified"], c["n"])
        ver += f" [{lo:.1f}, {hi:.1f}]"
    return (f"| `{name}` | {c['n']} | {_pct(c['written'], c['n'])} | {_pct(c['spoken'], c['n'])} | "
            f"{ver} | {c['hidden_spoken_err']}/{c['hidden']} | "
            f"{c['heard_spoken_err']}/{c['heard']} | {c['written_err_spoken_ok']} |")


_COLS = ("| units | written | spoken | verified{} | hidden: spoken err | heard: spoken err | "
         "written err, spoken ok |\n|---|---:|---:|---:|---|---:|---:|---:|")
HEADER = "| leaf " + _COLS.format(" [CI95]")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("leaves", nargs="+", help="leaf dirs results/<sys>/<set>/<lang>; globs allowed")
    ap.add_argument("--by-system", action="store_true",
                    help="also pool the published leaves (no `__` cross-channel) per "
                         "system x family")
    ap.add_argument("--examples", type=int, default=0,
                    help="print the N most frequent hidden units the spoken channel "
                         "grades as errors (written form -> spoken transcript)")
    args = ap.parse_args()
    leaves = sorted({p for pat in args.leaves for p in (glob.glob(pat) or [pat])})
    pooled, revealed = defaultdict(Counter), Counter()
    print(HEADER)
    for leaf in leaves:
        got = compare_leaf(leaf)
        if got is None:
            print(f"[compare] skip {leaf}: needs norm_eval.json and norm_eval.spoken.json",
                  file=sys.stderr)
            continue
        units, regions = got
        c = tally(units)
        name = os.path.relpath(leaf, REPO) if os.path.isabs(leaf) else leaf
        print(row(name, c))
        parts = Path(name).parts
        if "__" not in parts[-2]:
            pooled[(parts[-3], parts[-2].split("_")[0])] += c
        for sq, sp in regions:
            if (sq["verdict"] == "correct" and sq["strict"] is None
                    and sp["verdict"] not in ("correct", "asr_artifact")):
                revealed[(sq["written"], sp["hyp_text"])] += 1
    if args.by_system:
        # pooled over reference conditions, which share items: no interval
        print("\n| system / family " + _COLS.format(""))
        for (sysname, fam), c in sorted(pooled.items()):
            print(row(f"{sysname} / {fam}", c, ci=False))
    if args.examples:
        print("\nmost frequent hidden regions graded wrong in the spoken channel:")
        for (w, h), n in revealed.most_common(args.examples):
            print(f"{n:5}  [{w}] -> {h!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
