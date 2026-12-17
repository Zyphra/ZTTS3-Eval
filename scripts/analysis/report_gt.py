#!/usr/bin/env python3
"""Print the ground-truth baselines with 95% CIs, straight from the committed
metric files (no re-scoring). WER + CI come from each leaf's
`wav_res_ref_text.wer` footer (written by average_wer.py); SOTA-MOS + CI from
`sota_mos_mean.txt` / `sota_mos_ci.txt` (written by score_sota_mos.py).

    python scripts/analysis/report_gt.py                 # both GT sets
    python scripts/analysis/report_gt.py --set clean     # gt_clean only
    python scripts/analysis/report_gt.py --sort lang     # sort by lang instead of WER

Backend column B: utils/benchmark.py asr_backend -- Q = Qwen3-ASR (QWEN_LANGS), F =
fluid-speech-pro (FLUID_LANGS, English), W = Whisper large-v3 forced-language, O = omniASR
on held-out FLEURS data (OMNIASR_LANG_CODE; see docs/asr_whisper_vs_qwen.md).
"""
import argparse
import glob
import os
import re
import sys

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.benchmark import asr_backend  # noqa: E402

BACKEND_LETTER = {"omniasr": "O", "qwen": "Q", "fluid": "F", "whisper": "W"}
SETS = {"clean": "gt_clean", "in-the-wild": "gt_in-the-wild"}

WER_RE = re.compile(r"^WER:\s*([\d.]+)")
WER_CI_RE = re.compile(r"WER_CI95:\s*\[([\d.]+),\s*([\d.]+)\]")
MOS_CI_RE = re.compile(r"CI95\s+([\d.]+)\s+([\d.]+)")


def _last(path, pred):
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return None
    for ln in reversed(lines):
        if pred(ln):
            return ln
    return None


def read_leaf(d):
    werf = os.path.join(d, "wav_res_ref_text.wer")
    wl = _last(werf, lambda x: x.startswith("WER:"))
    if not wl:
        return None
    wer = float(WER_RE.match(wl).group(1))
    cil = _last(werf, lambda x: x.startswith("WER_CI95:"))
    wer_ci = tuple(map(float, WER_CI_RE.search(cil).groups())) if cil else None
    mos = mos_ci = None
    mf = os.path.join(d, "sota_mos_mean.txt")
    if os.path.exists(mf):
        try: mos = float(open(mf).read().strip())
        except ValueError: pass
    mc = os.path.join(d, "sota_mos_ci.txt")
    if os.path.exists(mc):
        m = MOS_CI_RE.search(open(mc).read())
        if m: mos_ci = tuple(map(float, m.groups()))
    raw = os.path.join(d, "wav_res_ref_text.wer.raw")
    n = sum(1 for _ in open(raw)) if os.path.exists(raw) else None
    return dict(lang=os.path.basename(d.rstrip("/")), wer=wer, wer_ci=wer_ci,
                mos=mos, mos_ci=mos_ci, n=n)


def fmt_ci(ci, w=5, p=2):
    if not ci:
        return "        —        "
    return f"[{ci[0]:{w}.{p}f}, {ci[1]:{w}.{p}f}]"


def report(setkey, sort):
    root = os.path.join(REPO, "results", SETS[setkey])
    rows = [r for d in sorted(glob.glob(root + "/*/")) if (r := read_leaf(d))]
    if not rows:
        print(f"  (no results under {root})")
        return
    rows.sort(key=(lambda r: r["lang"]) if sort == "lang" else (lambda r: r["wer"]))
    print(f"===== {SETS[setkey]} ({len(rows)} langs) =====")
    print(f"  {'lang':<5} {'B':<1} {'n':>5}  {'WER':>6}  {'WER 95% CI':>16}   "
          f"{'MOS':>5}  {'MOS 95% CI':>14}")
    for r in rows:
        b = BACKEND_LETTER[asr_backend(r["lang"])]
        mos = f"{r['mos']:5.2f}" if r["mos"] is not None else "   — "
        print(f"  {r['lang']:<5} {b:<1} {str(r['n'] or '?'):>5}  {r['wer']:6.2f}  "
              f"{fmt_ci(r['wer_ci']):>16}   {mos}  {fmt_ci(r['mos_ci'], 4, 2):>14}")
    macro = sum(r["wer"] for r in rows) / len(rows)
    print(f"  --- macro-WER over {len(rows)} langs = {macro:.2f}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["clean", "in-the-wild", "both"], default="both")
    ap.add_argument("--sort", choices=["wer", "lang"], default="wer")
    args = ap.parse_args()
    keys = ["clean", "in-the-wild"] if args.set == "both" else [args.set]
    for k in keys:
        report(k, args.sort)


if __name__ == "__main__":
    main()
