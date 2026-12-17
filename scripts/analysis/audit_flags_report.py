"""Audit flags (utils/audit_flags.py) over the results tree: one row per leaf, with GT for context.

    .venv/bin/python scripts/analysis/audit_flags_report.py --out audit_flags.tsv [--glob 'results/*/in-the-wild/*']

Columns: system, set, lang, n, one count per flag, audit_pct (clips with any `audit` flag),
gt_audit_pct (the same for the GT leaf of that set and language, where there is one) and
excess = audit_pct - gt_audit_pct. A leaf far above its GT is one whose score the instrument,
not the system, may be moving: read its flagged clips before reading its number.
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.audit_flags import SEVERITY, flags, summary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--glob", action="append",
                default=None, help="leaf globs relative to the repo (default: every scored leaf)")
args = ap.parse_args()
globs = args.glob or ["results/*/*/*/wav_res_ref_text.wer.raw", "results/gt_*/*/wav_res_ref_text.wer.raw"]
rows = []
for g in globs:
    for p in sorted(glob.glob(str(REPO / g))):
        leaf = Path(p).parent if p.endswith(".raw") else Path(p)
        parts = leaf.parts
        if parts[-2].startswith("gt_"):
            system, set_ = parts[-2], parts[-2][3:]
        else:
            system, set_ = parts[-3], parts[-2]
        if system.startswith("_"):
            continue
        n = sum(1 for _ in open(leaf / "wav_res_ref_text.wer.raw", encoding="utf-8"))
        rows.append(dict(system=system, set=set_, lang=leaf.name, n=n, **summary(flags(str(leaf)), n)))
d = pd.DataFrame(rows).fillna(0)
for f in SEVERITY:
    if f not in d:
        d[f] = 0
gt = d[d.system.str.startswith("gt_")].set_index(["set", "lang"]).audit_pct
d["gt_audit_pct"] = [gt.get((s, l), float("nan")) for s, l in zip(d.set, d.lang)]
d["excess"] = d.audit_pct - d.gt_audit_pct
d.to_csv(args.out, sep="\t", index=False, float_format="%.2f")
print(f"{len(d)} leaves -> {args.out}")
print(d.sort_values("excess", ascending=False).head(15).round(2).to_string(index=False))
