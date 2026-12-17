#!/usr/bin/env python3
"""Build docs/gop_dashboard.html: a standalone presentation of the pronunciation instruments.

    .venv/bin/python scripts/results_doc/build_gop_dashboard.py [--out docs/gop_dashboard.html]

Reads assets/gop/*.json (benchmarks, selection grids, instrument rule) and docs/gop_listen/examples.json, and writes
one HTML file with the data inlined as JSON and the charts drawn client-side as SVG (no libraries; it plays only the
gop_listen/*.mp3 clips next to it):

  1. headline: the numbers the decision rests on, each with its 95% CI
  2. phone level (speechocean762, Kokoro injection): AUC per method
  3. word level: EXC vs the CTC scores
  4. heteronyms: instruments on the WHD probe, frozen vs in-the-wild exemplars
  5. listening examples: heteronym and phone-edit cards with audio
  6. selection: GOP-SF-PC (lambda, Norm) grid and EXC (encoder, layer) grid

Per-system results are the explorer's pronunciation view, not this page. `read_leaf` (one homograph gop.txt) stays
here for its importers.
"""
import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

A = os.path.join(REPO, "assets", "gop")


def jload(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_leaf(path):
    """[{id, ok, inst, pred, gold, detail}] of one homograph gop.txt; `ok` is True/False, None for NA."""
    rows, footer = [], {}
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return None
    for ln in lines:
        if ln.startswith("#"):
            k, _, v = ln[1:].partition(":")
            footer.setdefault(k, v.strip())
            continue
        if ln.startswith("avg "):
            continue
        p = ln.split(" ")
        if len(p) >= 5 and p[1] in ("0", "1", "NA"):
            rows.append({"id": p[0], "ok": None if p[1] == "NA" else p[1] == "1", "inst": p[2],
                         "pred": p[3], "gold": p[4], "detail": " ".join(p[5:])})
    return {"rows": rows, "footer": footer}


def collect_bench():
    from scripts.analysis import bench_gop as B  # noqa: E402
    b = {n: jload(os.path.join(A, n)) for n in (
        "bench_inject_en.json", "bench_so762_en.json", "bench_exc_so762_en.json", "bench_exc_inject_en.json",
        "bench_exc_whd_en.json", "bench_kokoro_homograph_en.json", "instrument_en.json", "config_en.json",
        "exc_config_en.json")}
    gated = os.path.join(A, "bench_exc_whd_en_gated.json")     # the run with the `neither` gate, once it was dropped
    if os.path.exists(gated):
        b["bench_exc_whd_gated_en.json"] = jload(gated)
    prev = os.path.join(A, "bench_exc_whd_en_hubert18_typicality.json")   # as shipped until the 2026-12-11 encoder change
    if os.path.exists(prev):
        b["bench_exc_whd_prev_en.json"] = jload(prev)
    frozen = jload(os.path.join(A, "frozen_hom", "bench_exc_whd_en.json"))
    fz_cfg = jload(os.path.join(A, "frozen_hom", "exc_config_en.json"))
    kh = b["bench_kokoro_homograph_en.json"]
    if kh:
        kh.pop("per_item", None)
    whd = {}
    for key, f in (("legacy", "whd_legacy_en.json"), ("gop", "whd_gop_en.json")):
        if os.path.exists(os.path.join(A, f)):
            acc, c, n, neither, _ = B._whd_acc(os.path.join(A, f), lambda s: s == "test")
            whd[key] = {"acc": acc, "ci": c, "n": n, "neither": neither}
    return {**{k.replace("_en.json", ""): v for k, v in b.items()}, "frozen_exc_whd": frozen,
            "frozen_exc_config": fz_cfg, "whd": whd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "gop_dashboard.html"))
    args = ap.parse_args()
    data = {"bench": collect_bench()}
    lp = os.path.join(os.path.dirname(args.out), "gop_listen", "examples.json")
    if os.path.exists(lp):
        data["listen"] = jload(lp)
    tpl = open(os.path.join(SCRIPT_DIR, "gop_dashboard.tpl.html"), encoding="utf-8").read()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = tpl.replace("/*__DATA__*/null", blob)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[dashboard] {args.out}: {len(html) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
