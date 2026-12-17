#!/usr/bin/env python3
"""Which English heteronyms do systems get wrong, under the grader that is live today? (plan step 3.3)

The table behind `HOMOGRAPH_HARD_WORDS` (scripts/prep/build_eval_sets.py) was measured on 2026-12-07 with the
grader of that day. This recomputes it from the `homograph_clean/en` leaves as they are scored now and joins the
two reliability gates, so that the hard tier can be re-selected:

  hardness      a reading's failure rate on sentence-medial graded items, macro mean over systems (every
                results/<sys>/ leaf pooled with its results/_draws/run*/<sys>/ leaves; the zonos3-final
                checkpoints pooled as one system); a word's hardness is its harder reading's.
  word gate     assets/gop/homograph_word_gate_en.json: the forced-reading control in four voices, as the gate
                file's rule states (`graded`), and counted on every control pair (`all_pairs`: >= 20 pairs,
                both rates >= 0.90).
  human         each reading's held-out-speaker accuracy on human speech (assets/gop/bench_exc_loso_en_reading.json,
                measured with the HuBERT-18 grader; `human_acc_live` = the live grader's accuracy on the layer
                study's human clips of the reading, where it has any: reported, not gated on).

    .venv/bin/python scripts/analysis/homograph_hardness.py   -> assets/gop/homograph_hardness_en.json
"""
import collections
import datetime
import glob
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SET = REPO / "data" / "homograph_clean" / "en"
OUT = REPO / "assets" / "gop" / "homograph_hardness_en.json"
MIN_FAIL, MIN_HUMAN, MIN_PAIRS, MIN_RATE = 0.20, 0.75, 20, 0.90
POOLED = "zonos3-final"                      # its checkpoints are one system here
LIVE_EMBEDDING = "whisper_large_v3:28"       # the live EXC encoder and layer (assets/gop/exc_config_en.json)


def medial(text, span):
    """Another word on each side of the homograph's token (the builder's rule for the hard tier)."""
    left, right = text[:span[0]], text[span[1]:]
    cut = right.find(" ")
    return (re.search(r"\w", left[:left.rfind(" ") + 1]) is not None
            and cut >= 0 and re.search(r"\w", right[cut:]) is not None)


def leaf_rows(path):
    out = {}
    for ln in open(path, encoding="utf-8"):
        p = ln.split()
        if len(p) >= 5 and not ln.startswith("#") and p[1] in ("0", "1"):
            out[p[0]] = int(p[1])
    return out


def main():
    items = {it["uttid"]: it for it in json.loads((SET / "provenance.json").read_text(encoding="utf-8"))["items"]}
    leaves = collections.defaultdict(list)
    for p in sorted(glob.glob(str(REPO / "results" / "*" / "homograph_clean" / "en" / "gop.txt"))
                    + glob.glob(str(REPO / "results" / "_draws" / "run*" / "*" / "homograph_clean" / "en" / "gop.txt"))):
        sysname = Path(p).parents[2].name
        if sysname.startswith("_"):
            continue
        leaves[POOLED if sysname.startswith(POOLED) else sysname].append(p)
    fail = collections.defaultdict(dict)          # (word, reading) -> system -> (fails, n)
    for sysname, paths in leaves.items():
        cnt = collections.defaultdict(lambda: [0, 0])
        for p in paths:
            for u, ok in leaf_rows(p).items():
                it = items.get(u)
                if it is None or it.get("excluded") or not medial(it["text"], it["span"]):
                    continue
                c = cnt[(it["homograph"], it["wordid"])]
                c[0] += 1 - ok
                c[1] += 1
        for k, (f, n) in cnt.items():
            fail[k][sysname] = (f, n)
    gate = json.loads((REPO / "assets/gop/homograph_word_gate_en.json").read_text(encoding="utf-8"))["words"]
    loso_p = REPO / "assets/gop/bench_exc_loso_en_reading.json"
    loso = json.loads(loso_p.read_text(encoding="utf-8")) if loso_p.is_file() else {}
    per_reading = loso.get("per_reading") or {}
    # the same question under the live grader, where the layer study holds human clips of the reading (fewer
    # readings and clips than the file above, which was measured with the HuBERT-18 grader of 2026-12-07)
    live = collections.defaultdict(list)
    layers_p = REPO / "results" / "_gop_bench" / "exc_ctx" / "preds_layers.json"
    if layers_p.is_file():
        for e in json.loads(layers_p.read_text(encoding="utf-8")):
            if e.get("embedding") == LIVE_EMBEDDING:
                for r in e["human"]:
                    live[r["gold"]].append(r.get("wccn") == r["gold"])
    words = {}
    for w in sorted({k[0] for k in fail}):
        rd = {}
        for (ww, r), by in fail.items():
            if ww != w:
                continue
            rates = [f / n for f, n in by.values() if n]
            hum = per_reading.get(r)
            rd[r] = {"fail": round(sum(rates) / len(rates), 4) if rates else None, "systems": len(rates),
                     "n": sum(n for _, n in by.values()),
                     "human_acc": (hum.get("acc") if isinstance(hum, dict) else hum),
                     "human_acc_live": ([round(sum(live[r]) / len(live[r]), 4), len(live[r])] if live.get(r) else None)}
        g = gate.get(w, {})
        hard = max((d["fail"] for d in rd.values() if d["fail"] is not None), default=None)
        all_pairs = bool(g.get("pairs", 0) >= MIN_PAIRS and (g.get("hears_gold_all_pairs") or 0) >= MIN_RATE
                         and (g.get("catches_wrong_all_pairs") or 0) >= MIN_RATE)
        hum_ok = all(d["human_acc"] is not None and d["human_acc"] >= MIN_HUMAN for d in rd.values())
        words[w] = {"hardness": hard, "readings": rd,
                    "gate_as_written": bool(g.get("graded")), "gate_all_pairs": all_pairs,
                    "control": {k: g.get(k) for k in ("pairs", "realised", "hears_gold_all_pairs",
                                                      "catches_wrong_all_pairs")},
                    "human_ok": hum_ok}
    hard_words = [w for w, d in words.items() if d["hardness"] is not None and d["hardness"] >= MIN_FAIL]
    res = {"date": datetime.date.today().isoformat(),
           "systems": {s: len(p) for s, p in sorted(leaves.items())},
           "gates": {"min_fail": MIN_FAIL, "min_human": MIN_HUMAN, "min_pairs": MIN_PAIRS, "min_rate": MIN_RATE},
           "n_words": len(words), "n_hard": len(hard_words),
           "pass_as_written": sorted(w for w in hard_words if words[w]["gate_as_written"] and words[w]["human_ok"]),
           "pass_all_pairs": sorted(w for w in hard_words if words[w]["gate_all_pairs"] and words[w]["human_ok"]),
           "hard_but_grader_unreliable": sorted(w for w in hard_words if not words[w]["gate_all_pairs"]),
           "hard_but_human_low": sorted(w for w in hard_words if words[w]["gate_all_pairs"] and not words[w]["human_ok"]),
           "words": words}
    from utils.atomic import write_json_atomic
    write_json_atomic(str(OUT), res, indent=1, ensure_ascii=False)
    print(f"{len(words)} words over {len(leaves)} systems; {len(hard_words)} with hardness >= {MIN_FAIL}")
    for k in ("pass_as_written", "pass_all_pairs", "hard_but_grader_unreliable", "hard_but_human_low"):
        print(f"  {k} ({len(res[k])}): {' '.join(res[k])}")


if __name__ == "__main__":
    main()
