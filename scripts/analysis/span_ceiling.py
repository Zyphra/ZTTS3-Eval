#!/usr/bin/env python3
"""How often the span graders pass a correctly spoken word: the ceiling the `pseudoword` / `phoneseq` scores are
read against.

The pass rule (phone error rate <= 0.25, no flag, and since 2026-12-13 a far-neighbour margin: utils/pron_span.py)
also rejects some correct words, so a system that says every word right does not score 100. This reads the
known-answer bench (scripts/analysis/bench_span_per.py: Kokoro saying every word of a set right, two voices, scored
and with its margins) and writes, per set and group (arm / tier / stratum), the share of correct clips the live
rule passes, with a bootstrap over words:

    .venv/bin/python scripts/analysis/span_ceiling.py [--bench <set>=<bench dir>:<data root> ...]
        -> assets/gop/span_ceiling_en.json

scripts/results_doc/build_families.py shows the number beside the systems' scores. CPU only: it re-reads stored
rows. A set whose words were selected on these very clips (the rebuilt invented words: kept iff both voices pass)
needs clips of other voices here, or its ceiling is 100 by construction.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "assets" / "gop" / "span_ceiling_en.json"
KBENCH = REPO / "results" / "_gop_bench" / "pronsets" / "kbench"
#: set -> (family, bench folder holding <family>/right.<voice>/, data root of the set the bench was planned on)
DEFAULT = {"pseudoword_clean": ("pseudoword", KBENCH, REPO / "data"),
           "phoneseq_clean": ("phoneseq", KBENCH, REPO / "data")}
MAX_PER, N_BOOT = 0.25, 2000


def jl(path):
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def set_ceiling(fam: str, bench: Path, data_root: Path, set_name: str, fmin, only=None) -> dict:
    """`{group: {words, clips, voices, pass, ci, pass_without_margin}}` over the items of `set_name` (`only`:
    the uttids to count, e.g. the words a set kept)."""
    from utils.pron_span import span_passes

    items = {it["uttid"]: it for it in
             json.loads((data_root / set_name / "en" / "provenance.json").read_text(encoding="utf-8"))["items"]}
    ok = collections.defaultdict(dict)                   # uttid -> voice -> (without margin, live rule)
    voices = []
    for leaf in sorted((bench / fam).glob("right.*")):
        if not (leaf / f"{fam}.jsonl").is_file() or not (leaf / "neighbours.jsonl").is_file():
            continue
        voice = leaf.name.split(".", 1)[1]
        voices.append(voice)
        far = {e["uttid"]: e["far_margin"] for e in jl(leaf / "neighbours.jsonl")}
        for e in jl(leaf / f"{fam}.jsonl"):
            if e["uttid"] in items and (only is None or e["uttid"] in only):
                row = {**e, "far_margin": far.get(e["uttid"])}
                ok[e["uttid"]][voice] = (span_passes(row, MAX_PER), span_passes(row, MAX_PER, fmin))
    def groups(u):          # an invented word of a set with strata counts in its stratum and in its arm
        it = items[u]
        return [g for g in dict.fromkeys((it.get("stratum"), it.get("arm"), it.get("tier"))) if g]
    rng, out = random.Random(0), {}
    for g in sorted({g for u in ok for g in groups(u)}):
        us = sorted(u for u in ok if g in groups(u))

        def rate(sample, k):
            x = [ok[u][v][k] for u in sample for v in ok[u]]
            return 100 * sum(x) / len(x)
        bs = sorted(rate([rng.choice(us) for _ in us], 1) for _ in range(N_BOOT))
        out[g] = {"words": len(us), "clips": sum(len(ok[u]) for u in us), "pass": round(rate(us, 1), 1),
                  "ci": [round(bs[int(0.025 * N_BOOT)], 1), round(bs[int(0.975 * N_BOOT) - 1], 1)],
                  "pass_without_margin": round(rate(us, 0), 1)}
    return {"voices": voices, "groups": out}


def main():
    from utils.pron_span import far_min

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", action="append", default=[],
                    help="<set>=<family>:<bench dir>:<data root>[:<uttid list json>] for a set beyond the defaults")
    args = ap.parse_args()
    fmin = far_min()
    todo = dict(DEFAULT)
    only = {}
    for spec in args.bench:
        name, rest = spec.split("=", 1)
        fam, bench, root, *lst = rest.split(":")
        todo[name] = (fam, Path(bench).resolve(), Path(root).resolve())
        if lst:
            only[name] = set(json.loads(Path(lst[0]).read_text(encoding="utf-8")))
    prev = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {"sets": {}}
    sets = dict(prev.get("sets", {}))
    for name, (fam, bench, root) in todo.items():
        check_set = name if (root / name / "en" / "provenance.json").is_file() else f"{fam}_clean"
        sets[name] = {"bench": str(bench.relative_to(REPO)), **set_ceiling(fam, bench, root, check_set, fmin, only.get(name))}
    rule = json.loads((REPO / "assets" / "gop" / "span_rule_en.json").read_text(encoding="utf-8"))
    hum = (rule.get("evidence", {}).get("pseudoword", {}).get("dev", {}).get("human_pass"), rule.get("human_pass_shipped"))
    res = {"date": datetime.date.today().isoformat(),
           "what": "share of correctly spoken words the span graders' live rule passes (Kokoro saying each word of "
                   "the set with its gold reading, the voices listed; bootstrap over words); a system that says "
                   "every word right scores about this, not 100",
           "rule": {"max_per": MAX_PER, "far_margin_min": fmin},
           # the same rule on human recordings of 700 lexicon words (4,160 clips; assets/gop/bench_span_human_en.json)
           "human_speech": {"pass": None if hum[0] is None else round(100 * hum[0], 1),
                            "pass_without_margin": None if not hum[1] else round(100 * hum[1][0], 1)},
           "sets": sets}
    from utils.atomic import write_json_atomic

    write_json_atomic(str(OUT), res, indent=1, ensure_ascii=False)
    for name, d in sets.items():
        print(name, d["voices"], {g: (v["pass"], v["ci"], v["words"]) for g, v in d["groups"].items()})
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
