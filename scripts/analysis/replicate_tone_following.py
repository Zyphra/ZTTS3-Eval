#!/usr/bin/env python3
"""Replication of the tone-following confirmation outside Friends, on the
CoT-TTS English evaluation split (`cottts`: 400 lines from films, TV and radio
dramas). Written before its generations were scored; not part of the lock.

    python scripts/analysis/replicate_tone_following.py --out results/tone_following_cottts.md

Same probes (LAION tone, LAION emotions), same statistic (context gain:
following with the real context − without it, item by item), same failure
rule, bootstrap and sign-flip test, Holm over the two probes of a model, as
scripts/analysis/confirm_tone_following.py, which it imports. Two things differ because
the release has no speaker labels, no turn boundaries and no source ids:

* The previous turn is the history's last 3 s (`previous_turn.scp`, written by
  scripts/prep/build_eval_sets.py), not a labelled turn.
* Following is measured against every other item's previous turn, not only
  the same speaker's: following_i = mean_j d(x_i, p_j) − d(x_i, p_i), j ≠ i.
  An unrelated response still scores 0 on average, but a response can now
  also follow its turn's voice, not only its delivery: voices are no longer
  held fixed. The context gain cancels what the no-context arm already gets
  from the target's own voice prompt, but not a model copying the voice of the
  context turn. Each item is its own resampling unit (no conversation ids).
"""
import argparse
import os
import sys

import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.analysis import analyze_dialogue_context as A  # noqa: E402
from scripts.analysis import confirm_tone_following as C  # noqa: E402
from utils.scp import load_scp  # noqa: E402

FAMILY = "cottts"
PREVIOUS = "previous_turn_laion_scores.jsonl"
PROBE_NAMES = {**C.PROBE_NAMES}


def _parse(probe):
    return lambda r: A._laion(r, A.LAION_TONE if probe == "L-tone" else None)


def following_all(responses, heard, dist):
    """`following` with every other item as a partner (no speaker labels)."""
    out = np.full(len(responses), np.nan)
    have = [i for i, h in enumerate(heard) if h is not None]
    P = np.stack([heard[i] for i in have])
    for k, i in enumerate(have):
        if responses[i] is None:
            continue
        d = dist(responses[i], P)
        out[i] = float(np.delete(d, k).mean()) - float(d[k])
    return out


def evaluate(data_root, results_root):
    d = os.path.join(data_root, f"{FAMILY}_{C.REF}", "en")
    if not os.path.isdir(d):
        return "not built"
    prev_path = os.path.join(d, PREVIOUS)
    human_path = os.path.join(d, "human_laion_scores.jsonl")
    for p in (prev_path, human_path):
        if not os.path.exists(p):
            return f"{os.path.basename(p)} missing (scripts/score/score_laion_ev.py)"
    uids = list(load_scp(os.path.join(d, "previous_turn.scp")))
    clusters = np.array(uids)
    res = {"actor": {}, "models": [], "n": len(uids)}
    for probe in C.PROBES:
        parse, dist = _parse(probe), A.rms_difference
        human_by = A._vectors_by_uid(human_path, parse)
        human = [human_by.get(u) for u in uids]
        heard_by = A._vectors_by_uid(prev_path, parse)
        heard = [heard_by.get(u) for u in uids]
        k = 100.0 / A.chance_distance(human, dist)
        f = following_all(human, heard, dist)[:, None]
        res["actor"][probe] = C._scaled(C._test(f, np.zeros_like(f), clusters), k)
        res.setdefault("chance", {})[probe] = 100.0 / k
    for label, real_sys, none_sys in C.MODELS:
        rows, missing = {}, None
        for probe in C.PROBES:
            parse, dist = _parse(probe), A.rms_difference
            heard_by = A._vectors_by_uid(prev_path, parse)
            heard = [heard_by.get(u) for u in uids]
            human = [A._vectors_by_uid(human_path, parse).get(u) for u in uids]
            k = 100.0 / A.chance_distance(human, dist)
            arms = {}
            for arm, sys_ in (("real", real_sys), ("none", none_sys)):
                leaf = os.path.join(results_root, sys_, f"{FAMILY}_{C.REF}", "en")
                got = A._vectors_by_uid(os.path.join(leaf, "laion_scores.jsonl"), parse)
                if got is None:
                    missing = sys_
                    break
                failed = A.generation_failures(leaf, uids)
                arms[arm] = (following_all([None if failed[i] else got.get(u)
                                            for i, u in enumerate(uids)], heard, dist), failed)
            if missing:
                break
            (fr, xr), (fn, xn) = arms["real"], arms["none"]
            rows[probe] = {"gain": C._scaled(C._test(fr[:, None], fn[:, None], clusters), k),
                           "failed": (xr.mean(), xn.mean())}
        if missing:
            res["models"].append((label, f"`{missing}` has no LAION-scored `{FAMILY}_{C.REF}` leaf"))
            continue
        for probe, p_adj in zip(C.PROBES, C.holm([rows[p]["gain"]["p"] for p in C.PROBES])):
            rows[probe]["p_holm"] = float(p_adj)
        res["models"].append((label, rows))
    return res


def render(res):
    lines = ["# Tone following — replication on CoT-TTS (films, TV, radio dramas)", "",
             "Post-lock, written before the data were scored. Same probes, statistic, failure "
             "rule and tests as the locked MELD confirmation; partners are all other items "
             "(no speaker labels), the previous turn is the history's last 3 s, each item is "
             "its own resampling unit. `*` = Holm-adjusted p < 0.05 over the two probes of a "
             "model.", ""]
    if isinstance(res, str):
        return "\n".join(lines + [f"Not evaluated: {res}.", ""])
    lines += ["| model | probe | context gain | 95% CI | p | Holm p | with context | without "
              "| n | failed % with / without |", "|---|---|--:|---|--:|--:|--:|--:|--:|--:|"]
    for label, rows in res["models"]:
        if isinstance(rows, str):
            lines.append(f"| {label} | — | not evaluated: {rows} | | | | | | | |")
            continue
        for probe in C.PROBES:
            g, (fr, fn) = rows[probe]["gain"], rows[probe]["failed"]
            star = "*" if rows[probe]["p_holm"] < C.ALPHA else ""
            lines.append(f"| {label} | {PROBE_NAMES[probe]} | {g['diff']:+.1f}{star} | "
                         f"[{g['lo']:+.1f}, {g['hi']:+.1f}] | {g['p']:.3f} | "
                         f"{rows[probe]['p_holm']:.3f} | {g['a']:+.1f} | {g['b']:+.1f} | "
                         f"{g['n']} | {100 * fr:.1f} / {100 * fn:.1f} |")
    ceiling = "; ".join(f"{PROBE_NAMES[p]} {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"
                        for p, r in res["actor"].items())
    lines += ["", f"Real recording's following (ceiling; includes its turn's voice and "
                  f"recording conditions): {ceiling}.", "",
              "Chance distance " + ", ".join(f"{PROBE_NAMES[p]} {v:.3f}"
                                             for p, v in res["chance"].items()) + ".", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=os.path.join(REPO, "results"))
    ap.add_argument("--data", default=os.path.join(REPO, "data"))
    ap.add_argument("--out", help="also write the markdown here")
    args = ap.parse_args()
    text = render(evaluate(args.data, args.results))
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
