#!/usr/bin/env python3
"""Locked confirmatory test: does hearing the dialogue make a TTS model follow
the tone of the turn before its line?

    python scripts/analysis/confirm_tone_following.py --out results/tone_following.md
    python scripts/analysis/confirm_tone_following.py --write-lock   # once, before the confirmation data

Everything below was fixed on the exploratory MELD items (`dialogue`, MELD
test) before the confirmation items (`dialogueroll`) were generated. The
report states the sha256 of the code that produced it and whether it is the
code recorded in the lock (`assets/locks/tone_following.json`); an analysis
changed after the lock is reported as such.

* Sets: `dialogueroll` -- MELD dev + train, every usable turn, a seeded sample
  (the confirmation); `dialogue` -- MELD test, the items the analysis was
  designed on (exploratory, for reference); `multidialogroll` -- MultiDialog
  (the negative control). Clean reference condition only. All items, no
  subsets. Items whose target recording shares audio with a context turn are
  left out (`analyze_dialogue_context.load_family`).
* Probes, co-primary: LAION tone (nine affective delivery dimensions) and LAION
  emotions (40 intensities), display z-scores, RMS difference
  (scripts/score/score_laion_ev.py).
* Following (`analyze_dialogue_context.following`): the response's mean
  distance to the previous turns of the other items whose previous turn has
  the same speaker, from other conversations, minus its distance to its own
  previous turn -- 0 on average for a response unrelated to its turn -- in % of
  the set's chance distance (the mean distance between two different real
  target recordings).
* Statistic, per model and probe: the context gain = following with the real
  context - following without it, item by item. A failed generation
  (`analyze_dialogue_context.system_failures`: runaway, cut at the length cap,
  no word of the line recovered by the ASR, missing) removes the item from
  both arms. Mean over items; 95% bootstrap interval and two-sided sign-flip
  p-value with conversations as the resampling unit, 10,000 each, seed 0. Holm
  over the two probes of a model; `*` = Holm-adjusted p < 0.05.
* Reported alongside, not tested: each arm's following; the real recording's
  following, a ceiling only (it also carries the recording conditions it
  shares with its previous turn, from the same scene); failure rates.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.analysis import analyze_dialogue_context as A  # noqa: E402

#: (family, role) in report order.
SETS = (("dialogueroll", "MELD dev/train, new items — confirmation"),
        ("dialogue", "MELD test, the items the analysis was designed on — exploratory"),
        ("multidialogroll", "MultiDialog — negative control"))
REF = "clean"
PROBES = ("L-tone", "L-emo")
PROBE_NAMES = {"L-tone": "LAION tone", "L-emo": "LAION emotions"}
#: (label, real-context system, no-context system)
MODELS = tuple((label, real, none) for label, real, none, _ in A.DEFAULT_MODELS)
N_BOOT = 10000
SEED = 0
ALPHA = 0.05
LOCK = os.path.join(REPO, "assets", "locks", "tone_following.json")
#: The code whose sha256 the lock records.
LOCKED_CODE = ("scripts/analysis/confirm_tone_following.py", "scripts/analysis/analyze_dialogue_context.py",
               "scripts/score/score_laion_ev.py")


def code_sha256():
    h = hashlib.sha256()
    for rel in LOCKED_CODE:
        with open(os.path.join(REPO, rel), "rb") as f:
            h.update(rel.encode() + b"\0" + f.read() + b"\0")
    return h.hexdigest()


def holm(pvalues):
    """Holm-adjusted p-values, in input order."""
    p = np.asarray(pvalues, float)
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def _test(a, b, clusters):
    """`analyze_dialogue_context.paired_test` with its own seeded stream, so a
    result does not depend on what was tested before it."""
    return A.paired_test(a, b, np.random.default_rng(SEED), N_BOOT, clusters)


def _scaled(r, k):
    return None if r is None else {**r, **{key: k * r[key] for key in ("a", "b", "diff", "lo", "hi")}}


def _kind(probe):
    return dict(A.FOLLOW_KINDS)[A.VECTOR_METRICS[probe]["label"]]


def evaluate(data_root, results_root, family):
    """The set's tables, or a reason string when it cannot be evaluated yet."""
    if not os.path.isdir(os.path.join(data_root, f"{family}_{REF}", "en")):
        return "not built"
    fam = A.load_family(data_root, family)
    uids, speakers, clusters = fam["uids"], fam["prev_speaker"], fam["cluster"]
    kinds = {}
    for probe in PROBES:
        kind = _kind(probe)
        prev = A.load_previous_turns(data_root, family, kind)
        if prev is None or kind["human"](fam) is None:
            return "real recordings or context turns not scored by scripts/score/score_laion_ev.py"
        kinds[probe] = (kind, [prev["real"].get(u) for u in uids], 100.0 / fam["chance"][probe])
    actor = {}
    for probe, (kind, heard, k) in kinds.items():
        f = A.following(kind["human"](fam), heard, speakers, clusters, kind["dist"])[:, None]
        actor[probe] = _scaled(_test(f, np.zeros_like(f), clusters), k)
    models = []
    for label, real_sys, none_sys in MODELS:
        rows, missing = {}, None
        for probe, (kind, heard, k) in kinds.items():
            arms = {}
            for arm, sys_ in (("real", real_sys), ("none", none_sys)):
                vecs = A.arm_vectors(results_root, sys_, family, [REF], kind)
                if vecs is None:
                    missing = sys_
                    break
                failed = A.system_failures(results_root, sys_, family, [REF], uids)[:, 0]
                responses = [None if failed[i] else vecs[0].get(u) for i, u in enumerate(uids)]
                arms[arm] = (A.following(responses, heard, speakers, clusters, kind["dist"]),
                             failed)
            if missing:
                break
            eligible = A.partnered(heard, speakers, clusters)
            (f_real, fail_real), (f_none, fail_none) = arms["real"], arms["none"]
            rows[probe] = {"gain": _scaled(_test(f_real[:, None], f_none[:, None], clusters), k),
                           "failed": (fail_real[eligible].mean(), fail_none[eligible].mean())}
        if missing:
            models.append((label, f"`{missing}` has no LAION-scored `{family}_{REF}` leaf"))
            continue
        adjusted = holm([rows[p]["gain"]["p"] for p in PROBES])
        for probe, p_adj in zip(PROBES, adjusted):
            rows[probe]["p_holm"] = float(p_adj)
        models.append((label, rows))
    return {"actor": actor, "models": models, "dropped": fam["dropped"],
            "chance": {p: fam["chance"][p] for p in PROBES}}


def render(results, lock_line):
    lines = ["# Tone following — locked confirmatory test", "", lock_line, "",
             "**Primary statistic:** each model's context gain — following with the real "
             "context minus following without it, item by item — on LAION tone and LAION "
             "emotions (co-primary, Holm over the two per model). Following = how much "
             "closer the response is to its own previous turn than to the previous turns "
             "of other items by the same speaker in other conversations, in points of the "
             "chance distance (0 = no following). A failed generation removes the item "
             "from both arms. `*` = Holm-adjusted p < 0.05. Clean reference condition.", ""]
    for (family, role), res in zip(SETS, results):
        lines += [f"## {role} (`{family}`)", ""]
        if isinstance(res, str):
            lines += [f"Not evaluated: {res}.", ""]
            continue
        lines += ["| model | probe | context gain | 95% CI | p | Holm p | with context "
                  "| without | n (conversations) | failed % with / without |",
                  "|---|---|--:|---|--:|--:|--:|--:|--:|--:|"]
        for label, rows in res["models"]:
            if isinstance(rows, str):
                lines.append(f"| {label} | — | not evaluated: {rows} | | | | | | | |")
                continue
            for probe in PROBES:
                g, (fr, fn) = rows[probe]["gain"], rows[probe]["failed"]
                star = "*" if rows[probe]["p_holm"] < ALPHA else ""
                lines.append(f"| {label} | {PROBE_NAMES[probe]} | {g['diff']:+.1f}{star} | "
                             f"[{g['lo']:+.1f}, {g['hi']:+.1f}] | {g['p']:.3f} | "
                             f"{rows[probe]['p_holm']:.3f} | {g['a']:+.1f} | {g['b']:+.1f} | "
                             f"{A._n(g)} | {100 * fr:.1f} / {100 * fn:.1f} |")
        ceiling = "; ".join(f"{PROBE_NAMES[p]} {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}], "
                            f"n {A._n(r)}" for p, r in res["actor"].items())
        lines += ["", f"Real recording's following (ceiling, includes shared recording "
                      f"conditions): {ceiling}.", ""]
        notes = ["Chance distance " + ", ".join(f"{PROBE_NAMES[p]} {v:.3f}"
                                                for p, v in res["chance"].items())]
        if res["dropped"]:
            notes.append(f"{len(res['dropped'])} item(s) left out, target shares audio with a "
                         f"context turn")
        lines += ["; ".join(notes) + ".", ""]
    return "\n".join(lines)


def _confirmation_exists(results_root):
    return any(os.path.exists(os.path.join(results_root, sys_, f"{SETS[0][0]}_{REF}", "en",
                                           "laion_scores.jsonl"))
               for _, real, none in MODELS for sys_ in (real, none))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=os.path.join(REPO, "results"))
    ap.add_argument("--data", default=os.path.join(REPO, "data"))
    ap.add_argument("--out", help="also write the markdown here")
    ap.add_argument("--write-lock", action="store_true",
                    help="record this code's sha256 as the lock (once, before the "
                         "confirmation generations are scored)")
    args = ap.parse_args()

    sha = code_sha256()
    if args.write_lock:
        if os.path.exists(LOCK):
            raise SystemExit(f"error: {LOCK} exists; a lock is written once")
        if _confirmation_exists(args.results):
            raise SystemExit("error: confirmation leaves are already scored; the lock "
                             "must predate them")
        os.makedirs(os.path.dirname(LOCK), exist_ok=True)
        with open(LOCK, "w", encoding="utf-8") as f:
            json.dump({"locked_on": datetime.date.today().isoformat(), "code_sha256": sha,
                       "files": list(LOCKED_CODE),
                       "spec": {"sets": [s for s, _ in SETS], "ref": REF,
                                "probes": list(PROBES), "models": [list(m) for m in MODELS],
                                "n_boot": N_BOOT, "seed": SEED, "alpha": ALPHA,
                                "multiplicity": "Holm over the probes of a model"}},
                      f, indent=1)
            f.write("\n")
        print(f"[lock] {os.path.relpath(LOCK, REPO)}: code sha256 {sha}")
        return
    if os.path.exists(LOCK):
        with open(LOCK, encoding="utf-8") as f:
            lock = json.load(f)
        lock_line = (f"Code sha256 `{sha[:16]}` — the code locked on {lock['locked_on']}."
                     if lock["code_sha256"] == sha else
                     f"**Code sha256 `{sha[:16]}` differs from the code locked on "
                     f"{lock['locked_on']} (`{lock['code_sha256'][:16]}`): the analysis "
                     f"changed after the lock.**")
    else:
        lock_line = f"Code sha256 `{sha[:16]}` — no lock recorded."
    text = render([evaluate(args.data, args.results, family) for family, _ in SETS], lock_line)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
