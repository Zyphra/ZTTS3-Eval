#!/usr/bin/env python3
"""Post-lock check of the tone-following confirmation: do the models copy the
recording conditions of the context (laugh track, set, outdoor noise) rather
than, or as well as, its tone?

    python scripts/analysis/check_channel_copying.py --out results/channel_copying.md

Not part of the locked test. It imports scripts/analysis/confirm_tone_following.py and
scripts/analysis/analyze_dialogue_context.py unchanged and reuses their sets, clean
reference condition, same-speaker partners, failure rule, conversation
bootstrap and sign-flip test; no new generation is needed.

1. Membership: neither co-primary probe contains a recording-condition score.
2. Channel following: the context gain (with context − without, item by item)
   on LAION's background-noise and recording-quality scores alone (`CHANNEL`),
   and on a wider set of noise and quality scores (`CHANNEL_WIDE`). A clear
   gain means the models copy the recording conditions of what they heard.
3. Tone with recording conditions regressed out: each probe's dimensions minus
   their linear prediction from `CHANNEL_WIDE`, fitted on the set's real
   recordings (targets and real context turns) only, then the same context
   gain. What survives is not explained by recording conditions linearly.
4. Levels: mean z of the two `CHANNEL` scores of the real recordings and of
   each arm, on the confirmation set.

A cleaner test without the regression -- regenerate with the context heard in
another room and background -- was gated and failed: every room / noise change
large enough to move LAION's recording-condition scores also moved its tone
scores by about a third as much (14-41 points of chance distance), more than
any context gain measured. LAION's delivery dimensions respond to the room.

`*` = p < 0.05, unadjusted (these are checks, not the confirmatory test).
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

#: The two scores the check is about: LAION's Empathic Insight background-noise
#: and recording-quality estimates.
CHANNEL = ("eiv_extra:Background_Noise", "eiv_extra:Recording_Quality")
#: Every other noise / quality estimate of the release that scores the
#: recording rather than the delivery (DNSMOS background and signal, Audiobox
#: production quality, Empathic Insight background quality).
CHANNEL_WIDE = CHANNEL + ("dnsmos:BAK_raw", "dnsmos:SIG_raw", "audiobox:PQ",
                          "eiv_extra:score_background_quality")
#: Any score name containing one of these describes the recording, not the voice.
RECORDING_WORDS = ("noise", "quality", "bkgn", "background", "record", "dnsmos",
                   "audiobox")
CONTEXT, LEAF = "context_laion_scores.jsonl", "laion_scores.jsonl"


def _kind(parse):
    return {"context": CONTEXT, "leaf": LEAF, "parse": parse, "dist": A.rms_difference}


def _star(r):
    return "*" if r["p"] < 0.05 else ""


def membership(data_root):
    """`(probe -> dimension names, recording-condition names found in it)`."""
    row = A._read_jsonl(os.path.join(data_root, "dialogueroll_clean", "en",
                                     "human_laion_scores.jsonl"))[0]["z"]
    probes = {"L-tone": list(A.LAION_TONE), "L-emo": [k for k in row if k.startswith("emo_")]}
    return {p: (names, [n for n in names if any(w in n.lower() for w in RECORDING_WORDS)])
            for p, names in probes.items()}


def residualizer(rows, probe_names, channel_names):
    """Row -> the probe's z-scores minus their least-squares prediction from
    `channel_names` (intercept included), fitted on `rows`; and the R² of each
    probe dimension."""
    X, Y = [], []
    for r in rows:
        y, c = A._laion(r, probe_names), A._laion(r, channel_names)
        if y is not None and c is not None:
            X.append(np.r_[1.0, c])
            Y.append(y)
    X, Y = np.array(X), np.array(Y)
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r2 = 1 - ((Y - X @ B) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)

    def parse(r):
        y, c = A._laion(r, probe_names), A._laion(r, channel_names)
        return None if y is None or c is None else y - np.r_[1.0, c] @ B
    return parse, r2


def gains(data_root, results_root, family, fam, kind):
    """Actor following and every model's context gain in `kind`, in points of
    its own chance distance."""
    d = os.path.join(data_root, f"{family}_{C.REF}", "en")
    got = A._vectors_by_uid(os.path.join(d, "human_laion_scores.jsonl"), kind["parse"])
    uids, speakers, clusters = fam["uids"], fam["prev_speaker"], fam["cluster"]
    human = [got.get(u) for u in uids]
    k = 100.0 / A.chance_distance(human, kind["dist"])
    prev = A.load_previous_turns(data_root, family, kind)
    heard = [prev["real"].get(u) for u in uids]
    f = A.following(human, heard, speakers, clusters, kind["dist"])[:, None]
    out = {"actor": C._scaled(C._test(f, np.zeros_like(f), clusters), k)}
    for label, real_sys, none_sys in C.MODELS:
        arms = {}
        for arm, sys_ in (("real", real_sys), ("none", none_sys)):
            vecs = A.arm_vectors(results_root, sys_, family, [C.REF], kind)
            if vecs is None:
                raise SystemExit(f"error: {sys_}/{family}_{C.REF} has no {LEAF}")
            failed = A.system_failures(results_root, sys_, family, [C.REF], uids)[:, 0]
            arms[arm] = A.following([None if failed[i] else vecs[0].get(u)
                                     for i, u in enumerate(uids)],
                                    heard, speakers, clusters, kind["dist"])
        out[label] = C._scaled(C._test(arms["real"][:, None], arms["none"][:, None], clusters), k)
    return out


def levels(data_root, results_root, fam):
    """Mean z of each `CHANNEL` score: real targets, real previous turns, and
    each arm's successful generations, on the confirmation set."""
    family = C.SETS[0][0]
    d = os.path.join(data_root, f"{family}_{C.REF}", "en")
    uids = fam["uids"]
    out = {}
    for dim in CHANNEL:
        kind = _kind(lambda r, dim=dim: A._laion(r, (dim,)))
        human = A._vectors_by_uid(os.path.join(d, "human_laion_scores.jsonl"), kind["parse"])
        prev = A.load_previous_turns(data_root, family, kind)["real"]
        row = {"real target": np.mean([human[u][0] for u in uids if human.get(u) is not None]),
               "real previous turn": np.mean([prev[u][0] for u in uids if prev.get(u) is not None])}
        for label, real_sys, none_sys in C.MODELS:
            for arm, sys_ in (("with", real_sys), ("without", none_sys)):
                vecs = A.arm_vectors(results_root, sys_, family, [C.REF], kind)[0]
                failed = A.system_failures(results_root, sys_, family, [C.REF], uids)[:, 0]
                row[f"{label} {arm}"] = np.mean([vecs[u][0] for i, u in enumerate(uids)
                                                 if not failed[i] and vecs.get(u) is not None])
        out[dim] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=os.path.join(REPO, "results"))
    ap.add_argument("--data", default=os.path.join(REPO, "data"))
    ap.add_argument("--out", help="also write the markdown here")
    args = ap.parse_args()

    lines = ["# Recording-condition copying — post-lock check of the tone-following "
             "confirmation", "",
             "Not part of the locked test; same sets, partners, failure rule and statistics "
             "(scripts/analysis/confirm_tone_following.py). Context gain = following with the real "
             "context − without it, in points of the chance distance of the representation "
             "it is measured in. `*` = p < 0.05, unadjusted.", ""]

    lines += ["## 1. Are recording-condition scores part of the probes?", ""]
    for probe, (names, hits) in membership(args.data).items():
        lines.append(f"- {C.PROBE_NAMES[probe]} ({len(names)} dimensions): "
                     + ("none" if not hits else ", ".join(hits)) + ".")
    lines.append("")

    fams = {family: A.load_family(args.data, family) for family, _ in C.SETS}
    channel_kinds = {"background noise + recording quality": _kind(lambda r: A._laion(r, CHANNEL)),
                     "all noise / quality scores": _kind(lambda r: A._laion(r, CHANNEL_WIDE))}
    lines += ["## 2. Context gain on recording-condition scores alone", "",
              "`CHANNEL` = " + ", ".join(f"`{c}`" for c in CHANNEL)
              + "; all noise / quality scores add " + ", ".join(f"`{c}`" for c in CHANNEL_WIDE[2:])
              + ".", "",
              "| set | representation | model | context gain | 95% CI | p | with | without "
              "| n (conversations) |",
              "|---|---|---|--:|---|--:|--:|--:|--:|"]
    actors = []
    for family, role in C.SETS:
        for rep, kind in channel_kinds.items():
            res = gains(args.data, args.results, family, fams[family], kind)
            for label, *_ in C.MODELS:
                g = res[label]
                lines.append(f"| {role.split(' — ')[0]} | {rep} | {label} | "
                             f"{g['diff']:+.1f}{_star(g)} | [{g['lo']:+.1f}, {g['hi']:+.1f}] | "
                             f"{g['p']:.3f} | {g['a']:+.1f} | {g['b']:+.1f} | {A._n(g)} |")
            a = res["actor"]
            actors.append(f"{role.split(' — ')[0]}, {rep}: {a['diff']:+.1f}{_star(a)} "
                          f"[{a['lo']:+.1f}, {a['hi']:+.1f}]")
    lines += ["", "Real recordings' following on the same scores (shared scene conditions): "
              + "; ".join(actors) + ".", ""]

    family, role = C.SETS[0]
    d = os.path.join(args.data, f"{family}_{C.REF}", "en")
    fit_rows = (A._read_jsonl(os.path.join(d, "human_laion_scores.jsonl"))
                + [r for r in A._read_jsonl(os.path.join(d, CONTEXT)) if r["arm"] == "real"])
    lines += [f"## 3. Tone gain with recording conditions regressed out ({role.split(' — ')[0]})",
              "", "Each probe dimension minus its linear prediction from all noise / quality "
              "scores, fitted on the set's real recordings (targets + real context turns). "
              "Chance distance recomputed on the residuals.", "",
              "| model | probe | locked context gain | residualized context gain | 95% CI | p "
              "| n (conversations) |", "|---|---|--:|--:|---|--:|--:|"]
    r2_notes = []
    raw = {p: gains(args.data, args.results, family, fams[family],
                    _kind(lambda r, p=p: A._laion(r, A.LAION_TONE if p == "L-tone" else None)))
           for p in C.PROBES}
    for probe in C.PROBES:
        parse, r2 = residualizer(fit_rows, A.LAION_TONE if probe == "L-tone" else None,
                                 CHANNEL_WIDE)
        res = gains(args.data, args.results, family, fams[family], _kind(parse))
        r2_notes.append(f"{C.PROBE_NAMES[probe]}: R² from noise / quality median "
                        f"{np.median(r2):.2f} (range {r2.min():.2f}–{r2.max():.2f})")
        for label, *_ in C.MODELS:
            g, g0 = res[label], raw[probe][label]
            lines.append(f"| {label} | {C.PROBE_NAMES[probe]} | {g0['diff']:+.1f}{_star(g0)} | "
                         f"{g['diff']:+.1f}{_star(g)} | [{g['lo']:+.1f}, {g['hi']:+.1f}] | "
                         f"{g['p']:.3f} | {A._n(g)} |")
        a, a0 = res["actor"], raw[probe]["actor"]
        r2_notes.append(f"real recordings' following {a0['diff']:+.1f} → {a['diff']:+.1f}{_star(a)} "
                        f"[{a['lo']:+.1f}, {a['hi']:+.1f}]")
    lines += ["", "; ".join(r2_notes) + ".", ""]

    lines += [f"## 4. Recording-condition levels ({role.split(' — ')[0]}, mean display z)", "",
              "| | " + " | ".join(f"`{c}`" for c in CHANNEL) + " |",
              "|---|" + "--:|" * len(CHANNEL)]
    lv = levels(args.data, args.results, fams[family])
    for who in lv[CHANNEL[0]]:
        lines.append(f"| {who} | " + " | ".join(f"{lv[c][who]:+.2f}" for c in CHANNEL) + " |")
    lines += ["", "Sesame CSM-1B's arms were scored on CPU, everything else on GPU: its levels "
              "can carry a device offset; its context gains cannot (both arms share it).", ""]

    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
