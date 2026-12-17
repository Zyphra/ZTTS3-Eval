#!/usr/bin/env python3
"""§5.5 step 2: phone-level forced choice between a homograph's senses.

For each probe utterance, score the homograph's candidate pronunciations against
PhoneticXeus's frame-level CTC posteriors and pick the best. A tie counts as
incorrect.

Instruments (`--instrument`):

* `legacy` -- full-sentence CTC negative log-likelihood, argmin. The 2026-09
  instrument; kept so the number it produced stays reproducible.
* `gop` (default) -- the same forced choice on prior-normalised emissions
  (`utils/pron.PronScorer.decide_sense`). It has a GOP "neither" gate: when the
  winning reading's span is itself mostly flagged as mispronounced
  (`span_pmr >= 0.5`), the utterance matches neither sense and is scored wrong.
  `--neither-gate` switches it; the default is the instrument as shipped
  (`assets/gop/instrument_en.json` `neither_gate`, off since 2026-12-06). The
  pinned run `assets/gop/whd_gop_en.json` was made with the gate on, where it
  fired on 1 of 2,348 gateable utterances.

Why a forced choice rather than recognition: the candidates differ only inside
the homograph, so everything else in the utterance contributes equally and
cancels. That is what lets a phone recogniser with a ~10% error rate answer a
question about one word -- it never has to be right about the sentence, only
relatively right about two readings of one span.

Three properties the measurement depends on:

**Stress is not observable here, and that is a readability fact, not a bug.**
PhoneticXeus's vocabulary has no stress marks, so a homograph whose senses
differ *only* in stress (`insult`, `overthrow`, ...) cannot be scored by this
instrument at all. Those are reported `unreadable_stress_only` and excluded from
the gate rather than counted as failures -- scoring them would measure a coin
flip and call it an error rate.

**The full sentence is scored, with only the homograph swapped.** Scoring the
homograph's phones alone against the whole utterance's frames does not work: CTC
must then explain ~850 frames of audio with ~8 phones, so the cost is dominated
by the unexplained remainder and the two candidates differ by ~0.1%, which is
noise. Building the complete sentence IPA -- context words from the pinned G2P,
the homograph from WHD gold -- makes the two hypotheses identical everywhere
except one word, so the shared context contributes the same cost to both and
genuinely cancels in the comparison.

**Length bias is measured, not hoped away.** CTC cost grows with phone count, so
a scorer that always preferred the shorter candidate would look accurate
whenever the short reading happened to be correct. Accuracy is reported split by
whether the gold sense is the longer transcription; a large split means the
score is reading length, not pronunciation.

The "correct" answer is the frozen §D.5 sense label, so every number carries
`labels: llm-authored`.
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.pron import (RECOGNIZER_ID, IpaTokenizer, PronScorer, load_audio_16k,  # noqa: E402
                        load_vocab, normalize_ipa)
from utils.whd import pronunciation  # noqa: E402

WHD = REPO / "vendor" / "whd" / "data"
LIBRITTS = REPO / "vendor" / "libritts"
DEFAULT_LABELS = REPO.parent / "ZTTS2-Eval" / "assets" / "phase0" / "whd_senses_2026-09-14.jsonl"
DEFAULT_CONFIG = REPO / "assets" / "gop" / "config_en.json"
OVERALL_BAR = 0.95
PER_HOMOGRAPH_BAR = 0.70
SCHWA_PAIRS = ["contest", "convict", "conduct", "contract", "object", "project", "record"]


def load_inventory() -> dict[str, list[dict]]:
    """`{homograph: [{wordid, label, ipa}]}` of WHD, its pronunciation errors corrected (utils.whd)."""
    inv: dict[str, list[dict]] = collections.defaultdict(list)
    with open(WHD / "wordids.tsv", encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t", quotechar='"'):
            inv[x["homograph"]].append({"wordid": x["wordid"], "label": x["label"],
                                        "ipa": pronunciation(x["wordid"], x["pronunciation"])})
    return inv


def stress_only_set(inv) -> set[str]:
    """Homographs whose senses collapse once stress is stripped."""
    return {h for h, ss in inv.items()
            if len({normalize_ipa(s["ipa"]) for s in ss}) < len(ss)}


def probe_rows(labels_path):
    """(rows, readable) of the frozen 2026-09 probe; rows carry a gold `sense`."""
    labels_path = str(labels_path)
    rows = [json.loads(l) for l in open(labels_path, encoding="utf-8")]
    rows = [r for r in rows if r.get("sense")]
    meta = json.loads(Path(labels_path.replace(".jsonl", ".json")).read_text())
    readable = set(meta["readable_homographs"])
    return [r for r in rows if r["homograph"] in readable], readable


def _lev(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def min_edit_distance(cands, tok: IpaTokenizer) -> int:
    """Smallest token edit distance between any two senses of a homograph."""
    seqs = [tok(c["ipa"]) for c in cands]
    return min((_lev(seqs[i], seqs[j]) for i in range(len(seqs)) for j in range(i + 1, len(seqs))),
               default=0)


def sentence_variants(g2p, text: str, cs: int, ce: int, cands: list[dict]) -> list[str]:
    """Full-sentence IPA, once per candidate, differing only at the homograph."""
    left = [w.lower() for w in re.findall(r"[A-Za-z']+", text[:cs])]
    right = [w.lower() for w in re.findall(r"[A-Za-z']+", text[ce:])]
    lp = "".join(g2p(left, "eng-us")) if left else ""
    rp = "".join(g2p(right, "eng-us")) if right else ""
    return [lp + c["ipa"] + rp for c in cands]


def score_rows(scorer: PronScorer, rows, inv, audio_root, instrument: str, limit: int = 0,
               log=print, gate: bool = True):
    """Per-utterance predictions: [{utt_id, speaker, homograph, gold, pred, ...}]."""
    from utils.ctc_gop import sequence_logp
    if limit:
        rows = rows[:limit]
    out, skipped = [], 0
    for i, r in enumerate(rows):
        if i and i % 250 == 0:
            ok = sum(o["pred"] == o["gold"] for o in out)
            log(f"  {i}/{len(rows)}  acc {ok / max(len(out), 1):.4f}")
        p = Path(audio_root) / r["wav"]
        if not p.exists():
            skipped += 1
            continue
        cands = inv[r["homograph"]]
        z, lp = scorer.posteriors(load_audio_16k(p))
        rec = {"utt_id": r["utt_id"], "speaker": r["speaker"], "homograph": r["homograph"],
               "gold": r["sense"]}
        if instrument == "legacy":
            seqs = [scorer.tok(v) for v in sentence_variants(
                scorer.g2p, r["text"], r["char_start"], r["char_end"], cands)]
            if any(len(s) == 0 for s in seqs):
                skipped += 1
                continue
            costs = [-sequence_logp(lp, s) for s in seqs]
            tie = len({round(c, 6) for c in costs}) < len(costs)
            rec["pred"] = "tie" if tie else cands[int(np.argmin(costs))]["wordid"]
            rec["gold_longer"] = None
            gi = [k for k, c in enumerate(cands) if c["wordid"] == r["sense"]]
            if gi:
                rec["gold_longer"] = len(seqs[gi[0]]) >= max(len(s) for s in seqs)
        else:
            d = scorer.decide_sense(lp, r["text"], (r["char_start"], r["char_end"]), cands,
                                    gold=r["sense"], gate=gate)
            rec.update(pred=d["pred"], margin=d["margin"], span_pmr=d["span_pmr"],
                       gold_longer=None)
            gi = [k for k, c in enumerate(cands) if c["wordid"] == r["sense"]]
            if gi:
                lens = [len(c.labels) for c in [scorer.canonical(r["text"],
                        (r["char_start"], r["char_end"]), c["ipa"]) for c in cands]]
                rec["gold_longer"] = lens[gi[0]] >= max(lens)
        out.append(rec)
    return out, skipped


def summarise(per_utt, readable, stress_only, edit_dist, skipped):
    gateable = sorted(readable - stress_only)
    per_h = collections.defaultdict(lambda: [0, 0])
    longer, shorter = [0, 0], [0, 0]
    for o in per_utt:
        hit = int(o["pred"] == o["gold"])
        per_h[o["homograph"]][0] += hit
        per_h[o["homograph"]][1] += 1
        if o.get("gold_longer") is not None:
            (longer if o["gold_longer"] else shorter)[0] += hit
            (longer if o["gold_longer"] else shorter)[1] += 1
    gate_rows = {h: v for h, v in per_h.items() if h in gateable}
    gc = sum(v[0] for v in gate_rows.values())
    gn = sum(v[1] for v in gate_rows.values())
    acc = gc / max(gn, 1)
    boot = np.random.default_rng(20260914)
    flat = np.array([1] * gc + [0] * (gn - gc), dtype=float)
    bs = [flat[boot.integers(0, gn, gn)].mean() for _ in range(2000)] if gn else [0]
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    n_all = len(per_utt)
    ok_all = sum(o["pred"] == o["gold"] for o in per_utt)
    ed = {"1": [0, 0], "ge2": [0, 0]}
    for o in per_utt:
        if o["homograph"] not in gateable:
            continue
        k = "1" if edit_dist.get(o["homograph"], 2) <= 1 else "ge2"
        ed[k][0] += int(o["pred"] == o["gold"])
        ed[k][1] += 1
    return {
        "n_scored": n_all, "n_gateable": gn, "accuracy_gateable": round(acc, 4),
        "ci": [round(lo, 4), round(hi, 4)], "accuracy_all": round(ok_all / max(n_all, 1), 4),
        "skipped": skipped, "gateable_homographs": gateable,
        "unreadable_stress_only": sorted(readable & stress_only),
        "neither_rate": round(sum(o["pred"] == "neither" for o in per_utt) / max(n_all, 1), 4),
        "per_edit_distance": {k: {"correct": v[0], "n": v[1], "acc": round(v[0] / v[1], 4) if v[1] else None}
                              for k, v in ed.items()},
        "schwa_pairs": {h: {"correct": per_h[h][0], "n": per_h[h][1],
                            "acc": round(per_h[h][0] / per_h[h][1], 4)}
                        for h in SCHWA_PAIRS if per_h.get(h) and per_h[h][1]},
        "length_bias": {"gold_longer": longer, "gold_shorter": shorter},
        "below_bar": {h: round(v[0] / v[1], 3) for h, v in sorted(gate_rows.items())
                      if v[1] and v[0] / v[1] < PER_HOMOGRAPH_BAR},
        "per_homograph": {h: {"correct": v[0], "n": v[1], "acc": round(v[0] / v[1], 4)}
                          for h, v in per_h.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--audio-root", default=str(LIBRITTS))
    ap.add_argument("--corpus", default="libritts")
    ap.add_argument("--instrument", choices=["legacy", "gop"], default="gop")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--lambda", dest="lam", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--neither-gate", choices=["on", "off"], default=None,
                    help="gop: the `neither` gate (default: as shipped, assets/gop/instrument_en.json)")
    args = ap.parse_args()
    inst_p = REPO / "assets" / "gop" / "instrument_en.json"
    gate = (bool(json.loads(inst_p.read_text()).get("neither_gate", True)) if inst_p.exists() else True) \
        if args.neither_gate is None else args.neither_gate == "on"

    inv = load_inventory()
    rows, readable = probe_rows(args.labels)
    stress_only = stress_only_set(inv)
    gateable = sorted(readable - stress_only)
    print(f"readable (>=5 per sense): {len(readable)}")
    print(f"  minus stress-only pairs ({len(readable & stress_only)}): "
          f"{len(gateable)} gateable homographs")
    print(f"scoring {len(rows[:args.limit] if args.limit else rows)} utterances "
          f"[{args.instrument}]\n")

    cfg = None if args.instrument == "legacy" else args.config
    scorer = PronScorer(cfg, args.device, lam=args.lam if args.instrument == "gop" else None)
    per_utt, skipped = score_rows(scorer, rows, inv, args.audio_root, args.instrument, args.limit, gate=gate)
    tok = IpaTokenizer(load_vocab())
    edit_dist = {h: min_edit_distance(c, tok) for h, c in inv.items()}
    s = summarise(per_utt, readable, stress_only, edit_dist, skipped)

    print(f"\noverall (gateable homographs): {s['accuracy_gateable']:.4f} "
          f"[{s['ci'][0]:.4f},{s['ci'][1]:.4f}] n={s['n_gateable']}  bar {OVERALL_BAR} -> "
          f"{'PASS' if s['ci'][0] >= OVERALL_BAR else 'FAIL'}")
    print(f"all readable incl. stress-only: {s['accuracy_all']:.4f} (n={s['n_scored']}), "
          f"skipped {skipped}; neither rate {s['neither_rate']}")
    lb = s["length_bias"]
    if lb["gold_longer"][1] and lb["gold_shorter"][1]:
        a, b = lb["gold_longer"], lb["gold_shorter"]
        print(f"\nlength-bias check: gold-is-longer {a[0]/a[1]:.3f} (n={a[1]}) vs "
              f"gold-is-shorter {b[0]/b[1]:.3f} (n={b[1]})  gap {abs(a[0]/a[1]-b[0]/b[1]):.3f}")
    print(f"edit distance 1 / >=2: {s['per_edit_distance']}")
    print(f"\nreadable homographs below {PER_HOMOGRAPH_BAR}: {len(s['below_bar'])}")
    for h, a in list(s["below_bar"].items())[:12]:
        print(f"    {h:16} {a:.3f}  (n={s['per_homograph'][h]['n']})")

    out = {"probe": "whd_forced_choice", "instrument": args.instrument, "corpus": args.corpus,
           "model": RECOGNIZER_ID, "lambda": scorer.lam if args.instrument == "gop" else 0.0,
           "overall_bar": OVERALL_BAR, "per_homograph_bar": PER_HOMOGRAPH_BAR, **s,
           "per_utt": [{k: o[k] for k in ("utt_id", "speaker", "homograph", "gold", "pred")}
                       for o in per_utt],
           "labels": "llm-authored (§D.5)"}
    if args.instrument == "gop":
        out["neither_gate"] = gate
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
