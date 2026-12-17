#!/usr/bin/env python3
"""Pronunciation scorer for `pseudoword_clean` (regular control vs unseen nonce words).

    .venv/bin/python scripts/score/score_pseudoword.py \\
        --data data/pseudoword_clean/en --decode results/<sys>/pseudoword_clean/en [--overwrite]

Uses PhoneticXeus CTC span-PER, prior-normalised MaxLogit (`pn_maxlogit`), the raw logit margin, and calibrated GOP-SF-PC
(`utils.pron_span.span_ctc_metrics`) — zero reliance on lexical ASR priors so
unseen pseudowords are judged purely on faithful grapheme-to-phoneme articulation.
An item passes when its span-PER is at most 0.25 and GOP-SF-PC does not flag it. The span-PER compares
plain phonemes: both the decode and the target are folded by `utils.phone_fold` (aspiration, nasalization and
other diacritics dropped, affricates merged, word-initial lenis stops); the recognizer's strict PER stays in
the jsonl as `span_per_strict`.
An item that accepts several readings (`accepted_ipa`, the gold one first) is graded against the one
the audio is closest to (`utils.pron_span.span_metrics_accepted`); the jsonl keeps every reading's metrics as
`alts`, and #CONFIG carries `accepted=<sha8>` of the set's accepted readings, so a leaf scored before them is
scored again.

The far-neighbour rule (`assets/gop/span_rule_en.json`, `utils.pron_span.far_min`; off unless that file sets
`far_margin_min`): a word then also has to fit its accepted reading better than every clearly different reading
one phone away, by that margin; the jsonl keeps `far_margin` / `far_nb` and #CONFIG carries `far=<margin>`.

    --refold    CPU-only regrade of a scored leaf from its stored pseudoword.jsonl (no recognizer run)

Writes, next to the wavs:

  pseudoword.txt    <uttid> <ok> <arm> <word> per= pn= margin= dec= gold=   per scored item
                    avg <accuracy>, #N_SCORED, #N_EXPECTED, #METRIC, #MEAN_PER,
                    #ARM: <arm> acc= per= pn_maxlogit= logit_margin= n=,
                    #STRATUM: <stratum> acc= n= (sets whose invented words carry one), #CONFIG
  pseudoword.jsonl  per-item evidence

A leaf whose pseudoword.txt is newer than its wavs and carries the current
`span_metrics=v<N>` and `phone_fold=v<N>` tags is skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.atomic import write_text_atomic  # noqa: E402
from utils.phone_fold import PHONE_FOLD_TAG  # noqa: E402
from utils.pron_span import (SPAN_METRICS_VERSION, accepted_tag, far_evidence, far_min,  # noqa: E402
                             far_tag, refold_accepted, shortlist_tag, span_metrics_accepted, span_passes)
from utils.pron_span import context_tag, span_scorer  # noqa: E402

OUT_NAME = "pseudoword.txt"
JSONL_NAME = "pseudoword.jsonl"
PASS_MAX_PER = 0.25


def _fmt(v) -> str:
    return "nan" if v is None else f"{v:.4f}"


def _mean_finite(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if r[key] is not None and math.isfinite(r[key])]
    return sum(vals) / len(vals) if vals else float("nan")


def render_pseudoword(rows: list[dict], n_expected: int, config_line: str) -> str:
    lines = [
        f"{r['uttid']} {int(r['ok'])} {r['arm']} {r['word']} "
        f"per={r['span_per']:.3f} pn={_fmt(r['pn_maxlogit'])} margin={_fmt(r['logit_margin'])} "
        f"dec={r['decoded_ipa'] or '-'} gold={r['target_ipa'] or '-'}"
        for r in rows
    ]
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    mean_per = sum(r["span_per"] for r in rows) / len(rows) if rows else 1.0
    lines += [
        f"avg {acc:.4f}",
        f"#N_SCORED: {len(rows)}",
        f"#N_EXPECTED: {n_expected}",
        "#METRIC: pseudoword_acc",
        f"#MEAN_PER: {mean_per:.4f}",
    ]
    by_arm = collections.defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    for arm in ("regular", "pseudoword"):
        ar = by_arm.get(arm, [])
        if ar:
            a_acc = sum(1 for r in ar if r["ok"]) / len(ar)
            a_per = sum(r["span_per"] for r in ar) / len(ar)
            lines.append(f"#ARM: {arm} acc={a_acc:.4f} per={a_per:.4f} pn_maxlogit={_mean_finite(ar, 'pn_maxlogit'):.3f} logit_margin={_mean_finite(ar, 'logit_margin'):.3f} n={len(ar)}")
    by_stratum = collections.defaultdict(list)       # the rebuilt set's invented words come in strata
    for r in rows:
        if r.get("stratum"):
            by_stratum[r["stratum"]].append(r)
    for st in sorted(by_stratum):
        sr = by_stratum[st]
        lines.append(f"#STRATUM: {st} acc={sum(1 for r in sr if r['ok']) / len(sr):.4f} n={len(sr)}")
    lines.append(f"#CONFIG: {config_line}")
    return "\n".join(lines) + "\n"


def score_leaf(data_dir: Path, decode_dir: Path, scorer, fmin=None) -> tuple[list[dict], list[dict], int]:
    from utils.pron import load_audio_16k

    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items = prov["items"]
    wav_dir = decode_dir / "wavs"
    rows, evid = [], []
    for it in items:
        wav_p = wav_dir / f"{it['uttid']}.wav"
        if not wav_p.is_file():
            continue
        wav = load_audio_16k(wav_p)
        z, lp = scorer.posteriors(wav)
        m = span_metrics_accepted(z, lp, scorer, it, PASS_MAX_PER)
        if fmin is not None:                    # the far-neighbour rule is on: measure its margin
            m.update(far_evidence(scorer, lp, it))
        ok = span_passes(m, PASS_MAX_PER, fmin)
        extra = {"stratum": it["stratum"]} if it.get("stratum") else {}
        rows.append({
            "uttid": it["uttid"],
            "ok": ok,
            "arm": it["arm"],
            "word": it["word"],
            **extra,
            **m,
        })
        evid.append({
            "uttid": it["uttid"],
            "arm": it["arm"],
            "word": it["word"],
            "ok": ok,
            "freq_band": it.get("freq_band"),
            **extra,
            **m,
        })
    return rows, evid, len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/pseudoword_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/pseudoword_clean/en")
    ap.add_argument("--config", default=os.path.join(REPO, "assets", "gop", "config_en.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    ap.add_argument("--refold", action="store_true",
                    help="regrade from the stored pseudoword.jsonl with the current phone folding (CPU, no model)")
    args = ap.parse_args()

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    txt = decode_dir / OUT_NAME
    set_items_ = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))["items"]
    acc_tag, short_tag = accepted_tag(set_items_), shortlist_tag(set_items_)
    fmin = far_min()
    current = (f"span_metrics=v{SPAN_METRICS_VERSION} {PHONE_FOLD_TAG}" + (f" {acc_tag}" if acc_tag else "")
               + (f" {short_tag}" if short_tag else "") + (f" {far_tag(fmin)}" if fmin is not None else "")
               + (f" {ctx}" if (ctx := context_tag()) else ""))
    if args.refold:
        cfg_tail = txt.read_text(encoding="utf-8").rsplit("#CONFIG:", 1)[-1]
        if f"span_metrics=v{SPAN_METRICS_VERSION}" not in cfg_tail:
            raise SystemExit(f"{txt}: stored evidence predates span_metrics=v{SPAN_METRICS_VERSION}; rescore with the model")
        if acc_tag and acc_tag not in cfg_tail.split():
            raise SystemExit(f"{txt}: scored before the set's accepted readings ({acc_tag}); rescore with the model")
        recognizer = cfg_tail.split("recognizer=", 1)[1].split()[0]
        evid = [json.loads(ln) for ln in (decode_dir / JSONL_NAME).read_text(encoding="utf-8").splitlines() if ln]
        if ctx and ctx not in cfg_tail.split():
            raise SystemExit(f"{txt}: graded with other context-word readings than {ctx}; rescore with the model")
        if fmin is not None and any("far_margin" not in e for e in evid):
            raise SystemExit(f"{txt}: scored without the far-neighbour margin; rescore with the model")
        for e in evid:
            refold_accepted(e, PASS_MAX_PER, fmin)
        rows = evid
        n_exp = len(json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))["items"])
    else:
        if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
                and txt.stat().st_mtime >= (decode_dir / "wavs").stat().st_mtime
                and current in (tail := txt.read_text(encoding="utf-8").rsplit("#CONFIG:", 1)[-1])
                and (fmin is not None or " far=" not in tail)
                and (ctx or " ctx=" not in tail)):
            print(f"[skip] {txt} already scored (--overwrite to redo)")
            return 0

        from utils.pron import RECOGNIZER_ID

        scorer = span_scorer(args.config, args.device)
        rows, evid, n_exp = score_leaf(data_dir, decode_dir, scorer, fmin)
        recognizer = RECOGNIZER_ID
    cfg_line = f"config={Path(args.config).name} max_per={PASS_MAX_PER} recognizer={recognizer} {current}"
    write_text_atomic(str(decode_dir / JSONL_NAME),
                      "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
    write_text_atomic(str(txt), render_pseudoword(rows, n_exp, cfg_line))
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    print(f"[score_pseudoword] {decode_dir}: acc={acc * 100:.2f}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
