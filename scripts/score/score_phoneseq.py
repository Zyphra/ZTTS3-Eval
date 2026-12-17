#!/usr/bin/env python3
"""Phone-sequence articulation scorer for `phoneseq_clean` (common/mid/rare clusters).

    .venv/bin/python scripts/score/score_phoneseq.py \\
        --data data/phoneseq_clean/en --decode results/<sys>/phoneseq_clean/en [--overwrite]

Grades consonant cluster & rare diphone/triphone articulation using PhoneticXeus CTC
span-PER, prior-normalised MaxLogit (`pn_maxlogit`), the raw logit margin, and calibrated GOP-SF-PC (`utils.pron_span`). An
item passes when its span-PER is at most 0.25 and GOP-SF-PC does not flag it. The span-PER compares plain
phonemes: both the decode and the target are folded by `utils.phone_fold` (aspiration, nasalization and other
diacritics dropped, affricates merged, word-initial lenis stops); the recognizer's strict PER stays in the
jsonl as `span_per_strict`.
An item that accepts several readings (`accepted_ipa`, the gold one first) is graded against the one
the audio is closest to (`utils.pron_span.span_metrics_accepted`); the jsonl keeps every reading's metrics as
`alts`, and #CONFIG carries `accepted=<sha8>` of the set's accepted readings, so a leaf scored before them is
scored again.

The far-neighbour rule (`assets/gop/span_rule_en.json`, `utils.pron_span.far_min`; off unless that file sets
`far_margin_min`): a word then also has to fit its accepted reading better than every clearly different reading
one phone away, by that margin; the jsonl keeps `far_margin` / `far_nb` and #CONFIG carries `far=<margin>`.

    --refold    CPU-only regrade of a scored leaf from its stored phoneseq.jsonl (no recognizer run)

Writes, next to the wavs:

  phoneseq.txt    <uttid> <ok> <tier> <cluster> <word> per= pn= margin=   per scored item
                  avg <accuracy>, #N_SCORED, #N_EXPECTED, #METRIC, #MEAN_PER,
                  #TIER: <tier> acc= per= pn_maxlogit= logit_margin= n=, #CONFIG
  phoneseq.jsonl  per-item evidence

A leaf whose phoneseq.txt is newer than its wavs and carries the current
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

OUT_NAME = "phoneseq.txt"
JSONL_NAME = "phoneseq.jsonl"
PASS_MAX_PER = 0.25


def _fmt(v) -> str:
    return "nan" if v is None else f"{v:.4f}"


def _mean_finite(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if r[key] is not None and math.isfinite(r[key])]
    return sum(vals) / len(vals) if vals else float("nan")


def render_phoneseq(rows: list[dict], n_expected: int, config_line: str) -> str:
    lines = [
        f"{r['uttid']} {int(r['ok'])} {r['tier']} {r['cluster']} {r['word']} "
        f"per={r['span_per']:.3f} pn={_fmt(r['pn_maxlogit'])} margin={_fmt(r['logit_margin'])}"
        for r in rows
    ]
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    mean_per = sum(r["span_per"] for r in rows) / len(rows) if rows else 1.0
    lines += [
        f"avg {acc:.4f}",
        f"#N_SCORED: {len(rows)}",
        f"#N_EXPECTED: {n_expected}",
        "#METRIC: phoneseq_acc",
        f"#MEAN_PER: {mean_per:.4f}",
    ]
    by_tier = collections.defaultdict(list)
    for r in rows:
        by_tier[r["tier"]].append(r)
    for tier in ("common", "mid", "rare"):
        tr = by_tier.get(tier, [])
        if tr:
            t_acc = sum(1 for r in tr if r["ok"]) / len(tr)
            t_per = sum(r["span_per"] for r in tr) / len(tr)
            lines.append(f"#TIER: {tier} acc={t_acc:.4f} per={t_per:.4f} pn_maxlogit={_mean_finite(tr, 'pn_maxlogit'):.3f} logit_margin={_mean_finite(tr, 'logit_margin'):.3f} n={len(tr)}")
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
        rows.append({
            "uttid": it["uttid"],
            "ok": ok,
            "tier": it["tier"],
            "cluster": it["cluster"],
            "word": it["word"],
            **m,
        })
        evid.append({
            "uttid": it["uttid"],
            "tier": it["tier"],
            "cluster": it["cluster"],
            "word": it["word"],
            "ok": ok,
            **m,
        })
    return rows, evid, len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/phoneseq_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/phoneseq_clean/en")
    ap.add_argument("--config", default=os.path.join(REPO, "assets", "gop", "config_en.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    ap.add_argument("--refold", action="store_true",
                    help="regrade from the stored phoneseq.jsonl with the current phone folding (CPU, no model)")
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
    write_text_atomic(str(txt), render_phoneseq(rows, n_exp, cfg_line))
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    print(f"[score_phoneseq] {decode_dir}: acc={acc * 100:.2f}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
