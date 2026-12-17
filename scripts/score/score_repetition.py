#!/usr/bin/env python3
"""Exact-count repetition scorer for `repetition_clean`.

    .venv/bin/python scripts/score/score_repetition.py \\
        --data data/repetition_clean/en --decode results/<sys>/repetition_clean/en [--overwrite]

Grades exact lexical repetition counts (`N=2..5`), near-loop clauses, and shared-prefix
lists from the WER pass's transcript (`wav_res_ref_text.wer.raw`, else `.wer`; without
either the leaf is not ready: exit 75), with `generation_report.json` runaway flags and,
with `--align`, a `utils.alignment.unclaimed_spans` acoustic cross-check.

Classifies every item into:
  - `exact`     : heard_count == target_count (and not runaway)
  - `undercount`: heard_count < target_count
  - `overcount` : heard_count > target_count (without runaway)
  - `runaway`   : runaway flag in `generation_report.json` or heard_count >= target_count + 4

Writes, next to the wavs:

  repetition.txt    <uttid> <ok> <outcome> <subtype> heard= target= unit=   per scored item
                    avg <exact rate>, #N_SCORED, #N_EXPECTED, #METRIC, #OUTCOMES,
                    #SUBTYPE: <subtype> exact= under= over= run= n=
  repetition.jsonl  per-item evidence (with reference and heard text)

A leaf whose repetition.txt is newer than its transcript is skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.atomic import write_text_atomic  # noqa: E402
from utils.freq import prepare_tokens_fast  # noqa: E402
from utils.per_uid import parse_wer  # noqa: E402

OUT_NAME = "repetition.txt"
JSONL_NAME = "repetition.jsonl"
NOT_READY = 75


def count_unit_occurrences(hyp_text: str, target_unit: str, lang: str = "en") -> int:
    """Count exact non-overlapping token-sequence occurrences of `target_unit` in `hyp_text`."""
    hyp_toks = prepare_tokens_fast(hyp_text or "", lang)
    unit_toks = prepare_tokens_fast(target_unit or "", lang)
    if not hyp_toks or not unit_toks:
        return 0
    m = len(unit_toks)
    cnt = 0
    i = 0
    while i <= len(hyp_toks) - m:
        if hyp_toks[i:i + m] == unit_toks:
            cnt += 1
            i += m
        else:
            i += 1
    return cnt


def classify_repetition(heard: int, target: int, is_runaway: bool = False) -> str:
    if is_runaway or heard >= target + 4:
        return "runaway"
    if heard == target:
        return "exact"
    if heard < target:
        return "undercount"
    return "overcount"


def render_repetition(rows: list[dict], n_expected: int) -> str:
    lines = [
        f"{r['uttid']} {int(r['ok'])} {r['outcome']} {r['subtype']} "
        f"heard={r['heard_count']} target={r['target_count']} unit={r['target_unit'].replace(' ', '_')}"
        for r in rows
    ]
    n = len(rows)
    exact = sum(1 for r in rows if r["outcome"] == "exact") / n if n else 0.0
    under = sum(1 for r in rows if r["outcome"] == "undercount") / n if n else 0.0
    over = sum(1 for r in rows if r["outcome"] == "overcount") / n if n else 0.0
    run = sum(1 for r in rows if r["outcome"] == "runaway") / n if n else 0.0
    lines += [
        f"avg {exact:.4f}",
        f"#N_SCORED: {n}",
        f"#N_EXPECTED: {n_expected}",
        "#METRIC: repetition_exact",
        f"#OUTCOMES: exact={exact:.4f} undercount={under:.4f} overcount={over:.4f} runaway={run:.4f}",
    ]
    by_sub = collections.defaultdict(list)
    for r in rows:
        by_sub[r["subtype"]].append(r)
    for sub in ("exact_count", "near_loop", "shared_prefix"):
        sr = by_sub.get(sub, [])
        if sr:
            s_ex = sum(1 for r in sr if r["ok"]) / len(sr)
            s_un = sum(1 for r in sr if r["outcome"] == "undercount") / len(sr)
            s_ov = sum(1 for r in sr if r["outcome"] == "overcount") / len(sr)
            s_ru = sum(1 for r in sr if r["outcome"] == "runaway") / len(sr)
            lines.append(f"#SUBTYPE: {sub} exact={s_ex:.4f} under={s_un:.4f} over={s_ov:.4f} run={s_ru:.4f} n={len(sr)}")
    return "\n".join(lines) + "\n"


def score_leaf(data_dir: Path, decode_dir: Path, *, check_align: bool = False) -> tuple[list[dict], list[dict], int]:
    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items = prov["items"]
    lang = prov.get("lang", "en")

    wer_raw = decode_dir / "wav_res_ref_text.wer.raw"
    wer_full = decode_dir / "wav_res_ref_text.wer"
    wer_map = parse_wer(str(wer_raw if wer_raw.is_file() else wer_full))

    gen_rep_p = decode_dir / "generation_report.json"
    gen_items = {}
    if gen_rep_p.is_file():
        try:
            gen_items = (json.loads(gen_rep_p.read_text(encoding="utf-8")) or {}).get("items") or {}
        except Exception:
            gen_items = {}

    rows, evid = [], []
    for it in items:
        uid = it["uttid"]
        wd = wer_map.get(uid)
        if not wd:
            continue
        hyp = wd.get("hyp_text") or ""
        unit = it["target_unit"]
        target_n = int(it["target_count"])
        heard_n = count_unit_occurrences(hyp, unit, lang)
        g_rec = gen_items.get(uid) or {}
        is_ra = bool(g_rec.get("runaway"))
        outcome = classify_repetition(heard_n, target_n, is_runaway=is_ra)

        unclaimed_n = None
        if check_align:
            wav_p = decode_dir / "wavs" / f"{uid}.wav"
            if wav_p.is_file():
                try:
                    from utils.alignment import align, unclaimed_spans
                    al = align(wav_p, it["text"])
                    unclaimed_n = len(unclaimed_spans(al))
                except Exception:
                    unclaimed_n = None

        ok = (outcome == "exact")
        row = {
            "uttid": uid,
            "ok": ok,
            "outcome": outcome,
            "subtype": it["subtype"],
            "target_unit": unit,
            "target_count": target_n,
            "heard_count": heard_n,
            "count_err": heard_n - target_n,
            "wer": wd.get("wer"),
            "unclaimed_spans": unclaimed_n,
        }
        rows.append(row)
        evid.append({**row, "ref_text": it["text"], "hyp_text": hyp})
    return rows, evid, len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/repetition_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/repetition_clean/en")
    ap.add_argument("--align", action="store_true", help="cross-check unclaimed spans via MMS aligner")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    args = ap.parse_args()

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    src = [p for p in (decode_dir / "wav_res_ref_text.wer.raw", decode_dir / "wav_res_ref_text.wer")
           if p.is_file()]
    if not src:
        print(f"[score_repetition] {decode_dir}: no WER transcript yet (run the core WER pass first)",
              file=sys.stderr)
        return NOT_READY
    txt = decode_dir / OUT_NAME
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= src[0].stat().st_mtime):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0
    rows, evid, n_exp = score_leaf(data_dir, decode_dir, check_align=args.align)
    write_text_atomic(str(decode_dir / JSONL_NAME),
                      "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
    write_text_atomic(str(txt), render_repetition(rows, n_exp))
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    print(f"[score_repetition] {decode_dir}: exact={acc * 100:.2f}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
