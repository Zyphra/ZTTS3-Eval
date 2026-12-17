#!/usr/bin/env python3
"""Grade the `nsw` text family (numbers and written forms): was the value read right?

    .venv/bin/python scripts/score/score_nsw.py \\
        --data data/nsw_<cond>/<lang> --decode results/<sys>/nsw_<cond>/<lang> [--overwrite]

  en     Two channels.
         spoken   `utils.nsw_value.grade("en", class, value, hypothesis)` on the
                  spoken-form transcript `wav_res_ref_text.spoken.raw` (Parakeet CTC,
                  lowercase words, no ITN; `scripts/score/score_norm.py --asr spoken
                  --transcribe`): number words composed under a strict English grammar
                  ('nine thousand seven hundred ninety-nine thousand ...' is not
                  9,799,683), spelling and wording variants accepted, a measure's unit
                  only when its name is said. It is the item's grade for every class in
                  `SPOKEN_CLASSES` (all but `characters`).
         written  `utils.nsw_value.grade_en(item, hypothesis, units)`, on the transcript
                  and graded units (`utils.norm_eval._units`, adjudications applied) of
                  the leaf's `norm_eval.json` (scripts/score/score_norm.py, ITN applied):
                  norm_eval's value verdict by `utils.nsw_items.EN_GRADER`, with the unit
                  word checked for `measure` and `utils.entity_match` for `characters`,
                  `date` and `address`. It grades `characters`, and every item of a leaf
                  without the spoken transcript or with an empty spoken row.
         Without `norm_eval.json` the leaf is not ready: exit 75.
  other  `utils.nsw_value.grade(lang, class, value, hypothesis)` on the WER pass's
         transcript (`wav_res_ref_text.wer.raw`). Without that transcript the leaf is
         not ready: exit 75.

`reason` is the grader's (`ok`, `value` or `missing`), or `empty` below.

An item with no hypothesis on the channel that grades it (no transcript row, an empty
one, or run_wer.py's `<UNSCOREABLE:...>` imputation) is wrong with reason `empty`: a
failed generation counts against the system, never out of the denominator.

Writes, next to the wavs:

  nsw_eval.items.jsonl   {uttid, class, ok, reason, heard} per item, data order; en
                         adds channel ('spoken' | 'written', the one `ok` comes from),
                         ok_written, ok_spoken (null without a spoken transcript) and
                         heard_spoken (`heard` stays the written transcript)
  nsw_eval.txt           avg <rate over all expected items>
                         #N_SCORED: <items with a hypothesis>
                         #N_EXPECTED: <items in the set>
                         #CHANNEL: <spoken|written> <items graded on it>   (en only)
                         #CLASS: <class> <rate> <k>/<n>      (class order of the set)

A leaf whose `nsw_eval.txt` is newer than its inputs is skipped unless --overwrite.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.per_uid import parse_wer  # noqa: E402

RAW = "wav_res_ref_text.wer.raw"
SPOKEN_RAW = "wav_res_ref_text.spoken.raw"
NORM_JSON = "norm_eval.json"
ITEMS_OUT = "nsw_eval.items.jsonl"
TXT_OUT = "nsw_eval.txt"
NOT_READY = 75
_UNSCOREABLE = "<UNSCOREABLE"
#: English classes graded on the spoken channel when the item has a spoken transcript;
#: `characters` (letters the spoken ASR splits and merges at will) stays written.
SPOKEN_CLASSES = frozenset({"digits", "telephone", "money", "date", "address", "cardinal",
                            "ordinal", "decimal", "percent", "time", "measure"})
CHANNELS = ("spoken", "written")


def load_items(data_dir):
    with open(Path(data_dir) / "provenance.json", encoding="utf-8") as f:
        return json.load(f)["items"]


def _hyp(text):
    """The transcript, or None when there is none to grade."""
    if text is None:
        return None
    text = text.strip()
    if not text or text.startswith(_UNSCOREABLE):
        return None
    return text


def grade_en(items, decode_dir):
    """`[{uttid, class, ok, reason, heard, channel, ok_written, ok_spoken,
    heard_spoken}]`: `utils.nsw_value.grade` on the spoken transcript for
    `SPOKEN_CLASSES`, else `utils.nsw_value.grade_en` on norm_eval.json's written
    transcripts and units."""
    from utils import norm_eval as N
    from utils.nsw_value import grade, grade_en as grade_written
    decode_dir = Path(decode_dir)
    with open(decode_dir / NORM_JSON, encoding="utf-8") as f:
        graded = {it["uttid"]: it for it in json.load(f)["items"]}
    spoken_raw = decode_dir / SPOKEN_RAW
    spoken = parse_wer(str(spoken_raw)) if spoken_raw.is_file() else {}
    rows = []
    for it in items:
        u, cls = it["uttid"], it["class"]
        g = graded.get(u)
        heard = _hyp(g.get("hyp")) if g is not None else None
        if g is None or g.get("unscoreable") or heard is None:
            ok_w, reason_w = False, "empty"
        else:
            ok_w, reason_w = grade_written(it, heard, units=N._units(g["spans"]))
        heard_s = _hyp((spoken.get(u) or {}).get("hyp_text"))
        ok_s, reason_s = grade("en", cls, it["value"], heard_s) if heard_s is not None \
            else (None, None)
        channel = "spoken" if heard_s is not None and cls in SPOKEN_CLASSES else "written"
        ok, reason = (ok_s, reason_s) if channel == "spoken" else (ok_w, reason_w)
        rows.append({"uttid": u, "class": cls, "ok": bool(ok), "reason": reason,
                     "heard": heard, "channel": channel, "ok_written": bool(ok_w),
                     "ok_spoken": None if ok_s is None else bool(ok_s),
                     "heard_spoken": heard_s})
    return rows


def grade_other(items, decode_dir, lang):
    """`[{uttid, class, ok, reason, heard}]` via `utils.nsw_value.grade`."""
    from utils.nsw_value import grade
    hyps = parse_wer(str(Path(decode_dir) / RAW))
    rows = []
    for it in items:
        u = it["uttid"]
        heard = _hyp((hyps.get(u) or {}).get("hyp_text"))
        if heard is None:
            rows.append({"uttid": u, "class": it["class"], "ok": False, "reason": "empty",
                         "heard": None})
            continue
        ok, reason = grade(lang, it["class"], it["value"], heard)
        rows.append({"uttid": u, "class": it["class"], "ok": bool(ok), "reason": reason,
                     "heard": heard})
    return rows


def render(rows):
    n = len(rows)
    k = sum(r["ok"] for r in rows)
    lines = [f"avg {k / n if n else 0.0:.4f}",
             f"#N_SCORED: {sum(r['reason'] != 'empty' for r in rows)}",
             f"#N_EXPECTED: {n}"]
    if rows and "channel" in rows[0]:
        lines += [f"#CHANNEL: {c} {sum(r['channel'] == c for r in rows)}" for c in CHANNELS]
    for cls in dict.fromkeys(r["class"] for r in rows):
        sub = [r for r in rows if r["class"] == cls]
        hit = sum(r["ok"] for r in sub)
        lines.append(f"#CLASS: {cls} {hit / len(sub):.4f} {hit}/{len(sub)}")
    return "\n".join(lines) + "\n"


def score(data_dir, decode_dir, overwrite=False):
    """Grade one leaf and write its outputs. -> exit code."""
    data_dir, decode_dir = Path(data_dir), Path(decode_dir)
    lang = data_dir.name
    src = decode_dir / (NORM_JSON if lang == "en" else RAW)
    if not src.is_file():
        what = "scripts/score/score_norm.py" if lang == "en" else "the core WER pass"
        print(f"[nsw] {decode_dir}: no {src.name} yet (run {what} first)", file=sys.stderr)
        return NOT_READY
    inputs = [src] + ([decode_dir / SPOKEN_RAW] if lang == "en" else [])
    newest = max(p.stat().st_mtime for p in inputs if p.is_file())
    txt = decode_dir / TXT_OUT
    if (not overwrite and txt.is_file() and (decode_dir / ITEMS_OUT).is_file()
            and txt.stat().st_mtime >= newest):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0
    items = load_items(data_dir)
    rows = grade_en(items, decode_dir) if lang == "en" else grade_other(items, decode_dir, lang)
    with open(decode_dir / ITEMS_OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    body = render(rows)
    txt.write_text(body, encoding="utf-8")
    print(f"[nsw] {decode_dir}: {body.splitlines()[0]} over {len(rows)} items")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/nsw_<cond>/<lang>")
    ap.add_argument("--decode", required=True, help="results/<sys>/nsw_<cond>/<lang>")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    args = ap.parse_args(argv)
    return score(args.data, args.decode, args.overwrite)


if __name__ == "__main__":
    sys.exit(main())
