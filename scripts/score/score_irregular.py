#!/usr/bin/env python3
"""Pronunciation scorer for `irregular_clean` (accepted readings vs rule-regularized foil IPA).

    .venv/bin/python scripts/score/score_irregular.py \\
        --data data/irregular_clean/en --decode results/<sys>/irregular_clean/en [--overwrite]

Uses PhoneticXeus CTC forced-choice with calibrated GOP-SF-PC "neither" gate
(`utils.pron.PronScorer.decide_sense`) so every item is graded strictly as
established reading vs regularized foil without open-ended ASR transcription confounds.
An item's established reading is a set of accepted dictionary variants (`accepted_ipa`,
established first; e.g. dilettante /dɪlətɑnti/ or /dɪlətɑnt/): the item passes when the
best accepted reading beats the foil, and the margin is that reading's log-likelihood
minus the foil's. Items marked `ungraded` (their foil is itself an accepted reading)
are not scored and do not count in #N_EXPECTED. The candidates spell affricates as two
phones (t͡ʃ -> t ʃ, d͡ʒ -> d ʒ, `recognizer_ipa`): the recognizer never emits its one-token
affricates, which as candidate phones biased the choice against the reading holding one.

Writes, next to the wavs:

  irregular.txt    <uttid> <ok> <pred> <word> <freq band> margin= pmr=   per scored item
                   avg <accuracy>, #N_SCORED, #N_EXPECTED, #UNGRADED, #METRIC, #NEITHER,
                   #BAND / #CAT: <key> <rate> <k>/<n>, #CONFIG
  irregular.jsonl  per-item evidence (scores, margin, the best accepted reading, span PMR,
                   frequency)

The `names` family is graded the same way on one token of each name that has an authored reading and
passed the Kokoro check (`--out-name namepron --contract pron`: the item's `pron` field holds the token, its
span and its readings; names without it are ungraded) -> namepron.txt / namepron.jsonl.

A leaf whose irregular.txt is newer than its wavs, carries the current #CONFIG line
(scorer config, recognizer, grading rule) and grades exactly the set's graded items is
skipped unless --overwrite.

    --rerender    CPU-only: rewrite a scored leaf's irregular.txt / irregular.jsonl from its stored
                  irregular.jsonl with the set's item fields as they are now (frequency band,
                  category, `ungraded`); no recognizer run. Refused when the leaf was scored under
                  another #CONFIG or lacks a graded item that has a wav.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.atomic import write_text_atomic  # noqa: E402

OUT_NAME = "irregular.txt"
JSONL_NAME = "irregular.jsonl"
#: `--contract <key>` (the `names` family: `pron`): the item key that holds the pronunciation contract of a set
#: whose items belong to another family. Its fields (`word`, `span` of the graded token, readings) are laid over
#: the item, and an item without it is ungraded. None = the item itself carries the contract.
CONTRACT = None


def set_items(data_dir: Path) -> list[dict]:
    """The set's items as this scorer reads them (see `CONTRACT`)."""
    items = json.loads((Path(data_dir) / "provenance.json").read_text(encoding="utf-8"))["items"]
    if not CONTRACT:
        return items
    return [{**it, **it[CONTRACT]} if isinstance(it.get(CONTRACT), dict)
            else {**it, "ungraded": f"no {CONTRACT} contract"} for it in items]
#: Grading rule named in #CONFIG; a leaf scored under another rule is rescored.
RULE = "accepted-variants,affricates-split"


def accepted_readings(it: dict) -> list[str]:
    """The item's accepted IPA readings, established first."""
    return list(it.get("accepted_ipa") or [it["canonical_ipa"]])


def candidates(it: dict) -> list[dict]:
    """Forced-choice candidates: `canonical`, `variant_<i>` per accepted variant, `foil`."""
    acc = accepted_readings(it)
    return ([{"wordid": "canonical", "ipa": acc[0]}]
            + [{"wordid": f"variant_{i}", "ipa": ipa} for i, ipa in enumerate(acc[1:], 1)]
            + [{"wordid": "foil", "ipa": it["foil_ipa"]}])


def recognizer_ipa(ipa: str) -> str:
    """`ipa` with each affricate as the two phones PhoneticXeus emits for it: its one-token
    t͡ʃ / d͡ʒ never win a frame (0 argmax frames over 980 Kokoro clips, against ~6,000 for t,
    ʃ, d and ʒ), so as one token they biased the choice against the reading holding one. On
    Kokoro renderings of 166 irregular_hard candidates whose readings differ in an affricate,
    the foil rendering was graded `foil` 66 times with one-token affricates and 152 split; the
    canonical rendering `canonical` 156 and 166 times."""
    from utils.pron import normalize_ipa

    return normalize_ipa(ipa).replace("t͡ʃ", "tʃ").replace("d͡ʒ", "dʒ")


def grade_choice(scores: dict, pmr, gate: bool = True) -> dict:
    """The verdict of one item from its candidates' sentence log-likelihoods
    (`{wordid: score}` of `candidates`): the best accepted reading stands against the
    foil. `pred` is `canonical` (an accepted reading wins), `foil`, `tie` or `neither`
    (`utils.pron.sense_from_scores`); `margin` = best accepted − foil; `reading` = the
    wordid of the best accepted reading."""
    from utils.pron import sense_from_scores

    acc = {k: v for k, v in scores.items() if k != "foil"}
    best = max(acc, key=acc.get)
    pred = sense_from_scores({"canonical": acc[best], "foil": scores["foil"]}, pmr, gate)
    return {"pred": pred, "margin": float(acc[best] - scores["foil"]), "reading": best}


def config_line(config_path) -> str:
    from utils.pron import RECOGNIZER_ID

    return f"config={Path(config_path).name} recognizer={RECOGNIZER_ID} rule={RULE}"


def scored_config(txt: Path) -> str | None:
    """The #CONFIG value of a written irregular.txt."""
    for line in txt.read_text(encoding="utf-8").splitlines():
        if line.startswith("#CONFIG: "):
            return line[len("#CONFIG: "):]
    return None


def grades_the_set(txt: Path, data_dir: Path, decode_dir: Path) -> bool:
    """Whether a written irregular.txt grades exactly the set's graded items that have a
    wav: an item ungraded (or graded again) since makes the leaf stale."""
    scored = {line.split(None, 1)[0] for line in txt.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith(("#", "avg "))}
    want = {it["uttid"] for it in set_items(data_dir) if not it.get("ungraded")
            and (decode_dir / "wavs" / f"{it['uttid']}.wav").is_file()}
    return scored == want


def render_irregular(rows: list[dict], n_expected: int, config_line: str,
                     n_ungraded: int = 0) -> str:
    lines = [
        f"{r['uttid']} {int(r['ok'])} {r['pred']} {r['word']} {r['freq_band']} "
        f"margin={r['margin']:.3f} pmr={r['pmr']:.3f}"
        for r in rows
    ]
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    lines += [
        f"avg {acc:.4f}",
        f"#N_SCORED: {len(rows)}",
        f"#N_EXPECTED: {n_expected}",
        f"#UNGRADED: {n_ungraded}",
        "#METRIC: irregular_acc",
        f"#NEITHER: {sum(1 for r in rows if r['pred'] == 'neither')}",
    ]
    for fld, tag in (("freq_band", "#BAND"), ("category", "#CAT")):
        per = collections.OrderedDict()
        for r in rows:
            k = r.get(fld) or "unknown"
            h, t = per.get(k, (0, 0))
            per[k] = (h + int(r["ok"]), t + 1)
        for k, (h, t) in sorted(per.items()):
            lines.append(f"{tag}: {k} {h / t:.4f} {h}/{t}")
    lines.append(f"#CONFIG: {config_line}")
    return "\n".join(lines) + "\n"


def score_leaf(data_dir: Path, decode_dir: Path, scorer) -> tuple[list[dict], list[dict], int, int]:
    """`(rows, evidence, n_expected, n_ungraded)` of one leaf."""
    from utils.pron import load_audio_16k

    prov = {"items": set_items(data_dir)}
    items = [it for it in prov["items"] if not it.get("ungraded")]
    n_ungraded = len(prov["items"]) - len(items)
    wav_dir = decode_dir / "wavs"
    rows, evid = [], []
    for it in items:
        wav_p = wav_dir / f"{it['uttid']}.wav"
        if not wav_p.is_file():
            continue
        wav = load_audio_16k(wav_p)
        _z, lp = scorer.posteriors(wav)
        cands = candidates(it)
        d = scorer.decide_sense(lp, it["text"], tuple(it["span"]),
                                [{**c, "ipa": recognizer_ipa(c["ipa"])} for c in cands])
        g = grade_choice(d["scores"], d["span_pmr"])
        pmr = float(d["span_pmr"]) if d["span_pmr"] is not None else 1.0
        ok = bool(g["pred"] == "canonical")
        rows.append({
            "uttid": it["uttid"],
            "ok": ok,
            "pred": g["pred"],
            "word": it["word"],
            "freq_band": it.get("freq_band", "unknown"),
            "category": it.get("category", "unknown"),
            "margin": g["margin"],
            "pmr": pmr,
        })
        evid.append({
            "uttid": it["uttid"],
            "word": it["word"],
            "ok": ok,
            "pred": g["pred"],
            "reading": next(c["ipa"] for c in cands if c["wordid"] == g["reading"]),
            "scores": d["scores"],
            "margin": g["margin"],
            "span_pmr": d["span_pmr"],
            "freq_band": it.get("freq_band"),
            "freq_sub10": it.get("freq_sub10"),
        })
    return rows, evid, len(items), n_ungraded


def rerender_leaf(data_dir: Path, decode_dir: Path, cfg_line: str) -> tuple[list[dict], list[dict], int, int]:
    """`(rows, evidence, n_expected, n_ungraded)` of a scored leaf, from its stored
    irregular.jsonl and the set's provenance as it is now: verdicts, margins and scores
    are the stored ones; `freq_band`, `freq_sub10`, `category` and which items are graded
    come from the provenance."""
    txt, jl = decode_dir / OUT_NAME, decode_dir / JSONL_NAME
    if not (txt.is_file() and jl.is_file()):
        raise SystemExit(f"[rerender] {decode_dir}: not scored")
    if scored_config(txt) != cfg_line:
        raise SystemExit(f"[rerender] {decode_dir}: scored under another #CONFIG; needs the recognizer")
    prov = {"items": set_items(data_dir)}
    items = [it for it in prov["items"] if not it.get("ungraded")]
    stored = {}
    for line in jl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            stored[e["uttid"]] = e
    rows, evid = [], []
    for it in items:
        e = stored.get(it["uttid"])
        if e is None:
            if (decode_dir / "wavs" / f"{it['uttid']}.wav").is_file():
                raise SystemExit(f"[rerender] {decode_dir}: {it['uttid']} has a wav and no stored "
                                 "evidence; needs the recognizer")
            continue
        if e["word"] != it["word"]:
            raise SystemExit(f"[rerender] {decode_dir}: {it['uttid']} was scored as {e['word']!r}, "
                             f"the set has {it['word']!r}")
        rows.append({"uttid": it["uttid"], "ok": bool(e["pred"] == "canonical"), "pred": e["pred"],
                     "word": it["word"], "freq_band": it.get("freq_band", "unknown"),
                     "category": it.get("category", "unknown"), "margin": e["margin"],
                     "pmr": float(e["span_pmr"]) if e.get("span_pmr") is not None else 1.0})
        evid.append({**e, "ok": bool(e["pred"] == "canonical"), "freq_band": it.get("freq_band"),
                     "freq_sub10": it.get("freq_sub10")})
    return rows, evid, len(items), len(prov["items"]) - len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/irregular_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/irregular_clean/en")
    ap.add_argument("--config", default=os.path.join(REPO, "assets", "gop", "config_en.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    ap.add_argument("--rerender", action="store_true",
                    help="CPU-only: rewrite a scored leaf from its stored evidence and the set's "
                         "item fields as they are now")
    ap.add_argument("--out-name", default="irregular",
                    help="stem of the two output files (names: `namepron`, beside the set's other scores)")
    ap.add_argument("--contract", default=None,
                    help="item key holding the pronunciation contract (names: `pron`); an item without it is ungraded")
    args = ap.parse_args()
    global OUT_NAME, JSONL_NAME, CONTRACT
    OUT_NAME, JSONL_NAME, CONTRACT = f"{args.out_name}.txt", f"{args.out_name}.jsonl", args.contract

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    txt = decode_dir / OUT_NAME
    cfg_line = config_line(args.config)
    if args.rerender:
        rows, evid, n_exp, n_ungraded = rerender_leaf(data_dir, decode_dir, cfg_line)
        write_text_atomic(str(decode_dir / JSONL_NAME),
                          "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
        write_text_atomic(str(txt), render_irregular(rows, n_exp, cfg_line, n_ungraded))
        print(f"[score_irregular] {decode_dir}: rerendered {len(rows)}/{n_exp}")
        return 0
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= (decode_dir / "wavs").stat().st_mtime
            and scored_config(txt) == cfg_line and grades_the_set(txt, data_dir, decode_dir)):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0

    from utils.pron import PronScorer

    scorer = PronScorer(config_path=args.config, device=args.device, lang="en")
    rows, evid, n_exp, n_ungraded = score_leaf(data_dir, decode_dir, scorer)
    write_text_atomic(str(decode_dir / JSONL_NAME),
                      "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
    write_text_atomic(str(txt), render_irregular(rows, n_exp, cfg_line, n_ungraded))
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    print(f"[score_irregular] {decode_dir}: acc={acc * 100:.2f}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
