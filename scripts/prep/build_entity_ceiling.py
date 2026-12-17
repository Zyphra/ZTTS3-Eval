#!/usr/bin/env python3
"""Build the instrument-ceiling sets of the `entity` family (docs/entity_eval.md).

The entity grade is "a recogniser heard the entity". A system's rate is therefore
bounded by what the recogniser and the matcher can recover from speech that reads
the entity correctly. Two sets estimate that bound from two directions:

`--source spelled` (default) -> `data/ceiling_entity/en`
    The 120 items of `data/entity_clean/en` with every symbol spelled out
    (`utils.entity_items.spell_out`: digits as digit words, letters as NATO words,
    money / date / address as words), to be read by a preset-voice TTS that has no
    reading decision left. It cannot bound letter names -- NATO words are
    acoustically distinct -- so it says nothing about B/D/P/T/V.

`--source snuc` -> `data/ceiling_snuc/en` (audio in `waveform/`)
    Human speech: SNuC (Barker et al., LREC 2022; CC-BY-NC-4.0,
    https://doi.org/10.15131/shef.data.19673772.v3), 51 British-English speakers
    reading alphanumeric codes ("AI73926", "RRAL230810812") as letter names and
    digits. Every recording carries one or more human transcriptions of what the
    speaker actually said; a recording is kept only when every transcription reads
    as the prompt under the entity matcher, so a speaker's misread is never charged
    to the recogniser. This is the ceiling for letter names, confusable ones
    included, in human speech.

Both sets carry `text` and `provenance.json` with `entity` and `category`, so
`scripts/score/score_entity_match.py` grades them like any entity leaf.

    python scripts/prep/build_entity_ceiling.py
    python scripts/prep/build_entity_ceiling.py --source snuc
"""
import argparse
import csv
import json
import os
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.entity_items import spell_out  # noqa: E402
from utils.entity_match import matches  # noqa: E402

SNUC_CSV = "vendor/snuc/snuc_transcribed_recordings.csv"
SNUC_ZIP = "vendor/snuc/snuc_transcribed_recordings.zip"
SNUC_LEAF = "results/_entity_ceiling/snuc_human/ceiling_snuc/en"


def build_spelled(src, out):
    src, out = Path(src), Path(out)
    prov = json.loads((src / "provenance.json").read_text())
    items = []
    for it in prov["items"]:
        spoken = spell_out(it["entity"], it["category"])
        text = it["carrier"].format(spoken)
        # The ceiling text must itself be a correct reading by the grader's own
        # rules; if it is not, the ceiling would measure the matcher, not the ASR.
        if not matches(it["entity"], text, it["category"]):
            raise SystemExit(f"error: {it['uttid']}: the matcher rejects its own "
                             f"spelled-out reading {text!r} of {it['entity']!r}")
        items.append({"uttid": it["uttid"], "text": text, "entity": it["entity"],
                      "written": spoken, "category": it["category"],
                      "carrier": it["carrier"], "arm": "ceiling"})
    meta = {"set": out.parent.name, "text_family": "entity", "lang": out.name,
            "n_items": len(items), "arm": "ceiling",
            "builder": "scripts/prep/build_entity_ceiling.py --source spelled",
            "source_set": str(src), "text_source": {
                "module": "utils/entity_items.py", "generator": "spell_out",
                "note": "same uttids, entities and carriers as the source set"}}
    _write_set(out, items, meta)
    return items


def read_snuc(csv_path):
    """`OrderedDict{recording id: record}` from SNuC's transcription CSV.

    The CSV is not well-formed for every row: 3,041 rows have the accent region
    split by an unquoted comma AND a preprocessed-audio path where the prompt
    should be. Fields are therefore read from the ends that never move: the id
    (`<participant>_<prompt>`) first, the transcription last, the transcribed
    audio before it. The prompt is the id's suffix, which is exact for every
    well-formed row (asserted). A recording transcribed by several people has one
    row per transcription; they are grouped under its id.
    """
    recs = OrderedDict()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[0] != "id" or header[-1] != "transcription":
            raise SystemExit(f"unexpected SNuC header: {header}")
        for parts in reader:
            if len(parts) < len(header):
                continue
            rid, participant, transcription = parts[0], parts[1], parts[-1].strip()
            prompt = rid.split("_", 1)[1]
            if len(parts) == len(header) and not parts[-3].endswith(".wav"):
                assert parts[-3] == prompt, (rid, parts[-3])
            rec = recs.setdefault(rid, {"id": rid, "participant": participant,
                                        "number_type": parts[-4], "prompt": prompt,
                                        "audio": parts[-2], "transcriptions": []})
            if transcription:
                rec["transcriptions"].append(transcription)
    return recs


def select_snuc(recs):
    """(kept, n_misread, n_untranscribed): recordings whose every human
    transcription reads as the prompt under the entity matcher."""
    kept, misread, empty = [], 0, 0
    for rec in recs.values():
        if not rec["transcriptions"]:
            empty += 1
        elif all(matches(rec["prompt"], t, "characters") for t in rec["transcriptions"]):
            kept.append(rec)
        else:
            misread += 1
    return kept, misread, empty


def build_snuc(csv_path, zip_path, out, leaf):
    """Write the set to `out` and point the scoring leaf `leaf`/wavs at its audio.

    Human speech needs no generation step, so the leaf the scorer reads
    (`<leaf>/wavs/<uttid>.wav`) is a link to the set's own waveform directory.
    """
    out = Path(out)
    kept, misread, empty = select_snuc(read_snuc(csv_path))
    wav_dir = out / "waveform"
    wav_dir.mkdir(parents=True, exist_ok=True)
    items = []
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        for rec in kept:
            if rec["audio"] not in names:
                raise SystemExit(f"error: {rec['audio']} is not in {zip_path}")
            uttid = f"snuc_{rec['id']}"
            dst = wav_dir / f"{uttid}.wav"
            if not dst.is_file():
                dst.write_bytes(z.read(rec["audio"]))
            items.append({"uttid": uttid, "text": rec["transcriptions"][0],
                          "entity": rec["prompt"], "category": "characters",
                          "participant": rec["participant"],
                          "number_type": rec["number_type"],
                          "n_transcriptions": len(rec["transcriptions"]),
                          "source_audio": rec["audio"]})
    meta = {"set": out.parent.name, "text_family": "entity", "lang": out.name,
            "n_items": len(items), "arm": "human",
            "builder": "scripts/prep/build_entity_ceiling.py --source snuc",
            "source": {"corpus": "SNuC v3", "doi": "10.15131/shef.data.19673772.v3",
                       "license": "CC-BY-NC-4.0", "csv": str(csv_path), "zip": str(zip_path)},
            "selection": {"rule": "every human transcription reads as the prompt "
                                  "(utils.entity_match.matches, category characters)",
                          "n_recordings": len(kept) + misread + empty,
                          "n_kept": len(items), "n_misread": misread,
                          "n_untranscribed": empty,
                          "n_speakers": len({it["participant"] for it in items})}}
    _write_set(out, items, meta)
    leaf = Path(leaf)
    leaf.mkdir(parents=True, exist_ok=True)
    link = leaf / "wavs"
    if not link.is_symlink():
        link.symlink_to(os.path.relpath(wav_dir.resolve(), leaf.resolve()))
    return items, meta["selection"]


def _write_set(out, items, meta):
    out.mkdir(parents=True, exist_ok=True)
    (out / "text").write_text("".join(f"{it['uttid']} {it['text']}\n" for it in items),
                              encoding="utf-8")
    (out / "provenance.json").write_text(
        json.dumps({**meta, "items": items}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=("spelled", "snuc"), default="spelled")
    ap.add_argument("--src", default="data/entity_clean/en",
                    help="(spelled) the entity set to spell out")
    ap.add_argument("--out", default="",
                    help="output set dir (default data/ceiling_entity/en or data/ceiling_snuc/en)")
    ap.add_argument("--snuc-csv", default=SNUC_CSV)
    ap.add_argument("--snuc-zip", default=SNUC_ZIP)
    ap.add_argument("--snuc-leaf", default=SNUC_LEAF,
                    help="(snuc) the scoring leaf whose wavs/ links to the set's audio")
    args = ap.parse_args()
    if args.source == "spelled":
        out = args.out or "data/ceiling_entity/en"
        items = build_spelled(REPO / args.src, REPO / out)
        print(f"[ceiling] {len(items)} items -> {out}")
    else:
        out = args.out or "data/ceiling_snuc/en"
        items, sel = build_snuc(REPO / args.snuc_csv, REPO / args.snuc_zip, REPO / out,
                                REPO / args.snuc_leaf)
        print(f"[ceiling] SNuC: {sel['n_kept']} of {sel['n_recordings']} recordings kept "
              f"({sel['n_misread']} misread or unparsable, {sel['n_untranscribed']} "
              f"untranscribed), {sel['n_speakers']} speakers -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
