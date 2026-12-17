#!/usr/bin/env python3
"""Fetch the English evaluation split of the ISCSLP 2026 CoT-TTS dataset into
`vendor/cottts/` for the `cottts` family.

The split (HKUSTAudio/ISCSLP2026-CoT-TTS, `eval-dataset/`) has 400 English
cases, each a target line of a film / TV / radio drama with four files: the
dialogue history before it as one audio file, a reference clip of the target
speaker, the target text, and the real target recording (16 kHz mono). It
carries no transcript of the history, no speaker labels and no source ids.

    python scripts/prep/acquire_cottts.py

Pinned by dataset revision; every file's sha256 is recorded in
`vendor/cottts/provenance.json`. Licence: non-commercial research use only,
no redistribution, no reconstruction of the source media
(`vendor/cottts/LICENSE.md`). Never commit or redistribute the audio.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "vendor" / "cottts"
DATASET = "HKUSTAudio/ISCSLP2026-CoT-TTS"
REVISION = "968bbb0e624413702a25fc1c5fd1327ed3b97783"
KINDS = ("history_audio", "reference_audio", "target_audio", "target_text")
LICENSE = ("ISCSLP 2026 CoT-TTS Dataset licence v1.0: non-commercial research use only; "
           "no redistribution; no reconstruction of the source media")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lang", default="en", choices=("en",))
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    snapshot_download(DATASET, repo_type="dataset", revision=REVISION, local_dir=OUT,
                      allow_patterns=["eval-dataset/metadata.jsonl", "LICENSE.md",
                                      f"eval-dataset/{args.lang}/*"])
    root = OUT / "eval-dataset"
    cases = [json.loads(line) for line in open(root / "metadata.jsonl", encoding="utf-8")
             if line.strip()]
    cases = [c for c in cases if c["lang"] == args.lang]
    files, missing = {}, []
    for c in cases:
        for k in KINDS:
            p = root / c[k]
            if p.is_file():
                files[str(p.relative_to(OUT))] = sha256_file(p)
            else:
                missing.append(str(p.relative_to(OUT)))
    if missing:
        raise SystemExit(f"error: {len(missing)} files missing, first {missing[0]}")
    prov = {"acquisition_version": "cottts-v1", "script": "scripts/prep/acquire_cottts.py",
            "fetched_on": datetime.date.today().isoformat(), "dataset": DATASET,
            "revision": REVISION, "license": LICENSE, "lang": args.lang,
            "n_cases": len(cases), "sha256": files}
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n", encoding="utf-8")
    print(f"[cottts] {len(cases)} {args.lang} cases, {len(files)} files")


if __name__ == "__main__":
    sys.exit(main())
