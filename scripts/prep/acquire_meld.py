#!/usr/bin/env python3
"""Fetch MELD (annotations + audio) into `vendor/meld/`: the test split for the
`dialogue` family, dev and train for `dialogueroll`.

Sources are pinned by commit/revision and sha256:
  * the annotation CSVs from declare-lab/MELD on GitHub (proper UTF-8 text; the Hugging Face
    mirror's own CSVs strip apostrophes, so they are never used);
  * 16 kHz mono FLACs from the Hugging Face dataset ajyy/MELD_audio (archive/<split>.tar.gz).

Outputs, per split (test, dev, train):
  vendor/meld/_raw/{<split>_sent_emo.csv,<split>.tar.gz}  downloads (skipped when sha256 matches)
  vendor/meld/<split>_sent_emo.csv                          byte copy of the raw CSV
  vendor/meld/audio/<split>/dia{D}_utt{U}.flac              every archive member with that basename
and vendor/meld/provenance.json.

`--from-cache` never touches the network and fails if a raw file is missing. MELD audio is
Friends excerpts: research use only, never commit or redistribute it.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT_DIR = REPO / "vendor" / "meld"
RAW = OUT_DIR / "_raw"
PROVENANCE = OUT_DIR / "provenance.json"

USER_AGENT = "ZTTS3-Eval acquire_meld"
LICENSE = ("annotations GPL-3.0 (declare-lab/MELD); audio: Friends excerpts, research use only, "
           "not redistributed")
CSV_URL = ("https://raw.githubusercontent.com/declare-lab/MELD/"
           "ca3e1266db4cc4a4e802156e2f721c4cd114a696/data/MELD/{split}_sent_emo.csv")
TAR_URL = ("https://huggingface.co/datasets/ajyy/MELD_audio/resolve/"
           "90175e5207b0f1fb6f3742b3d9036b0fda509086/archive/{split}.tar.gz")
#: split -> ((csv sha256, bytes), (tar sha256, bytes))
SPLITS = {
    "test": (("8d37103938f7067600839fe29d5a114a6cd1bcdafb75bec101e06464c5006888", 294526),
             ("aef4ba7ea47a9c2b7653db869fcbc677cb50e795f46ec1e00077a3214de1ee66", 315241247)),
    "dev": (("2e89c6f8aa182d6f62f8c6331aece905ac7273ca4999660bfb5213e1d0370c1c", 121640),
            ("1b04cc9368d66a24442666eaa32a8c2da19332fd769c9b1aa02258a605748678", 121095370)),
    "train": (("d2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db", 1119290),
              ("ddf650657ed9232b27bd4789adcfc504156df3f87d4b6073c37de637b9f97aa9", 1087456563)),
}
FLAC_NAME = re.compile(r"^dia(\d+)_utt(\d+)\.flac$")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, url, sha, from_cache):
    """Return the raw path of `name`, downloading it unless a file with the pinned sha256 exists."""
    path = RAW / name
    if path.exists():
        got = sha256_file(path)
        if got == sha:
            print(f"cached {path.relative_to(REPO)} (sha256 ok)", file=sys.stderr)
            return path
        if from_cache:
            raise SystemExit(f"--from-cache: {path} sha256 {got}, expected {sha}")
    elif from_cache:
        raise SystemExit(f"--from-cache: missing {path}")
    print(f"download {url}", file=sys.stderr)
    tmp = path.with_name(path.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = sha256_file(tmp)
    if got != sha:
        tmp.unlink()
        raise SystemExit(f"{url}: sha256 {got}, expected {sha}")
    os.replace(tmp, path)
    return path


def extract_flacs(tar_path, out_dir):
    """Write every member whose basename is dia{D}_utt{U}.flac to `out_dir`; return the basenames."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    names = set()
    with tarfile.open(tar_path, "r:gz") as tar:
        for m in tar:
            base = os.path.basename(m.name)
            if not m.isfile() or not FLAC_NAME.match(base):
                continue
            if base in names:
                raise SystemExit(f"{tar_path}: duplicate member basename {base}")
            with tar.extractfile(m) as src, open(out_dir / base, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            names.add(base)
    if not names:
        raise SystemExit(f"{tar_path}: no dia*_utt*.flac members; inspect `tar tzf {tar_path}`")
    return names


def acquire(split, from_cache):
    """Fetch and unpack one split; return its provenance entry."""
    (csv_sha, csv_bytes), (tar_sha, tar_bytes) = SPLITS[split]
    csv_url, tar_url = CSV_URL.format(split=split), TAR_URL.format(split=split)
    raw_csv = fetch(f"{split}_sent_emo.csv", csv_url, csv_sha, from_cache)
    raw_tar = fetch(f"{split}.tar.gz", tar_url, tar_sha, from_cache)
    csv_out = OUT_DIR / f"{split}_sent_emo.csv"
    shutil.copyfile(raw_csv, csv_out)
    flacs = extract_flacs(raw_tar, OUT_DIR / "audio" / split)
    with open(csv_out, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [(int(r["Dialogue_ID"]), int(r["Utterance_ID"])) for r in rows]
    missing = [f"{split}/dia{d}_utt{u}" for d, u in sorted(ids)
               if f"dia{d}_utt{u}.flac" not in flacs]
    print(f"{split}: n_csv_rows {len(rows)}, n_flac {len(flacs)}, "
          f"rows without audio {len(missing)}")
    return {"sources": [{"url": csv_url, "sha256": csv_sha, "bytes": csv_bytes},
                        {"url": tar_url, "sha256": tar_sha, "bytes": tar_bytes}],
            "n_csv_rows": len(rows), "n_flac": len(flacs), "csv_rows_without_audio": missing}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-cache", action="store_true",
                    help="rebuild only from vendor/meld/_raw (no network)")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    splits = {split: acquire(split, args.from_cache) for split in SPLITS}
    prov = {"acquisition_version": "meld-v2", "script": "scripts/prep/acquire_meld.py",
            "fetched_on": datetime.date.today().isoformat(), "license": LICENSE,
            "splits": splits}
    PROVENANCE.write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
