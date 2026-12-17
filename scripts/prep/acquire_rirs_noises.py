#!/usr/bin/env python3
"""Fetch OpenSLR 28 (RIRS_NOISES: measured room impulse responses and the noise
recorded in the same rooms) into `vendor/rirs_noises/` for the `room` reference
condition (utils/channels.py apply_room).

    python scripts/prep/acquire_rirs_noises.py

Writes vendor/rirs_noises/{rirs_noises.zip, RIRS_NOISES/, provenance.json}.
Idempotent: nothing is fetched when provenance.json's sha256 matches the zip
on disk (and the zip is unpacked again only if RIRS_NOISES/ is missing).
"""
import datetime
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
LICENSE = "Apache-2.0 (OpenSLR SLR28)"
OUT = os.path.join(REPO, "vendor", "rirs_noises")
ZIP = os.path.join(OUT, "rirs_noises.zip")
PROV = os.path.join(OUT, "provenance.json")
UNPACKED = os.path.join(OUT, "RIRS_NOISES")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    prov = None
    if os.path.isfile(PROV) and os.path.isfile(ZIP):
        with open(PROV, encoding="utf-8") as f:
            prov = json.load(f)
        if prov.get("sha256") != sha256(ZIP):
            print(f"[rirs] {ZIP} does not match {PROV}; fetching again")
            prov = None
    if prov is None:
        tmp = ZIP + ".part"
        print(f"[rirs] fetching {URL}", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f, length=1 << 22)
        os.replace(tmp, ZIP)
        prov = {"url": URL, "sha256": sha256(ZIP), "bytes": os.path.getsize(ZIP),
                "fetched_on": datetime.date.today().isoformat(), "license": LICENSE}
        if os.path.isdir(UNPACKED):
            shutil.rmtree(UNPACKED)
    if not os.path.isdir(UNPACKED):
        print(f"[rirs] unpacking into {OUT}", flush=True)
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(OUT)
    with open(PROV, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=1)
        f.write("\n")
    print(f"[rirs] ok: {prov['bytes']} bytes, sha256 {prov['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
