#!/usr/bin/env python3
"""Fetch MultiDialog's held-out splits into `vendor/multidialog/` for the `multidialog` family.

MultiDialog (Park et al., ACL 2024; huggingface.co/datasets/IVLLab/MultiDialog) is
TopicalChat conversations performed by 12 actors in pairs, recorded face to face,
16 kHz, one wav per turn, with the emotion each turn was acted in. Only the four
held-out splits are fetched (test_freq, test_rare, valid_freq, valid_rare); every
file is pinned by repository revision and sha256 (the LFS object id).

Outputs:
  vendor/multidialog/_raw/<split>_metadata_0000.jsonl, <split>_chunks_0000.tar.gz
                                                     downloads (skipped when sha256 matches)
  vendor/multidialog/metadata.jsonl                  the four metadata files, concatenated
                                                     in split order, `split` added per row
  vendor/multidialog/audio/<audpath>                 every archive wav named in the metadata
                                                     (matched by its unique basename)
  vendor/multidialog/provenance.json

`--from-cache` never touches the network and fails if a raw file is missing.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT_DIR = REPO / "vendor" / "multidialog"
RAW = OUT_DIR / "_raw"
AUDIO_OUT = OUT_DIR / "audio"
METADATA = OUT_DIR / "metadata.jsonl"
PROVENANCE = OUT_DIR / "provenance.json"

USER_AGENT = "ZTTS3-Eval acquire_multidialog"
REVISION = "18c793a357d24a779252915ad7374408da62cafc"
BASE_URL = f"https://huggingface.co/datasets/IVLLab/MultiDialog/resolve/{REVISION}"
LICENSE = ("dataset card: 'cc' (variant unspecified); loading script: Apache-2.0; texts from "
           "Amazon Topical-Chat (CDLA-Sharing-1.0). Research use, not redistributed")
#: split -> ((metadata sha256, bytes), (audio archive sha256, bytes))
SPLITS = {
    "test_freq": (("61173bb842c4424ee11687fc7c3172681b2eb3448f4c1ad187423854f29f163b", 4359014),
                  ("7ec5284759faa7170a304356f3c7869e548d3543a4e194e32e52d28f5af01110", 1825122123)),
    "test_rare": (("5b64c36180ce08721da871cc2260c453452d1e120b82423b4453a6da0dbb7483", 3699801),
                  ("84cab27c5bf744692612b17b17e4be175164d083bb9c8e2e17fb1f5067c25bc7", 1468689271)),
    "valid_freq": (("406b75a0b24291385cbe3a8ead432b5eb680d12fc02cb93cb810259318b0d3d4", 3802164),
                   ("fcf603623617e0a88dc8970ac7edcd19f6f9bc73e0882dd66085fe0788f24b29", 1442356427)),
    "valid_rare": (("e7ec94b3fe0e745f3aaf27ebd88c0b652604c2a43677389cbe3f935856b77ce5", 4272165),
                   ("076a5e7acf17b6fd86ab564c9d6b209141b5954f9abbd68065d56a7c80dfaffb", 1701708996)),
}


def sources():
    """[(raw name, url, sha256, bytes)] in split order, metadata before audio."""
    out = []
    for split, ((m_sha, m_size), (a_sha, a_size)) in SPLITS.items():
        out.append((f"{split}_metadata_0000.jsonl",
                    f"{BASE_URL}/metadata/{split}/{split}_metadata_0000.jsonl", m_sha, m_size))
        out.append((f"{split}_chunks_0000.tar.gz",
                    f"{BASE_URL}/data/{split}/{split}_chunks_0000.tar.gz", a_sha, a_size))
    return out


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-cache", action="store_true",
                    help="rebuild only from vendor/multidialog/_raw (no network)")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    raw = {name: fetch(name, url, sha, args.from_cache) for name, url, sha, _ in sources()}
    pinned = [{"url": url, "sha256": sha, "bytes": size} for _, url, sha, size in sources()]
    if PROVENANCE.exists() and METADATA.exists() and AUDIO_OUT.is_dir():
        prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
        if prov.get("sources") == pinned:
            print(f"up to date: {PROVENANCE.relative_to(REPO)}", file=sys.stderr)
            print(f"n_metadata_rows {prov['n_metadata_rows']}")
            print(f"n_wav {prov['n_wav']}")
            print(f"metadata_rows_without_audio {len(prov['metadata_rows_without_audio'])}")
            return

    rows = []
    for split in SPLITS:
        with open(raw[f"{split}_metadata_0000.jsonl"], encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append({"split": split, **json.loads(line)})
    by_base = {}
    for r in rows:
        base = os.path.basename(r["audpath"])
        if base in by_base:
            raise SystemExit(f"duplicate audio basename {base} in the metadata")
        by_base[base] = r["audpath"]

    if AUDIO_OUT.exists():
        shutil.rmtree(AUDIO_OUT)
    written, unlisted = set(), 0
    for split in SPLITS:
        tar_path = raw[f"{split}_chunks_0000.tar.gz"]
        with tarfile.open(tar_path, "r:gz") as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                audpath = by_base.get(os.path.basename(m.name))
                if audpath is None:
                    unlisted += 1
                    continue
                dst = AUDIO_OUT / audpath
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                written.add(audpath)
    if not written:
        raise SystemExit("no archive wav matches a metadata audpath; inspect `tar tzf` of the archives")

    with open(METADATA, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    missing = sorted(r["audpath"] for r in rows if r["audpath"] not in written)
    prov = {
        "acquisition_version": "multidialog-v1",
        "script": "scripts/prep/acquire_multidialog.py",
        "fetched_on": datetime.date.today().isoformat(),
        "revision": REVISION,
        "splits": list(SPLITS),
        "sources": pinned,
        "license": LICENSE,
        "n_metadata_rows": len(rows),
        "n_wav": len(written),
        "archive_wavs_not_in_metadata": unlisted,
        "metadata_rows_without_audio": missing,
    }
    PROVENANCE.write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"n_metadata_rows {len(rows)}")
    print(f"n_wav {len(written)}")
    print(f"metadata_rows_without_audio {len(missing)}")


if __name__ == "__main__":
    main()
