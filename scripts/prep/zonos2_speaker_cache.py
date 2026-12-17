#!/usr/bin/env python3
"""Precompute Zonos2 speaker embeddings, once per distinct prompt of a set, with the server's own code.

The Zonos2 server computes the speaker embedding of every request's prompt audio synchronously, inside its event loop,
on CPU (`_compute_speaker_embedding_from_audio`; ZONOS2_SPEAKER_EMBEDDER_DEVICE defaults to cpu), so one server serves
one request at a time and the engine never batches. The prompt audio is used for nothing else
(`_resolve_speaker_embedding`). This runs that same function, on the same device, for each distinct prompt file of a
set and saves the float32 vector as `<sha256 of the wav bytes>.npy`; `generate_zonos2.py --speaker-cache DIR` then
sends the vector (`speaker_embedding_base64`, which the server only loads) instead of the audio. The conditioning is
the same vector the server would have computed; the server then batches concurrent requests.

Runs in the Zonos2 venv:
    ~/ZONOS2/.venv/bin/python scripts/prep/zonos2_speaker_cache.py --data data/joyo_clean/ja --cache results/zonos2/_speaker_cache
"""
import argparse
import asyncio
import base64
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="set dir with prompt_wav.scp")
    ap.add_argument("--cache", required=True, help="directory of <sha256>.npy embeddings (shared across sets)")
    a = ap.parse_args()
    os.environ.setdefault("ZONOS2_SPEAKER_EMBEDDER_DEVICE", "cpu")          # the server's default
    from zonos2.server import api_server as server

    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    wavs = sorted({line.split(maxsplit=1)[1].strip() for line in open(Path(a.data) / "prompt_wav.scp", encoding="utf-8")
                   if line.strip()})
    todo = {}
    for w in wavs:
        b = Path(w).read_bytes()
        todo.setdefault(hashlib.sha256(b).hexdigest(), b)
    done = new = 0
    t0 = time.time()
    for sha, b in todo.items():
        out = cache / f"{sha}.npy"
        if out.exists():
            done += 1
            continue
        emb = asyncio.run(server._compute_speaker_embedding_from_audio(base64.b64encode(b).decode(), 2048))
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, emb.numpy().astype(np.float32))
        os.replace(tmp, out)
        new += 1
    print(f"[speaker-cache] {a.data}: {len(wavs)} prompt files, {len(todo)} distinct; {done} cached, {new} computed "
          f"in {time.time() - t0:.0f}s -> {cache}")


if __name__ == "__main__":
    sys.exit(main())
