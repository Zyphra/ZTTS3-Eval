#!/usr/bin/env python3
"""Generate a zonos3-large manifest with the ZONOS3-Small engine (`zonos3.Engine`, int8 experts, one GPU).

Runs under ZONOS3-Small's venv with the pinned `zonos3` package on PYTHONPATH ($ZONOS3_ENV
`z3f_zonos3_env`); the manifest comes from `scripts/gen/zonos3_ctl.py manifest`. A row is spoken as
`engine.speak(text, voices=[Voice(ref codes)], sampling={"seed": 0}, max_seconds=max_tokens / 15)`:
- the reference is the row's opus-dual codes (first `ref_frames` frames of the `ref_codes` .npy, i.e. <= 30 s), no
  transcript, so every runtime of this eval sees the same prompt codes; a row with `voices` has one reference per
  speaker, in speaker order;
- sampling is the engine's audio default (T 0.75, top-k 80, top-p 0.69, repetition 2.4 over the last 96 rows of
  codebooks 0-5) with seed 0;
- the audio is the engine's own streaming codec decode (44.1 kHz).
A row's `gen` (from the set's provenance) changes the request: `text` (the text sent, e.g. with [pause:<s>] or
[speaker:k] surfaces), `instructions`, `pauses` (⟨pauses⟩) for a plain speak; `mode` "stream" voices `chunks` in the
trained ⟨stream⟩ layout, each chunk finished before the next is taken (`PreChunked`), and records each chunk's frames
(`chunk_frames`); `mode` "turns" speaks the dialogue turn by turn as the trained per-turn exchanges, every earlier
turn (its text, speaker and the codes of its generated audio) as history, and records each turn's samples in the
concatenated wav (`turn_samples`).

Writes `<out_dir>/wavs/<uid>.wav` (PCM16, atomic) and then `<out_dir>/gen/<uid>.json`; a row whose json exists is
skipped, so a rerun resumes. Exit 1 when any row failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import zonos3
from zonos3 import Audio, Done, Engine, Voice
from zonos3 import program as zprog
from zonos3 import prompt as zprompt
from zonos3.audio import write_wav

SR, FPS, HOP = 44100, 15, 2940
STALL_SECONDS = 600  # no row finished for this long (the longest row is 200 s of audio at ~35 frames/s per stream)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_atomic(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


class PreChunked(zprog.StreamedTTS):
    """The trained ⟨stream⟩ layout over a fixed chunk list: the whole text is known, so chunk i + 1 is taken as soon as
    chunk i's span is complete and the last one carries ⟨eot⟩; `chunk_frames` keeps the frames each chunk's span
    emitted."""

    def __init__(self, tokenizer, chunks):
        super().__init__(tokenizer, None)
        self._todo = list(chunks)
        self._ended = True
        self._frames = 0
        self.chunk_frames: list[int] = []

    def _take_chunk(self):
        if not self._todo:
            return None
        return self._todo.pop(0), not self._todo

    def on_audio(self, codes) -> list:
        span = self.span
        events = super().on_audio(codes)
        self._frames += sum(int(ev.codes.shape[0]) for ev in events if isinstance(ev, zprog.Frames))
        if span is not None and span.complete:
            self.chunk_frames.append(self._frames)
            self._frames = 0
        return events


def collect(stream) -> tuple[torch.Tensor, Done]:
    """(pcm, Done) of a speech stream."""
    chunks, done = [], None
    for ev in stream:
        if isinstance(ev, Audio):
            chunks.append(ev.pcm)
        elif isinstance(ev, Done):
            done = ev
    return (torch.cat(chunks) if chunks else torch.zeros(0)), done


def voice_of(path: str, frames: int) -> Voice:
    return Voice(torch.from_numpy(np.ascontiguousarray(np.load(path)[:frames])).to(torch.int16))


def synthesize(engine: Engine, r: dict) -> tuple[torch.Tensor, str, dict, dict]:
    """(pcm, finish reason, usage, extra gen-json fields) of one manifest row."""
    gen = r.get("gen") or {}
    if gen.get("no_voice"):
        voices = ()
    else:
        voices = ([voice_of(v["codes"], v["frames"]) for v in r["voices"]] if r.get("voices")
                  else [voice_of(r["ref_codes"], r["ref_frames"])])
    mode = gen.get("mode", "speak")
    seed = {"seed": 0}
    if mode == "stream":
        ops, _, cut = zprompt.tts_stream(engine.tokenizer, voices=voices, instructions=gen.get("instructions"))
        program = PreChunked(engine.tokenizer, gen["chunks"])
        stream = engine._request(ops, program, engine._sampling(seed, engine.audio_defaults), audio=True,
                                 max_new_rows=int(np.ceil(r["max_tokens"] * 1.25)), cut=cut)
        pcm, done = collect(stream)
        return pcm, done.finish_reason, done.usage, {"mode": mode, "chunk_frames": program.chunk_frames}
    if mode == "turns":
        pcms, bounds, history, reasons, pos = [], [], [], [], 0
        for turn in gen["turns"]:
            k = int(turn["speaker"])
            pcm, done = collect(engine.speak(f"[speaker:{k}]{turn['text']}", voices=voices, history=history,
                                             instructions=gen.get("instructions"), sampling=seed))
            if not pcm.numel():
                raise RuntimeError(f"no audio for turn {len(bounds) + 1}")
            pcms.append(pcm)
            bounds.append([pos, pos + int(pcm.numel())])
            pos += int(pcm.numel())
            reasons.append(done.finish_reason)
            history.append(zprompt.HistoryTurn(text=turn["text"], speaker=k, codes=engine.encode(pcm, SR)))
        reason = next((x for x in reasons if x != "stop"), "stop")
        return torch.cat(pcms), reason, None, {"mode": mode, "turn_samples": bounds, "turn_finish": reasons}
    pcm, done = collect(engine.speak(gen.get("text") or r["text"], voices=voices, instructions=gen.get("instructions"),
                                     pauses=bool(gen.get("pauses")), sampling=seed, max_seconds=r["max_tokens"] / FPS))
    return pcm, done.finish_reason, done.usage, {"mode": mode}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--max-streams", type=int, default=16, help="concurrent requests on the GPU")
    a = ap.parse_args()

    rows = [json.loads(line) for line in a.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [r for r in rows if not (Path(r["out_dir"]) / "gen" / f"{r['uid']}.json").exists()]
    log(f"{a.manifest}: {len(rows)} rows, {len(rows) - len(todo)} already done")
    if not todo:
        return 0
    source = Path(zonos3.__file__).resolve().parents[1] / "SOURCE.txt"
    runtime = {"package": "zonos3", "commit": source.read_text().strip() if source.exists() else None,
               "artifact": str(a.artifact), "precision": "q8", "max_streams": a.max_streams}
    t0 = time.time()
    engine = Engine.load(a.artifact, devices=(0,), precision="q8", max_streams=a.max_streams,
                         max_queue=4 * a.max_streams)
    log(f"engine ready in {time.time() - t0:.0f}s")

    lock = threading.Lock()
    stats = {"done": 0, "failed": 0, "length": 0, "frames": 0, "last": time.time()}
    t_gen = time.time()

    def watchdog() -> None:
        """A dead engine thread (e.g. its codec thread) leaves every stream waiting forever: exit instead, so the
        job fails and is retried (finished rows are kept)."""
        while True:
            time.sleep(30)
            with lock:
                idle, left = time.time() - stats["last"], len(todo) - stats["done"] - stats["failed"]
            if left and idle > STALL_SECONDS:
                log(f"STALLED: no row finished in {idle:.0f}s with {left} left; exiting")
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()

    def run(r: dict) -> None:
        out = Path(r["out_dir"])
        t = time.time()
        try:
            pcm, reason, usage, extra = synthesize(engine, r)
            if not pcm.numel():
                raise RuntimeError("no audio")
            (out / "wavs").mkdir(parents=True, exist_ok=True)
            (out / "gen").mkdir(parents=True, exist_ok=True)
            write_atomic(out / "wavs" / f"{r['uid']}.wav", lambda p: write_wav(p, pcm, SR))
            rec = {"uid": r["uid"], "set": r["set"], "lang": r["lang"], "step": r.get("step"),
                   "finish_reason": reason, "usage": usage,
                   "hit_max_tokens": reason == "length", "frames": round(pcm.numel() / HOP),
                   "audio_seconds": round(pcm.numel() / SR, 3), "seconds": round(time.time() - t, 3),
                   "ref_frames": r["ref_frames"], "max_tokens": r["max_tokens"], "seed": 0, "runtime": runtime,
                   **extra}
            write_atomic(out / "gen" / f"{r['uid']}.json",
                         lambda p: p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8"))
        except Exception as e:  # noqa: BLE001 - counted; the job's completeness check fails the run
            with lock:
                stats["failed"] += 1
                stats["last"] = time.time()
            log(f"FAILED {r['set']}/{r['lang']}/{r['uid']}: {e!r}")
            return
        with lock:
            stats["done"] += 1
            stats["length"] += rec["hit_max_tokens"]
            stats["frames"] += rec["frames"]
            stats["last"] = time.time()
            n = stats["done"]
        if n % 250 == 0:
            el = time.time() - t_gen
            log(f"{n}/{len(todo)} done in {el:.0f}s ({n / el:.2f} items/s, {stats['frames'] / el:.0f} frames/s), "
                f"{stats['length']} at max length, {stats['failed']} failed")

    # twice the streams keeps the engine's queue fed when a stream finishes
    with ThreadPoolExecutor(max_workers=2 * a.max_streams) as pool:
        list(pool.map(run, todo))
    el = time.time() - t_gen
    log(f"GEN_DONE done={stats['done']} failed={stats['failed']} at_max_length={stats['length']} "
        f"frames={stats['frames']} seconds={el:.0f} items_per_s={stats['done'] / max(el, 1e-9):.2f}")
    engine.close()
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
