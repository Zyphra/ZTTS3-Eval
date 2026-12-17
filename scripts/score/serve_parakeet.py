"""OpenAI-compatible transcription server for NVIDIA Parakeet-CTC (spoken-form ASR).

The norm families' spoken-form scorer (scripts/score/run_wer.py route `spoken`, used by
scripts/score/score_norm.py --asr spoken; docs/norm_eval.md, "Spoken-form ASR"). Parakeet-CTC
was trained on normalized lowercase English: it writes "one hundred dollars" and
"main saint", never "$100" or "Main St.", so the transcript keeps the reading that a
written-form ASR (Qwen3-ASR, Whisper) hides.

  POST /v1/audio/transcriptions   multipart: file (audio); model/language/seed/...
                                  accepted and ignored  ->  {"text": "..."}
  GET  /health                    200 once the model is loaded

Runs in the main .venv (transformers' ParakeetForCTC). Concurrent requests are
micro-batched: the worker takes whatever arrived within
--batch-wait seconds (up to --max-gather), sorts it by duration and runs batches of at
most --max-chunk clips and --max-padded-sec of padded audio. Greedy CTC decoding in
float32: the same audio gives the same transcript.

Every clip gets --pad-sec of silence on both ends. TTS output often stops right on
the last phone, and without the margin Parakeet drops or garbles the final word
("two thousand and" for "two thousand two"). Against no padding, 0.5 s / 1 s after
the clip and 1 s at both ends, 0.5 s at both ends gave the lowest carrier WER, or
within 0.15 of it, on four norm leaves (docs/norm_eval.md, "Spoken-form ASR").

Errors: a clip that cannot be decoded or transcribed is the audio's fault (400 --
run_wer.py scores it as maximum error, as for the other backends).

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/score/serve_parakeet.py --port 8013
"""
import argparse
import asyncio
import io
import queue
import threading
import time
from concurrent.futures import Future

import librosa
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoProcessor, ParakeetForCTC

SR = 16000

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="nvidia/parakeet-ctc-1.1b")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8013)
ap.add_argument("--max-gather", type=int, default=64,
                help="requests collected per round, then length-sorted into chunks")
ap.add_argument("--max-chunk", type=int, default=16, help="clips per model batch")
ap.add_argument("--batch-wait", type=float, default=0.05)
ap.add_argument("--max-padded-sec", type=float, default=600.0)
ap.add_argument("--pad-sec", type=float, default=0.5,
                help="silence added before and after every clip")
args = ap.parse_args()

proc = AutoProcessor.from_pretrained(args.model)
model = ParakeetForCTC.from_pretrained(args.model, torch_dtype=torch.float32).cuda().eval()
jobs: "queue.Queue[tuple[np.ndarray, float, Future]]" = queue.Queue()


def _run(chunk):
    """Transcribe one padded batch; on failure isolate the clip(s) responsible."""
    try:
        x = proc([c[0] for c in chunk], sampling_rate=SR, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            ids = model.generate(**x)
        for c, t in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
            c[2].set_result(t)
    except Exception as e:  # noqa: BLE001 -- decide per clip below
        torch.cuda.empty_cache()
        if len(chunk) == 1:
            chunk[0][2].set_exception(e)
            return
        for c in chunk:
            _run([c])


def _worker():
    while True:
        batch = [jobs.get()]
        deadline = time.monotonic() + args.batch_wait
        while len(batch) < args.max_gather:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                batch.append(jobs.get(timeout=left))
            except queue.Empty:
                break
        batch.sort(key=lambda c: c[1])
        chunk = []
        for c in batch:  # ascending duration: the last clip sets the padded length
            if chunk and (len(chunk) == args.max_chunk
                          or (len(chunk) + 1) * c[1] > args.max_padded_sec):
                _run(chunk)
                chunk = []
            chunk.append(c)
        _run(chunk)


def _load(data):
    a, sr = sf.read(io.BytesIO(data), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    if not len(a):
        raise ValueError("empty audio")
    pad = np.zeros(int(args.pad_sec * SR), dtype=np.float32)
    return np.concatenate([pad, a.astype(np.float32), pad])


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "model": args.model}


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    form = await request.form()
    data = await form["file"].read()
    try:
        audio = _load(data)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": {
            "message": f"undecodable audio: {e}"}})
    fut: Future = Future()
    jobs.put((audio, len(audio) / SR, fut))
    try:
        text = await asyncio.wrap_future(fut)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": {
            "message": f"parakeet could not transcribe this audio: {type(e).__name__}: {e}"}})
    return {"text": " ".join(text.split())}


threading.Thread(target=_worker, daemon=True).start()
print(f"[parakeet] {args.model} ready on {args.host}:{args.port}", flush=True)
uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
