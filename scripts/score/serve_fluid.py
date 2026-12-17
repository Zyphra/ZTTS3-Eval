"""OpenAI-compatible transcription server for FluidVoice-Labs/fluid-speech-pro (English).

scripts/score/run_wer.py routes the languages in utils/benchmark.py FLUID_LANGS here and talks
to it exactly as it talks to the vLLM Qwen3-ASR / Whisper servers:

  POST /v1/audio/transcriptions   multipart: file (audio); model/language/seed/...
                                  accepted and ignored  ->  {"text": "..."}
  GET  /health                    200 once the model is loaded

Runs in its own venv (scripts/setup/setup_fluid_env.sh: transformers >= 5.22, which the main
.venv does not have); scripts/score/serve_asr.sh starts and stops it (start_fluid_server). The
model is a Parakeet-TDT 0.6B v3 fine-tune (transformers ParakeetForTDT), decoded greedily in
float32. Each clip goes through the transformers ASR pipeline's own steps -- ffmpeg decode and
resample of the uploaded bytes, the feature extractor on the CPU for that clip alone, generate(),
the pipeline's postprocess -- so a served transcript is the one `asr(path)` gives offline.

Batching: concurrent requests are micro-batched. The worker takes whatever arrived within
--batch-wait seconds (up to --max-gather), sorts it by length and runs model batches of at most
--max-batch clips and --max-padded-sec of padded audio, zero-padded with the attention mask as
the pipeline's own collate does. A batched clip ends where its own audio ends: transformers'
TDT generate() keeps decoding a clip that has walked past its encoder length until the whole
batch has (GenerationMixin only blanks finished rows when there is an EOS criterion, and TDT
has none), reading padding frames and writing words after the clip's end -- unmasked, 123 of
the 1,500 English In-The-Wild GT clips gained a tail such as "...Yeah, you're not gonna be able
to get a" for a clip that ends "...Yeah, you". _transcribe() therefore blanks every token
emitted at or past the clip's own encoder length, or past the max_length generate() gives that
clip alone. Measured 2026-11-23 against the one-clip-per-pass server on GT In-The-Wild en and
moss-tts in-the-wild en (3,000 clips): batches of one reproduce all 3,000 transcripts; served
batched (defaults, two runs), 2,997-2,998 are identical and the rest differ by one word or
punctuation (floating-point reduction order in a padded batch whose composition follows request
arrival, as for the vLLM backends; GT WER 8.195 -> 8.196 / 8.199, moss-tts 4.476 unchanged);
a 1,500-clip leaf takes ~47 s instead of ~4 min (the model alone: 765 audio-seconds per second
against 82 one clip at a time).

Abandoned requests: run_wer.py gives up on a request after ASR_TIMEOUT. A request whose client
has gone is cancelled before the worker reaches it, so a queue of abandoned runaway clips cannot
keep the server busy until every later request times out too.

Errors: a clip that cannot be decoded or transcribed is the audio's fault (400 -- run_wer.py
scores it as maximum error, as for the other backends). A failed batch is retried clip by clip,
so only the clip responsible fails.
"""
import argparse
import asyncio
import io
import queue
import threading
import time
from concurrent.futures import Future

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import pipeline
from transformers.pipelines.audio_utils import ffmpeg_read

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="FluidVoice-Labs/fluid-speech-pro")
ap.add_argument("--revision", default=None, help="HF revision (utils/benchmark.py ASR_MODELS)")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8014)
ap.add_argument("--max-gather", type=int, default=64,
                help="requests collected per round, then length-sorted into batches")
ap.add_argument("--max-batch", type=int, default=32, help="clips per model batch")
ap.add_argument("--max-padded-sec", type=float, default=960.0,
                help="cap on clips x longest clip (seconds) per model batch")
ap.add_argument("--batch-wait", type=float, default=0.05)
args = ap.parse_args()

asr = pipeline("automatic-speech-recognition", model=args.model, revision=args.revision,
               device=0 if torch.cuda.is_available() else -1, dtype=torch.float32)
model, fe = asr.model, asr.feature_extractor
SR = fe.sampling_rate
GEN_KW = asr._prepare_generate_kwargs({})  # the pipeline's generate() arguments
MAX_FRAMES = args.max_padded_sec * SR / fe.hop_length
jobs: "queue.Queue[tuple[object, Future]]" = queue.Queue()


def _features(audio):
    """The pipeline's preprocess for one decoded clip: features and attention mask (CPU)."""
    p = fe(audio, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
    return p["input_features"][0].to(torch.float32), p["attention_mask"][0]


@torch.inference_mode()
def _transcribe(chunk):
    """Transcripts of one model batch [(features, mask, future)]."""
    T = max(c[0].shape[0] for c in chunk)
    x = torch.zeros(len(chunk), T, chunk[0][0].shape[1])
    m = torch.zeros(len(chunk), T, dtype=chunk[0][1].dtype)
    for i, (f, a, _) in enumerate(chunk):
        x[i, :f.shape[0]] = f
        m[i, :a.shape[0]] = a
    out = model.generate(input_features=x.to(model.device), attention_mask=m.to(model.device), **GEN_KW)
    seq, dur = out.sequences, out.durations
    # Blank what a clip emitted after its own end (see the module docstring): tokens at or past
    # its encoder length, and past the max_length generate() derives for the clip alone.
    valid = model.encoder._get_subsampling_output_length(m.sum(-1).to(seq.device))[:, None]
    pos = dur.cumsum(1) - dur  # the encoder frame each token was emitted at
    step = torch.arange(seq.shape[1], device=seq.device)[None, :]
    late = (pos >= valid) | (step >= model.max_symbols_per_step * valid)
    late[:, 0] = False  # decoder start token
    seq = seq.masked_fill(late, model.config.blank_token_id).cpu()
    return [asr.postprocess([{"tokens": seq[i:i + 1], "is_last": True}])["text"]
            for i in range(len(chunk))]


def _run(chunk):
    """Answer one model batch; on failure isolate the clip(s) responsible."""
    try:
        texts = _transcribe(chunk)
    except Exception as e:  # noqa: BLE001 -- decide per clip below
        torch.cuda.empty_cache()
        if len(chunk) == 1:
            chunk[0][2].set_exception(e)
            return
        for c in chunk:
            _run([c])
        return
    for c, t in zip(chunk, texts):
        c[2].set_result(t)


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
        ready = []
        for audio, fut in batch:
            # Claim the job; a request abandoned while it was queued is skipped, not run.
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                ready.append((*_features(audio), fut))
            except Exception as e:  # noqa: BLE001 -- the clip's failure, answered as 400
                fut.set_exception(e)
        ready.sort(key=lambda c: c[0].shape[0])
        chunk = []
        for c in ready:  # ascending length: the last clip sets the padded length
            if chunk and (len(chunk) == args.max_batch
                          or (len(chunk) + 1) * c[0].shape[0] > MAX_FRAMES):
                _run(chunk)
                chunk = []
            chunk.append(c)
        if chunk:
            _run(chunk)


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "model": args.model}


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    form = await request.form()
    data = await form["file"].read()
    try:
        sf.info(io.BytesIO(data))
        # ffmpeg decode + resample, as the pipeline does for bytes; off the event loop and the
        # worker so the next batch's clips decode while the GPU runs this one.
        audio = await asyncio.to_thread(ffmpeg_read, data, SR)
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": {
            "message": f"undecodable audio: {e}"}})
    fut: Future = Future()
    jobs.put((audio, fut))
    waiter = asyncio.wrap_future(fut)
    while not waiter.done():
        await asyncio.wait({waiter}, timeout=1.0)
        if not waiter.done() and await request.is_disconnected():
            fut.cancel()  # no-op once the worker has claimed it
            waiter.cancel()
            return JSONResponse(status_code=499, content={"error": {
                "message": "client disconnected before transcription"}})
    try:
        text = waiter.result()
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": {
            "message": f"fluid-speech-pro could not transcribe this audio: {type(e).__name__}: {e}"}})
    return {"text": " ".join(text.split())}


threading.Thread(target=_worker, daemon=True).start()
print(f"[fluid] {args.model} ready on {args.host}:{args.port}", flush=True)
uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
