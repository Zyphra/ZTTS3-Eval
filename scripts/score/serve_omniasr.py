"""OpenAI-compatible transcription server for Meta Omnilingual ASR (omniASR).

scripts/score/run_wer.py routes the languages in utils/benchmark.py OMNIASR_LANG_CODE here and talks to it
exactly as it talks to the vLLM Qwen3-ASR / Whisper servers:

  POST /v1/audio/transcriptions   multipart: file (audio), language (omniASR id, e.g.
                                  ben_Beng; required), model/seed/... accepted and
                                  ignored  ->  {"text": "..."}
  GET  /health                    200 once the model is loaded

Runs in the omniASR venv (scripts/setup/setup_omniasr_env.sh); scripts/score/serve_asr.sh starts
and stops it (start_omniasr_server). Concurrent requests are micro-batched: the
worker takes whatever arrived within --batch-wait seconds (up to --max-gather),
sorts it by duration and splits it into model batches of at most --max-batch clips.

Batching. The model (omniASR_LLM_Unlimited_7B_v2) is a streaming model: it encodes the
audio in 15 s segments and decodes them one after another, each segment conditioned on
the previous one; its cost is the decoder's token steps (~90% of the time). Memory is
the decoder's KV cache (~0.8 GB per clip in flight: an audio context of two segments),
not the padded audio, so a batch is capped in clips (--max-batch), and a batch that
hits CUDA OOM is split in half and retried rather than run clip by clip. Two bounds
shape a batch (clips are added in ascending duration):
  --max-seg-waste  segments are decoded in sequence and a clip past its last segment
                   drops out, so a batch's segment count should be close to its clips'
                   own (the old 320 padded-second cap ran every clip over 160 s alone);
  --max-pad        a clip's last segment reaches the encoder zero-padded up to the
                   batch's length (at most to the segment end); that padding, summed
                   over the batch, is bounded relative to the batch's audio.
Measured on 144 real In-The-Wild target clips (ml bn ta): mean WER 27.69 with this
server's batching, 27.68 with the old one (16 clips / 320 padded seconds), 27.44
decoding each clip alone.

Decoding. The library's beam search (nbest 1 = greedy) reorders every layer's whole KV
cache on every step, which at nbest 1 is the identity, and keeps finished clips in the
batch until the last one ends, so a batch of B long clips cost about as much as B
single runs. greedy_one_segment below skips the identity reorder and drops finished
clips from the batch once they are half of it; at batch size 1 its tokens are identical
to the library's (112 of 112 clips). Batched decoding is not bit-identical to
single-clip decoding (bf16 kernels differ by batch shape, plus the padding above), with
or without this change: a clip's transcript depends on the batch it lands in.

Errors: a missing or unsupported language is a request error (422 -- run_wer.py
retries it and leaves the clip unscored, so coverage fails loudly). A clip the model
cannot decode or transcribe is the audio's fault (400 -- run_wer.py scores it as
maximum error, as for the vLLM backends).

Abandoned requests: run_wer.py gives up on a request after ASR_TIMEOUT. A request whose
client has gone is cancelled before the worker reaches it, so a queue of abandoned
runaway clips cannot keep the server busy until every later request times out too
(which run_wer.py would score as maximum error on audio that was never transcribed).
"""
import argparse
import asyncio
import io
import math
import queue
import threading
import time
import types
from concurrent.futures import Future

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import uvicorn
from fairseq2.nn import BatchLayout, IncrementalStateBag
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="omniASR_LLM_Unlimited_7B_v2",
                help="omniASR model card (the Unlimited variant has no 40 s input cap)")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8003)
ap.add_argument("--max-gather", type=int, default=64,
                help="requests collected per round, then length-sorted into batches")
ap.add_argument("--max-batch", type=int, default=32,
                help="clips per model batch (a batch that hits CUDA OOM is halved)")
ap.add_argument("--max-seg-waste", type=float, default=0.25,
                help="a batch's 15 s segments may exceed its clips' own by this fraction")
ap.add_argument("--max-pad", type=float, default=0.1,
                help="zero padding inside the clips' last segments, at most this fraction "
                     "of the batch's audio")
ap.add_argument("--batch-wait", type=float, default=0.05)
ap.add_argument("--stock-decode", action="store_true",
                help="use the library's beam search instead of greedy_one_segment")
args = ap.parse_args()

SUPPORTED = set(supported_langs)
pipe = ASRInferencePipeline(model_card=args.model)
jobs: "queue.Queue[tuple[bytes, str, float, Future]]" = queue.Queue()


def greedy_one_segment(gen, decoder_context_inputs, decoder_context_seq_lens):
    """Wav2Vec2LlamaBeamSearchSeq2SeqGenerator.generate_hypotheses_one_segment for
    nbest 1 / length_norm False, step for step, without the per-step KV reorder (the
    identity at nbest 1) and with finished rows dropped once they are half the batch.
    A row's tokens depend only on its own context, so dropping a finished row changes
    nothing but the batch shape of the remaining rows' kernels."""
    model, cfg = gen.model, gen.config
    B = decoder_context_inputs.size(0)
    device, dtype = decoder_context_inputs.device, decoder_context_inputs.dtype
    max_len = model.max_generation_length
    pad, bos, eos_id = gen.pad_idx, gen.bos_idx, gen.eos_idx

    dec_in = torch.zeros([B, max_len, model.model_dim], device=device, dtype=dtype)
    dec_in[:, : decoder_context_inputs.size(1)] = decoder_context_inputs
    ctx = torch.tensor(decoder_context_seq_lens, device=device)
    out = torch.full_like(dec_in[:, :, 0], fill_value=pad, dtype=torch.int)
    res = out.clone()  # rows by original index; finished rows land here when dropped
    rows = torch.arange(B, device=device)
    scores = torch.zeros_like(dec_in[:, 0, 0], dtype=torch.float)

    # Prefill the shortest context; longer contexts are consumed step by step below.
    state_bag = IncrementalStateBag(max_num_steps=max_len)
    min_ctx = int(ctx.min()) - 1  # remove double BOS input
    prefill = dec_in[:, :min_ctx]
    model.llama_decoder(seqs=prefill, seqs_layout=BatchLayout.of(prefill, [min_ctx] * B),
                        state_bag=state_bag)
    state_bag.increment_step_nr(min_ctx)

    eos = torch.zeros_like(ctx, dtype=torch.bool)
    t = min_ctx
    while True:
        n = dec_in.size(0)
        x = dec_in[:, t: t + 1]
        h = model.llama_decoder(seqs=x, seqs_layout=BatchLayout.of(x, [1] * n),
                                state_bag=state_bag)
        state_bag.increment_step_nr(1)
        log_probs = F.log_softmax(model.final_proj(h).squeeze(1), dim=-1)
        cand = scores.unsqueeze(1) + log_probs
        cand[eos] = -torch.inf
        cand[eos, eos_id] = scores[eos]
        top_scores, top_idx = cand.topk(k=1, dim=-1, sorted=True)
        scores = torch.where(eos, scores, top_scores.view(-1))
        out[:, t] = top_idx.view(-1)
        no_tok = t < ctx - 1  # still consuming its own (longer) context
        out[no_tok, t] = pad
        scores[no_tok] = 0.0
        out[eos, t] = eos_id
        new = out[:, t: t + 1]
        eos = (new == eos_id).squeeze(1)
        emb = model.embed_text(new, dtype=dtype)
        dec_in[~no_tok, t + 1] = emb[~no_tok].to(dec_in.dtype).squeeze(1)
        if t % 250 == 0:  # the library's repetition early stop, unchanged
            cpu = out[:, t - cfg.compression_window: t].cpu().numpy()
            ratios = torch.tensor(
                [gen.compression_ratio(np.array_str(cpu[i]).replace("\n", "")) for i in range(n)],
                device=device)
            eos = eos | ((ratios > cfg.compression_threshold) & (t > ctx + cfg.compression_window))
        if bool(eos.all()) or t == max_len - 4:
            break
        t += 1
        n_fin = int(eos.sum())
        if n_fin and 2 * n_fin >= n:
            keep = (~eos).nonzero().squeeze(1)
            fin = eos.nonzero().squeeze(1)
            res[rows[fin]] = out[fin]
            state_bag.reorder(keep)
            dec_in, out, scores, eos, ctx, rows = (
                dec_in[keep], out[keep], scores[keep], eos[keep], ctx[keep], rows[keep])
    res[rows] = out

    valid = (res != pad) & (res != bos) & (res != eos_id)
    cnt = valid.sum(dim=1)
    final = torch.full([B, int(cnt.max())], fill_value=pad, dtype=torch.int64, device=device)
    for i in range(B):
        final[i, : cnt[i]] = res[i][valid[i]]
    return final, cnt.tolist()


_gen = pipe.beam_search_generator
if not args.stock_decode and _gen.config.nbest == 1 and not _gen.config.length_norm:
    _gen.generate_hypotheses_one_segment = types.MethodType(greedy_one_segment, _gen)
    print("[omniasr] greedy_one_segment decoding", flush=True)
SEG = pipe.streaming_config.segment_secs


def _fits(chunk, dur):
    """May a clip of `dur` seconds (>= every clip in `chunk`) join it? See --max-seg-waste
    and --max-pad: a clip's last segment is padded up to min(its segment end, dur)."""
    if len(chunk) == args.max_batch:
        return False
    durs = [c[2] for c in chunk] + [dur]
    segs = [max(1, math.ceil(d / SEG)) for d in durs]
    if len(durs) * segs[-1] > (1 + args.max_seg_waste) * sum(segs):
        return False
    pad = sum(min(s * SEG, dur) - d for d, s in zip(durs, segs))
    return pad <= args.max_pad * sum(durs)


def _run(chunk):
    """Transcribe one batch; halve it on CUDA OOM, isolate the clip(s) behind any other
    failure."""
    try:
        texts = pipe.transcribe([c[0] for c in chunk], lang=[c[1] for c in chunk],
                                batch_size=len(chunk))
        for c, t in zip(chunk, texts):
            c[3].set_result(t)
    except Exception as e:  # noqa: BLE001 -- decide per clip below
        torch.cuda.empty_cache()
        if len(chunk) == 1:
            chunk[0][3].set_exception(e)
            return
        if isinstance(e, torch.cuda.OutOfMemoryError):
            print(f"[omniasr] OOM on a batch of {len(chunk)}; halving", flush=True)
            half = len(chunk) // 2
            _run(chunk[:half])
            _run(chunk[half:])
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
        # Claim each job; a request abandoned while it was queued is skipped, not run.
        batch = [c for c in batch if c[3].set_running_or_notify_cancel()]
        batch.sort(key=lambda c: c[2])
        chunk = []
        for c in batch:  # ascending duration: the last clip sets the padded length
            if chunk and not _fits(chunk, c[2]):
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
    lang = form.get("language")
    if lang not in SUPPORTED:
        return JSONResponse(status_code=422, content={"error": {
            "message": f"language must be a supported omniASR id, got {lang!r}"}})
    data = await form["file"].read()
    try:
        dur = sf.info(io.BytesIO(data)).duration
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=400, content={"error": {
            "message": f"undecodable audio: {e}"}})
    fut: Future = Future()
    jobs.put((data, lang, dur, fut))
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
            "message": f"omniASR could not transcribe this audio: {type(e).__name__}: {e}"}})
    return {"text": " ".join(text.split())}


threading.Thread(target=_worker, daemon=True).start()
print(f"[omniasr] {args.model} ready on {args.host}:{args.port}", flush=True)
uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
