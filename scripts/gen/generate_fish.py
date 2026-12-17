"""Generate zero-shot cloned audio via Fish Audio's hosted TTS API for a ZTTS3-Eval test set.

For each utterance in <data-dir>/text, synthesizes the target text with a Fish
Audio model (POST /v1/tts) in the voice of the per-utterance reference
(prompt_wav.scp) and writes <out-dir>/wavs/<uttid>.wav -- the layout
scripts/score/run_score.sh expects.

Cloning is inline: every request carries its reference clip and that clip's
transcript in `references` (the API requires both), so no voice is created on
the account and nothing needs deleting afterwards. Inline references must be
sent as MessagePack (raw audio bytes); the JSON body cannot carry them.
voices.txt records the reference clip name.

Models (--model), each in its own results tree:
    s3-pro       S3 Pro, the hosted flagship (default; API only, no open weights)
    s3-pro-free  the same model on the free tier (fair-use limits, no latency
                 guarantee; `--latency low` is not available on it)

Everything the request does not need is left at the provider default: sampling
(S3 Pro accepts temperature / top_p / repetition_penalty but they do not change
its audio), the `latency` mode (balanced) unless --latency is given, text
normalization (on), loudness normalization, and the 44.1 kHz WAV sample rate.
The API has no seed.

The benchmark language is the basename of --data-dir. Fish's `language` field
only selects text normalization (it is not passed to the speech model); it is
sent for the languages S3 Pro has a normalizer for and omitted otherwise.

Billing is per UTF-8 byte of text; the client prints the list-price estimate
of what is still to generate before it starts. An authentication, payment or
permission error (HTTP 401 / 402 / 403) stops the run: the remaining utterances
are not sent.

Requires `requests` and `msgpack` (the 'fish' extra) and a Fish Audio API key:
    uv sync --inexact --extra fish
    export FISH_API_KEY=...

Usage:
    python scripts/gen/generate_fish.py --model s3-pro \\
        --data-dir data/clean/en --out-dir results/fish_s3-pro_clone/clean/en
"""
import argparse
import os
import sys
import threading

import requests

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.genclient import (  # noqa: E402
    apply_limit, benchmark_lang, bytes_to_wav, format_error, http_status_of,
    load_test_set, pending_uids, run_generate_loop, with_retry, write_gen_meta_once)


# --- model ids ---------------------------------------------------------------
# Keys are the `model` request header; each lands in a distinct
# results/fish_<key>_clone/ tree (never conflate two models in one dir).
DEFAULT_MODEL = "s3-pro"
MODEL_IDS = {"s3-pro": "s3-pro", "s3-pro-free": "s3-pro-free"}

#: List price in USD per million UTF-8 bytes of text (docs.fish.audio, 2026-12).
PRICE_PER_MBYTE = {"s3-pro": 15.0, "s3-pro-free": 0.0}

# --- endpoint ----------------------------------------------------------------
TTS_URL = "https://api.fish.audio/v1/tts"   # returns the audio bytes (chunked)

# A complete WAV so soundfile can read the result directly. No sample_rate is
# sent: the provider default for wav is 44.1 kHz.
AUDIO_FORMAT = "wav"
LATENCY_MODES = ("low", "normal", "balanced")   # provider default: balanced

# Benchmark language -> `language` tag, for the languages S3 Pro has a text
# normalizer for (docs.fish.audio models/s3-pro). Every other language is sent
# without the field (the API answers 400 to a tag it does not accept).
FISH_NORM_LANG = {lg: lg for lg in (
    "en", "zh", "ja", "ko", "es", "fr", "de", "pt", "ru", "ar", "hi")}

#: HTTP statuses that no retry and no other utterance can get past: bad key,
#: no credit, forbidden. The first one stops the run.
FATAL_STATUS = (401, 402, 403)


class FishHTTPError(requests.HTTPError):
    """An HTTP error whose message keeps the status and the head of the body."""


def build_payload(text, ref_audio, ref_text, lang=None, latency=None):
    """The /v1/tts request body for one inline-reference clone, before packing."""
    payload = {
        "text": text,
        "references": [{"audio": ref_audio, "text": ref_text}],
        "format": AUDIO_FORMAT,
    }
    if lang in FISH_NORM_LANG:
        payload["language"] = FISH_NORM_LANG[lang]
    if latency:
        payload["latency"] = latency
    return payload


def synth(headers, payload, timeout, retries, base_delay):
    """Run one Fish synthesis and return the result audio bytes, retried."""
    import msgpack

    body = msgpack.packb(payload, use_bin_type=True)

    def _call():
        r = requests.post(TTS_URL, headers=headers, data=body, timeout=timeout)
        if r.status_code >= 400:
            detail = (r.text or "").strip().replace("\n", " ")[:300]
            raise FishHTTPError(f"HTTP {r.status_code}: {detail}", response=r)
        if not r.content:
            raise RuntimeError("empty response body from fish")
        return r.content

    return with_retry(_call, retries, base_delay)


def text_bytes(texts, uids):
    """UTF-8 bytes of the target texts of `uids` (what the API bills)."""
    return sum(len(texts[u].encode("utf-8")) for u in uids)


def main():
    ap = argparse.ArgumentParser(
        description="Generate zero-shot cloned audio via the Fish Audio API for a ZTTS3-Eval test set.")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODEL_IDS),
                    help=f"Fish Audio TTS model (default: {DEFAULT_MODEL})")
    ap.add_argument("--data-dir", required=True,
                    help="test-set dir with 'text', 'prompt_text', 'prompt_wav.scp'")
    ap.add_argument("--out-dir", required=True,
                    help="output dir; wavs are written to <out-dir>/wavs/")
    ap.add_argument("--latency", default="", choices=("",) + LATENCY_MODES,
                    help="`latency` mode; '' (default) sends none = provider default (balanced)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances")
    ap.add_argument("--workers", type=int, default=4,
                    help="concurrent fish requests (the pay-as-you-go tier allows 5)")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="per-request timeout in seconds")
    ap.add_argument("--retries", type=int, default=6,
                    help="attempts per fish call (429 = concurrency limit, backed off)")
    ap.add_argument("--retry-base-delay", type=float, default=2.0,
                    help="base backoff delay between retries, in seconds")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate even if the output wav already exists")
    args = ap.parse_args()

    api_key = os.environ.get("FISH_API_KEY")
    if not api_key:
        sys.exit("error: FISH_API_KEY environment variable is not set")

    model_id = MODEL_IDS[args.model]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/msgpack",
        "model": model_id,
    }

    texts, prompts, prompt_texts, uids = load_test_set(args.data_dir)
    uids = apply_limit(uids, args.limit)
    lang = benchmark_lang(args.data_dir)

    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    todo = pending_uids(uids, wav_dir, args.overwrite)
    nbytes = text_bytes(texts, todo)
    print(f"[fish:{args.model}] {args.data_dir} -> {wav_dir} | {len(uids)} utterances "
          f"(text={len(texts)}, prompt_wav={len(prompts)}, prompt_text={len(prompt_texts)}) | "
          f"to generate: {len(todo)} utterances, {nbytes} UTF-8 bytes of text = "
          f"${nbytes / 1e6 * PRICE_PER_MBYTE[args.model]:.2f} at list price")
    if lang not in FISH_NORM_LANG:
        print(f"[fish:{args.model}] no `language` sent for '{lang}' (no S3 Pro text normalizer)")

    # Deterministic, so written upfront: the reference clip each utterance clones.
    missing_clips = 0
    vpath = os.path.join(args.out_dir, "voices.txt")
    with open(vpath, "w", encoding="utf-8") as f:
        for uid in uids:
            clip = prompts[uid]
            if not os.path.exists(clip):
                missing_clips += 1
            f.write(f"{uid}\t{os.path.splitext(os.path.basename(clip))[0]}\t{lang}\n")
    if missing_clips:
        print(f"[warn] {missing_clips}/{len(uids)} prompt_wav clips not found on disk "
              f"(those utterances will fail)")

    # Kept from the FIRST run of a resumed dir unless --overwrite regenerates.
    write_gen_meta_once(args.out_dir, args.overwrite, provider="fish-audio", model=model_id,
                        endpoint=TTS_URL, voice_mode="clone", reference="inline audio + transcript",
                        language=lang, language_sent=FISH_NORM_LANG.get(lang),
                        output_format={"format": AUDIO_FORMAT, "sample_rate": "provider default"},
                        latency=args.latency or "provider default", seed=None)

    fatal = threading.Event()
    fatal_msg = []

    def generate(uid):
        if fatal.is_set():
            return uid, f"error: not sent ({fatal_msg[0]})", 0.0
        out_path = os.path.join(wav_dir, uid + ".wav")
        clip = prompts[uid]
        if not os.path.exists(clip):
            # A missing local file is permanent -- don't burn retries on it.
            return uid, f"error: prompt wav missing ({clip})", 0.0
        try:
            with open(clip, "rb") as fh:
                ref_audio = fh.read()
            payload = build_payload(texts[uid], ref_audio, prompt_texts[uid], lang,
                                    args.latency or None)
            raw = synth(headers, payload, args.timeout, args.retries, args.retry_base_delay)
            dur = bytes_to_wav(raw, out_path)
            return uid, "ok", dur
        except Exception as e:  # noqa: BLE001
            if http_status_of(e) in FATAL_STATUS and not fatal.is_set():
                fatal_msg.append(str(e))
                fatal.set()
            return uid, format_error(e), 0.0

    run_generate_loop(uids, generate, args.workers, desc=f"fish:{args.model}",
                      wav_dir=wav_dir, overwrite=args.overwrite)
    if fatal.is_set():
        sys.exit(f"error: run stopped on {fatal_msg[0]}")


if __name__ == "__main__":
    main()
