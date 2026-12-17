"""Generate Fish Audio Drama 3 audio from a vLLM-Omni server for a ZTTS3-Eval test set.

Drama 3 (fishaudio/drama-3, Fish Audio Research License) is served by vLLM-Omni
(`vllm serve fishaudio/drama-3 --omni`, slurm/drama3_set_job.sh) and driven
through its OpenAI-compatible /v1/audio/speech endpoint, as the vLLM recipe
(https://recipes.vllm.ai/fishaudio/drama-3) does: for each utterance in
<data-dir>/text, the target text plus a voice clone from the prompt wav
(`ref_audio`, sent inline as a base64 data URL) and its transcript (`ref_text`;
Drama 3 needs both), the audio written to <out-dir>/wavs/<uttid>.wav at the
model's 44.1 kHz.

Non-verbal events: Drama 3 has no fixed tag list. An event is any short
natural-language descriptor in square brackets at the position where it should
happen (`[sighs]`, `[laughs]`, ...), ordinary text with no special tokens. The
`nonverbal` sets already write one bracketed NVMOS tag at the event's position
(`[laugh]`, `[cough]`, `[ahem]`, ...), so their text is sent verbatim, as it is
to every other system. Sampling is the server's deploy default (temperature 1.0,
top_k 30, top_p 0.9) with max_new_tokens 500 (~23 s at ~21.5 frames/s).

Usage:
    python scripts/gen/generate_drama3.py --server http://127.0.0.1:8091 \\
        --data-dir data/nonverbal_clean/en --out-dir results/drama3/nonverbal_clean/en
"""
import argparse
import base64
import io
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import soundfile as sf

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.genclient import (  # noqa: E402
    apply_limit, format_error, load_test_set, run_generate_loop, save_wav_atomic,
    with_retry, write_gen_meta)

MODEL = "fishaudio/drama-3"
#: vllm_omni/deploy/fish_omni.yaml stage 0 default_sampling_params, recorded in gen_meta.json.
SERVER_SAMPLING = {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "repetition_penalty": 1.0}


def _get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def main():
    ap = argparse.ArgumentParser(description="Generate TTS audio from a Drama 3 vLLM-Omni server.")
    ap.add_argument("--server", default="http://127.0.0.1:8091")
    ap.add_argument("--data-dir", required=True,
                    help="test-set dir with 'text', 'prompt_wav.scp' and 'prompt_text'")
    ap.add_argument("--out-dir", required=True, help="output dir; wavs go to <out-dir>/wavs/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=500,
                    help="codec frames, ~21.5 per second (500 is the server default)")
    ap.add_argument("--workers", type=int, default=16, help="concurrent requests")
    ap.add_argument("--timeout", type=float, default=900.0, help="per-request seconds")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--retry-base-delay", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate even if the output wav already exists")
    args = ap.parse_args()

    server = args.server.rstrip("/")
    try:
        served = [m["id"] for m in _get_json(server + "/v1/models")["data"]]
    except Exception as e:
        sys.exit(f"error: cannot read /v1/models: {format_error(e)} (server {server})")
    if MODEL not in served:
        sys.exit(f"error: server serves {served}, not {MODEL}")

    texts, prompts, prompt_texts, uids = load_test_set(args.data_dir)
    uids = apply_limit(uids, args.limit)
    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    if args.overwrite or not os.path.exists(os.path.join(args.out_dir, "gen_meta.json")):
        write_gen_meta(args.out_dir, model=MODEL, base_url=args.server, served_model=served[0],
                       runtime="vllm-omni /v1/audio/speech", seed=args.seed,
                       max_new_tokens=args.max_new_tokens, sampling=SERVER_SAMPLING,
                       voice_clone="ref_audio (base64 data URL) + ref_text",
                       nv_tags="set text sent verbatim (Drama 3 takes any [descriptor])")

    def generate(uid):
        out_path = os.path.join(wav_dir, uid + ".wav")
        if os.path.exists(out_path) and not args.overwrite:
            return uid, "skip", 0.0
        try:
            with open(prompts[uid], "rb") as pf:
                ref = "data:audio/wav;base64," + base64.b64encode(pf.read()).decode()
            payload = {"model": MODEL, "input": texts[uid], "voice": "default",
                       "ref_audio": ref, "ref_text": prompt_texts[uid],
                       "response_format": "wav", "seed": args.seed,
                       "max_new_tokens": args.max_new_tokens}
            req = urllib.request.Request(server + "/v1/audio/speech",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})

            def _call():
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    return resp.read()

            raw = with_retry(_call, args.retries, args.retry_base_delay)
            pcm, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if pcm.size == 0:
                return uid, "empty response", 0.0
            return uid, "ok", save_wav_atomic(pcm, sr, out_path)
        except urllib.error.HTTPError as e:
            return uid, f"http {e.code}: {e.read().decode(errors='replace')[:200]}", 0.0
        except Exception as e:
            return uid, format_error(e), 0.0

    run_generate_loop(uids, generate, args.workers, desc="generate", wav_dir=wav_dir)


if __name__ == "__main__":
    main()
