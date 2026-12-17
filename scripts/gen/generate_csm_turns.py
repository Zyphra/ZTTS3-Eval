"""Generate a test set with a ZONOS3 Mini CSM-turns fine-tune (its Mini-SGLang server).

For each utterance in <data-dir>/text the prompt wav is cached as the target
speaker's voice (`POST /tts/speakers`), then one `/tts/conversation` request is
sent: the set's dialogue context (`dialogue.jsonl`) as *given* turns -- real
audio the model conditions on, never synthesizes -- followed by the target line,
which the model generates in the cached voice. With `--no-context`, or on a set
without `dialogue.jsonl` (every family but the dialogue ones), the target line is
the whole conversation. `--mismatched-context` sends the set's
`dialogue_mismatch.jsonl` turns instead: the same speakers in the same order,
from another conversation (items without one are skipped). Writes
<out-dir>/wavs/<uttid>.wav at the server's rate.

Sampling and text normalization stay at the server's defaults: the checkpoint
family's conversation preset, TN on.

Usage:
    python scripts/gen/generate_csm_turns.py --server http://127.0.0.1:1919 \\
        --data-dir data/dialogue_clean/en --out-dir results/csmturns_<key>/dialogue_clean/en
"""
import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.genclient import (  # noqa: E402
    MISMATCH_FILE, apply_limit, format_error, load_dialogue, load_test_set,
    run_generate_loop, save_wav_atomic, with_retry, write_gen_meta)

#: data-dir basename -> the server's language code.
SERVER_LANG = {"en": "en_us", "zh": "cmn", "de": "de", "es": "es", "fr": "fr_fr",
               "it": "it", "ja": "ja", "ko": "ko", "pt": "pt_br"}


def _b64_file(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def main():
    ap = argparse.ArgumentParser(description="Generate audio with a CSM-turns server.")
    ap.add_argument("--server", default="http://127.0.0.1:1919")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ctx = ap.add_mutually_exclusive_group()
    ctx.add_argument("--no-context", action="store_true",
                     help="drop the dialogue context: the target line alone")
    ctx.add_argument("--mismatched-context", action="store_true",
                     help=f"send {MISMATCH_FILE}: same speakers, another conversation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="concurrent requests")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-request seconds")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--retry-base-delay", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate even if the output wav already exists")
    args = ap.parse_args()

    lang = os.path.basename(os.path.normpath(args.data_dir))
    if lang not in SERVER_LANG:
        raise SystemExit(f"error: no CSM-turns server language for '{lang}'")
    language = SERVER_LANG[lang]

    texts, prompts, _, uids = load_test_set(args.data_dir, need_prompt_text=False)
    if args.no_context:
        dialogue, context = None, "none"
    elif args.mismatched_context:
        dialogue, context = load_dialogue(args.data_dir, MISMATCH_FILE), "mismatched"
        if dialogue is None:
            raise SystemExit(f"error: {args.data_dir} has no {MISMATCH_FILE}")
        uids = [u for u in uids if u in dialogue]
    else:
        dialogue = load_dialogue(args.data_dir)
        context = "real" if dialogue is not None else "none"
        missing = [u for u in texts if dialogue is not None and u not in dialogue]
        if missing:
            raise SystemExit(f"error: {missing[0]} has no dialogue.jsonl entry")
    uids = apply_limit(uids, args.limit)

    base = args.server.rstrip("/")
    session_id = f"ztts3eval-{os.getpid()}"
    headers = {"Content-Type": "application/json", "X-TTS-Session-ID": session_id}

    def get_json(path):
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return json.loads(r.read())

    def post_json(path, payload):
        req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                     headers=headers)

        def _call():
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                return json.loads(r.read())
        return with_retry(_call, args.retries, args.retry_base_delay)

    caps = get_json("/tts/capabilities")
    checkpoint = get_json("/v1/models")["data"][0]["id"]

    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    if args.overwrite or not os.path.exists(os.path.join(args.out_dir, "gen_meta.json")):
        write_gen_meta(
            args.out_dir, model="csm-turns", checkpoint=checkpoint, base_url=args.server,
            language=language, seed=args.seed, context=context,
            session_id=session_id,
            conversation_sampling_preset=caps.get("conversation_sampling_preset"),
            conversation_sampling_defaults=caps.get("conversation_sampling_defaults"))

    def generate(uid):
        out_path = os.path.join(wav_dir, uid + ".wav")
        if os.path.exists(out_path) and not args.overwrite:
            return uid, "skip", 0.0
        try:
            spk = post_json("/tts/speakers", {
                "label": uid, "speaker_audio_base64": _b64_file(prompts[uid]),
                "speaker_audio_name": os.path.basename(prompts[uid])})["id"]
            if dialogue is None:
                turns = [{"speaker": 0, "text": texts[uid], "speaker_embedding_id": spk}]
            else:
                entry = dialogue[uid]
                turns = ([{"speaker": c["speaker"], "text": c["text"],
                           "audio_base64": _b64_file(c["wav"])} for c in entry["context"]]
                         + [{"speaker": entry["target_speaker"], "text": texts[uid],
                             "speaker_embedding_id": spk}])
            res = post_json("/tts/conversation", {
                "conversation_id": uid, "turns": turns, "language": language,
                "seed": args.seed, "force": True})
            generated = [t for t in res["turns"] if not t["given"]]
            if len(generated) != 1:
                return uid, f"expected 1 generated turn, got {len(generated)}", 0.0
            pcm = np.frombuffer(base64.b64decode(generated[0]["audio_base64"]), np.float32)
            if pcm.size == 0:
                return uid, "empty response", 0.0
            return uid, "ok", save_wav_atomic(pcm, int(res["sample_rate"]), out_path)
        except urllib.error.HTTPError as e:
            return uid, f"http {e.code}: {e.read().decode(errors='replace')[:200]}", 0.0
        except Exception as e:
            return uid, format_error(e), 0.0

    run_generate_loop(uids, generate, args.workers, desc="generate", wav_dir=wav_dir)


if __name__ == "__main__":
    main()
