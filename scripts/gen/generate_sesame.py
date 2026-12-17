"""Generate a test set with Sesame CSM-1B, in-process (transformers), no server.

CSM-1B has no speaker-embedding input: its only voice channel is earlier audio
of the same role. So every conversation opens with the prompt clip and its
transcript as a turn of the target speaker; on a `dialogue` set the context
turns (`dialogue.jsonl`, real audio) follow as earlier segments; the target
line comes last, text only, and is what the model speaks. `--no-context` (or a
set without `dialogue.jsonl`) keeps the prompt turn and drops the context, so
the two arms differ by the context alone. `--mismatched-context` swaps in the
set's `dialogue_mismatch.jsonl`: the same speakers in the same order, turns from
another conversation -- the control that separates hearing the voices from
hearing what was said.

Conversations are generated `--batch-size` at a time (left-padded; one torch
seed per batch), in float32. On an H100 a batch of 32 takes ~1.2 s per item
against ~8.7 s one at a time (16: ~1.4 s, 8: ~2.6 s); bfloat16 and TF32 were
slower, and static caches + torch.compile fail in this transformers version
(arange on tensor bounds).

Usage:
    HF_HUB_OFFLINE=1 python scripts/gen/generate_sesame.py \\
        --data-dir data/dialogue_clean/en --out-dir results/sesame_csm1b/dialogue_clean/en
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.genclient import (  # noqa: E402
    MISMATCH_FILE, apply_limit, format_error, load_dialogue, load_test_set,
    save_wav_atomic, write_gen_meta)

MODEL_ID = "sesame/csm-1b"
REVISION = "c92a71e1c419772e25be7dc14d952c2521a740ab"  # main as of 2025-12-01
SR = 24000                     # the Mimi codec rate
#: 20 s at 12.5 frames/s. generation_config.json caps at 125 (10 s), which would
#: clip targets whose real recording runs up to 10 s.
DEFAULT_MAX_NEW_TOKENS = 250
DEFAULT_BATCH_SIZE = 32


def _audio_24k(path):
    """Mono float32 samples of `path` at the codec rate."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser(description="Generate audio with Sesame CSM-1B.")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ctx = ap.add_mutually_exclusive_group()
    ctx.add_argument("--no-context", action="store_true",
                     help="drop the dialogue context; the prompt turn stays")
    ctx.add_argument("--mismatched-context", action="store_true",
                     help=f"use {MISMATCH_FILE}: same speakers, another conversation "
                          "(items without one are skipped)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                    help="conversations generated together (left-padded)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate even if the output wav already exists")
    args = ap.parse_args()

    lang = os.path.basename(os.path.normpath(args.data_dir))
    if lang != "en":
        raise SystemExit(f"error: CSM-1B is English-only; got '{lang}'")

    texts, prompts, prompt_texts, uids = load_test_set(args.data_dir)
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

    import torch
    from tqdm import tqdm
    from transformers import AutoProcessor, CsmForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = CsmForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, device_map=args.device).eval()

    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    if args.overwrite or not os.path.exists(os.path.join(args.out_dir, "gen_meta.json")):
        write_gen_meta(
            args.out_dir, model=MODEL_ID, revision=REVISION, seed=args.seed,
            max_new_tokens=args.max_new_tokens, context=context,
            batch_size=args.batch_size, dtype="float32",
            voice="prompt clip + transcript as an earlier turn of the target speaker",
            sampling="generation_config.json defaults: do_sample, temperature 0.9, "
                     "depth decoder temperature 0.9 / top_k 50; one torch seed per batch")

    def conversation(uid):
        """The chat template wants stringified-integer roles and exactly one text
        + one audio item on every turn but the last."""
        entry = dialogue[uid] if dialogue else None
        role = str(entry["target_speaker"]) if entry else "0"
        return ([{"role": role, "content": [
                    {"type": "text", "text": prompt_texts[uid]},
                    {"type": "audio", "path": _audio_24k(prompts[uid])}]}]
                + [{"role": str(c["speaker"]), "content": [
                    {"type": "text", "text": c["text"]},
                    {"type": "audio", "path": _audio_24k(c["wav"])}]}
                   for c in (entry["context"] if entry else [])]
                + [{"role": role, "content": [{"type": "text", "text": texts[uid]}]}])

    def out_path(uid):
        return os.path.join(wav_dir, uid + ".wav")

    todo = [u for u in uids if args.overwrite or not os.path.exists(out_path(u))]
    ok, fail, durations = 0, 0, []
    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    for batch in tqdm(batches, desc=f"generate (batch {args.batch_size})"):
        try:
            inputs = processor.apply_chat_template(
                [conversation(u) for u in batch], tokenize=True,
                return_dict=True).to(args.device)
            torch.manual_seed(args.seed)
            with torch.inference_mode():
                audio = model.generate(**inputs, output_audio=True,
                                       max_new_tokens=args.max_new_tokens)
        except Exception as e:
            for uid in batch:
                print(f"[gen] {uid}: {format_error(e)}")
            fail += len(batch)
            continue
        for uid, a in zip(batch, audio):
            pcm = a.float().cpu().numpy()
            if pcm.size == 0:
                print(f"[gen] {uid}: empty response")
                fail += 1
                continue
            durations.append(save_wav_atomic(pcm, SR, out_path(uid)))
            ok += 1
    mean = sum(durations) / len(durations) if durations else 0.0
    print(f"done: {ok} ok, {len(uids) - len(todo)} skipped, {fail} failed | "
          f"mean audio {mean:.2f}s -> {wav_dir}")
    if fail:
        print(f"[warn] {fail} failed; re-run to retry before scoring -- finished wavs are skipped.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
