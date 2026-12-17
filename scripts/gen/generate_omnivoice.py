"""Generate TTS audio with OmniVoice (native upstream) for a ZTTS3-Eval test set.

Runs the authors' `omnivoice` package IN-PROCESS the way their own batch tool does
(omnivoice-infer-batch): float16, voice cloning from the reference wav + its transcript,
the language given as upstream's language ID, samples sorted by estimated length and
packed into batches of up to --batch-duration seconds of (reference + generated) audio,
generation settings at upstream defaults (32 steps, guidance 2.0, reference and output
silence handling on). Not the vLLM-Omni port (scripts/gen/run_omni.sh --model
omnivoice-reftext), which conditions the model differently: see
scripts/setup/setup_omnivoice_env.sh.

    ~/.venvs/omnivoice/bin/python scripts/gen/generate_omnivoice.py \\
        --data-dir data/clean/hu --out-dir results/omnivoice/clean/hu
"""
import argparse
import importlib.metadata
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub's regexes, py3.12
# Plain PyTorch layers, not transformers' hub kernels (a load-time download; see
# scripts/gen/run_omnivoice.sh). Must be set before transformers is imported.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.genclient import (  # noqa: E402
    apply_limit, benchmark_lang, format_error, load_test_set, pending_uids,
    save_wav_atomic, seed_everything, write_gen_meta_once)

MODEL_ID = os.environ.get("OMNIVOICE_DIR", "k2-fsa/OmniVoice")

#: Benchmark language code -> OmniVoice language ID, where the two differ. Every other
#: benchmark code is itself an OmniVoice ID (omnivoice.utils.lang_map.LANG_IDS). FLEURS
#: `ar` is Modern Standard Arabic; upstream lists Arabic only by variety.
LANG_ID_OVERRIDES = {"ar": "arb", "ne": "npi"}


def load_audio_torchaudio(audio_path, sampling_rate):
    """omnivoice.utils.audio.load_audio with the resampling done by torchaudio's default
    filter (the vLLM-Omni port's reference path): mono float32 (1, T) at `sampling_rate`."""
    import soundfile as sf
    import torchaudio
    wav, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    sig = torch.from_numpy(wav.mean(axis=1)).unsqueeze(0)
    if sr != sampling_rate:
        sig = torchaudio.functional.resample(sig, sr, sampling_rate)
    return sig.numpy()


def omnivoice_lang_id(code, lang_ids):
    """The OmniVoice language ID for a benchmark language code, or None (the model's
    language-agnostic mode) when upstream has no ID for it."""
    lid = LANG_ID_OVERRIDES.get(code, code)
    return lid if lid in lang_ids else None


def main():
    ap = argparse.ArgumentParser(description="Generate TTS audio with OmniVoice (native).")
    ap.add_argument("--data-dir", required=True,
                    help="test-set dir with 'text', 'prompt_wav.scp' and 'prompt_text'")
    ap.add_argument("--out-dir", required=True,
                    help="output dir; wavs are written to <out-dir>/wavs/")
    ap.add_argument("--model-dir", default=MODEL_ID, help="OmniVoice model (HF id or path)")
    ap.add_argument("--language", default="",
                    help="benchmark language code or OmniVoice language ID; '' = from the "
                         "data dir name (data/<task>/<lang>); 'none' = language-agnostic")
    # Generation settings: upstream defaults (OmniVoiceGenerationConfig).
    ap.add_argument("--num-step", type=int, default=32)
    ap.add_argument("--guidance-scale", type=float, default=2.0)
    ap.add_argument("--batch-duration", type=float, default=1000.0,
                    help="max total (reference + generated) seconds per batch, as in "
                         "omnivoice-infer-batch (default 1000)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                    help="upstream loads float16 everywhere")
    ap.add_argument("--ref-resampler", default="librosa", choices=["librosa", "torchaudio"],
                    help="how a reference below the model's 24 kHz is upsampled. 'librosa' "
                         "(default) is upstream: soxr_hq, nothing above the source's band "
                         "limit. 'torchaudio' is its default windowed sinc, as the vLLM-Omni "
                         "port: it leaves faint energy above that limit, the model copies "
                         "it, and speaker similarity and SOTA-MOS come out higher (Clean hu, "
                         "the same 300 clips, 2026-12-05: +1.2 and +0.05; WER unchanged)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N utterances")
    ap.add_argument("--stratified-bins", type=int, default=0,
                    help="if >0, pick K evenly-spaced utts across the full set")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed every RNG before each batch (default: unseeded)")
    ap.add_argument("--overwrite", action="store_true",
                    help="regenerate even if the output wav already exists")
    args = ap.parse_args()

    texts, prompts, prompt_texts, uids = load_test_set(args.data_dir)
    uids = apply_limit(uids, args.limit, args.stratified_bins)
    wav_dir = os.path.join(args.out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    todo = pending_uids(uids, wav_dir, args.overwrite)
    skip = len(uids) - len(todo)

    from omnivoice import OmniVoice
    from omnivoice.cli.infer_batch import cluster_samples_by_duration
    from omnivoice.utils.lang_map import LANG_IDS
    if args.ref_resampler == "torchaudio":
        import omnivoice.models.omnivoice as ov_module
        ov_module.load_audio = load_audio_torchaudio  # create_voice_clone_prompt's loader

    code = args.language or benchmark_lang(args.data_dir)
    if code.lower() == "none":
        lang_id = None
    else:
        lang_id = omnivoice_lang_id(code, LANG_IDS)
        if lang_id is None:
            print(f"[omnivoice] WARNING: no OmniVoice language ID for '{code}'; running "
                  f"language-agnostic", flush=True)
    version = importlib.metadata.version("omnivoice")
    write_gen_meta_once(args.out_dir, args.overwrite, model=args.model_dir,
                        engine=f"omnivoice=={version}", mode="clone", dtype=args.dtype,
                        language_id=lang_id, ref_resampler=args.ref_resampler,
                        num_step=args.num_step,
                        guidance_scale=args.guidance_scale,
                        batch_duration=args.batch_duration, seed=args.seed,
                        no_ref_text=False)
    print(f"[omnivoice] {args.data_dir} -> {wav_dir} | {len(uids)} utterances, "
          f"{len(todo)} to generate, language id {lang_id!r}, reference resampler "
          f"{args.ref_resampler}", flush=True)
    if not todo:
        print(f"done: 0 ok, {skip} skipped, 0 failed | mean audio 0.00s -> {wav_dir}")
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)  # as upstream's batch workers
    print(f"[omnivoice] loading {args.model_dir} ({args.dtype}) on {device}, "
          f"omnivoice {version} ...", flush=True)
    model = OmniVoice.from_pretrained(args.model_dir, device_map=device,
                                      dtype=getattr(torch, args.dtype))
    sr = int(model.sampling_rate)

    # Upstream's sample tuple: (id, ref_text, ref_audio, text, lang_id, lang_name,
    # duration, speed, instruct); batches are its own length-sorted packing.
    samples = [(u, prompt_texts[u], prompts[u], texts[u], lang_id, lang_id, None, None, None)
               for u in todo]
    batches = cluster_samples_by_duration(samples, model.duration_estimator,
                                          args.batch_duration)
    print(f"[omnivoice] {len(samples)} utterances in {len(batches)} batches "
          f"(<= {args.batch_duration:.0f} s of audio each)", flush=True)

    def synth(batch):
        return model.generate(
            text=[s[3] for s in batch], language=[s[4] for s in batch],
            ref_audio=[s[2] for s in batch], ref_text=[s[1] for s in batch],
            num_step=args.num_step, guidance_scale=args.guidance_scale)

    def run(batch):
        """[(uid, status, duration_s)]; a failed batch is split until single items."""
        try:
            audios = synth(batch)
        except Exception as e:  # noqa: BLE001 -- isolate the failing utterance
            if device != "cpu":
                torch.cuda.empty_cache()
            if len(batch) == 1:
                return [(batch[0][0], format_error(e), 0.0)]
            mid = len(batch) // 2
            return run(batch[:mid]) + run(batch[mid:])
        out = []
        for s, audio in zip(batch, audios):
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                out.append((s[0], "empty audio", 0.0))
                continue
            out.append((s[0], "ok", save_wav_atomic(audio, sr, os.path.join(wav_dir, s[0] + ".wav"))))
        return out

    from tqdm import tqdm
    ok = fail = 0
    durations = []
    synth_s = 0.0
    with tqdm(total=len(samples), desc="clone") as bar:
        for batch in batches:
            if args.seed is not None:
                seed_everything(args.seed)
            t0 = time.time()
            results = run(batch)
            synth_s += time.time() - t0
            for uid, status, dur in results:
                if status == "ok":
                    ok += 1
                    durations.append(dur)
                else:
                    fail += 1
                    print(f"[gen] {uid}: {status}", flush=True)
            bar.update(len(batch))

    audio_s = sum(durations)
    mean_dur = audio_s / len(durations) if durations else 0.0
    if audio_s:
        print(f"[omnivoice] {ok / synth_s:.2f} clips/s, RTF {synth_s / audio_s:.4f} "
              f"({synth_s:.0f} s for {audio_s / 3600:.2f} h of audio)")
    print(f"done: {ok} ok, {skip} skipped, {fail} failed | mean audio {mean_dur:.2f}s -> {wav_dir}")
    if fail:
        print(f"[warn] {fail} failed; scoring counts a missing wav as maximum error "
              f"(scripts/score/run_wer.py), so re-run to retry before scoring -- finished "
              f"wavs are skipped.")


if __name__ == "__main__":
    main()
