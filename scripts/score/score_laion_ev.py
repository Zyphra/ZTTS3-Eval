#!/usr/bin/env python3
"""LAION's encoder-only Whisper-Base emotion / voice model on the dialogue
families' audio: 192 scalar scores per clip (40 Empathic Insight emotion
intensities, 57 VoiceNet delivery and voice dimensions, Empathic Insight extras
such as arousal, valence and warm-vs-cold, quality scores), stored as the
model's display z-scores.

    python scripts/score/score_laion_ev.py --decode results/*/multidialog_*/en
    python scripts/score/score_laion_ev.py --human data/multidialog_clean/en
    python scripts/score/score_laion_ev.py --context data/multidialog_clean/en

Model: laion/whisper-tiny-base-emotion-voice-burst (CC BY 4.0), the `base`
checkpoint, pinned by revision, run through the release's own
`fast_inference.FastWhisperSession`: log-mel on the GPU, bf16 autocast,
batches of similar-length clips with attention masks (the release checks this
path against its reference; raw scores differ by at most 0.014). Each raw
score is `head × training_std + training_mean`; the stored value is the display
z-score `(raw − training median) / training std`, null where the release gives
no reference. The z-scores are what make dimensions with different teacher
scales comparable in a distance.

Modes and files are `utils/dialogue_scoring.py`'s with stem `laion`
(`laion_scores.jsonl`, `human_laion_scores.jsonl`, `context_laion_scores.jsonl`);
each row carries `z`: {score name: z}. Audio is downmixed, resampled to 16 kHz
and capped at 30 s; a clip under the model's 0.1 s minimum fails on its own.
`scripts/analysis/analyze_dialogue_context.py` reads the outputs. The speaker vectors
and burst frames the model also produces are not stored.
"""
import argparse
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.dialogue_scoring import add_mode_args, run  # noqa: E402

MODEL_ID = "laion/whisper-tiny-base-emotion-voice-burst"
REVISION = "e4e20c29eb3f989fc0772e7c6b76dbb8860b0d67"
CHECKPOINT = "base"


def build_model(device):
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=[
        f"{CHECKPOINT}/*", "model.py", "inference.py", "fast_inference.py",
        "training_normalization.json", "display_normalization.json"]))
    sys.path.insert(0, str(root))
    from fast_inference import FastWhisperSession   # the release's batched path

    session = FastWhisperSession(root / CHECKPOINT, device=device)
    names = session.names

    def score_batch(waves):
        return [{"z": dict(zip(names, p["scores_z"]))} for p in session.predict_waves(waves)]
    return score_batch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_mode_args(ap, batch_size=32)
    return run(ap.parse_args(), "laion", build_model)


if __name__ == "__main__":
    sys.exit(main())
