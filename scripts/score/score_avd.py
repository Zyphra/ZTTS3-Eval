#!/usr/bin/env python3
"""Arousal / dominance / valence of the dialogue families' audio, with audEERING's
dimensional speech-emotion model (wav2vec2-large-robust, 12 layers, fine-tuned
on MSP-Podcast; outputs roughly 0..1 per dimension).

    python scripts/score/score_avd.py --decode results/<sys>/<set>/en --data data/<set>/en
    python scripts/score/score_avd.py --human data/multidialog_clean/en
    python scripts/score/score_avd.py --context data/multidialog_clean/en

Where emotion2vec+ (scripts/score/score_emotion.py) gives a nine-class posterior that
small shifts in tone stay measurable. Modes and files are
`utils/dialogue_scoring.py`'s with stem `avd` (`avd_scores.jsonl`,
`human_avd_scores.jsonl`, `context_avd_scores.jsonl`); each row carries
`arousal`, `dominance`, `valence`. Audio is downmixed, resampled to 16 kHz and
capped at 30 s (as emotion2vec+ is). Clips are run one at a time: the model
mean-pools every frame, so padding a batch would change its output. The model
is research-only (CC BY-NC-SA 4.0) and is pinned by revision;
`scripts/analysis/analyze_dialogue_context.py` reads the outputs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.dialogue_scoring import add_mode_args, run  # noqa: E402

MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
DIMS = ("arousal", "dominance", "valence")      # the model's output order


def build_model(device):
    """The model card's regression head over `Wav2Vec2Model`, and its feature
    extractor (zero-mean, unit-variance normalisation)."""
    import torch
    from torch import nn
    from transformers import Wav2Vec2FeatureExtractor
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Model, Wav2Vec2PreTrainedModel)

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.post_init()

        def forward(self, input_values):
            return self.classifier(self.wav2vec2(input_values)[0].mean(dim=1))

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID, revision=REVISION)
    model, info = EmotionModel.from_pretrained(MODEL_ID, revision=REVISION,
                                               output_loading_info=True)
    if info["missing_keys"]:
        raise SystemExit(f"error: {MODEL_ID} left weights uninitialized: "
                         f"{info['missing_keys'][:5]}")
    model = model.to(device).eval()

    def score_batch(waves):
        out = []
        for wave in waves:
            x = extractor(wave, sampling_rate=16000)["input_values"][0]
            with torch.inference_mode():
                y = model(torch.from_numpy(np.asarray(x, np.float32))[None].to(device))
            out.append(dict(zip(DIMS, (float(v) for v in y[0].cpu()))))
        return out
    return score_batch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_mode_args(ap)
    return run(ap.parse_args(), "avd", build_model)


if __name__ == "__main__":
    sys.exit(main())
