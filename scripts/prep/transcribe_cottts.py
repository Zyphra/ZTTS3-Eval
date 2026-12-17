#!/usr/bin/env python3
"""Transcribe the history and reference audio of the CoT-TTS English
evaluation split (`vendor/cottts/`, scripts/prep/acquire_cottts.py), which the
dataset releases without transcripts. The `cottts` family needs them: the
models take every context turn and the voice prompt with its text.

    ~/.venvs/ttsds/bin/python scripts/prep/transcribe_cottts.py

openai-whisper large-v3, English, greedy (temperature 0), on GPU. Writes
`vendor/cottts/transcripts.jsonl`, one row per case:
{case_id, history_text, reference_text, history_words: [[start, end, word], ...]}.
The word timestamps let the builder cut the history's final seconds as the
"previous turn" the tone-following analysis measures against. Resumable: cases
already in the file are kept.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
ROOT = REPO / "vendor" / "cottts" / "eval-dataset"
OUT = REPO / "vendor" / "cottts" / "transcripts.jsonl"
MODEL = "large-v3"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import whisper
    cases = [json.loads(line) for line in open(ROOT / "metadata.jsonl", encoding="utf-8")
             if line.strip()]
    cases = [c for c in cases if c["lang"] == "en"]
    done = {}
    if OUT.is_file():
        done = {r["case_id"]: r for r in map(json.loads, open(OUT, encoding="utf-8"))}
    model = whisper.load_model(MODEL, device=args.device)
    opts = dict(language="en", temperature=0.0, condition_on_previous_text=False)
    with open(OUT, "a", encoding="utf-8") as f:
        for c in cases:
            if c["case_id"] in done:
                continue
            h = model.transcribe(str(ROOT / c["history_audio"]), word_timestamps=True, **opts)
            r = model.transcribe(str(ROOT / c["reference_audio"]), **opts)
            words = [[round(w["start"], 3), round(w["end"], 3), w["word"].strip()]
                     for seg in h["segments"] for w in seg.get("words", [])]
            f.write(json.dumps({"case_id": c["case_id"], "history_text": h["text"].strip(),
                                "reference_text": r["text"].strip(), "history_words": words},
                               ensure_ascii=False) + "\n")
            f.flush()
    n = sum(1 for _ in open(OUT, encoding="utf-8"))
    print(f"[transcribe] {OUT.relative_to(REPO)}: {n} cases")
    return 0 if n == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
