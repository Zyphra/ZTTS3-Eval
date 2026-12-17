#!/usr/bin/env python3
"""Repetition count by likelihood contrast: a second channel for the `repetition` families.

    ~/.venvs/omnivoice/bin/python scripts/score/score_repetition_contrast.py \\
        --data data/repetition_clean/en --decode results/<sys>/repetition_clean/en [--overwrite]

score_repetition.py counts the unit in the ASR transcript. A recogniser can get that count
wrong in both directions: it collapses spoken repeats (fluid wrote "tap tap" for three audible
taps) and hyphenation merges units ("tap-top"). This channel does not read a transcript. For
every `exact_count` item it re-writes the TTS input text with the unit repeated k times,
k = max(1, n-2) .. n+2 (plus the transcript's count when it lies outside that range), and scores
each variant teacher-forced under Qwen3-ASR-1.7B: log p(text_k | audio), audio-conditioned,
not PMI (the text prior dislikes repetition and biases the count down). The heard count is
the argmax; `margin` is its lead over the runner-up, in nats.

Validated 2026-12-06 (scripts/analysis/pmi_families_build.py, pmi_pairs_score.py): on 20 grader
fails, the contrast count matched the transcript count 14 times; of the 6 disagreements, 5 were
transcripts that under-counted (the units are visible on the spectrogram) and 1 a real
under-count that the contrast got right. Qwen margins on those were 16-22 nats.

Writes, next to the wavs:
  repetition_contrast.jsonl  {uttid, target_count, transcript_count, contrast_count, margin,
                              lp: {k: log p}, ok_contrast, disagree} per exact_count item
  repetition_contrast.txt    avg <exact rate by contrast>, #N_SCORED, #N_EXPECTED,
                             #AGREE <share where contrast == transcript count>,
                             #DISAGREE_CONFIDENT <n with disagreement and margin >= --margin>

Items whose run of units is not found verbatim in the text are skipped (counted in #N_SKIPPED).
The transcript count is read from repetition.jsonl (score_repetition.py) when present.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.atomic import write_text_atomic as write_text  # noqa: E402

SEPS = (" ", ", ", ". ", "... ", " - ", "-")


def count_variants(text, unit, n, extra=()):
    """{k: text with the run of n units re-written to k units}, or {} if the run is not found."""
    ks = set(range(max(1, n - 2), n + 3)) | {k for k in extra if 1 <= k <= n + 6}
    for sep in SEPS:
        run = sep.join([unit] * n)
        m = re.search(r"(?<![\w-])" + re.escape(run) + r"(?![\w-])", text)
        if m:
            return {k: text[:m.start()] + sep.join([unit] * k) + text[m.end():] for k in sorted(ks)}
    return {}


class Scorer:
    M = "Qwen/Qwen3-ASR-1.7B-hf"

    def __init__(self, dev="cuda"):
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        self.dev = dev
        self.proc = AutoProcessor.from_pretrained(self.M)
        # float32: bf16 batched scores move by tenths of a nat, enough to flip close counts.
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(self.M, dtype=torch.float32).to(dev).eval()
        self.tok = self.proc.tokenizer
        self.sr = self.proc.feature_extractor.sampling_rate

    def load(self, path):
        a, sr = sf.read(path, dtype="float32", always_2d=True)
        a = a.mean(1)
        if sr != self.sr:
            import librosa
            a = librosa.resample(a, orig_sr=sr, target_sr=self.sr)
        return a

    @torch.inference_mode()
    def logprobs(self, audio, texts):
        """log p(text | audio) summed over the text's tokens, for each text (one batch)."""
        inp = self.proc.apply_transcription_request(audio, language="English", return_tensors="pt").to(self.dev)
        P = inp["input_ids"].shape[1]
        toks = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        L = max(len(t) for t in toks)
        B = len(texts)
        ids = torch.full((B, P + L), self.tok.pad_token_id or 0, dtype=torch.long, device=self.dev)
        att = torch.zeros((B, P + L), dtype=torch.long, device=self.dev)
        for i, t in enumerate(toks):
            ids[i, :P] = inp["input_ids"][0]
            ids[i, P:P + len(t)] = torch.tensor(t, device=self.dev)
            att[i, :P + len(t)] = 1
        feats = inp["input_features"].to(self.model.dtype).expand(B, *inp["input_features"].shape[1:])
        fmask = inp["input_features_mask"].expand(B, *inp["input_features_mask"].shape[1:])
        logits = self.model(input_ids=ids, attention_mask=att, input_features=feats,
                            input_features_mask=fmask).logits.float()
        lp = torch.log_softmax(logits[:, P - 1:-1], -1)
        out = []
        for i, t in enumerate(toks):
            tt = torch.tensor(t, device=self.dev)
            out.append(float(lp[i, :len(t)].gather(1, tt[:, None]).sum()))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--margin", type=float, default=5.0, help="nats; a disagreement below it is not flagged")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--scorer", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    data, dec = Path(args.data), Path(args.decode)
    out_j, out_t = dec / "repetition_contrast.jsonl", dec / "repetition_contrast.txt"
    if out_t.exists() and not args.overwrite:
        print(f"[rep-contrast] {dec}: done (use --overwrite)")
        return 0
    items = [it for it in json.loads((data / "provenance.json").read_text())["items"]
             if it.get("subtype") == "exact_count"]
    heard = {}
    if (dec / "repetition.jsonl").exists():
        for line in open(dec / "repetition.jsonl", encoding="utf-8"):
            r = json.loads(line)
            heard[r["uttid"]] = r.get("heard_count")
    sc = Scorer()
    rows, skipped = [], 0
    for it in items:
        wav = dec / "wavs" / f"{it['uttid']}.wav"
        n = int(it["target_count"])
        tc = heard.get(it["uttid"])
        var = count_variants(it["text"], it["target_unit"], n, extra=(tc,) if tc else ())
        if not wav.exists() or not var:
            skipped += 1
            continue
        ks = list(var)
        lps = sc.logprobs(sc.load(str(wav)), [var[k] for k in ks])
        order = np.argsort(lps)[::-1]
        best = ks[order[0]]
        margin = lps[order[0]] - lps[order[1]] if len(ks) > 1 else float("inf")
        rows.append(dict(uttid=it["uttid"], target_unit=it["target_unit"], target_count=n,
                         transcript_count=tc, contrast_count=best, margin=round(margin, 3),
                         lp={str(k): round(v, 3) for k, v in zip(ks, lps)},
                         ok_contrast=best == n,
                         disagree=(tc is not None and tc != best)))
    write_text(out_j, "".join(json.dumps(r) + "\n" for r in rows))
    n_ok = sum(r["ok_contrast"] for r in rows)
    with_t = [r for r in rows if r["transcript_count"] is not None]
    agree = sum(not r["disagree"] for r in with_t)
    conf = sum(r["disagree"] and r["margin"] >= args.margin for r in rows)
    write_text(out_t, (f"avg {n_ok / max(len(rows), 1):.4f}\n#N_SCORED: {len(rows)}\n#N_EXPECTED: {len(items)}\n"
                       f"#N_SKIPPED: {skipped}\n#AGREE: {agree / max(len(with_t), 1):.4f} {agree}/{len(with_t)}\n"
                       f"#DISAGREE_CONFIDENT: {conf} (margin >= {args.margin:g} nats)\n"
                       f"#SCORER: {Scorer.M} teacher-forced log p(text_k|audio), k = n-2..n+2\n"))
    print(f"[rep-contrast] {dec}: exact {n_ok}/{len(rows)}, agree {agree}/{len(with_t)}, "
          f"confident disagreements {conf}, skipped {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
