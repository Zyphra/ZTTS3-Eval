"""Generation failures, so the report can count them instead of dropping them.

    failures(data_dir, decode_dir) -> {uttid: reason}

over the uttids of `data_dir/text`; an item absent from the result did not
fail. The first reason that applies, in REASONS order:

    missing           no decode_dir/wavs/<uttid>.wav
    runaway           the audio runs far past its text (utils.runaway)
    truncated_at_cap  the generation stopped at its length cap
    empty             the ASR hypothesis is empty, `<UNSCOREABLE:...>`, or
                      absent from a scored leaf's wav_res_ref_text.wer.raw

runaway / truncated_at_cap come from decode_dir/generation_report.json, or are
computed (utils.runaway.compute) when it is absent; a leaf without length
information skips both. A leaf not scored yet (no .wer.raw) skips `empty`.

The report's rule: a failed item is wrong on a binary metric, WER_CLIP 100,
and dropped from speaker similarity and MOS (a similarity of garbage audio is
not an identity score); every table shows `fail %`.
"""
import json
import os

from utils.per_uid import parse_text, parse_wer
from utils.runaway import REPORT, compute

REASONS = ("missing", "runaway", "truncated_at_cap", "empty")


def _length_report(decode_dir, refs):
    path = os.path.join(decode_dir, REPORT)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return compute(decode_dir, refs)


def failures(data_dir, decode_dir):
    refs = parse_text(os.path.join(data_dir, "text"))
    report = _length_report(decode_dir, refs)
    lengths = report["items"] if report else {}
    wer_path = os.path.join(decode_dir, "wav_res_ref_text.wer.raw")
    if not os.path.isfile(wer_path):
        wer_path = os.path.join(decode_dir, "wav_res_ref_text.wer")
    hyps = parse_wer(wer_path) if os.path.isfile(wer_path) else None
    wav_dir = os.path.join(decode_dir, "wavs")
    # one directory listing, not a stat per item (leaves hold up to 13k wavs on
    # a network filesystem)
    have = {f[:-4] for f in os.listdir(wav_dir) if f.endswith(".wav")} \
        if os.path.isdir(wav_dir) else set()
    out = {}
    for uid in refs:
        if uid not in have:
            out[uid] = "missing"
            continue
        rec = lengths.get(uid) or {}
        if rec.get("runaway"):
            out[uid] = "runaway"
            continue
        if rec.get("truncated_at_cap"):
            out[uid] = "truncated_at_cap"
            continue
        if hyps is not None:
            hyp = (hyps.get(uid) or {}).get("hyp_text")
            if hyp is None or not hyp.strip() or hyp.startswith("<UNSCOREABLE:"):
                out[uid] = "empty"
    return out
