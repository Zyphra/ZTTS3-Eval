"""Audit flags: per-clip evidence that a SCORE may be the instrument's error, not the system's.

    flags(decode_dir, lang) -> {uttid: [{"flag", "source", "detail"}]}

utils/failures.py names clips the GENERATION failed (missing, runaway, ...). This module is
its counterpart for the MEASUREMENT: clips where an independent signal says the recogniser
or a grader may have mis-read audio that is fine. Flags never change a score. They are read
from artefacts the scorers already wrote, so building them needs no GPU, and a flag whose
source file is absent is simply not raised.

    edge_pad            info   the WER transcript came from silence-padded audio (run_wer.py
                               EDGE_PAD fallback; the unpadded transcript was a dropout)
    asr_dropout         audit  the transcript has < 1/2 of the reference tokens and >= 80% of
                               what it has are reference tokens (or it is empty), and the
                               audio is long enough to hold the whole reference (>= 0.7 of
                               the human-rate duration, generation_report.json): a clean
                               truncation of full-length audio, the recogniser's failure
                               shape -- not garble (character bigrams for zh/ja/ko/th/yue),
                               not a TTS that stopped early, not a runaway. Not
                               raised on imputed rows (those are generation failures), nor
                               on a generated leaf without a generation report.
    repetition_count    audit  the likelihood count (score_repetition_contrast.py) is HIGHER
                               than the transcript count, by a margin >= REP_MARGIN nats (the
                               transcript collapsed repeats; the reverse direction is the
                               likelihood's own under-count bias on long runs, not flagged)
    stutter             audit  the audio supports the reference with a 1-3 word (zh: 1-6 character)
                               span said twice: Qwen3-ASR or verbatim-prompted Whisper standout
                               above the 97.5th percentile of the human clean recordings
                               (scripts/score/score_stutter.py, assets/audit/stutter_thresholds.json),
                               and the WER transcript does not already hold the doubled span -- a
                               repeat WER did not count. en de zh only.

`severity` "info" records a correction already applied; "audit" asks for a look. The
evidence behind every rule: docs/audit_flags.md.

    python -m utils.audit_flags results/<sys>/<set>/<lang>    # print the flags of a leaf
"""
import json
import os
import sys
from collections import Counter

from utils.per_uid import parse_wer
from utils.text_norm import CHAR_LANGS

DROPOUT_SHARE = 0.5   # transcript tokens / reference tokens below this ...
DROPOUT_PREC = 0.8    # ... and this share of them reference tokens
DROPOUT_DUR = 0.7     # ... and audio at least this share of what the text needs (human rate)
DROPOUT_MAX_S = 60.0  # ... and no longer than this (a length-cap generation is not a dropout;
                      # utils/runaway.py misses some: its Malayalam human rate expects ~150 s
                      # for 28 words, so 164 s cap-length clips pass as normal)
REP_MARGIN = 5.0      # nats

SEVERITY = {"edge_pad": "info", "asr_dropout": "audit", "repetition_count": "audit", "stutter": "audit"}
STUTTER_THRESHOLDS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "assets", "audit", "stutter_thresholds.json")


def _base(lang):
    from utils.text_norm import base_lang
    return base_lang(lang)


def _bigrams(toks):
    return [a + b for a, b in zip(toks, toks[1:])]


def _tokens(text, lang):
    from utils.text_norm import base_lang, prepare
    return prepare(text or "", base_lang(lang)).split()


def _wer_flags(decode_dir, lang, out):
    raw = os.path.join(decode_dir, "wav_res_ref_text.wer.raw")
    if not os.path.isfile(raw):
        return
    meta = {}
    try:
        with open(raw + ".meta", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        pass
    for u, rec in ((meta.get("edge_pad") or {}).get("items") or {}).items():
        out.setdefault(u, []).append(dict(flag="edge_pad", source="wav_res_ref_text.wer.raw.meta",
                                          detail=f"{rec['n_unpadded']} -> {rec['n_padded']} of {rec['n_ref']} tokens"))
    try:
        with open(os.path.join(decode_dir, "generation_report.json"), encoding="utf-8") as f:
            lengths = json.load(f).get("items") or {}
    except (OSError, ValueError):
        lengths = {}
    # GT leaves hold the human recordings themselves: their audio always holds the text.
    char = _base(lang) in CHAR_LANGS
    human = os.path.basename(os.path.dirname(os.path.normpath(decode_dir))).startswith("gt_")
    for u, r in parse_wer(raw).items():
        ln = lengths.get(u) or {}
        if not human and (not ln.get("expected_s") or ln.get("duration_s", 0) < DROPOUT_DUR * ln["expected_s"]
                          or ln.get("runaway") or ln.get("truncated_at_cap")
                          or ln.get("duration_s", 0) > DROPOUT_MAX_S):
            continue
        hyp = r.get("hyp_text") or ""
        if hyp.startswith("<UNSCOREABLE"):
            continue
        ref, h = _tokens(r.get("ref_text"), lang), _tokens(hyp, lang)
        if not ref or len(h) >= DROPOUT_SHARE * len(ref):
            continue
        if char and h:  # single characters recur in any text of the script: compare bigrams
            ref, h = _bigrams(ref), _bigrams(h) or h
        rc = Counter(ref)
        prec = sum(min(c, rc[t]) for t, c in Counter(h).items()) / len(h) if h else 1.0
        if prec >= DROPOUT_PREC:
            out.setdefault(u, []).append(dict(flag="asr_dropout", source="wav_res_ref_text.wer.raw",
                                              detail=(f"{len(h)} of {len(ref)} reference tokens, precision {prec:.2f}, "
                                                      + (f"audio {ln['duration_s']:.1f} s for {ln['expected_s']:.1f} s of text"
                                                         if ln else "human recording"))))


def _repetition_flags(decode_dir, out):
    p = os.path.join(decode_dir, "repetition_contrast.jsonl")
    if not os.path.isfile(p):
        return
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            # Only the transcript-collapsed direction: the likelihood under-counts long fast runs
            # (Kokoro, whose text is the truth: 96% exact at 6 repeats, 66% at 11, nearly all -1;
            # 0 of 11 confident "likelihood fewer" disagreements right, 3 of 4 "likelihood more").
            if (r.get("disagree") and r.get("margin", 0) >= REP_MARGIN
                    and r.get("contrast_count", 0) > r.get("transcript_count", 0)):
                out.setdefault(r["uttid"], []).append(dict(
                    flag="repetition_count", source="repetition_contrast.jsonl",
                    detail=(f"transcript {r['transcript_count']}, likelihood {r['contrast_count']} "
                            f"(target {r['target_count']}, margin {r['margin']:.1f} nats)")))


def _stutter_flags(decode_dir, lang, out):
    p = os.path.join(decode_dir, "stutter.jsonl")
    if not os.path.isfile(p):
        return
    try:
        with open(STUTTER_THRESHOLDS, encoding="utf-8") as f:
            thr = json.load(f).get(_base(lang))
    except (OSError, ValueError):
        thr = None
    if not thr:
        return
    raw = os.path.join(decode_dir, "wav_res_ref_text.wer.raw")
    hyps = {u: r.get("hyp_text") or "" for u, r in parse_wer(raw).items()} if os.path.isfile(raw) else {}
    char = _base(lang) in CHAR_LANGS
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            q, w = r.get("q_stand"), r.get("w_stand")
            hits = [(name, s, t, span) for name, s, t, span in
                    (("Qwen3", q, thr["q"], r.get("q_span")), ("Whisper", w, thr["w"], r.get("w_span")))
                    if s is not None and s > t]
            if not hits:
                continue
            hyp = _tokens(hyps.get(r["uttid"]), lang)
            hyp_s = "".join(hyp) if char else " " + " ".join(hyp) + " "
            span = hits[0][3] or ""
            doubled = (span + span) if char else f" {span} {span} "
            if span and doubled in hyp_s:
                continue  # the transcript already has the repeat: WER counted it
            out.setdefault(r["uttid"], []).append(dict(
                flag="stutter", source="stutter.jsonl",
                detail="; ".join(f"{n} {s:.1f} > {t:.1f} '{sp}'" for n, s, t, sp in hits)))


def flags(decode_dir, lang=None):
    """{uttid: [flag records]} for one leaf; `lang` defaults to the leaf's directory name."""
    lang = lang or os.path.basename(os.path.normpath(decode_dir))
    out = {}
    _wer_flags(decode_dir, lang, out)
    _repetition_flags(decode_dir, out)
    _stutter_flags(decode_dir, lang, out)
    for recs in out.values():
        for r in recs:
            r["severity"] = SEVERITY[r["flag"]]
    return out


def summary(fl, n):
    """{flag: count} plus the share of the leaf's n clips with any `audit` flag."""
    c = Counter(r["flag"] for recs in fl.values() for r in recs)
    audit = sum(any(r["severity"] == "audit" for r in recs) for recs in fl.values())
    return dict(c, audit_pct=100.0 * audit / max(n, 1))


if __name__ == "__main__":
    for leaf in sys.argv[1:]:
        for u, recs in sorted(flags(leaf).items()):
            for r in recs:
                print(f"{leaf}\t{u}\t{r['flag']}\t{r['severity']}\t{r['detail']}")
