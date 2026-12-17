"""LACI study helper: count skip / hallucination spans in a WER alignment (scripts/analysis/laci_report.py).

LACI itself (detector, ACI centre, the per-request rollback driver) lives in the ZONOS3 runtime,
zonos2.tts.laci in the bingua2-z3m-laci worktree; scripts/gen/generate_zonos3_inproc.py --laci and the server's laci=true both run
it inside the scheduler.

IMPORT RULE: stdlib only at import time (the report runs in the eval venv); jiwer is imported inside failure_spans.
"""
import math

SKIP_MIN_WORDS = 10
HALLUC_MIN_WORDS = 20
#: Character-tokenized languages (utils.text_norm.CHAR_LANGS) are counted in characters, ~1.5 per spoken word, so
#: the word thresholds are scaled by CHAR_SCALE for them.
CHAR_LANGS = ("zh", "ja", "ko", "th", "yue")
CHAR_SCALE = 1.5


def failure_spans(ref, hyp, lang="en"):
    """(n_skips, n_hallucinations) from the token alignment of ref against hyp.

    A skip is a maximal run of consecutive `delete` chunks covering >= the skip
    threshold of reference tokens; a hallucination is a maximal run of
    consecutive `substitute`/`insert` chunks covering >= the hallucination
    threshold of hypothesis tokens. An `equal` chunk (or a chunk of the other
    family) ends a run. Tokens are words, or characters for CHAR_LANGS (the
    strings come from utils.text_norm.prepare), with the thresholds scaled
    CHAR_SCALE x for characters.
    """
    import jiwer

    scale = CHAR_SCALE if lang in CHAR_LANGS else 1.0
    skip_min, halluc_min = math.ceil(SKIP_MIN_WORDS * scale), math.ceil(HALLUC_MIN_WORDS * scale)
    n_ref, n_hyp = len(ref.split()), len(hyp.split())
    if n_ref == 0:  # jiwer rejects an empty reference: everything is inserted
        return 0, int(n_hyp >= halluc_min)
    chunks = jiwer.process_words(ref, hyp).alignments[0]

    skips = halluc = 0
    del_run = hal_run = 0
    for c in chunks:
        if c.type == "delete":
            del_run += c.ref_end_idx - c.ref_start_idx
        else:
            skips += del_run >= skip_min
            del_run = 0
        if c.type in ("substitute", "insert"):
            hal_run += c.hyp_end_idx - c.hyp_start_idx
        else:
            halluc += hal_run >= halluc_min
            hal_run = 0
    skips += del_run >= skip_min
    halluc += hal_run >= halluc_min
    return int(skips), int(halluc)
