"""The default long-form harness: sentence-wise synthesis, stitched.

Single source of the long-form split. Live consumers: the oration generation
harness (scripts/gen/generate_longform_harness.py) and the set builder
(scripts/prep/build_eval_sets.py, `split_sentences` / `SENTENCE_FINAL`). The retired
protocol-v2 §5.1 runner imported it from here too, which is why the version string
keeps its §5.1 name: the splitter's behaviour is unchanged since that release.

Most SUTs are raw models, not products. Measuring one vendor's long-form
implementation against another vendor's absence of one is not a system
comparison, so this module supplies the simplest thing a competent integrator
would build, identically for every SUT: split the text into sentences,
synthesize each one on its own, concatenate with a fixed pause.

It deliberately does **not** carry context across requests — no teacher
forcing, no acoustic prefix, no rolling window. That is what makes it a
baseline rather than a competitor to a vendor's long-form path: every SUT gets
the same, minimal treatment, and the §5.1 curves then read the model.

What the harness is expected to cost, and why the curves can see it:

* every join is a cut between two independent generations, so
  `boundary_df0_st` and `boundary_dlufs_db` measure exactly the seam this
  design creates;
* prosody is sentence-local — no paragraph contour — which `rate_drift_pct`
  and `f0_range_st` carry;
* nothing ties sentence *n* to sentence 1, so speaker drift across a chapter
  shows up in the self-referenced `sim_self`.

A harness that scored well on those curves by construction would be measuring
itself. This one cannot: it has no mechanism for continuity at all.
"""
from __future__ import annotations

import re

HARNESS_VERSION = "longform51-harness-sentence-v1"


#: Sentence enders. ASCII enders need following whitespace to count (so "Dr." or
#: "3.5" do not split); CJK enders usually carry no trailing space and count on
#: their own.
_ASCII_END = ".!?…"
_CJK_END = "。！？"
#: Closing marks that belong to the sentence they close, not to the next one.
_CLOSERS = "\"'”’)]》」』"
#: Fallback break points for a sentence longer than the per-request cap, in
#: descending preference: clause punctuation, then any whitespace.
_CLAUSE = re.compile(r'(?<=[;:,；：、，])')
#: A period after one of these, or after a single letter, is an abbreviation or
#: an initial rather than a sentence end. Splitting there would hand the SUT
#: "Dr." as its own request and open a seam inside a noun phrase - a harness
#: defect the curves would read as the model's boundary behaviour.
_ABBREV = frozenset("""mr mrs ms dr prof st sr jr rev hon gen col sgt lt capt
                       inc ltd co corp dept est fig no vol pp ed eds al etc
                       vs approx dept univ mt ft ave blvd rd apt""".split())
#: What a long-form item is allowed to end on (the set builder's verifier).
SENTENCE_FINAL = _ASCII_END + _CJK_END


def _is_abbreviation(text: str, dot: int) -> bool:
    """True if the period at `dot` ends a known abbreviation or an initial."""
    start = dot
    while start and (text[start - 1].isalpha() or text[start - 1] == "."):
        start -= 1
    word = text[start:dot]
    if not word:
        return False
    # "J. R. R. Tolkien": a single letter is an initial, never a sentence.
    return len(word) == 1 and word.isalpha() or word.lower().strip(".") in _ABBREV


def split_sentences(text: str, lang: str = "en") -> list[str]:
    """Sentences in reading order, whitespace-normalized, no empties.

    Cuts are made by index and never consume a character: closing quotes and
    brackets stay with the sentence they close, so concatenating the result
    reproduces the input up to whitespace. A splitter that ate its separators
    would delete punctuation the SUT is supposed to read.
    """
    out, start, i, n = [], 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "." and _is_abbreviation(text, i):
            i += 1
            continue
        if ch in _ASCII_END or ch in _CJK_END:
            j = i + 1
            while j < n and text[j] in _CLOSERS:
                j += 1
            follows_space = j >= n or text[j].isspace()
            if ch in _CJK_END or follows_space:
                piece = text[start:j].strip()
                if piece:
                    out.append(re.sub(r"\s+", " ", piece))
                start = j
                i = j
                continue
        i += 1
    tail = text[start:].strip()
    if tail:
        out.append(re.sub(r"\s+", " ", tail))
    return out


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Break one over-long sentence at clause punctuation, then whitespace.

    A sentence longer than the cap is split rather than dropped: a request the
    SUT refuses would otherwise leave a silent hole in the stitched audio, which
    the curves would read as the model deleting text.
    """
    out, current = [], ""
    for piece in _CLAUSE.split(sentence):
        if current and len(current) + len(piece) > max_chars:
            out.append(current.strip())
            current = piece
        else:
            current += piece
    if current.strip():
        out.append(current.strip())
    final = []
    for part in out:
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            final.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            final.append(part)
    return final


def plan(text: str, lang: str = "en", max_chars: int = 400) -> list[str]:
    """The request list for one item: every unit the harness will synthesize.

    Concatenating the plan reproduces the item's text up to whitespace, so no
    content is added or lost by the split itself.
    """
    units = []
    for sentence in split_sentences(text, lang):
        units.extend(_split_long(sentence, max_chars) if len(sentence) > max_chars
                     else [sentence])
    return units


def spec(max_chars: int, pause_ms: int, seed: int, lang: str) -> dict:
    """The harness identity bound into every recording it produces.

    Every field here is hashed into the audio cache identity, **including the
    note**: editing any of it invalidates existing recordings instead of
    rebinding them to different text handling. Reword nothing without bumping
    `HARNESS_VERSION` and regenerating, which is the intended cost - the split
    and the pause are what the SUT was actually asked to do.
    """
    return {"harness_version": HARNESS_VERSION, "mode": "sentence",
            "max_chars": max_chars, "pause_ms": pause_ms, "seed": seed, "lang": lang,
            "carries_context": False,
            "note": ("each unit is synthesized independently and concatenated with a fixed "
                     "pause; no context, prefix or state crosses a request")}


def stitch(pieces, sr: int, pause_ms: int):
    """Concatenate unit waveforms in plan order with a fixed silent pause.

    Returns ``(wave, starts)``: the float32 mono recording and the sample offset
    at which each unit begins. The pause is ``round(sr * pause_ms / 1000)``
    samples of digital silence between consecutive units only - none before the
    first or after the last - so the joins are the harness's and nothing else.
    """
    import numpy as np  # local: the splitter above stays stdlib-only

    gap = np.zeros(int(round(sr * pause_ms / 1000.0)), dtype=np.float32)
    out, starts, pos = [], [], 0
    for index, piece in enumerate(pieces):
        piece = np.asarray(piece, dtype=np.float32)
        if piece.ndim != 1:
            raise ValueError(f"unit {index}: expected mono audio, got shape {piece.shape}")
        if out:
            out.append(gap)
            pos += gap.size
        starts.append(pos)
        out.append(piece)
        pos += piece.size
    wave = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    return wave, starts
