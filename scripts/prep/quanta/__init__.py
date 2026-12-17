"""Quanta probe catalog: one narrow skill ("quantum") per probe set, so its acquisition across training shows as
its own curve instead of being averaged into a broad metric (the quantization model of neural scaling: capability
is a sum of discrete skills, each learned fairly abruptly, roughly in order of how often training data uses it).

Every quantum is a set of teacher-forced minimal pairs: one written text the TTS model reads, rendered by Kokoro
once correctly and once with one specific error (`scripts/prep/build_quanta_probes.py`, `utils/kokoro_pairs.py`),
scored by `scripts/score/score_likelihood.py --mode minimal_pairs` (target-span NLL margin, no sampling).

A family module (`numbers`, `abbreviations`, `pronunciation`, `counts`) defines `QUANTA: tuple[Quantum, ...]`;
`scripts/prep/quanta_catalog.py` collects them. `Quantum.make(rng, k)` returns up to `k` distinct items
(deterministic for a seeded `rng`); the builder asks for `Quantum.candidates`, renders them in order and keeps the
first `n` that pass the gates, so `candidates` > `n` absorbs drops. Item fields by `Quantum.check`:

  asr    spoken pairs: `text` (written sentence), `correct_spoken` / `foil_spoken` (the whole sentence as Kokoro
         reads it: same carrier, target read correctly / wrongly), `correct_target` / `foil_target` (the spoken
         target phrase of each; the content gate requires each in Parakeet's spoken-form transcript of its own
         rendering and, when not a sub-phrase of the other, absent from the other's).
  phone  phoneme-override pairs: `text`, `span` ([start, end) characters of the target in `text`), `word`
         (= text[span]), `correct_ipa`, `foil_ipa`, `accepted_ipa` (correct first, then accepted variants; the
         foil is none of them), optional `stress_nucleus` (vowel index of the primary stress, misaki convention).
         The content gate is `score_irregular`'s forced choice on both renderings (`canonical` / `foil`).
  count  repeat pairs: `text` (N repeats written), `correct_spoken` (N), `foil_spoken` (N-1), `unit`,
         `n_correct`, `n_foil`; the gate counts `unit` in Parakeet's transcript of each rendering.

Every item also carries `uid` (unique within its quantum), `contrast` (short human-readable description) and,
optionally, `band` (frequency band of a pronunciation ladder: `common` / `mid` / `rare`) and `value` (the source
value, for numbers). IPA uses the `IRREGULAR_BANK` inventory plus ð (`scripts/prep/suite_family_items.py`).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

FAMILIES = ("numbers", "abbreviations", "pronunciation", "counts")
CHECKS = ("asr", "phone", "count")
BANDS = ("common", "mid", "rare")


@dataclass(frozen=True)
class Quantum:
    id: str                                        # "<family prefix>.<name>", e.g. "num.millions"
    family: str                                    # one of FAMILIES
    title: str                                     # short label for tables and plots
    skill: str                                     # one sentence: the single rule this set tests
    make: Callable[[random.Random, int], list[dict]]
    check: str                                     # one of CHECKS
    freq_regex: str                                # written-form pattern counted in training text (extract_quanta_freq)
    n: int = 60                                    # pairs kept per quantum
    candidates: int = 84                           # items the builder asks of `make`: n plus a margin for gate drops


def place(template: str, target: str) -> tuple[str, list[int]]:
    """`template` with its one `{}` replaced by `target`, and the target's [start, end) character span."""
    if template.count("{}") != 1:
        raise ValueError(f"carrier needs exactly one slot: {template!r}")
    a = template.index("{}")
    return template.replace("{}", target), [a, a + len(target)]
