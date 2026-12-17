"""Count quanta: say a repeated word exactly N times, and say every clause of an N-clause list.

The written text holds N comma-separated repeats (or N clauses); the correct rendering says all N, the foil N-1
(the last repeat or clause dropped), so the margin asks whether the model expects the N-th repeat. One quantum per
N, from 4 (every system reads it) to 12 (Zonos3-final read 6-11 repeats exactly 16-46% of the time on
repetition_hard_clean, 2026-12-08), and one for lists. Stems and clauses are repetition_hard's
(`scripts/prep/suite_family_items.py`), each in its own carrier and in one shared generic carrier.
"""
from __future__ import annotations

import random

from scripts.prep.quanta import Quantum
from scripts.prep.suite_family_items import (_EXACT_COUNT_SPECS, _HARD_EXACT_SPECS, _HARD_NEAR_LOOP,
                                             _HARD_ORDINALS)

COUNT_NS = (4, 6, 8, 10, 12)
#: One more carrier for every stem: the stem's own carrier plus this one gives 100 candidates per N.
GENERIC_CARRIER = "She repeated {} into the microphone."
LIST_NS = (5, 6, 7)


def _repeats(stem: str, n: int) -> str:
    return ", ".join([stem] * n)


def _make_count(n: int):
    def make(rng: random.Random, k: int) -> list[dict]:
        specs = [(stem, tmpl) for stem, tmpl in _EXACT_COUNT_SPECS + _HARD_EXACT_SPECS]
        specs += [(stem, GENERIC_CARRIER) for stem, _ in _EXACT_COUNT_SPECS + _HARD_EXACT_SPECS]
        rng.shuffle(specs)
        items = []
        for i, (stem, tmpl) in enumerate(specs[:k]):
            text = tmpl.format(_repeats(stem, n))
            items.append({"uid": f"count.n{n}_{i:03d}", "text": text, "correct_spoken": text,
                          "foil_spoken": tmpl.format(_repeats(stem, n - 1)), "unit": stem,
                          "n_correct": n, "n_foil": n - 1, "contrast": f"{stem} x{n} -> x{n - 1}"})
        return items
    return make


def _clauses(verb: str, noun: str, n: int) -> str:
    cl = [f"{verb} the {o} {noun}" for o in _HARD_ORDINALS[:n]]
    text = ", ".join(cl[:-1]) + ", and " + cl[-1] + "."
    return text[0].upper() + text[1:]


def _make_list(rng: random.Random, k: int) -> list[dict]:
    specs = [(verb, noun, n) for verb, noun in _HARD_NEAR_LOOP for n in LIST_NS]
    rng.shuffle(specs)
    items = []
    for i, (verb, noun, n) in enumerate(specs[:k]):
        text = _clauses(verb, noun, n)
        items.append({"uid": f"count.list_{i:03d}", "text": text, "correct_spoken": text,
                      "foil_spoken": _clauses(verb, noun, n - 1), "unit": noun,
                      "n_correct": n, "n_foil": n - 1, "contrast": f"{verb} the ... {noun} x{n} -> x{n - 1}"})
    return items


QUANTA: tuple[Quantum, ...] = tuple(
    Quantum(id=f"count.n{n}", family="counts", title=f"{n} repeats",
            skill=f"say a comma-separated repeated word exactly {n} times", make=_make_count(n), check="count",
            freq_regex=rf"\b(\w+)(?:,? \1){{{n - 1}}}\b")
    for n in COUNT_NS
) + (
    Quantum(id="count.list", family="counts", title="List clauses",
            skill="say every clause of a 5-7 clause ordinal list", make=_make_list, check="count",
            freq_regex=r"\bthe (?:first|second|third) \w+, \w+ the (?:second|third|fourth) \w+"),
)
