"""Quanta family `abbreviations`: one abbreviation-reading rule per quantum, items authored in
`assets/quanta/abbr_en.jsonl` (one row per written target + carrier: `quantum`, `target`, `carrier`, and either
the spoken `correct` / `foil` readings or `correct_ipa` / `foil_ipa` / `accepted_ipa` / `stress_nucleus`).

Check per quantum:
  phone  `abbr.initialism`, `abbr.acronym_word`: the contrast is letters-spelled vs read-as-a-word, and a
         word reading of an all-caps token has no spelling an ASR transcribes reliably ("fibby", "nasa"), so
         the target is forced with a phoneme override and graded by the forced-choice phone scorer. The letter
         reading is misaki's letter names (no initialism is in misaki's US gold lexicon as a word; each
         acronym's word reading is its gold entry, flaps resolved by spelling); the initialism foil is a
         letters-as-a-word reading (letter sounds, schwa between consonants); the acronym foil spells it. No
         initialism contains W (two common letter names), and tokens with two standard readings (SQL, GIF, GERD,
         ASAP, LED, SAT) are left out.
  asr    every other quantum: both readings are plain words an ASR writes deterministically (spelled letters
         as single letters, numbers as words; the foil reads the abbreviation literally: letters when it is
         unpronounceable, its word when it is one, the symbol dropped). Spelled letters never include A,
         which Kokoro reads as the article. Left out as having two standard readings: a.m. / p.m., cf.,
         mph, GB, aka, et al., and @.

Carriers are words only, contain the target once, and (phone) never put 'the' / 'to' right before the
target, whose Kokoro reading would follow the overridden word's first sound. Written targets and correct
readings are disjoint across quanta. `make(rng, k)` returns `k` of a quantum's rows in an `rng`-shuffled
order; uids number the rows in asset order, so an item keeps its uid under any seed.
"""
from __future__ import annotations

import json
import random
import re
from functools import lru_cache
from pathlib import Path

from scripts.prep.quanta import Quantum, place

FAMILY = "abbreviations"
ASSET = Path(__file__).resolve().parents[3] / "assets" / "quanta" / "abbr_en.jsonl"


@lru_cache(maxsize=1)
def _rows() -> dict[str, tuple[dict, ...]]:
    """Asset rows grouped by quantum, in file order."""
    out: dict[str, list[dict]] = {}
    for line in ASSET.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out.setdefault(row["quantum"], []).append(row)
    return {q: tuple(rows) for q, rows in out.items()}


def asr_form(reading: str) -> str:
    """A spoken reading as the lowercase spoken-form ASR writes it."""
    return " ".join(re.sub(r"[^a-z']+", " ", reading.lower()).split())


def spoken(carrier: str, reading: str) -> str:
    """The whole sentence Kokoro reads: the carrier with `reading` in its slot, capitalized, end-punctuated."""
    s = carrier.replace("{}", reading)
    s = s[0].upper() + s[1:]
    return s if s[-1] in ".?!" else s + "."


def _item(qid: str, i: int, row: dict) -> dict:
    text, span = place(row["carrier"], row["target"])
    uid = f"{qid}_{i:03d}"
    if "correct_ipa" in row:
        return {"uid": uid, "text": text, "span": span, "word": row["target"], "correct_ipa": row["correct_ipa"],
                "foil_ipa": row["foil_ipa"], "accepted_ipa": list(row["accepted_ipa"]),
                "stress_nucleus": row["stress_nucleus"],
                "contrast": f"{row['target']}: /{row['correct_ipa']}/ -> /{row['foil_ipa']}/"}
    ct, ft = asr_form(row["correct"]), asr_form(row["foil"])
    return {"uid": uid, "text": text, "correct_spoken": spoken(row["carrier"], row["correct"]),
            "foil_spoken": spoken(row["carrier"], row["foil"]), "correct_target": ct, "foil_target": ft,
            "contrast": f"{row['target']}: {ct} -> {ft}"}


def _maker(qid: str):
    def make(rng: random.Random, k: int) -> list[dict]:
        items = [_item(qid, i, row) for i, row in enumerate(_rows()[qid])]
        return rng.sample(items, len(items))[:k]
    return make


def _alt(words) -> str:
    """Regex alternation of `words`, longest first."""
    return "|".join(re.escape(w) for w in sorted(set(words), key=lambda w: (-len(w), w)))


def _targets(qid: str) -> list[str]:
    return [r["target"] for r in _rows()[qid]]


_UNIT = re.compile(r"\d+ (.+)")
_ROMAN = re.compile(r"(.+) [IVXLC]+")
FREQ_REGEX = {
    "abbr.initialism": rf"\b(?:{_alt(_targets('abbr.initialism'))})\b",
    "abbr.acronym_word": rf"\b(?:{_alt(_targets('abbr.acronym_word'))})\b",
    "abbr.latin": r"\b(?:e\.g\.|i\.e\.|etc\.|vs\.)|\bNo\. ?\d",
    "abbr.honorific": r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sgt|Lt|Capt|Gen|Rev|Gov|Col|Fr|Sen|Rep)\. [A-Z]",
    "abbr.st_context": r"\bSt\. [A-Z]|\b[A-Z][a-z]+ St\.",
    "abbr.regnal": rf"\b(?:{_alt(_ROMAN.fullmatch(t)[1] for t in _targets('abbr.regnal'))}) [IVXL]+\b",
    "abbr.numbered_title":
        rf"\b(?:{_alt(_ROMAN.fullmatch(t)[1] for t in _targets('abbr.numbered_title'))}) [IVXLC]+\b",
    "abbr.unit_symbol":
        rf"\b\d+(?:\.\d+)? ?(?:{_alt(_UNIT.fullmatch(t)[1] for t in _targets('abbr.unit_symbol'))})(?![\w/])",
    "abbr.month": r"\b(?:Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec)\. ?\d{1,2}\b|\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\.",
    "abbr.symbol": r"\b[A-Z]&[A-Z]\b|\w &(?= \w)|\d%|#\d",
}

_SPECS = (
    ("abbr.initialism", "phone", "Initialisms spelled",
     "An all-caps initialism with no word reading (FBI, HTML) is read letter by letter."),
    ("abbr.acronym_word", "phone", "Acronyms read as words",
     "An all-caps acronym with a conventional word reading (NASA, FEMA) is read as that word, not spelled."),
    ("abbr.latin", "asr", "Latin abbreviations",
     "e.g., i.e., etc., vs. and No. before a number are read as their expansions."),
    ("abbr.honorific", "asr", "Honorific titles",
     "An abbreviated title before a surname (Dr., Sgt., Rev.) is read as the full title."),
    ("abbr.st_context", "asr", "St. by context",
     "St. before a name is Saint, after a street name is Street."),
    ("abbr.regnal", "asr", "Regnal numerals",
     "A Roman numeral after a monarch's or pope's name is read as 'the' plus the ordinal."),
    ("abbr.numbered_title", "asr", "Numbered titles",
     "A Roman numeral after a title head word (World War, Super Bowl, Stage) is read as a cardinal."),
    ("abbr.unit_symbol", "asr", "Unit symbols",
     "A unit symbol after a number (km/h, mg, kWh) is read as the plural unit name."),
    ("abbr.month", "asr", "Month and day abbreviations",
     "An abbreviated month in a date (Jan. 5) or weekday (Sat.) is read as the full name."),
    ("abbr.symbol", "asr", "Symbols in context",
     "& is read 'and', % after a number 'percent', # before a number 'number'."),
)

QUANTA: tuple[Quantum, ...] = tuple(
    Quantum(id=qid, family=FAMILY, title=title, skill=skill, make=_maker(qid), check=check,
            freq_regex=FREQ_REGEX[qid])
    for qid, check, title, skill in _SPECS
)
