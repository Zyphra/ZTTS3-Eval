"""`pronunciation` quanta: one reading rule per set, every item a phoneme-override pair (`check="phone"`): the
target word read correctly and with the one misreading the rule predicts.

Items come from `assets/quanta/pron_en.jsonl` (`scripts/prep/mine_quanta_pron.py`: misaki-lexicon mining by
spelling + aligned phone, an LLM validity screen, WHD homograph sentences); only rows with `status == "kept"` are
used, and no word serves two quanta. Orthographic rules sit in neutral carriers (the word once, capitalization
kept); the homograph quanta use their WHD sentences, whose context fixes the reading.

Quanta in `LADDERED` carry `band` (corpus_10pct count: common >= 1000, mid 50-999, rare 2-49) and `make` interleaves
the bands so any prefix is balanced; the others have too few words in some band and come unbanded. Readings are
in the bank inventory; the stress-shift quanta (derivational stress, both homograph quanta) write each reading's
own primary stress mark (`stress_nucleus` None), since correct and foil stress different vowels.
"""
from __future__ import annotations

import json
import random
import re
import zlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from scripts.prep.quanta import BANDS, Quantum, place

ASSET = Path(__file__).resolve().parents[3] / "assets" / "quanta" / "pron_en.jsonl"

CARRIERS = (
    "The next word on the reading list was {} this morning.",
    "She asked him to say {} once more for the recording.",
    "On the card in front of her was the word {} in bold print.",
    "Our guide said {} slowly so that everyone could hear it.",
    "He paused before reading {} and then carried on.",
    "The teacher wrote {} on the board after lunch.",
    "In the third line of the letter, {} was underlined twice.",
    "The announcer read {} clearly into the microphone.",
)

#: (id, title, skill); orthographic quanta first, in `mine_quanta_pron.RULE_QUANTA` order, then the WHD quanta
SPECS = (
    ("pron.greek_ch", "Greek ch = /k/", "Read Greek-derived 'ch' as /k/ (chorus, chimera), not /t͡ʃ/."),
    ("pron.silent_onset", "Silent kn/gn/pn/ps/pt", "Keep the first letter of initial kn, gn, pn, ps, pt silent."),
    ("pron.french_final", "French endings", "Read French loans and names with their silent final consonant / "
                                            "French ending (-et, -ot, -ois, -ier, -eaux), not the English one."),
    ("pron.italian", "Italian spelling", "Read Italian c/cc before e/i as /t͡ʃ/, ch as /k/, z/zz as /ts/, gn as "
                                         "/nj/, sc before e/i as /ʃ/."),
    ("pron.spanish", "Spanish spelling", "Read Spanish j/x as /h/, ll as /j/, initial h silent, qu as /k/."),
    ("pron.pinyin", "Pinyin initials", "Read pinyin q as /t͡ʃ/, x as /ʃ/, zh as /d͡ʒ/, c as /ts/."),
    ("pron.german", "German spelling", "Read German w as /v/, z as /ts/, sch as /ʃ/, ei as /aɪ/, v as /f/, "
                                       "j as /j/."),
    ("pron.ough", "-ough readings", "Pick the right one of the -ough readings (though, through, bough, cough, "
                                    "rough, thought) for each word."),
    ("pron.derivational_stress", "Derivational stress shift", "Stress a derived word on its own syllable "
                                                              "(photography, democracy), not the base word's."),
    ("pron.pos_stress", "Noun/verb stress", "Stress a noun/verb heteronym by its part of speech in context "
                                            "(REcord vs reCORD)."),
    ("pron.semantic_homograph", "Meaning homographs", "Read a homograph by its meaning in context (bass, lead, "
                                                      "tear, wind, bow)."),
)
WHD = ("pron.pos_stress", "pron.semantic_homograph")
LADDERED = ("pron.greek_ch", "pron.silent_onset", "pron.french_final", "pron.spanish", "pron.german", "pron.ough",
            "pron.derivational_stress")


@lru_cache(maxsize=1)
def kept_rows() -> dict[str, list[dict]]:
    """quantum id -> its kept asset rows, in file order."""
    out = defaultdict(list)
    with open(ASSET, encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["status"] == "kept":
                out[r["quantum"]].append(r)
    return dict(out)


def _carrier_text(word: str) -> tuple[str, list[int]]:
    """`word` in the first carrier (from a per-word start) that holds it exactly once."""
    start = zlib.crc32(word.encode("utf-8")) % len(CARRIERS)
    for j in range(len(CARRIERS)):
        text, span = place(CARRIERS[(start + j) % len(CARRIERS)], word)
        if text.lower().count(word.lower()) == 1:
            return text, span
    raise ValueError(f"no carrier holds {word!r} once")


def _rule_item(r: dict, laddered: bool) -> dict:
    text, span = _carrier_text(r["word"])
    it = {"uid": r["word"].lower(), "text": text, "span": span, "word": r["word"], "correct_ipa": r["correct_ipa"],
          "foil_ipa": r["foil_ipa"], "accepted_ipa": [r["correct_ipa"], *r["variants"]],
          "stress_nucleus": r["stress_nucleus"],
          "contrast": f"{r['word']} ({r['rule']}): /{r['correct_ipa']}/ vs /{r['foil_ipa']}/"}
    if laddered:
        it["band"] = r["band"]
    return it


def _whd_item(r: dict) -> dict:
    return {"uid": r["uid"], "text": r["text"], "span": r["span"], "word": r["word"],
            "correct_ipa": r["correct_ipa"], "foil_ipa": r["foil_ipa"], "accepted_ipa": [r["correct_ipa"]],
            "stress_nucleus": None, "contrast": f"{r['word']}: {r['wordid']} vs {r['foil_wordid']}"}


def _make_rule(qid: str):
    laddered = qid in LADDERED

    def make(rng: random.Random, k: int) -> list[dict]:
        rows = kept_rows().get(qid, [])
        if not laddered:
            pick = list(rows)
            rng.shuffle(pick)
            return [_rule_item(r, False) for r in pick[:k]]
        per = {b: [r for r in rows if r["band"] == b] for b in BANDS}
        for b in BANDS:
            rng.shuffle(per[b])
        order, i = [], 0
        while len(order) < k and any(i < len(per[b]) for b in BANDS):
            order += [per[b][i] for b in BANDS if i < len(per[b])]
            i += 1
        return [_rule_item(r, True) for r in order[:k]]
    return make


def _make_whd(qid: str):
    def make(rng: random.Random, k: int) -> list[dict]:
        by_word = defaultdict(lambda: defaultdict(list))
        for r in kept_rows().get(qid, []):
            by_word[r["homograph"]][r["wordid"]].append(r)
        queues = []
        for w in sorted(by_word):
            senses = [by_word[w][s] for s in sorted(by_word[w])]
            for s in senses:
                rng.shuffle(s)
            rng.shuffle(senses)
            q = [s[i] for i in range(max(map(len, senses))) for s in senses if i < len(s)]
            queues.append(q)
        rng.shuffle(queues)
        out, i = [], 0
        while len(out) < k and any(i < len(q) for q in queues):
            out += [q[i] for q in queues if i < len(q)]
            i += 1
        return [_whd_item(r) for r in out[:k]]
    return make


def _freq_regex(qid: str) -> str:
    """The quantum's words as written (any case, whole words)."""
    words = sorted({(r["homograph"] if qid in WHD else r["word"]).lower() for r in kept_rows().get(qid, [])})
    return r"(?i)\b(?:" + "|".join(re.escape(w) for w in words) + r")\b"


# Quanta whose renderings often fail the phone gate (PhoneticXeus does not hear stress, and an added onset
# consonant is easy to miss): 2026-12-11 build, 84 candidates each, pos_stress kept 25 and silent_onset 47.
CANDIDATES = {"pron.pos_stress": 240, "pron.silent_onset": 118}

QUANTA: tuple[Quantum, ...] = tuple(
    Quantum(id=qid, family="pronunciation", title=title, skill=skill,
            make=_make_whd(qid) if qid in WHD else _make_rule(qid), check="phone", freq_regex=_freq_regex(qid),
            candidates=CANDIDATES.get(qid, 84))
    for qid, title, skill in SPECS)
