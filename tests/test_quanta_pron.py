"""`pronunciation` quanta: every item is a gradable phone pair in the bank inventory, the frequency ladder is filled,
and no word is shared with another quantum or with the irregular banks."""
import difflib
import random
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.quanta import BANDS  # noqa: E402
from scripts.prep.quanta import pronunciation as m  # noqa: E402
from scripts.prep.suite_family_items import (  # noqa: E402
    IRREGULAR_BANK,
    IRREGULAR_VARIANTS,
    irregular_hard_bank,
)
from scripts.score.score_irregular import recognizer_ipa  # noqa: E402
from utils.pron import IpaTokenizer, load_vocab, normalize_ipa  # noqa: E402

try:
    TOK = IpaTokenizer(load_vocab())
except FileNotFoundError:
    TOK = None
FIELDS = {"uid", "text", "span", "word", "correct_ipa", "foil_ipa", "accepted_ipa", "stress_nucleus", "contrast"}
REDUCED = {"ə", "ɪ"}
VOWELS = {"a", "e", "i", "o", "u", "æ", "ɑ", "ɔ", "ə", "ə˞", "ɛ", "ɜ˞", "ɪ", "ʊ", "ʌ"}


def phones(ipa: str) -> list[str]:
    """The scorer's phones of `ipa`; fails when the tokenizer would skip a character."""
    out = [TOK.inv[i] for i in TOK(ipa)]
    if "".join(out) != normalize_ipa(ipa):
        raise AssertionError(f"/{ipa}/ has characters outside the recognizer vocabulary")
    return out


INVENTORY = ({p for _w, c, f, _ in IRREGULAR_BANK for s in (c, f) for p in phones(s)} | {"ð"}) if TOK else set()
ITEMS = {q.id: q.make(random.Random(1), 84) for q in m.QUANTA}


def audible(a: list[str], b: list[str]) -> bool:
    """Some differing phone is a consonant or a full vowel (not only ə/ɪ)."""
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return any(op != "equal" and any(x not in REDUCED for x in a[i1:i2] + b[j1:j2])
               for op, i1, i2, j1, j2 in sm.get_opcodes())


@unittest.skipIf(TOK is None, "vendor/phonetic_xeus/ipa_vocab.json not fetched")
class PronunciationQuantaTest(unittest.TestCase):
    def test_eleven_phone_quanta_with_enough_items(self):
        self.assertEqual(len(m.QUANTA), 11)
        self.assertEqual(len({q.id for q in m.QUANTA}), 11)
        for q in m.QUANTA:
            self.assertEqual((q.family, q.check), ("pronunciation", "phone"))
            self.assertGreaterEqual(len(ITEMS[q.id]), 60, q.id)
            re.compile(q.freq_regex)

    def test_items_carry_the_phone_contract(self):
        for qid, items in ITEMS.items():
            self.assertEqual(len({it["uid"] for it in items}), len(items), qid)
            for it in items:
                self.assertLessEqual(FIELDS, set(it), (qid, it["uid"]))
                a, b = it["span"]
                self.assertEqual(it["text"][a:b], it["word"])
                self.assertEqual(it["text"].lower().count(it["word"].lower()), 1, it["text"])
                self.assertEqual(it["accepted_ipa"][0], it["correct_ipa"])
                self.assertTrue(re.search(next(q.freq_regex for q in m.QUANTA if q.id == qid), it["text"]))
                n_vowels = sum(p in VOWELS for p in phones(it["correct_ipa"]))
                if it["stress_nucleus"] is None:
                    self.assertIn("ˈ", it["correct_ipa"], it["word"])
                    self.assertIn("ˈ", it["foil_ipa"], it["word"])
                else:
                    self.assertLess(it["stress_nucleus"], max(n_vowels, 1), it["word"])

    def test_ipa_uses_the_bank_inventory(self):
        for items in ITEMS.values():
            for it in items:
                for ipa in (it["foil_ipa"], *it["accepted_ipa"]):
                    self.assertLessEqual(set(phones(ipa)), INVENTORY, (it["word"], ipa))

    def test_foil_differs_audibly_from_every_accepted_reading(self):
        for items in ITEMS.values():
            for it in items:
                foil = phones(recognizer_ipa(it["foil_ipa"]))
                for ipa in it["accepted_ipa"]:
                    acc = phones(recognizer_ipa(ipa))
                    self.assertNotEqual(acc, foil, it["word"])
                    self.assertTrue(audible(acc, foil), (it["word"], ipa, it["foil_ipa"]))

    def test_ladder_bands(self):
        for q in m.QUANTA:
            items = ITEMS[q.id]
            if q.id not in m.LADDERED:
                self.assertTrue(all("band" not in it for it in items), q.id)
                continue
            kept = m.kept_rows()[q.id]
            for b in BANDS:
                self.assertGreaterEqual(sum(r["band"] == b for r in kept), 20, (q.id, b))
                self.assertGreaterEqual(sum(it["band"] == b for it in items), 20, (q.id, b))
            self.assertEqual({it["band"] for it in items[:3]}, set(BANDS), q.id)

    def test_words_are_disjoint_across_quanta_and_from_the_irregular_banks(self):
        banned = ({w.lower() for w, *_ in IRREGULAR_BANK} | {w.lower() for w in IRREGULAR_VARIANTS}
                  | {r["word"].lower() for r in irregular_hard_bank()} | {"cello"})
        owner = {}
        for qid, rows in m.kept_rows().items():
            for r in rows:
                w = r["word"].lower()
                self.assertNotIn(w, banned, (qid, w))
                self.assertEqual(owner.setdefault(w, qid), qid, w)

    def test_make_is_deterministic(self):
        for q in m.QUANTA:
            self.assertEqual(q.make(random.Random(1), 84), ITEMS[q.id], q.id)
            self.assertEqual(q.make(random.Random(7), 30), q.make(random.Random(7), 30), q.id)


if __name__ == "__main__":
    unittest.main()
