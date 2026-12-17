"""`irregular_hard`: the bank's IPA fits the scorer's phone inventory, every item is a
gradable forced choice, and the items carry `irregular`'s contract."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.suite_family_items import (  # noqa: E402
    IRREGULAR_BANK,
    irregular_hard_bank,
    make_irregular_hard_items,
    make_irregular_items,
)
from scripts.score.score_irregular import candidates  # noqa: E402
from utils.pron import IpaTokenizer, load_vocab, normalize_ipa  # noqa: E402

try:
    TOK = IpaTokenizer(load_vocab())
except FileNotFoundError:
    TOK = None


def phones(ipa: str) -> list[str]:
    """The scorer's phones of `ipa`; fails when the tokenizer would skip a character."""
    out = [TOK.inv[i] for i in TOK(ipa)]
    if "".join(out) != normalize_ipa(ipa):
        raise AssertionError(f"/{ipa}/ has characters outside the recognizer vocabulary")
    return out


@unittest.skipIf(TOK is None, "vendor/phonetic_xeus/ipa_vocab.json not fetched")
class IrregularHardBankTest(unittest.TestCase):
    def test_ipa_uses_the_base_bank_inventory_and_eth(self):
        inventory = {p for _w, c, f, _ in IRREGULAR_BANK for s in (c, f) for p in phones(s)} | {"ð"}
        for row in irregular_hard_bank():
            for ipa in (row["canonical_ipa"], row["foil_ipa"], *row["variants"]):
                self.assertLessEqual(set(phones(ipa)), inventory, (row["word"], ipa))

    def test_words_are_new_and_unique(self):
        base = {w.lower() for w, *_ in IRREGULAR_BANK}
        words = [row["word"].lower() for row in irregular_hard_bank()]
        self.assertEqual(len(words), len(set(words)))
        self.assertFalse(base & set(words))

    def test_foil_differs_from_every_accepted_reading(self):
        for it in make_irregular_hard_items():
            foil = phones(it["foil_ipa"])
            for ipa in it["accepted_ipa"]:
                self.assertNotEqual(phones(ipa), foil, it["word"])
            self.assertNotIn("ungraded", it)

    def test_items_carry_the_irregular_contract(self):
        items = make_irregular_hard_items()
        self.assertGreaterEqual(len(items), 300)
        self.assertEqual(set(items[0]), set(make_irregular_items()[0]) - {"ungraded"})
        for it, row in zip(items, irregular_hard_bank()):
            a, b = it["span"]
            self.assertEqual(it["text"][a:b], it["word"])
            self.assertEqual(it["text"].lower().count(it["word"].lower()), 1, it["text"])
            self.assertEqual(it["accepted_ipa"], [row["canonical_ipa"], *row["variants"]])
            self.assertEqual([c["ipa"] for c in candidates(it)],
                             [*it["accepted_ipa"], it["foil_ipa"]])

    def test_items_are_deterministic(self):
        self.assertEqual(make_irregular_hard_items(), make_irregular_hard_items())


if __name__ == "__main__":
    unittest.main()
