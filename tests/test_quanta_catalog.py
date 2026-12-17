"""The quanta probe catalog (`scripts/prep/quanta_catalog.py`) as `scripts/prep/build_quanta_probes.py` consumes it:
every quantum can fill its pairs, deterministically, with items whose fields its content gate needs, and no
written target is probed by two quanta (a shared item would tie their curves together)."""
import random
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.quanta import BANDS, CHECKS, FAMILIES  # noqa: E402
from scripts.prep.quanta_catalog import BY_ID, QUANTA  # noqa: E402

SEED = 20261211
PREFIX = {"numbers": "num.", "abbreviations": "abbr.", "pronunciation": "pron.", "counts": "count."}
FIELDS = {
    "asr": ("text", "correct_spoken", "foil_spoken", "correct_target", "foil_target"),
    "phone": ("text", "span", "word", "correct_ipa", "foil_ipa", "accepted_ipa"),
    "count": ("text", "correct_spoken", "foil_spoken", "unit", "n_correct", "n_foil"),
}


class CatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = {q.id: q.make(random.Random(SEED), q.candidates) for q in QUANTA}

    def test_registry(self):
        self.assertEqual(len(BY_ID), len(QUANTA))
        for q in QUANTA:
            self.assertIn(q.family, FAMILIES)
            self.assertIn(q.check, CHECKS)
            self.assertTrue(q.id.startswith(PREFIX[q.family]), q.id)
            self.assertTrue(q.title and q.skill, q.id)
            re.compile(q.freq_regex)

    def test_fills_and_is_deterministic(self):
        for q in QUANTA:
            items = self.items[q.id]
            self.assertGreaterEqual(len(items), q.n, f"{q.id}: {len(items)} candidates for {q.n} pairs")
            self.assertEqual(items, q.make(random.Random(SEED), q.candidates), q.id)
            self.assertEqual(len({it["uid"] for it in items}), len(items), f"{q.id}: duplicate uid")

    def test_item_fields(self):
        for q in QUANTA:
            for it in self.items[q.id]:
                for f in FIELDS[q.check] + ("uid", "contrast"):
                    self.assertIn(f, it, f"{q.id} {it.get('uid')}: no {f}")
                if "band" in it:
                    self.assertIn(it["band"], BANDS)
                if q.check == "asr":
                    self.assertNotEqual(it["correct_spoken"], it["foil_spoken"], it["uid"])
                    # targets are in the ASR's spoken form: compared case-blind
                    self.assertIn(it["correct_target"].lower(), it["correct_spoken"].lower(), it["uid"])
                    self.assertIn(it["foil_target"].lower(), it["foil_spoken"].lower(), it["uid"])
                elif q.check == "phone":
                    a, b = it["span"]
                    self.assertEqual(it["text"][a:b], it["word"], it["uid"])
                    self.assertEqual(it["accepted_ipa"][0], it["correct_ipa"], it["uid"])
                    self.assertNotIn(it["foil_ipa"], it["accepted_ipa"], it["uid"])
                else:
                    self.assertEqual(it["n_foil"], it["n_correct"] - 1, it["uid"])

    def test_no_target_in_two_quanta(self):
        """A written sentence or phone-probe word belongs to one quantum only."""
        owner = {}
        for q in QUANTA:
            for it in self.items[q.id]:
                key = it["word"].lower() if q.check == "phone" else it["text"]
                self.assertIn(owner.setdefault(key, q.id), (q.id,), f"{key!r} in {owner[key]} and {q.id}")


if __name__ == "__main__":
    unittest.main()
