"""`numbers` quanta: every item is a well-formed asr minimal pair (words-only readings that differ from the
written sentence only at the target), nsw-class targets grade correct / foil as intended, values and
targets do not repeat, and each quantum's frequency regex finds its own written targets."""
import random
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.quanta import numbers as m  # noqa: E402
from utils.nsw_items import number_words  # noqa: E402
from utils.nsw_value import grade  # noqa: E402

K = 84
ITEMS = {q.id: q.make(random.Random(1), K) for q in m.QUANTA}
FIELDS = {"uid", "text", "correct_spoken", "foil_spoken", "correct_target", "foil_target", "contrast", "value"}
WORDS_ONLY = re.compile(r"[A-Za-z][A-Za-z ,.'-]*")


def written(it: dict) -> str:
    return it["contrast"].split(": ", 1)[0]


class NumbersQuantaTest(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(m.QUANTA), 16)
        self.assertEqual(len({q.id for q in m.QUANTA}), 16)
        for q in m.QUANTA:
            self.assertEqual((q.family, q.check), ("numbers", "asr"))
            self.assertTrue(q.id.startswith("num."))

    def test_carriers(self):
        nums = number_words("en")
        for kind, templates in m.CARRIERS.items():
            self.assertEqual(len(templates), 12, kind)
            self.assertEqual(len(set(templates)), 12, kind)
            for t in templates:
                self.assertEqual(t.count("{}"), 1, t)
                self.assertFalse(t.startswith("{}"), t)
                self.assertFalse(re.search(r"\d", t), t)
                words = set(re.findall(r"[a-z]+", t.lower()))
                self.assertFalse(words & nums, t)
                self.assertFalse(re.search(r"\b(?:to|for)\s*\{\}|\{\}\s*(?:to|for)\b", t), t)

    def test_counts_and_determinism(self):
        for q in m.QUANTA:
            self.assertEqual(len(ITEMS[q.id]), K, q.id)
            self.assertEqual(q.make(random.Random(1), K), ITEMS[q.id], q.id)
            self.assertNotEqual(q.make(random.Random(2), K), ITEMS[q.id], q.id)
            self.assertEqual(q.make(random.Random(1), 10), q.make(random.Random(1), 10), q.id)

    def test_item_contract(self):
        for qid, items in ITEMS.items():
            self.assertEqual([it["uid"] for it in items], [f"{qid}_{i:03d}" for i in range(K)])
            self.assertEqual(len({it["text"] for it in items}), K, qid)
            for it in items:
                self.assertEqual(set(it), FIELDS, it["uid"])
                for key in ("correct_spoken", "foil_spoken", "correct_target", "foil_target"):
                    self.assertTrue(WORDS_ONLY.fullmatch(it[key]), (it["uid"], it[key]))
                self.assertEqual(it["correct_target"], it["correct_target"].lower())
                self.assertNotEqual(it["correct_target"], it["foil_target"], it["uid"])
                self.assertEqual(it["contrast"],
                                 f"{written(it)}: {it['correct_target']} -> {it['foil_target']}")

    def test_pair_differs_only_at_target(self):
        for items in ITEMS.values():
            for it in items:
                w, text = written(it), it["text"]
                self.assertEqual(text.count(w), 1, it["uid"])
                pre, post = text.split(w)
                for side in ("correct", "foil"):
                    said = it[f"{side}_spoken"]
                    self.assertTrue(said.startswith(pre) and said.endswith(post), (it["uid"], said))
                    self.assertEqual(said[len(pre):len(said) - len(post)].lower(), it[f"{side}_target"])

    def test_nsw_grades(self):
        for qid, cls in m.NSW_CLASS.items():
            for it in ITEMS[qid]:
                value = it["value"]
                self.assertTrue(grade("en", cls, value, it["correct_target"])[0], it["uid"])
                self.assertFalse(grade("en", cls, value, it["foil_target"])[0], it["uid"])

    def test_distinct(self):
        seen_written, seen_correct = {}, {}
        for qid, items in ITEMS.items():
            values = [repr(it["value"]) for it in items]
            if qid != "num.fraction":    # 21 fractions, each in 4 carriers
                self.assertEqual(len(set(values)), K, qid)
            for it in items:
                for seen, key in ((seen_written, written(it)), (seen_correct, it["correct_target"])):
                    self.assertIn(seen.setdefault(key, qid), (qid,), (key, qid, seen[key]))

    def test_fraction_balance(self):
        texts = [it["text"] for it in ITEMS["num.fraction"]]
        self.assertEqual(len(m.FRACTIONS), 21)
        self.assertEqual({written(it) for it in ITEMS["num.fraction"][:21]}, set(m.FRACTIONS))
        self.assertEqual(len(set(texts)), K)

    def test_freq_regex(self):
        for q in m.QUANTA:
            rx = re.compile(q.freq_regex)
            for it in ITEMS[q.id]:
                w = written(it)
                a = it["text"].index(w)
                hits = [x.span() for x in rx.finditer(it["text"])]
                self.assertTrue(any(a <= s and e <= a + len(w) for s, e in hits), (q.id, it["text"]))
                self.assertTrue(rx.search(w), (q.id, w))

    def test_freq_regex_negatives(self):
        cases = {"num.d2": ["347", "22nd", "3.14", "4,347", "1980s"],
                 "num.d3": ["4,347", "1984", "3.145", "103rd"],
                 "num.thousands": ["7,412,305", "4,347.5", "1984"],
                 "num.millions": ["3,200,000,000", "4,347"],
                 "num.zero_groups": ["3,200,000", "7,412,305"],
                 "num.decimal": ["0.05", "$3.14", "3.1"],
                 "num.year20": ["2000", "1984"],
                 "num.ordinal_irreg": ["11th", "12th", "24th"],
                 "num.clock": ["3:15", "3:00"]}
        by_id = {q.id: re.compile(q.freq_regex) for q in m.QUANTA}
        for qid, texts in cases.items():
            for t in texts:
                self.assertIsNone(by_id[qid].search(f"was {t} today"), (qid, t))

    def test_spec_examples(self):
        examples = {
            "num.d2": (47, "47", "forty-seven", "four seven"),
            "num.d3": (347, "347", "three hundred forty-seven", "three four seven"),
            "num.thousands": (4347, "4,347", "four thousand three hundred forty-seven",
                              "four three hundred forty-seven"),
            "num.millions": (7412305, "7,412,305", "seven million four hundred twelve thousand three hundred five",
                             "seven thousand four hundred twelve thousand three hundred five"),
            "num.billions": (3200000000, "3,200,000,000", "three billion two hundred million",
                             "three million two hundred thousand"),
            "num.zero_groups": (3000050, "3,000,050", "three million fifty", "three million fifty thousand"),
            "num.decimal": ("3.14", "3.14", "three point one four", "three fourteen"),
            "num.decimal_lead0": ("0.05", "0.05", "zero point zero five", "zero point five"),
            "num.year19": (1984, "1984", "nineteen eighty-four", "one thousand nine hundred eighty-four"),
            "num.year20": (2008, "2008", "two thousand eight", "two zero zero eight"),
            "num.ordinal_irreg": (103, "103rd", "one hundred third", "one hundred three"),
            "num.fraction": ("3/4", "3/4", "three quarters", "three slash four"),
            "num.clock": ((3, 5), "3:05", "three oh five", "three five"),
            "num.money_scale": ("1.5M", "$1.5M", "one point five million dollars", "one point five M dollars"),
            "num.range": ((5, 10), "5\u201310", "five to ten", "five ten"),
            "num.negative_temp": ({"value": "-5", "unit": "\u00b0C"}, "-5 \u00b0C", "minus five degrees Celsius",
                                  "five degrees Celsius"),
        }
        self.assertEqual(set(examples), set(m.PAIRS))
        for qid, (value, *want) in examples.items():
            self.assertEqual(m.PAIRS[qid](value), tuple(want), qid)

    def test_readers(self):
        self.assertEqual(m.year_words(1905), "nineteen oh five")
        self.assertEqual(m.year_words(1900), "nineteen hundred")
        self.assertEqual(m.year_words(2045), "twenty forty-five")
        self.assertEqual(m.fraction_words("1/2"), "one half")
        self.assertEqual(m.fraction_words("5/8"), "five eighths")
        self.assertEqual(m.digit_words("2008"), "two zero zero eight")


if __name__ == "__main__":
    unittest.main()
