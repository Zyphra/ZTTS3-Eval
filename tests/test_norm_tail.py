"""norm_tail (scripts/prep/families/norm_tail.py, assets/norm/tail_items_en.jsonl) against the
norm grader (utils/norm_eval): every item, every listed reading."""
import collections
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.families import norm_tail as T  # noqa: E402
from utils import norm_eval as N  # noqa: E402

CASES = T.norm_tail_items()


def spec_of(case):
    return N.ItemSpec({"uttid": case["id"], "text": case["text"], "nsw": case["nsw"],
                       "gold_spoken": case["accepted"][0], "accepted_spoken": case["accepted"],
                       "rejected_spoken": case["rejected"]})


class NormTailItemTests(unittest.TestCase):
    def test_every_accepted_reading_grades_fully_correct(self):
        for c in CASES:
            spec = spec_of(c)
            for reading in c["accepted"]:
                with self.subTest(id=c["id"], reading=reading):
                    r = N.score_item(spec, reading)
                    self.assertEqual(r["edits"], 0)
                    self.assertTrue(all(s["verdict"] == "correct" for s in r["spans"]), r["spans"])

    def test_every_rejected_reading_is_graded_wrong(self):
        for c in CASES:
            spec = spec_of(c)
            self.assertTrue(c["rejected"], c["id"])
            for reading in c["rejected"]:
                with self.subTest(id=c["id"], reading=reading):
                    r = N.score_item(spec, reading)
                    self.assertTrue(any(s["verdict"] != "correct" for s in r["spans"]), r["spans"])

    def test_every_region_is_an_annotated_token_written_once(self):
        for c in CASES:
            with self.subTest(id=c["id"]):
                self.assertTrue(all(r["group"] is not None for r in spec_of(c).regions))
                for t in c["nsw"]:
                    self.assertEqual(c["text"].count(t["written"]), 1, t["written"])
                    self.assertEqual(t["class"].split(":")[0], c["category"])

    def test_curve_sized_classes_interleaved_and_new(self):
        counts = collections.Counter(c["category"] for c in CASES)
        self.assertGreaterEqual(min(counts.values()), 35, counts)
        k = len(counts)
        self.assertEqual(len({c["category"] for c in CASES[:k]}), k)
        self.assertEqual(T.FAMILY_N["norm_tail"], len(CASES))
        self.assertEqual(len({c["text"] for c in CASES}), len(CASES))
        self.assertEqual(len({c["id"] for c in CASES}), len(CASES))
        import json
        with open(REPO / "assets/norm/hard_items_en.jsonl", encoding="utf-8") as f:
            hard = {json.loads(line)["text"] for line in f if line.strip()}
        self.assertFalse([c["id"] for c in CASES if c["text"] in hard])


class NormTailFamilyTests(unittest.TestCase):
    POOL = [{"source_uttid": f"p{i}", "prompt_text": f"prompt {i}",
             "clean_source_wav": f"w{i}.wav"} for i in range(7)]

    def build(self, n, seed=0):
        from unittest import mock
        import scripts.prep.build_eval_sets as B
        with mock.patch.object(B, "_short_prompt_silent", return_value=False):
            return T.texts_norm_tail("en", n, seed, self.POOL)

    def test_deterministic_items_carry_class_and_prompt(self):
        a, src = self.build(40)
        b, _ = self.build(40)
        self.assertEqual(a, b)
        self.assertEqual(a[0]["uttid"], "normtail_en_0001")
        self.assertEqual(a[0]["semiotic_class"], CASES[0]["category"])
        self.assertEqual(a[0]["subclass"], [t["class"] for t in CASES[0]["nsw"]])
        self.assertEqual(sum(src["categories"].values()), 40)
        self.assertTrue(all(it["source_uttid"].startswith("p") for it in a))

    def test_english_only(self):
        with self.assertRaises(SystemExit):
            T.texts_norm_tail("de", 10, 0, self.POOL)


if __name__ == "__main__":
    unittest.main()
