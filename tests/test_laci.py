"""LACI study helper (utils/laci.py): the skip / hallucination span counter of scripts/analysis/laci_report.py.

LACI itself is tested with the runtime (bingua2-z3m-laci minisgl/tests/misc/test_laci.py).
"""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.laci import failure_spans  # noqa: E402


def words(prefix, n):
    return [f"{prefix}{i}" for i in range(n)]


class FailureSpansTest(unittest.TestCase):
    def spans(self, ref, hyp):
        return failure_spans(" ".join(ref), " ".join(hyp))

    def test_clean(self):
        ref = words("w", 60)
        self.assertEqual(self.spans(ref, ref), (0, 0))

    def test_deletion_threshold(self):
        head, gap12, gap9, tail = words("h", 8), words("d", 12), words("e", 9), words("t", 8)
        self.assertEqual(self.spans(head + gap12 + tail, head + tail), (1, 0))
        self.assertEqual(self.spans(head + gap9 + tail, head + tail), (0, 0))

    def test_deletions_separated_by_equal_are_not_merged(self):
        a, mid, b = words("a", 6), words("m", 4), words("b", 6)
        ref = words("h", 5) + a + mid + b + words("t", 5)
        hyp = words("h", 5) + mid + words("t", 5)
        self.assertEqual(self.spans(ref, hyp), (0, 0))

    def test_substitution_threshold(self):
        head, tail = words("h", 8), words("t", 8)
        self.assertEqual(self.spans(head + words("r", 20) + tail,
                                    head + words("s", 20) + tail), (0, 1))
        self.assertEqual(self.spans(head + words("r", 19) + tail,
                                    head + words("s", 19) + tail), (0, 0))

    def test_insertion_threshold(self):
        head, tail = words("h", 8), words("t", 8)
        self.assertEqual(self.spans(head + tail, head + words("i", 20) + tail), (0, 1))
        self.assertEqual(self.spans(head + tail, head + words("i", 19) + tail), (0, 0))

    def test_empty_hypothesis_is_one_skip(self):
        self.assertEqual(failure_spans(" ".join(words("w", 30)), ""), (1, 0))

    def test_empty_reference(self):
        self.assertEqual(failure_spans("", " ".join(words("w", 25))), (0, 1))
        self.assertEqual(failure_spans("", " ".join(words("w", 5))), (0, 0))

    def test_character_languages_scale_the_thresholds(self):
        head, tail = words("h", 8), words("t", 8)
        ref = " ".join(head + words("d", 15) + tail)
        self.assertEqual(failure_spans(ref, " ".join(head + tail), "zh"), (1, 0))   # 15 chars = 10 words x 1.5
        self.assertEqual(failure_spans(" ".join(head + words("d", 14) + tail), " ".join(head + tail), "zh"), (0, 0))
        self.assertEqual(failure_spans(" ".join(head + tail), " ".join(head + words("i", 30) + tail), "zh"), (0, 1))
        self.assertEqual(failure_spans(" ".join(head + tail), " ".join(head + words("i", 29) + tail), "zh"), (0, 0))
        self.assertEqual(failure_spans(ref, " ".join(head + tail), "en"), (1, 0))


if __name__ == "__main__":
    unittest.main()
