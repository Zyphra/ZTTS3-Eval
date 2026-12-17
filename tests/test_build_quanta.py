"""`scripts/results_doc/build_quanta.py`: the acquisition fit finds a skill's switch step, flips and statuses read
per-pair margins the way the payload documents, and the order test has the right sign."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.results_doc.build_quanta import fit_logistic, logistic, spearman, stable_flip, status_of  # noqa: E402

STEPS = [6600, 11000, 22000, 26400, 31900, 42900, 48400, 53900, 64900, 67100, 74800, 85800, 96800, 107800]


class FitTest(unittest.TestCase):
    def test_recovers_the_switch_step(self):
        x = np.log10(STEPS)
        for t50 in (20000, 50000, 90000):
            y = logistic(x, 0.08, 0.93, math.log10(t50), 0.04)
            fit = fit_logistic(x, y)
            self.assertIsNotNone(fit)
            self.assertLess(abs(math.log10(fit["t50"]) - math.log10(t50)), 0.1, (t50, fit))

    def test_width_is_the_10_90_rise_in_decades(self):
        x = np.log10(STEPS)
        fit = fit_logistic(x, logistic(x, 0.0, 1.0, math.log10(40000), 0.15))
        self.assertAlmostEqual(fit["width_decades"], 2 * 0.15 * math.log(9), delta=0.05)


class FlipTest(unittest.TestCase):
    def test_stable_flip(self):
        steps = [1, 2, 3, 4]
        self.assertEqual(stable_flip([-1, -1, 2, 3], steps), 3)
        self.assertEqual(stable_flip([1, -1, 2, 3], steps), 3)      # an early positive that falls back is no flip
        self.assertEqual(stable_flip([1, 2, 3, 4], steps), "before")
        self.assertIsNone(stable_flip([-1, 2, 3, -1], steps))


class StatusTest(unittest.TestCase):
    def _boot(self, acc, se=0.02, n=500):
        rng = np.random.default_rng(0)
        return np.asarray(acc)[None, :] + rng.normal(0, se, size=(n, len(acc)))

    def test_statuses(self):
        cases = {"acquired_before": [0.9, 0.92, 0.95, 0.94], "acquired": [0.1, 0.12, 0.85, 0.9],
                 "acquiring": [0.1, 0.12, 0.5, 0.6], "not_acquired": [0.2, 0.22, 0.21, 0.2],
                 "flat": [0.6, 0.62, 0.61, 0.63]}
        for want, acc in cases.items():
            self.assertEqual(status_of(np.asarray(acc), self._boot(acc)), want, acc)


class OrderTest(unittest.TestCase):
    def test_more_frequent_learned_first_is_negative(self):
        freq = np.log10([1000, 300, 100, 30, 10])
        t50 = np.log10([8000, 15000, 30000, 60000, 90000])
        self.assertLess(spearman(freq, t50), -0.9)


if __name__ == "__main__":
    unittest.main()
