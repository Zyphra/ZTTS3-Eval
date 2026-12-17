"""Paired contrasts (utils/paired_stats.py): exact values and invariants."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.paired_stats import holm, mcnemar, paired_bootstrap  # noqa: E402


class McNemarTests(unittest.TestCase):
    def test_ten_discordant_items_all_one_way(self):
        a = [0] * 10 + [1] * 5
        b = [1] * 10 + [1] * 5
        r = mcnemar(a, b)
        self.assertEqual((r["only_a"], r["only_b"]), (0, 10))
        self.assertEqual(r["p"], 0.001953125)
        self.assertAlmostEqual(r["delta_pts"], 100 * 10 / 15)

    def test_no_discordant_items_is_p_one(self):
        r = mcnemar([1, 0, 1], [1, 0, 1])
        self.assertEqual((r["p"], r["delta_pts"]), (1.0, 0.0))

    def test_balanced_discordance_is_capped_at_one(self):
        self.assertEqual(mcnemar([1, 0], [0, 1])["p"], 1.0)

    def test_ragged_input_is_refused(self):
        with self.assertRaises(ValueError):
            mcnemar([1, 0], [1])


class HolmTests(unittest.TestCase):
    def test_step_down_is_monotone_in_the_input_order(self):
        out = holm([0.01, 0.04, 0.03])
        for got, want in zip(out, [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(got, want)

    def test_none_is_skipped_and_kept(self):
        out = holm([None, 0.02, 0.5])
        self.assertIsNone(out[0])
        self.assertAlmostEqual(out[1], 0.04)
        self.assertAlmostEqual(out[2], 0.5)


class BootstrapTests(unittest.TestCase):
    a = [0.0, 1.0, 0.5, 0.2, 0.9, 0.4, 0.3, 0.8] * 10
    b = [x + d for x, d in zip(a, [0.1, -0.05, 0.2, 0.0, 0.15, 0.1, 0.05, 0.1] * 10)]

    def test_interval_brackets_the_delta_and_is_seed_stable(self):
        r = paired_bootstrap(self.a, self.b, n_boot=2000)
        self.assertLessEqual(r["lo"], r["delta"])
        self.assertLessEqual(r["delta"], r["hi"])
        self.assertGreater(r["lo"], 0)          # every block of 8 moves up
        self.assertLess(r["p"], 0.05)
        self.assertEqual(r, paired_bootstrap(self.a, self.b, n_boot=2000))
        self.assertNotEqual(r, paired_bootstrap(self.a, self.b, n_boot=2000, seed=1))

    def test_strata_keep_their_sizes(self):
        # stratum x moves +1 on every item, stratum y never moves: a
        # within-stratum resample keeps the 50/50 mix, so the interval collapses
        a = [0.0] * 20
        b = [1.0] * 10 + [0.0] * 10
        strata = ["x"] * 10 + ["y"] * 10
        r = paired_bootstrap(a, b, strata=strata, n_boot=500)
        self.assertAlmostEqual(r["lo"], 0.5)
        self.assertAlmostEqual(r["hi"], 0.5)
        free = paired_bootstrap(a, b, n_boot=500)
        self.assertLess(free["lo"], 0.5)

    def test_no_difference_is_not_significant(self):
        r = paired_bootstrap(self.a, self.a, n_boot=500)
        self.assertEqual((r["delta"], r["p"]), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
