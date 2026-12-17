"""Unit tests for utils/discreteness.py (3-draw bimodality & pairwise order violations)."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.discreteness import bimodality_stats, order_violation_pair  # noqa: E402


class BimodalityTest(unittest.TestCase):
    def test_pure_discrete_all_or_nothing(self):
        # 50% always wrong (0/3), 50% always right (3/3) -> ICC == 1.0, excess_bimodal == 75.0 pp
        T = np.vstack([np.zeros((200, 3)), np.ones((200, 3))])
        st = bimodality_stats(T, n_boot=500, seed=0)
        self.assertIsNotNone(st)
        self.assertEqual(st["bimodal_mass"], 100.0)
        self.assertEqual(st["sometimes_pct"], 0.0)
        self.assertAlmostEqual(st["null_bimodal"], 25.0, places=2)
        self.assertAlmostEqual(st["excess_bimodal"], 75.0, places=2)
        self.assertAlmostEqual(st["icc"], 1.0, places=3)
        self.assertEqual(st["hist"], [50.0, 0.0, 0.0, 50.0])

    def test_homogeneous_binomial_noise(self):
        # Large i.i.d. Bernoulli(0.5) draw matrix -> ICC ≈ 0, excess_bimodal ≈ 0
        rng = np.random.default_rng(42)
        T = (rng.random((6000, 3)) < 0.5).astype(float)
        st = bimodality_stats(T, n_boot=500, seed=0)
        self.assertAlmostEqual(st["icc"], 0.0, delta=0.03)
        self.assertAlmostEqual(st["excess_bimodal"], 0.0, delta=2.0)
        self.assertLessEqual(st["icc_ci"][0], 0.03)
        self.assertGreaterEqual(st["icc_ci"][1], -0.03)

    def test_single_draw_returns_none(self):
        T = np.ones((50, 1))
        self.assertIsNone(bimodality_stats(T))


class OrderViolationTest(unittest.TestCase):
    def test_strict_guttman_nesting_zero_violation(self):
        # Model A gets items 0..49 always right; Model B gets items 0..79 always right.
        keys = [f"u{i}" for i in range(100)]
        Ta = np.vstack([np.ones((50, 3)), np.zeros((50, 3))])
        Tb = np.vstack([np.ones((80, 3)), np.zeros((20, 3))])
        ov = order_violation_pair(Ta, Tb, keys, keys, keep_order=True, n_boot=500, seed=0)
        self.assertEqual(ov["delta_pass"], 30.0)
        self.assertEqual(ov["hard_regression"], 0.0)
        self.assertEqual(ov["soft_regression"], 0.0)
        self.assertEqual(ov["guttman_violation"], 0.0)
        self.assertEqual(ov["n_a_beats_b"], 0)
        self.assertEqual(ov["n_b_beats_a"], 30)

    def test_hard_regression_and_guttman_ratio(self):
        # 10 items A always right & B always wrong; 30 items A always wrong & B always right; 60 ties
        keys = [f"u{i}" for i in range(100)]
        Ta = np.vstack([np.ones((10, 3)), np.zeros((30, 3)), np.ones((60, 3))])
        Tb = np.vstack([np.zeros((10, 3)), np.ones((30, 3)), np.ones((60, 3))])
        ov = order_violation_pair(Ta, Tb, keys, keys, keep_order=True, n_boot=500, seed=0)
        self.assertEqual(ov["delta_pass"], 20.0)
        self.assertEqual(ov["hard_regression"], 10.0)
        self.assertEqual(ov["soft_regression"], 10.0)
        # 10 / (10 + 30) = 25.0%
        self.assertAlmostEqual(ov["guttman_violation"], 25.0, places=2)


if __name__ == "__main__":
    unittest.main()
