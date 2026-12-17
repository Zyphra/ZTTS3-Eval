"""Capability index fit (scripts/results_doc/build_capability_index.py).

Noise-free synthetic scores drawn from the model itself, so the expected placement
is known exactly.

    .venv/bin/python -m unittest tests.test_capability_index
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.results_doc import build_capability_index as ci  # noqa: E402


def synthetic(capability, coverage):
    """(system, item, dimension, performance) from sigmoid(a·(C − D)); `coverage`
    maps a system to the item indices it was scored on (default: all)."""
    rng = np.random.default_rng(0)
    n_items = 48
    difficulty = np.linspace(-2.5, 2.5, n_items)
    slope = rng.uniform(0.6, 1.8, n_items)
    obs = []
    for s, c in capability.items():
        for i in coverage.get(s, range(n_items)):
            p = 1 / (1 + np.exp(-slope[i] * (c - difficulty[i])))
            obs.append((s, f"m{i % 4}|t|l{i}", ci.DIMENSIONS[i % 4], float(p)))
    return obs, difficulty


class CapabilityIndexFitTest(unittest.TestCase):
    def fit(self, obs, anchors):
        P = ci.Problem(obs)
        C = P.unpack(P.fit(P.si, P.ii, P.y, P.w, P.x0()))[0]
        a, b = ci.anchor_map(P.systems, C, anchors)
        return dict(zip(P.systems, a + b * C))

    def test_partial_coverage_is_placed_by_item_difficulty_not_raw_mean(self):
        capability = {"s0": -1.5, "s1": -0.5, "s2": 0.5, "s3": 1.5, "s4": 2.5}
        obs, difficulty = synthetic(capability, {})
        easy = [i for i in range(len(difficulty)) if difficulty[i] < 0]
        # s2 is scored only on the easy half: its raw mean beats s3's full-set mean
        obs = [o for o in obs if o[0] != "s2" or int(o[1].rsplit("l", 1)[1]) in easy]
        raw = {s: np.mean([o[3] for o in obs if o[0] == s]) for s in capability}
        self.assertGreater(raw["s2"], raw["s3"])

        index = self.fit(obs, (("s4", 100.0), ("s0", 50.0)))
        self.assertEqual(sorted(index, key=index.get), ["s0", "s1", "s2", "s3", "s4"])
        self.assertAlmostEqual(index["s4"], 100.0, places=9)
        self.assertAlmostEqual(index["s0"], 50.0, places=9)
        # equally spaced true capabilities stay roughly equally spaced on the index
        gaps = np.diff([index[s] for s in ("s0", "s1", "s2", "s3", "s4")])
        self.assertLess(gaps.max() / gaps.min(), 1.5)

    def test_inverted_anchors_refuse_to_define_a_scale(self):
        obs, _ = synthetic({"lo": -1.0, "hi": 1.0}, {})
        with self.assertRaises(SystemExit):
            self.fit(obs, (("lo", 100.0), ("hi", 50.0)))


class BreakdownTest(unittest.TestCase):
    def test_parts_add_up_to_the_index(self):
        # Noisy scores, so every group pulls on the fit; two test sets, four dimensions.
        obs, _ = synthetic({"s0": -1.5, "s1": 0.0, "s2": 0.8, "s3": 2.0}, {})
        rng = np.random.default_rng(1)
        obs = [(s, it.replace("|t|", "|clean|" if k % 3 else "|in-the-wild|"), d,
                float(np.clip(p + rng.normal(0, 0.08), 0, 1)))
               for k, (s, it, d, p) in enumerate(obs)]
        metrics = {f"m{k}": (ci.DIMENSIONS[k], None, "", None) for k in range(4)}
        P = ci.Problem(obs)
        x = P.fit(P.si, P.ii, P.y, P.w, P.x0())
        C = P.unpack(x)[0]
        a, b = ci.anchor_map(P.systems, C, (("s3", 100.0), ("s0", 50.0)))
        for i, part in enumerate(ci.breakdown(P, x, a, b, obs, metrics, ci.DIMENSIONS)):
            index = a + b * C[i]
            dims, sets = part["dimensions"], part["sets"]
            self.assertAlmostEqual(sum(g["points"] for g in dims), index, delta=0.3)
            self.assertAlmostEqual(sum(g["points"] for g in sets), index, delta=0.3)
            self.assertAlmostEqual(sum(g["weight"] for g in dims), 1.0, delta=0.005)
            for g in dims:
                self.assertAlmostEqual(sum(m["points"] for m in g["metrics"]), g["points"], delta=0.15)


class CharSecItemsTest(unittest.TestCase):
    def test_char_s_counts_only_leaves_the_snapshot_scored(self):
        # A partial generation that build_results' coverage gate dropped still gets a
        # speaking-rate series; it must not credit the system with that language.
        sr = {"panels": [{"key": "clean|ar", "set": "clean", "lang": "ar", "series": [
            {"name": "gt_clean", "d_ref": 0.2, "x_ceiling": 1.0, "split": "random 50/50"},
            {"name": "partial", "d_ref": 0.4, "x_ceiling": 1.5}]}]}
        rows = [{"model": "partial", "task": "clean", "set": "en"},
                {"model": "partial", "task": "clean", "set": "ALL"}]
        names = {o[0] for o in ci.charsec_observations(sr, ci.scored_leaves(rows))}
        self.assertEqual(names, {ci.REAL})


class ItemCurvesTest(unittest.TestCase):
    def test_curves_on_the_index_scale_equal_the_fitted_model(self):
        # The interpreting-the-index panels draw sigmoid(slope·(index − difficulty)) on
        # the anchored scale: at every system's index it must give the fitted model's own
        # prediction sigmoid(α·(C − D)).
        capability = {"s0": -1.5, "s1": -0.5, "s2": 0.5, "s3": 1.5}
        obs, _ = synthetic(capability, {})
        obs = [o + (o[3],) for o in obs]                 # raw value = performance here
        P = ci.Problem(obs)
        x = P.fit(P.si, P.ii, P.y, P.w, P.x0())
        C, D, A = P.unpack(x)
        a, b = ci.anchor_map(P.systems, C, (("s3", 100.0), ("s0", 50.0)))
        cur = ci.item_curves(P, x, a, b, obs)
        worst = 0.0
        for i, it in enumerate(cur["items"]):
            for s, _ in it["obs"]:
                t = a + b * C[s]
                p_index = 1 / (1 + np.exp(-it["slope"] * (t - it["difficulty"])))
                p_model = 1 / (1 + np.exp(-A[i] * (C[s] - D[i])))
                worst = max(worst, abs(p_index - p_model))
        self.assertLess(worst, 1e-3)


class RealSpeechObservationsTest(unittest.TestCase):
    def test_panel_restricted_baseline_rows_are_not_counted_again(self):
        row = {"wer": [5.0, 0.0, 5.0], "set": "en"}
        rows = [dict(row, model="gt_in-the-wild", task=""),
                dict(row, model="gt_in-the-wild", task="in-the-wild_mini"),
                dict(row, model="gt_in-the-wild", task="in-the-wild_delta"),
                dict(row, model="sys", task="in-the-wild")]
        obs = ci.observations(rows, {"wer": ci.METRICS["wer"]})
        self.assertEqual(sorted(o[0] for o in obs), ["real speech", "sys"])


class DomainIndexTest(unittest.TestCase):
    def test_domain_refit_recovers_each_system_from_its_domain_scores_alone(self):
        # Noise-free scores: with the general fit's item parameters fixed, a system's
        # domain-only refit lands where the general fit put it, on the same scale.
        capability = {"s0": -1.5, "s1": -0.5, "s2": 0.5, "s3": 1.5, "s4": 2.5}
        obs, _ = synthetic(capability, {})
        P = ci.Problem(obs)
        x = P.fit(P.si, P.ii, P.y, P.w, P.x0())
        C, D, A = P.unpack(x)
        a, b = ci.anchor_map(P.systems, C, (("s4", 100.0), ("s0", 50.0)))
        dim = ci.DIMENSIONS[1]
        rows = np.flatnonzero(np.array([o[2] for o in obs]) == dim)
        systems = list(range(P.nS))
        dom = ci.domain_capabilities(P.si[rows], P.ii[rows], P.y[rows], D, A, systems,
                                     len(set(P.ii[rows])))
        for s in systems:
            self.assertAlmostEqual(a + b * dom[s], a + b * C[s], delta=1.0)

    def test_eligibility_needs_two_families_scored_within_range(self):
        # s_in: two families inside [5%, 95%]; s_one: one inside, one saturated at 99%
        obs = [("s_in", "fa|families|en", "reading", 0.5, 50.0),
               ("s_in", "fb|families|en", "reading", 0.4, 40.0),
               ("s_one", "fa|families|en", "reading", 0.6, 60.0),
               ("s_one", "fb|families|en", "reading", 0.99, 99.0),
               ("s_one", "wer|clean|en", "intelligibility", 0.5, 50.0)]
        P = ci.Problem(obs)
        names = [P.systems[s] for s in ci.domain_eligible(P, obs, "reading")]
        self.assertEqual(names, ["s_in"])


class DeclaredLanguagesTest(unittest.TestCase):
    DECLARED = {"narrow": frozenset({"en", "de"}), "zonos3*": frozenset({"en", "ja"}),
                "zonos3-mini_x": frozenset({"en"})}

    def test_scores_outside_the_declared_languages_are_left_out(self):
        obs = [("narrow", "wer|in-the-wild|en", "intelligibility", 0.9, 10.0),
               ("narrow", "wer|in-the-wild|si", "intelligibility", 0.0, 100.0),
               ("narrow", "nsw_value|families|ja", "reading", 0.2, 20.0),
               ("zonos3-rate30", "wer|clean|ja", "intelligibility", 0.8, 20.0),   # prefix entry
               ("zonos3-mini_x", "wer|clean|ja", "intelligibility", 0.8, 20.0),   # exact entry wins
               (ci.REAL, "wer|in-the-wild|si", "intelligibility", 0.9, 10.0)]
        kept, dropped = ci.in_distribution(obs, self.DECLARED)
        self.assertEqual([(o[0], o[1]) for o in kept],
                         [("narrow", "wer|in-the-wild|en"), ("zonos3-rate30", "wer|clean|ja"),
                          (ci.REAL, "wer|in-the-wild|si")])
        self.assertEqual(dropped, {"narrow": 2, "zonos3-mini_x": 1})

    def test_a_system_without_declared_languages_stops_the_build(self):
        with self.assertRaises(SystemExit):
            ci.in_distribution([("new-tts", "wer|clean|en", "intelligibility", 0.9, 10.0)],
                               self.DECLARED)


if __name__ == "__main__":
    unittest.main()
