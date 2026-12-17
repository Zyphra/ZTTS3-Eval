"""Tests for the families view payload (scripts/results_doc/build_families.py).

Only the two rules the view's honesty rests on: a Report record becomes a cell
on the right scale (and an unknown table is an error, never a silent drop), and
a folder's coverage state follows from its generated and scored item counts.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.results_doc import build_families as BF  # noqa: E402
from scripts.results_doc.build_conditions import METRICS  # noqa: E402


class RecordMapping(unittest.TestCase):
    def test_entityx_pass_stats_cell(self):
        rec = {"table": BF.T_ENTITYX, "row": "zonos2", "col": "en",
               "stats": {"pass_at_1": 0.88, "pass_at_1_ci": [0.87, 0.89], "k": 1, "n": 9000}}
        [(family, kind, cell)] = BF.map_record(rec)
        self.assertEqual((family, kind), ("entityx", "cell"))
        self.assertEqual((cell["system"], cell["lang"], cell["metric"]), ("zonos2", "en", "pass"))
        self.assertEqual(cell["value"], 88.0)
        self.assertEqual(cell["ci"], [87.0, 89.0])
        self.assertNotIn("pass_at_k", cell)
        self.assertNotIn("pass_all_k", cell)

    def test_unknown_title_raises(self):
        with self.assertRaisesRegex(ValueError, "unmapped table: 14. something new"):
            BF.map_record({"table": "14. something new", "row": "x", "col": "en", "stats": {}})


class CoverageState(unittest.TestCase):
    """Folder states for entityx-like leaves: `wavs/*.wav` + `entity_match.items.jsonl`."""

    N = 1500

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.universe = {f"u{i:04d}" for i in range(self.N)}
        self.loader = METRICS["entity"][1]

    def tearDown(self):
        self.tmp.cleanup()

    def leaf(self, name, n_wavs, n_scored):
        leaf = os.path.join(self.tmp.name, name)
        os.makedirs(os.path.join(leaf, "wavs"))
        uids = sorted(self.universe)
        for u in uids[:n_wavs]:
            Path(leaf, "wavs", f"{u}.wav").touch()
        if n_scored:
            with open(os.path.join(leaf, "entity_match.items.jsonl"), "w") as f:
                for u in uids[:n_scored]:
                    f.write(json.dumps({"uttid": u, "ok": True}) + "\n")
        return leaf

    def state(self, n_wavs, n_scored, name):
        return BF.folder_state(self.universe, self.leaf(name, n_wavs, n_scored), self.loader)[0]

    def test_states(self):
        self.assertEqual(self.state(1500, 1500, "done"), "complete")
        self.assertEqual(self.state(1500, 120, "stale"), "unscored")
        self.assertEqual(self.state(120, 0, "cut"), "partial")
        self.assertEqual(self.state(0, 0, "none"), "missing")


class PairUnitCoverage(unittest.TestCase):
    """A per-item-file family scored on pairs (punctprosody): 180 wavs, 90 pair units.
    A run over the whole set is complete even when the scorer could not measure a few
    pairs; a run over part of the set is not."""

    def leaf(self, tmp, n_expected, n_lines):
        os.makedirs(os.path.join(tmp, "wavs"))
        for i in range(180):
            Path(tmp, "wavs", f"uttid_{i + 1}.wav").touch()
        with open(os.path.join(tmp, "punctprosody.txt"), "w") as f:
            for i in range(n_lines):
                f.write(f"pair_{i + 1:03d} {i % 2} question_vs_decl\n")
            f.write("avg 0.5\n")
            if n_expected is not None:
                f.write(f"#N_EXPECTED: {n_expected}\n")
        return tmp

    def state(self, n_expected, n_lines):
        with tempfile.TemporaryDirectory() as tmp:
            st, n_wavs, n_scored, sc = BF.item_folder_state(180, 90, self.leaf(tmp, n_expected, n_lines),
                                                            "punctprosody")
            return st, n_scored, len(sc[2])

    def test_whole_set_with_unmeasurable_pairs_is_complete(self):
        self.assertEqual(self.state(90, 88), ("complete", 180, 88))

    def test_part_of_the_set_is_unscored(self):
        self.assertEqual(self.state(None, 40), ("unscored", 80, 40))


if __name__ == "__main__":
    unittest.main()
