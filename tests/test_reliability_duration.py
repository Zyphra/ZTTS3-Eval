"""Unit tests for length/duration-conditioned reliability in build_reliability.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.results_doc import build_reliability as BR  # noqa: E402


class ReliabilityDurationTest(unittest.TestCase):
    def test_runaway_uses_expected_duration_not_generated_duration(self):
        # A short 4-word utterance whose generation ran away to 35 seconds MUST land in
        # the 0-4s expected-duration bin, NOT 25-60s (avoiding runaway circularity). The task
        # has no `results/gt_<task>` leaf, so the expected duration comes from the reference
        # char rate alone (hermetic: no repository results are read).
        with tempfile.TemporaryDirectory() as tmp:
            leaf = Path(tmp) / "sys" / "lengthtest" / "en"
            leaf.mkdir(parents=True)
            rows = []
            items = {}
            for i in range(25):
                uid = f"u{i:03d}"
                is_ra = i < 5
                # Short 20-char text (~1.3s expected)
                ref = "Hello world today ok"
                hyp = "um" if is_ra else ref
                wer = 1.0 if is_ra else 0.0
                rows.append(f"/w/{uid}.wav\t{wer}\t{ref}\t{hyp}\t0.0\t0.0\t{wer}\n")
                items[uid] = {
                    "runaway": is_ra,
                    "truncated_at_cap": False,
                    "duration_s": 35.0 if is_ra else 1.5,
                    "expected_s": 1.3,
                }
            raw_path = leaf / "wav_res_ref_text.wer.raw"
            raw_path.write_text("".join(rows), encoding="utf-8")
            (leaf / "generation_report.json").write_text(json.dumps({"items": items}), encoding="utf-8")

            lr = BR.load_length_records([str(raw_path)], task="lengthtest", is_gt=False)
            self.assertEqual(lr["edits"].size, 25)
            # Every utterance has expected duration < 4s despite 5 runaways lasting 35s
            self.assertTrue(np.all(lr["exp_s"] < 4.0))
            self.assertEqual(int(lr["runaway"].sum()), 5)
            self.assertEqual(int(lr["fail"].sum()), 5)

            rng = np.random.default_rng(1)
            summ = BR.summarize_by_length(lr, "exp_s", BR.DURATION_BINS, rng, boot=200)
            self.assertEqual(len(summ["bins"]), 1)
            b0 = summ["bins"][0]
            self.assertEqual(b0["bin"], "0-4s")
            self.assertEqual(b0["n"], 25)
            self.assertAlmostEqual(b0["fail_pct"], 20.0, places=2)
            self.assertAlmostEqual(b0["runaway_pct"], 20.0, places=2)


if __name__ == "__main__":
    unittest.main()
