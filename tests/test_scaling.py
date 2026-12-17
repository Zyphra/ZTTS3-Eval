"""Unit tests for the same-recipe scaling arms (`assets/scaling_arms.json`,
`scripts/results_doc/build_scaling.py`)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.results_doc import build_scaling  # noqa: E402


class ScalingArmsTest(unittest.TestCase):
    def test_scaling_arms_config_and_payload(self):
        spec = json.loads(Path(REPO / "assets" / "scaling_arms.json").read_text(encoding="utf-8"))
        self.assertIn("arms", spec)
        ids = {a["id"] for a in spec["arms"]}
        self.assertTrue(ids and all(i.startswith("zonos3_") for i in ids), ids)

        payload = build_scaling.build_payload()
        self.assertIn("arms", payload)
        self.assertIn("metric_catalog", payload)
        self.assertIn("param_overlays", payload)

        self.assertEqual(ids, {"zonos3_final_train_steps"})
        arm = spec["arms"][0]
        self.assertEqual(arm["codec_floor"], "codec_opus_dual_15hz")
        self.assertGreaterEqual(len(arm["points"]), 10)


if __name__ == "__main__":
    unittest.main()
