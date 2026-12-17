"""The failure rule (utils/failures.py): one reason per failed item, in precedence order."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.failures import REASONS, failures  # noqa: E402


class FailureRuleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="ztts_fail_"))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.data = self.root / "data"
        self.dec = self.root / "dec"
        self.data.mkdir()
        (self.dec / "wavs").mkdir(parents=True)
        uids = ["ok", "gone", "loop", "capped", "silent", "unscoreable", "loop_and_silent"]
        (self.data / "text").write_text("".join(f"{u} some words here\n" for u in uids))
        for u in uids:
            if u != "gone":
                sf.write(str(self.dec / "wavs" / f"{u}.wav"), np.zeros(800, dtype="float32"), 8000)
        report = {"items": {u: {"runaway": u.startswith("loop"), "truncated_at_cap": u == "capped"}
                            for u in uids}}
        (self.dec / "generation_report.json").write_text(json.dumps(report))
        hyp = {"ok": "some words here", "loop": "", "capped": "some", "silent": "",
               "unscoreable": "<UNSCOREABLE:APITimeoutError>", "loop_and_silent": ""}
        (self.dec / "wav_res_ref_text.wer.raw").write_text("".join(
            f"{self.dec}/wavs/{u}.wav\t0.5\tsome words here\t{h}\t0\t0\t0\n" for u, h in hyp.items()))

    def test_precedence_missing_runaway_truncated_empty(self):
        self.assertEqual(failures(self.data, self.dec), {
            "gone": "missing", "loop": "runaway", "capped": "truncated_at_cap",
            "silent": "empty", "unscoreable": "empty", "loop_and_silent": "runaway"})
        self.assertEqual(REASONS, ("missing", "runaway", "truncated_at_cap", "empty"))

    def test_unscored_leaf_without_length_info_only_counts_missing(self):
        (self.dec / "generation_report.json").unlink()
        (self.dec / "wav_res_ref_text.wer.raw").unlink()
        # no gen_meta.json / harness.json: utils.runaway.compute has nothing to judge
        self.assertEqual(failures(self.data, self.dec), {"gone": "missing"})


if __name__ == "__main__":
    unittest.main()
