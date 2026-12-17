"""Unit tests for the speaker-rarity readouts (`scripts/prep/extract_speaker_rarity.py`,
`scripts/results_doc/build_voice_rarity.py`)."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.extract_speaker_rarity import (  # noqa: E402
    _acoustic_extremity,
    _quintiles,
    _within_lang_knn_rarity,
)
from scripts.results_doc.build_voice_rarity import _macro_aggregate, _summarize_leaf  # noqa: E402


class SpeakerRarityTest(unittest.TestCase):
    def test_knn_rarity_separates_outlier_from_cluster(self):
        rng = np.random.default_rng(0)
        # 40 speakers clustered near e0, 1 outlier near e1
        embs = np.zeros((41, 16), dtype=np.float32)
        embs[:40, 0] = 1.0
        embs[:40] += rng.normal(0, 0.08, size=(40, 16))
        embs[40, 1] = 1.0
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        r = _within_lang_knn_rarity(embs, k=5, dup_cos=0.999)
        self.assertGreater(r[40], float(np.median(r[:40])) + 0.5)

    def test_acoustic_extremity_and_quintiles_and_summary(self):
        rng = np.random.default_rng(7)
        n = 100
        feats = np.column_stack([
            rng.normal(160.0, 20.0, n),  # f0
            rng.normal(3.0, 0.5, n),     # iqr
            np.full(n, 0.6),
            np.full(n, 5.0),
            rng.normal(15.0, 2.0, n),    # char_rate
        ])
        feats[-1, 0] = 420.0
        feats[-1, 4] = 28.0
        ext = _acoustic_extremity(feats)
        qs = _quintiles(ext)
        self.assertEqual(int(qs[-1]), 5)
        self.assertEqual(set(qs.tolist()), {1, 2, 3, 4, 5})

        # Verify _summarize_leaf and _macro_aggregate preserve exact Q5 - Q1 drop
        rar = {
            f"u{i}": {
                "train_rarity": float(i) / n, "knn_rarity": float(i) / n, "acoustic_ext": float(ext[i]),
                "train_q": int((i * 5) // n) + 1, "knn_q": int((i * 5) // n) + 1, "ac_q": int(qs[i]),
            }
            for i in range(n)
        }
        xutt = {f"u{i}": 80.0 - 2.0 * ((i * 5) // n) for i in range(n)}
        spk = {f"u{i}": 84.0 - 2.0 * ((i * 5) // n) for i in range(n)}
        wer = {f"u{i}": {"wer": 0.10} for i in range(n)}
        leaf = _summarize_leaf(rar, xutt, spk, wer, np.random.default_rng(1))
        self.assertAlmostEqual(leaf["train_q"]["delta_q5_q1"]["spk_xutt"], -8.0, places=2)
        agg = _macro_aggregate([leaf, leaf], np.random.default_rng(2))
        self.assertAlmostEqual(agg["train_q"]["delta_q5_q1"]["spk_xutt"], -8.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
