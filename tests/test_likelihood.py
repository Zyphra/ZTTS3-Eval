"""Unit tests for the teacher-forced likelihood layer (`utils/likelihood_backend.py`,
`scripts/score/score_likelihood.py`, `scripts/results_doc/build_likelihood.py`)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.results_doc import build_likelihood  # noqa: E402
from scripts.score.score_likelihood import build_auto_minimal_pairs  # noqa: E402
from utils.likelihood_backend import make_likelihood_backend  # noqa: E402


class LikelihoodBackendTest(unittest.TestCase):
    def test_mock_nll_and_minimal_pairs(self):
        b = make_likelihood_backend("mock", model_id="mock-0.6b")
        u = b.score_utterance("audio_001.wav", "The quick brown fox jumps over the lazy dog.", lang="en")
        self.assertEqual(len(u.nll_per_cb), 16)
        self.assertEqual(len(u.quarter_cb0_nll), 4)
        self.assertEqual(len(u.quarter_acoustic_nll), 4)
        self.assertAlmostEqual(u.cb0_nll, u.nll_per_cb[0], places=5)
        self.assertAlmostEqual(u.acoustic_nll, float(np.mean(u.nll_per_cb[1:])), places=4)

        p_txt = b.score_text_pair("audio_001.wav", "The quick brown fox.", "The foil brown fox.", lang="en")
        self.assertTrue(p_txt.preferred_cb0)
        self.assertGreater(p_txt.delta_cb0, 0.0)

        p_spk = b.score_speaker_pair(
            "audio_001.wav", "Hello world.", "ref_same.wav", "ref_mismatch.wav", lang="en"
        )
        self.assertTrue(p_spk.preferred_total)
        self.assertGreater(p_spk.delta_acoustic, 0.0)

    def test_window_margin_compares_equal_frame_counts(self):
        """A correct reading 6 frames longer than its foil: the span margin prefers the shorter foil by its extra
        frames alone; the window margin compares equal frame counts (the longer span's, clipped to what is left of
        the foil), so the foil's window runs on into its following context, where a surprising frame decides it."""
        from utils.likelihood_backend import LikelihoodBackend, UtteranceNLL

        def utt(cb0: list[float]) -> UtteranceNLL:
            m = np.repeat(np.asarray(cb0, dtype=np.float32)[:, None], 2, axis=1)
            return UtteranceNLL(nll_total=0.0, cb0_nll=0.0, acoustic_nll=0.0, nll_per_cb=[0.0, 0.0], eos_nll=None,
                                n_frames=len(cb0), dur_s=0.0, quarter_cb0_nll=[None] * 4,
                                quarter_acoustic_nll=[None] * 4, frame_nll=m)

        b = LikelihoodBackend()
        b.frame_rate_hz = 1.0
        cor = utt([1.0] * 2 + [2.0] * 10 + [1.0] * 4)              # span = frames [2, 12): 10 frames at 2 nats
        foi = utt([1.0] * 2 + [2.0] * 4 + [9.0] + [1.0] * 3)        # span = frames [2, 6); a 9-nat frame follows it
        p = b._pair_from("audio", cor, foi, [2.0, 12.0], [2.0, 6.0])
        self.assertLess(p.delta_cb0_span, 0.0)                     # 8 - 20: the shorter foil wins the span margin
        self.assertEqual(p.win_frames, 8)                           # 10, clipped to the 8 frames left in the foil
        self.assertAlmostEqual(p.delta_cb0_win, (4 * 2 + 9 + 3) - 8 * 2.0)
        self.assertTrue(p.preferred_cb0_win)

    def test_score_likelihood_cli_mock_and_builder(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = os.path.join(td, "data")
            wav_dir = os.path.join(td, "wavs")
            out_dir = os.path.join(td, "results", "mock_sys", "likelihood_clean_en")
            os.makedirs(data_dir)
            os.makedirs(wav_dir)

            t = np.linspace(0, 0.4, 6400, endpoint=False, dtype=np.float32)
            wav = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
            lines_txt, lines_scp = [], []
            sents = [
                ("u1", "Is this a real question about elephants?"),
                ("u2", "This is a calm declarative sentence about astronomy."),
                ("u3", "Did the scientist discover a remarkable mineral?"),
                ("u4", "The musicians rehearsed quietly before the concert."),
            ]
            for uid, txt in sents:
                wp = os.path.join(wav_dir, f"{uid}.wav")
                sf.write(wp, wav, 16000)
                lines_txt.append(f"{uid} {txt}\n")
                lines_scp.append(f"{uid} {wp}\n")
            Path(data_dir, "text").write_text("".join(lines_txt), encoding="utf-8")
            Path(data_dir, "prompt_text").write_text("".join(lines_txt), encoding="utf-8")
            Path(data_dir, "prompt_wav.scp").write_text("".join(lines_scp), encoding="utf-8")
            Path(data_dir, "target_wav.scp").write_text("".join(lines_scp), encoding="utf-8")

            cmd = [
                sys.executable, str(REPO / "scripts" / "score" / "score_likelihood.py"),
                "--mode", "both", "--backend", "mock", "--model-id", "mock-0.6b",
                "--system", "mock_sys", "--task", "in-the-wild", "--lang", "en",
                "--data", data_dir, "--out-dir", out_dir, "--max-per-suite", "4",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "likelihood_nll.jsonl")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "likelihood_pairs.jsonl")))

            payload = build_likelihood.build_payload(
                results_root=os.path.join(td, "results"),
                snapshot_path=os.path.join(td, "no_snap.json"),
            )
            self.assertIn("clean_en", payload["datasets"])
            sys_entry = payload["datasets"]["clean_en"]["systems"][0]
            self.assertEqual(sys_entry["system"], "mock_sys")
            self.assertEqual(sys_entry["nll"]["n_utts"], 4)
            self.assertEqual(len(sys_entry["nll"]["per_cb"]), 16)
            self.assertEqual(len(sys_entry["nll"]["by_position"]), 4)
            self.assertGreaterEqual(len(sys_entry["pairs"]), 2)

    def test_auto_minimal_pair_builder(self):
        items = [
            {"uid": "u1", "text": "Does the volcano erupt often?", "audio": "a1.wav", "ref_audio": "r1.wav"},
            {"uid": "u2", "text": "The observatory tracks comets nightly.", "audio": "a2.wav", "ref_audio": "r2.wav"},
            {"uid": "u3", "text": "Can telescopes resolve distant galaxies?", "audio": "a3.wav", "ref_audio": "r3.wav"},
        ]
        pairs = build_auto_minimal_pairs(items, "en", max_per_suite=4)
        suites = {p["suite"] for p in pairs}
        self.assertEqual(suites, {"punctuation", "lexical", "speaker_match"})

    def test_zonos3_gdn_and_shear_math(self):
        import torch
        import torch.nn.functional as F
        from utils.likelihood_backend import _pure_chunk_gated_delta_rule, _zonos3_shear

        torch.manual_seed(7)
        B, T, H, D = 1, 79, 4, 16
        q = F.normalize(torch.randn(B, T, H, D), dim=-1)
        k = F.normalize(torch.randn(B, T, H, D), dim=-1)
        v = torch.randn(B, T, H, D)
        g = -F.softplus(torch.randn(B, T, H)) * 0.25
        beta = torch.sigmoid(torch.randn(B, T, H))
        o_chunk = _pure_chunk_gated_delta_rule(torch, F, q, k, v, g, beta, chunk_size=32)

        S = torch.zeros(B, H, D, D)
        o_rec = torch.zeros_like(v)
        qs = q * (D ** -0.5)
        for t in range(T):
            S = S * g[:, t].exp()[..., None, None]
            kv = (S * k[:, t, :, :, None]).sum(-2)
            dv = (v[:, t] - kv) * beta[:, t, :, None]
            S = S + k[:, t].unsqueeze(-1) * dv.unsqueeze(-2)
            o_rec[:, t] = torch.einsum("bhd,bhdm->bhm", qs[:, t], S)
        self.assertLess(float((o_chunk - o_rec).abs().max()), 1e-4)

        # Verify shear delay pattern: codebook c delayed by c steps
        codes = torch.arange(1, 31, dtype=torch.long).view(10, 3)
        pad = 4097
        sh = _zonos3_shear(torch, codes, pad)
        self.assertEqual(tuple(sh.shape), (10, 3))
        self.assertEqual(int(sh[0, 1]), pad)
        self.assertEqual(int(sh[0, 2]), pad)
        self.assertEqual(int(sh[1, 2]), pad)
        for t in range(7):
            for c in range(3):
                self.assertEqual(int(sh[t + c, c]), int(codes[t, c]))


if __name__ == "__main__":
    unittest.main()
