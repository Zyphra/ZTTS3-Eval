"""Codec-resynthesis floor: the generator (`scripts/gen/resynthesize_codec.py`), its
`codec` scoring mode in the shared loop (`scripts/score/lib_infer_scoring.sh`,
`utils.benchmark`) and its reference-row semantics (`scripts/results_doc/rd_common.py`)."""
from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.gen.resynthesize_codec import (  # noqa: E402
    make_codec,
    resample_audio,
    roundtrip_snr_db,
    source_items,
)
from scripts.results_doc import rd_common  # noqa: E402
from utils.benchmark import expected_kinds, scoring_mode  # noqa: E402


class CodecResynthesisTest(unittest.TestCase):
    def test_pcm_passthrough_roundtrip(self):
        sr = 16000
        t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
        wav = 0.4 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
        codec = make_codec("pcm_passthrough", target_sr=24000)
        recon, out_sr, n_frames = codec.resynthesize(wav, sr)
        self.assertEqual(out_sr, 24000)
        self.assertEqual(n_frames, 0)
        self.assertGreater(len(recon), 11000)
        orig24 = resample_audio(wav, sr, 24000)
        snr = roundtrip_snr_db(orig24, recon)
        self.assertIsNotNone(snr)
        self.assertGreater(snr, 40.0)

    def test_codec_baseline_labels_and_conditions(self):
        self.assertEqual(rd_common.label("codec_qwen3_12hz"), "codec:qwen3-12hz")
        self.assertIsNone(rd_common.condition("codec_qwen3_12hz"))
        self.assertTrue(rd_common.is_reference("codec_qwen3_12hz"))
        self.assertFalse(rd_common.is_reference("omni_voxcpm2"))

    def test_unknown_codec_raises(self):
        with self.assertRaises(ValueError):
            make_codec("nonexistent_codec")

    def test_opus_dual_codec_class_metadata(self):
        from scripts.gen import resynthesize_codec

        self.assertEqual(resynthesize_codec.OpusDual15HzCodec.name, "opus_dual_15hz")
        self.assertEqual(resynthesize_codec.OpusDual15HzCodec.sample_rate, 44100)
        self.assertEqual(resynthesize_codec.OpusDual15HzCodec.frame_rate, 15.0)
        self.assertEqual(resynthesize_codec.OpusDual15HzCodec.num_codebooks, 10)
        self.assertAlmostEqual(resynthesize_codec.OpusDual15HzCodec.bitrate_kbps, 1.8, places=3)
        with self.assertRaises(ValueError) as cm:
            resynthesize_codec.make_codec("nonexistent_codec")
        self.assertIn("opus_dual_15hz", str(cm.exception))


def _set(root, with_target):
    """A data/<task>/<lang> dir of two items and a matching leaf with two wavs."""
    dd = Path(root, "data")
    dd.mkdir()
    (dd / "text").write_text("u1 target one\nu2 target two\n")
    (dd / "prompt_text").write_text("u1 prompt one\nu2 prompt two\n")
    (dd / "prompt_wav.scp").write_text(f"u1 {root}/p1.wav\nu2 {root}/p2.wav\n")
    if with_target:
        (dd / "target_wav.scp").write_text(f"u1 {root}/t1.wav\nu2 {root}/t2.wav\n")
    leaf = Path(root, "leaf")
    (leaf / "wavs").mkdir(parents=True)
    for u in ("u1", "u2"):
        (leaf / "wavs" / f"{u}.wav").write_bytes(b"")
    return dd, leaf


class CodecScoringModeTest(unittest.TestCase):
    """A codec leaf resynthesizes the real recordings: the prompt clip on Clean (so WER
    is graded against prompt_text, not the target text) and the held-out target on ITW
    (so its prompt similarity is already the held-out one and no xutt pass runs)."""

    def test_mode_and_kinds(self):
        self.assertEqual(scoring_mode("codec_qwen3_12hz"), "codec")
        self.assertEqual(scoring_mode("omni_voxcpm2"), "system")
        with tempfile.TemporaryDirectory() as d:
            Path(d, "target_wav.scp").write_text("u1 /t/u1.wav\n")
            self.assertEqual(expected_kinds("system", d), ["wer", "spk", "xutt", "mos"])
            self.assertEqual(expected_kinds("codec", d), ["wer", "spk", "mos"])

    def test_generator_source_matches_scoring_reference(self):
        for with_target, audio in ((False, "p1.wav"), (True, "t1.wav")):
            with tempfile.TemporaryDirectory() as d:
                dd, _ = _set(d, with_target)
                self.assertEqual(source_items(str(dd))[0], ("u1", f"{d}/{audio}"))

    def _score(self, with_target):
        """Run score_lang_dir in codec mode with a PY that records every scorer call
        (and runs the real interpreter for the resume gates)."""
        with tempfile.TemporaryDirectory() as d:
            dd, leaf = _set(d, with_target)
            log = Path(d, "calls.log")
            py = Path(d, "py")
            py.write_text("#!/bin/bash\n"
                          f'echo "$*" >> "{log}"\n'
                          f'case "$1" in -m|-c|-) exec "{sys.executable}" "$@" ;; esac\n'
                          "exit 0\n")
            py.chmod(py.stat().st_mode | stat.S_IXUSR)
            proc = subprocess.run(
                ["bash", "-c", '. scripts/score/lib_infer_scoring.sh; '
                               'score_lang_dir "$1" "$2" en codec', "_", str(dd), str(leaf)],
                cwd=REPO, capture_output=True, text=True, timeout=120,
                env={**os.environ, "PY": str(py), "SCORE_GPU": "0"})
            self.assertEqual(proc.returncode, 0, proc.stderr)
            calls = [c for c in log.read_text().splitlines() if not c.startswith(("-m", "-c"))]
            return dd, calls

    def test_clean_codec_leaf_grades_wer_against_prompt_text(self):
        dd, calls = self._score(with_target=False)
        ref = next(c for c in calls if "get_wav_res_ref_text.py" in c).split()[1]
        self.assertEqual(ref, f"{dd}/prompt_text")
        spk = [c for c in calls if "eval_speaker_similarity.py" in c]
        self.assertEqual(len(spk), 1)
        self.assertIn(f"--prompt-wavs {dd}/prompt_wav.scp", spk[0])

    def test_itw_codec_leaf_has_no_xutt_pass(self):
        dd, calls = self._score(with_target=True)
        ref = next(c for c in calls if "get_wav_res_ref_text.py" in c).split()[1]
        self.assertEqual(ref, f"{dd}/text")
        spk = [c for c in calls if "eval_speaker_similarity.py" in c]
        self.assertEqual(len(spk), 1)
        self.assertIn(f"--prompt-wavs {dd}/prompt_wav.scp", spk[0])


class HeldoutSimilarityTest(unittest.TestCase):
    """build_results copies `spk` into `spk_xutt` only for rows whose audio is the
    held-out recording itself."""

    def test_heldout_rows(self):
        self.assertTrue(rd_common.spk_is_heldout("gt_in-the-wild", ""))
        self.assertTrue(rd_common.spk_is_heldout("codec_qwen3_12hz", "in-the-wild_mini"))
        self.assertFalse(rd_common.spk_is_heldout("codec_qwen3_12hz", "clean_mini"))
        self.assertFalse(rd_common.spk_is_heldout("gt_clean", ""))
        self.assertFalse(rd_common.spk_is_heldout("omni_voxcpm2", "in-the-wild"))


if __name__ == "__main__":
    unittest.main()
