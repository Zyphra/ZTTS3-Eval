"""Long-form harness + chunked long-form WER (oration family).

    .venv/bin/python -m unittest tests.test_longform_harness

Pins: the sentence splitter's boundaries (abbreviations, the 400-char cap, no
cut inside a sentence that fits), the stitch timing (fixed 250 ms gaps, unit
order), the silence segmenter's bounds, and that scripts/score/score_longform_wer.py
writes `.wer.raw` / `.wer` byte-identical to scripts/score/run_wer.py + average_wer.py
on the same fixture (both talking to a local stub ASR server). No GPU, no
network beyond 127.0.0.1.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.gen import generate_longform_harness as harness  # noqa: E402
from scripts.score import score_longform_wer as lfwer  # noqa: E402
from utils.longform_harness import (  # noqa: E402
    _CLOSERS, HARNESS_VERSION, SENTENCE_FINAL, plan, split_sentences, stitch,
)

ORATION_TEXT = REPO / "data/oration_clean/en/text"


def squash(s):
    return "".join(s.split())


class SplitterTest(unittest.TestCase):
    def test_version_and_exports_are_the_archived_harness(self):
        self.assertEqual(HARNESS_VERSION, "longform51-harness-sentence-v1")
        self.assertEqual(SENTENCE_FINAL, ".!?…。！？")

    def test_abbreviations_and_initials_do_not_split(self):
        text = ("Mr. and Mrs. Dursley met Dr. Watson at St. Paul. "
                "J. R. R. Tolkien wrote it in vol. 2, etc. as well. "
                "It cost 3.5 dollars! Gen. Lee agreed?")
        self.assertEqual(plan(text), [
            "Mr. and Mrs. Dursley met Dr. Watson at St. Paul.",
            "J. R. R. Tolkien wrote it in vol. 2, etc. as well.",
            "It cost 3.5 dollars!",
            "Gen. Lee agreed?",
        ])

    def test_frozen_quirks_of_v1_are_kept(self):
        # Behaviour of the archived longform51-harness-sentence-v1, kept exactly
        # (existing longform sets depend on it): a possessive "'s." reads as an
        # initial (no split), and "e.g." is not an abbreviation (split).
        self.assertEqual(plan("It is Paul's. Then he left."), ["It is Paul's. Then he left."])
        self.assertEqual(plan("Some, e.g. this one."), ["Some, e.g.", "this one."])

    def test_closing_quote_stays_with_its_sentence(self):
        self.assertEqual(plan('He cried, "Liberty or death!" The hall rose.'),
                         ['He cried, "Liberty or death!"', "The hall rose."])

    def test_over_long_sentence_breaks_at_clause_punctuation_under_the_cap(self):
        clause = "and the people of this nation shall not falter in the task, "
        sentence = (clause * 12).strip().rstrip(",") + "."
        self.assertGreater(len(sentence), 400)
        units = plan(sentence, "en", 400)
        self.assertGreater(len(units), 1)
        self.assertTrue(all(len(u) <= 400 for u in units), [len(u) for u in units])
        for u in units[:-1]:
            self.assertTrue(u.endswith(","), u)  # cut after a clause mark, not mid-clause
        self.assertEqual(squash("".join(units)), squash(sentence))

    def test_fitting_sentences_are_never_cut(self):
        text = "First short one. " + "x" * 380 + " end. Last."
        self.assertEqual(plan(text, "en", 400), split_sentences(text))

    def test_real_orations_respect_the_cap_and_sentence_boundaries(self):
        if not ORATION_TEXT.is_file():
            self.skipTest("oration set not built")
        enders = tuple(SENTENCE_FINAL)
        for line in ORATION_TEXT.read_text(encoding="utf-8").splitlines():
            uttid, text = line.split(" ", 1)
            units = plan(text, "en", 400)
            self.assertTrue(all(0 < len(u) <= 400 for u in units), uttid)
            self.assertEqual(squash("".join(units)), squash(text), uttid)
            for sentence in split_sentences(text):
                if len(sentence) <= 400:
                    self.assertIn(sentence, units, uttid)  # kept whole
            # every unit that is a whole sentence ends on a sentence-final mark
            for u in units:
                if u in split_sentences(text) and u is not units[-1]:
                    self.assertTrue(u.rstrip(_CLOSERS).endswith(enders), (uttid, u))


class StitchTest(unittest.TestCase):
    def test_fixed_gaps_and_order(self):
        sr = 16000
        pieces = [np.full(n, v, dtype=np.float32) for n, v in ((1000, 0.1), (2500, 0.2),
                                                              (700, 0.3))]
        wave, starts = stitch(pieces, sr, 250)
        gap = 4000  # 250 ms at 16 kHz
        self.assertEqual(starts, [0, 1000 + gap, 1000 + gap + 2500 + gap])
        self.assertEqual(len(wave), 1000 + 2500 + 700 + 2 * gap)
        for s, p in zip(starts, pieces):
            np.testing.assert_array_equal(wave[s:s + len(p)], p)
        np.testing.assert_array_equal(wave[1000:1000 + gap], 0)
        np.testing.assert_array_equal(wave[starts[2] - gap:starts[2]], 0)

    def test_gap_rounds_at_44k1(self):
        wave, starts = stitch([np.ones(10), np.ones(10)], 44100, 250)
        self.assertEqual(starts[1] - 10, 11025)

    def test_stitch_item_reads_units_in_plan_order(self):
        sr = 24000
        units = [f"Sentence {k}." for k in range(12)]  # k >= 10 must follow k = 9
        with tempfile.TemporaryDirectory() as td:
            udir = os.path.join(td, "units")
            os.makedirs(udir)
            for k in reversed(range(12)):  # written out of order on purpose
                sf.write(os.path.join(udir, harness.unit_uttid("oration_en_0001", k) + ".wav"),
                         np.full(240 * (k + 1), (k + 1) / 20, dtype=np.float32), sr,
                         subtype="FLOAT")
            dst = os.path.join(td, "out", "oration_en_0001.wav")
            rec = harness.stitch_item("oration_en_0001", units, udir, dst)
            wave, rate = sf.read(dst, dtype="float32")
            self.assertEqual(rate, sr)
            self.assertEqual(rec["n_units"], 12)
            gap = sr * 250 // 1000
            pos = 0
            for k, u in enumerate(rec["units"]):
                self.assertEqual(u["text"], units[k])
                self.assertAlmostEqual(u["start_s"], round(pos / sr, 3))
                self.assertAlmostEqual(u["duration_s"], round(240 * (k + 1) / sr, 3))
                self.assertAlmostEqual(float(wave[pos + 5]), (k + 1) / 20, places=3)
                pos += 240 * (k + 1) + gap
            self.assertEqual(len(wave), pos - gap)

    def test_missing_unit_fails_the_item_visibly(self):
        with tempfile.TemporaryDirectory() as td:
            sf.write(os.path.join(td, harness.unit_uttid("a", 0) + ".wav"),
                     np.zeros(100, dtype=np.float32), 16000)
            dst = os.path.join(td, "a.wav")
            with self.assertRaisesRegex(FileNotFoundError, r"a__u001\.wav"):
                harness.stitch_item("a", ["One.", "Two."], td, dst)
            self.assertFalse(os.path.exists(dst))

    def test_unit_set_layout(self):
        with tempfile.TemporaryDirectory() as td:
            plans = harness.write_unit_set(td, [
                ("oration_en_0001", "Dr. Who spoke. Then he left.", "p.wav", "hi there", "en")])
            self.assertEqual(plans, {"oration_en_0001": ["Dr. Who spoke.", "Then he left."]})
            read = lambda n: Path(td, n).read_text().splitlines()  # noqa: E731
            self.assertEqual(read("text"), ["oration_en_0001__u000 Dr. Who spoke.",
                                            "oration_en_0001__u001 Then he left."])
            self.assertEqual(read("prompt_wav.scp"), ["oration_en_0001__u000 p.wav",
                                                      "oration_en_0001__u001 p.wav"])
            self.assertEqual(read("prompt_text"), ["oration_en_0001__u000 hi there",
                                                   "oration_en_0001__u001 hi there"])


class SegmenterTest(unittest.TestCase):
    def test_segments_are_bounded_contiguous_and_cut_in_silence(self):
        sr = 16000
        rng = np.random.default_rng(0)
        speech = lambda s: 0.3 * rng.standard_normal(int(s * sr))  # noqa: E731
        quiet = lambda s: np.zeros(int(s * sr))  # noqa: E731
        wav = np.concatenate([speech(9.6), quiet(0.4)] * 9 + [speech(5)])  # 95 s
        spans = lfwer.split_on_silence(wav, sr)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(wav))
        for (a, b), (c, _) in zip(spans, spans[1:]):
            self.assertEqual(b, c)
        for a, b in spans:
            self.assertLessEqual(b - a, lfwer.SEG_MAX_S * sr)
        for _, b in spans[:-1]:
            self.assertTrue(np.all(wav[b:b + 100] == 0), b / sr)  # cut inside a pause

    def test_no_silence_falls_back_to_the_hard_cap(self):
        sr = 8000
        wav = 0.3 * np.random.default_rng(1).standard_normal(60 * sr)
        spans = lfwer.split_on_silence(wav, sr)
        self.assertEqual(spans[0], (0, int(lfwer.SEG_MAX_S * sr)))


# --- run_wer.py parity on a fixture through a stub ASR server -----------------------
class _StubASR(BaseHTTPRequestHandler):
    """Answers /v1/audio/transcriptions with the transcript keyed by frame count."""
    by_frames = {}

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        i = body.find(b"RIFF")
        size = int.from_bytes(body[i + 4:i + 8], "little") + 8
        frames = sf.info(io.BytesIO(body[i:i + size])).frames
        out = json.dumps({"text": self.by_frames[frames]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class WerParityTest(unittest.TestCase):
    def test_raw_and_wer_match_run_wer(self):
        sr = 16000
        fixture = [  # uttid, seconds, reference, what the "ASR" hears
            ("oration_en_0001", 3.0, "Four score and seven years ago, our fathers' land!",
             "Four score and 7 years ago our fathers land"),
            ("oration_en_0002", 4.5, "We shall fight on the beaches.",
             "we shall fight on the the beach"),
            ("oration_en_0003", 2.0, "Ask not what your country can do for you.",
             "Ask not what your country can do for you."),
        ]
        server = ThreadingHTTPServer(("127.0.0.1", 0), _StubASR)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)  # cleanups run LIFO: shutdown, then close
        with tempfile.TemporaryDirectory() as td:
            data = Path(td, "data", "en")
            dec = Path(td, "dec", "en")
            (dec / "wavs").mkdir(parents=True)
            data.mkdir(parents=True)
            with open(data / "text", "w") as f:
                for uttid, secs, ref, hyp in fixture:
                    n = int(secs * sr)
                    t = np.arange(n) / sr
                    sf.write(dec / "wavs" / f"{uttid}.wav",
                             (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr,
                             subtype="PCM_16")
                    _StubASR.by_frames[n] = hyp
                    f.write(f"{uttid} {ref}\n")
            env = {**os.environ, "ASR_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                   "ASR_RETRIES": "0", "ASR_ROUTING": "0"}
            env.pop("WHISPER_BASE_URL", None)
            subprocess.run([sys.executable, str(REPO / "scripts/score/score_longform_wer.py"),
                            "--data", str(data), "--decode", str(dec)],
                           env=env, check=True, capture_output=True)
            # The standard pipeline on the manifest the long-form scorer wrote.
            ref_raw = Path(td, "std.wer.raw")
            subprocess.run([sys.executable, str(REPO / "scripts/score/run_wer.py"),
                            str(dec / "wav_res_ref_text"), str(ref_raw), "en"],
                           env=env, check=True, capture_output=True)
            subprocess.run([sys.executable, str(REPO / "utils/average_wer.py"),
                            str(ref_raw), str(Path(td, "std.wer"))],
                           check=True, capture_output=True)

            ours = (dec / "wav_res_ref_text.wer.raw").read_text()
            self.assertEqual(ours, ref_raw.read_text())
            for row in ours.splitlines():
                self.assertEqual(len(row.split("\t")), 7)
            self.assertEqual((dec / "wav_res_ref_text.wer").read_text(),
                             Path(td, "std.wer").read_text())
            footer = (dec / "wav_res_ref_text.wer").read_text()
            for key in ("WER:", "WER_L50", "WER_CLIP", "WER_CI95", "N_SCORED: 3",
                        "N_EXPECTED: 3", "N_IMPUTED: 0"):
                self.assertIn(key, footer)
            segs = [json.loads(x) for x in
                    (dec / "wav_res_ref_text.segments.jsonl").read_text().splitlines()]
            self.assertEqual([s["uttid"] for s in segs], [f[0] for f in fixture])
            self.assertEqual([s["segments"][0]["hyp"] for s in segs], [f[3] for f in fixture])


if __name__ == "__main__":
    unittest.main()
