"""stream (scripts/prep/families/stream.py) and its grader scripts/score/score_stream.py.

Builder: every passage comes in the four forms with one `passage_id`, every stream item's chunks join back to its
text, chunks are cut as chat_format.py's `chunk_words` cuts them, passages keep clear of spans already taken
(lengthsweep_hard's windows) and the build is deterministic.

Grader: the silence at a chunk join is read off the wav at the join times the gen record's `chunk_frames` give;
a stream item is graded against its `whole` twin; intact follows the lengthsweep rule.

Calibration of the join-silence reading (2026-12-14, numbers in assets/stream/join_silence_calibration.json;
error = measured - true, seconds):
  * TIMIT test, 168 speakers' 10 sentences concatenated, 0-2 s of floor noise or zeros spliced at 6 hand-labelled
    within-sentence word boundaries each (truth = inserted + the labelled h#/pau/epi/closure run there): 2016 joins,
    median 0.000, MAE 0.016, p90 |err| 0.055; >= 0.5 s decided wrongly on 4 of 2016 (2 false, 2 missed).
  * TIMIT unspliced, all 12,873 within-sentence word boundaries: MAE 0.016, p90 0.050; 3 read >= 0.5 s where the
    labels have < 0.5 s (0.02%).
  * LibriSpeech-Long test (80 x 90 s) / Zonos3 161.7k lengthsweep_hard readings (20 x 2-8 min), silence spliced at
    vowel frames: MAE 0.0003 / 0.0001 over 1276 / 320 joins; spliced into natural pauses (truth = pause + inserted):
    MAE 0.005 / 0.000; unspliced vowel points read >= 0.5 s on 0 of 638 / 160.
"""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.families import stream as B  # noqa: E402
from scripts.score import score_stream as S  # noqa: E402

WORDS = ("river mill field stone harvest lantern meadow orchard bridge valley shepherd market winter "
         "chapel garden letter council summer harbour fortune").split()
SR = 44100
FRAME = SR // 15


def synthetic_docs(n_docs=25, n_sents=120):
    rng = random.Random(0)
    docs = []
    for d in range(n_docs):
        sents = []
        for k in range(n_sents):
            words = rng.sample(WORDS, rng.randint(4, 12))
            if k % 7 == 0:                         # long sentences, some with clause marks
                words = words + [w + ("," if i == 8 else "") for i, w in enumerate(rng.sample(WORDS, 18))]
            sents.append(" ".join(words).capitalize() + ".")
        docs.append({"doc_id": f"d{d:02d}", "title": f"Doc {d}", "author": "A", "paragraphs": [" ".join(sents)]})
    return docs


class ChunkTest(unittest.TestCase):
    def test_word_and_few(self):
        words = " ".join(WORDS).split()
        self.assertEqual(B.chunks_of(" ".join(words), "word"), words)
        spans = B.chunk_words(words, "few", random.Random(1))
        self.assertTrue(all(2 <= j - i <= 4 for i, j in spans[:-1]))
        self.assertEqual([i for i, _ in spans[1:]], [j for _, j in spans[:-1]])

    def test_sentence_cut_as_training(self):
        long_plain = " ".join(f"w{i}" for i in range(30)) + "."
        self.assertEqual([len(c.split()) for c in B.chunks_of("One two. " + long_plain, "sentence")], [2, 26, 4])
        # the cut goes to the first clause mark from the sixth word on (one at the third word does not count)
        words = [f"w{i}" for i in range(30)]
        words[2] += ","
        words[9] += ";"
        words[-1] += "."
        self.assertEqual([len(c.split()) for c in B.chunks_of(" ".join(words), "sentence")], [10, 20])
        # a sentence of exactly 26 words is cut too: the length check follows the sentence-end count
        w26 = [f"w{i}" for i in range(26)]
        w26[7] += ","
        w26[-1] += "!"
        self.assertEqual([len(c.split()) for c in B.chunks_of(" ".join(w26), "sentence")], [8, 18])
        self.assertEqual(B.chunks_of('He said, "Go home." Then left.', "sentence"),
                         ['He said, "Go home."', "Then left."])


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.docs = synthetic_docs()
        self.alien = lambda tok: False

    def test_items(self):
        items = B.make_items(self.docs, self.alien, seed=5)
        self.assertEqual(len(items), B.FAMILY_N["stream"])
        self.assertEqual([it["uttid"] for it in items], [f"uttid_{i}" for i in range(1, len(items) + 1)])
        rate = B.LENGTHSWEEP_CHAR_RATE["en"]
        by_p = {}
        for it in items:
            by_p.setdefault(it["passage_id"], []).append(it)
            self.assertNotIn("[", it["text"])
            if it["form"] == "whole":
                self.assertNotIn("gen", it)
                self.assertEqual(it["n_chunks"], 1)
            else:
                self.assertEqual(it["gen"]["mode"], "stream")
                self.assertEqual(" ".join(it["gen"]["chunks"]), it["text"])
                self.assertEqual(it["n_chunks"], len(it["gen"]["chunks"]))
            self.assertLessEqual(abs(it["text_units"] / rate - B.PASSAGE_S), B.PASSAGE_S * B.TOLERANCE)
        self.assertEqual(len(by_p), B.PASSAGES)
        for group in by_p.values():
            self.assertEqual([it["form"] for it in group], list(B.FORMS))
            self.assertEqual(len({it["text"] for it in group}), 1)
        self.assertEqual(len({g[0]["doc_id"] for g in by_p.values()}), B.PASSAGES)
        self.assertEqual(items, B.make_items(self.docs, self.alien, seed=5))
        self.assertNotEqual(items, B.make_items(self.docs, self.alien, seed=6))

    def test_taken_spans_are_avoided(self):
        items = B.make_items(self.docs, self.alien, seed=5, taken={d["doc_id"]: [(40, 120)] for d in self.docs})
        self.assertTrue(all(it["sentence_span"][1] <= 40 for it in items))
        with self.assertRaises(ValueError):
            B.make_items(self.docs, self.alien, seed=5, taken={d["doc_id"]: [(5, 120)] for d in self.docs})


def tone(frames, amp=0.3, seed=0):
    return np.random.default_rng(seed).normal(0, amp, frames * FRAME)


def quiet(frames):
    return np.random.default_rng(frames).normal(0, 1e-4, frames * FRAME)


def clip(parts):
    """`parts`: [(kind, codec frames)] -> audio; kind 's' speech-like noise, 'q' near-silence."""
    return np.concatenate([tone(n, seed=i) if k == "s" else quiet(n) for i, (k, n) in enumerate(parts)])


class MeasureTest(unittest.TestCase):
    def test_join_silences(self):
        # joins after chunk 1 (12 quiet frames = 0.8 s straddling it), chunk 2 (none: speech on both sides)
        x = clip([("q", 3), ("s", 15), ("q", 6), ("q", 6), ("s", 10), ("s", 10), ("q", 3)])
        m = S.measure(x, SR, [24 / 15, 40 / 15])
        self.assertAlmostEqual(m["join_sil_s"][0], 0.8, delta=0.02)
        self.assertEqual(m["join_sil_s"][1], 0.0)
        self.assertAlmostEqual(m["speech_s"], 47 / 15, delta=0.02)
        self.assertAlmostEqual(m["pauses_pm"], 60 / (53 / 15), delta=0.5)          # per minute of audio
        self.assertEqual(len(m["join_runs_s"]), 1)

    def test_a_run_shared_by_many_joins_counts_once(self):
        # a 2 s stall over five word chunks: every join in it reads the run, the run is one join silence
        x = clip([("q", 3), ("s", 15), ("q", 30), ("s", 15), ("q", 3)])
        m = S.measure(x, SR, [18 / 15, 25 / 15, 26 / 15, 26 / 15, 40 / 15, 56 / 15])
        self.assertEqual(len(m["join_sil_s"]), 6)
        for s in m["join_sil_s"][:5]:
            self.assertAlmostEqual(s, 2.0, delta=0.02)
        self.assertEqual(m["join_sil_s"][5], 0.0)
        self.assertEqual(len(m["join_runs_s"]), 1)
        self.assertAlmostEqual(m["join_runs_s"][0], 2.0, delta=0.02)

    def test_silent_clip(self):
        m = S.measure(np.zeros(SR * 3), SR, [1.0, 2.0])
        self.assertEqual(m["speech_s"], 0.0)
        self.assertEqual(m["join_runs_s"], [3.0])

    def test_near_join_and_digital_zeros(self):
        x = clip([("q", 3), ("s", 15), ("q", 3), ("s", 15), ("q", 3)])
        x[18 * FRAME:21 * FRAME] = 0.0
        m = S.measure(x, SR, [18 / 15 - 0.03, 18 / 15 - 0.2])
        self.assertAlmostEqual(m["join_sil_s"][0], 0.2, delta=0.02)      # within JOIN_TOL_S of the silence
        self.assertEqual(m["join_sil_s"][1], 0.0)                         # well inside speech

    def test_join_times(self):
        self.assertEqual(S.join_times({"chunk_frames": [15, 30, 15]}, 4.0), [1.0, 3.0])
        self.assertIsNone(S.join_times({"chunk_frames": [15, 30, 15]}, 5.0))
        self.assertIsNone(S.join_times({}, 4.0))
        self.assertEqual(S.voiced_chunk_frac({"chunk_frames": [0, 1, 2, 30]}), 0.5)
        self.assertIsNone(S.voiced_chunk_frac({}))


class LeafTest(unittest.TestCase):
    TEXT = "river mill field stone harvest lantern meadow orchard bridge valley"

    def leaf(self, d, hyp=None, gen_extra=None):
        import soundfile as sf
        data, dec = Path(d) / "data", Path(d) / "dec"
        (dec / "wavs").mkdir(parents=True)
        (dec / "gen").mkdir()
        data.mkdir()
        chunks = [" ".join(self.TEXT.split()[:4]), " ".join(self.TEXT.split()[4:7]), " ".join(self.TEXT.split()[7:])]
        items = [{"uttid": "uttid_1", "text": self.TEXT, "form": "whole", "passage_id": "p01", "n_chunks": 1,
                  "expected_s": 3.0},
                 {"uttid": "uttid_2", "text": self.TEXT, "form": "word", "passage_id": "p01", "n_chunks": 3,
                  "expected_s": 3.0, "gen": {"mode": "stream", "chunks": chunks}}]
        (data / "provenance.json").write_text(json.dumps({"lang": "en", "items": items}))
        whole = clip([("q", 2), ("s", 15), ("q", 3), ("s", 15), ("q", 3), ("s", 15), ("q", 2)])
        cf = [2 + 15 + 6, 6 + 15 + 6, 6 + 15 + 2]
        stream = clip([("q", 2), ("s", 15), ("q", 12), ("s", 15), ("q", 12), ("s", 15), ("q", 2)])
        sf.write(dec / "wavs" / "uttid_1.wav", whole, SR, subtype="PCM_16")
        sf.write(dec / "wavs" / "uttid_2.wav", stream, SR, subtype="PCM_16")
        (dec / "gen" / "uttid_1.json").write_text(json.dumps({"mode": "speak", "hit_max_tokens": False}))
        (dec / "gen" / "uttid_2.json").write_text(json.dumps(
            {"mode": "stream", "hit_max_tokens": False, "chunk_frames": cf, **(gen_extra or {})}))
        lines = [f"wavs/{u}.wav\t0.0\t{self.TEXT}\t{self.TEXT if u == 'uttid_1' or hyp is None else hyp}\t0\t0\t0"
                 for u in ("uttid_1", "uttid_2")]
        (dec / "wav_res_ref_text.wer.raw").write_text("\n".join(lines) + "\n")
        return data, dec

    def test_twin_and_joins(self):
        with tempfile.TemporaryDirectory() as d:
            rows, n = S.score_leaf(*self.leaf(d))
        self.assertEqual(n, 2)
        whole, word = rows
        self.assertTrue(whole["ok"] and word["ok"])
        self.assertIsNone(whole["join_sil_s"])
        self.assertEqual(word["n_joins"], 2)
        for s in word["join_sil_s"]:
            self.assertAlmostEqual(s, 0.8, delta=0.02)
        self.assertEqual(word["long_joins"], 2)
        self.assertAlmostEqual(word["long_joins_pm"], 2 * 60 / (73 / 15), delta=0.01)
        self.assertAlmostEqual(word["join_sil_per_join_s"], 0.8, delta=0.02)
        self.assertEqual(word["voiced_chunk_frac"], 1.0)
        self.assertIsNone(whole["voiced_chunk_frac"])
        self.assertAlmostEqual(word["dur_ratio"], 69 / 51, delta=0.01)
        self.assertAlmostEqual(word["join_cost_s"], 0.6, delta=0.02)
        self.assertEqual(whole["dur_ratio"], 1.0)
        text = S.render(rows, n)
        self.assertIn("#STREAM_INTACT_PCT: 100.00", text)
        self.assertIn("#VOICED_CHUNK_PCT: 100.00", text)
        self.assertIn("#FORM: word intact=100.00% wer=0.00 voiced=100.0%", text)

    def test_stalled_chunks_share_one_long_join(self):
        # chunks of 1 and 0 frames end inside the second silence: five joins, two silent runs, 4 of 6 chunks voiced
        with tempfile.TemporaryDirectory() as d:
            rows, _ = S.score_leaf(*self.leaf(d, gen_extra={"chunk_frames": [23, 21, 1, 0, 5, 23]}))
        word = rows[1]
        self.assertEqual(word["n_joins"], 5)
        self.assertEqual(word["n_join_runs"], 2)
        self.assertEqual(word["long_joins"], 2)
        self.assertAlmostEqual(word["join_sil_per_join_s"], 1.6 / 5, delta=0.01)
        self.assertAlmostEqual(word["join_run_mean_s"], 0.8, delta=0.02)
        self.assertAlmostEqual(word["voiced_chunk_frac"], 4 / 6, places=3)

    def test_not_intact(self):
        with tempfile.TemporaryDirectory() as d:
            rows, _ = S.score_leaf(*self.leaf(d, gen_extra={"hit_max_tokens": True}))
            self.assertFalse(rows[1]["ok"])
            self.assertIsNone(rows[1]["dur_ratio"])
        with tempfile.TemporaryDirectory() as d:
            skipped = " ".join(self.TEXT.split()[:2] + self.TEXT.split()[2 + S.MAX_RUN:])
            rows, _ = S.score_leaf(*self.leaf(d, hyp=skipped))
            self.assertFalse(rows[1]["ok"])
            self.assertEqual(rows[1]["miss_run"], S.MAX_RUN)


if __name__ == "__main__":
    unittest.main()
