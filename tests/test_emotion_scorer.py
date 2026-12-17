"""Tests for scripts/score/score_emotion.py (the CV3-Eval emotion2vec+ protocol).

The model itself is not exercised here (the CV3-vs-ours comparison does that);
these pin what the scorer adds around it:

* the reference emotion/level come from `provenance.json`, never the uttid, and
  must be valid for the set's text family (`emotion` or `dialogue`);
* the 30 s cap and 16 kHz are what reaches the loader, and a load or inference
  failure is graded `unk` (scored, not dropped), as in CV3;
* the `emotion_match.txt` writer: per-item lines, the footer the dashboards
  parse, per-level accuracy, and the classification_report rows.
"""
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


se = _load("score_emotion", "scripts/score/score_emotion.py")


def _scores(label, top=0.9):
    """A 9-way score vector whose argmax is `label`."""
    rest = (1.0 - top) / 8
    return [top if lab == label else rest for lab in se.LABELS]


def _write_set(root, items, text_ids=None, family="emotion"):
    """A minimal data/<set>/<lang> dir: `text` + `provenance.json`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ids = text_ids if text_ids is not None else [it["uttid"] for it in items]
    (root / "text").write_text("".join(f"{u} some target text\n" for u in ids))
    (root / "provenance.json").write_text(json.dumps({"text_family": family,
                                                      "items": items}))
    return root


class TestProvenanceReference(unittest.TestCase):
    def test_reference_comes_from_provenance_not_the_uttid(self):
        with tempfile.TemporaryDirectory() as td:
            # The uttid deliberately *looks* like CV3's (happy_high_...) and
            # disagrees with provenance: provenance must win.
            d = _write_set(td, [
                {"uttid": "happy_high_uttid_1", "emotion": "sad", "level": "low"},
                {"uttid": "emotion_en_0002", "emotion": "angry", "level": "high"},
            ])
            self.assertEqual(se.load_items(d)[0], [
                ("happy_high_uttid_1", "sad", "low"),
                ("emotion_en_0002", "angry", "high"),
            ])

    def test_item_set_and_order_follow_text(self):
        with tempfile.TemporaryDirectory() as td:
            prov = [{"uttid": f"emotion_en_{i:04d}", "emotion": "happy",
                     "level": "high"} for i in range(3)]
            d = _write_set(td, prov,
                           text_ids=["emotion_en_0002", "emotion_en_0000"])
            self.assertEqual([u for u, _, _ in se.load_items(d)[0]],
                             ["emotion_en_0002", "emotion_en_0000"])

    def test_missing_or_invalid_reference_is_refused(self):
        for bad in ({"uttid": "emotion_en_0000", "level": "high"},
                    {"uttid": "emotion_en_0000", "emotion": "joy", "level": "high"},
                    {"uttid": "emotion_en_0000", "emotion": "sad", "level": "mid"}):
            with tempfile.TemporaryDirectory() as td:
                d = _write_set(td, [bad])
                with self.assertRaises(SystemExit):
                    se.load_items(d)

    def test_text_uttid_absent_from_provenance_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            d = _write_set(td, [{"uttid": "emotion_en_0000", "emotion": "sad",
                                 "level": "low"}],
                           text_ids=["emotion_en_0000", "emotion_en_0001"])
            with self.assertRaises(SystemExit):
                se.load_items(d)

    def test_dialogue_set_grades_its_own_golds_and_levels(self):
        with tempfile.TemporaryDirectory() as td:
            d = _write_set(td, [{"uttid": "dialogue_en_0001", "emotion": "neutral",
                                 "level": "carry"}], family="dialogue")
            self.assertEqual(se.load_items(d),
                             ([("dialogue_en_0001", "neutral", "carry")], "dialogue"))

    def test_levels_of_another_family_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            d = _write_set(td, [{"uttid": "dialogue_en_0001", "emotion": "sad",
                                 "level": "high"}], family="dialogue")
            with self.assertRaises(SystemExit):
                se.load_items(d)

    def test_a_family_without_emotion_golds_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            d = _write_set(td, [{"uttid": "sent_en_0001", "emotion": "sad",
                                 "level": "high"}], family="sent")
            with self.assertRaises(SystemExit):
                se.load_items(d)


class TestClassify(unittest.TestCase):
    def test_audio_is_loaded_at_16k_and_capped_at_30s(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "long.wav"
            sf.write(wav, np.zeros(45 * 22050, dtype=np.float32), 22050)
            y = se.load_audio(str(wav))
            self.assertEqual(len(y), se.MAX_SECONDS * se.SAMPLE_RATE)
            self.assertEqual((se.MAX_SECONDS, se.SAMPLE_RATE), (30, 16000))

    def test_loader_receives_cv3_arguments(self):
        with mock.patch("librosa.load",
                        return_value=(np.zeros(10, np.float32), 16000)) as m:
            se.load_audio("x.wav")
        m.assert_called_once_with("x.wav", sr=16000, duration=30)

    def test_argmax_over_cv3_label_list(self):
        seen = []

        def infer(y):
            seen.append(y)
            return [{"scores": _scores("surprised", 0.7)}]

        hyp, scores = se.classify("u", "p.wav", infer, load=lambda p: "AUDIO")
        self.assertEqual(hyp, "surprised")
        self.assertEqual(len(scores), 9)
        self.assertEqual(seen, ["AUDIO"])

    def test_first_maximum_wins_a_tie(self):
        tie = [0.0] * 9
        tie[3] = tie[6] = 0.5                       # happy == sad
        hyp, _ = se.classify("u", "p", lambda y: [{"scores": tie}],
                             load=lambda p: None)
        self.assertEqual(hyp, "happy")

    def test_inference_failure_is_unk(self):
        def boom(y):
            raise RuntimeError("CUDA OOM")
        with mock.patch("sys.stderr"):
            self.assertEqual(se.classify("u", "p", boom, load=lambda p: None),
                             ("unk", None))

    def test_load_failure_is_unk(self):
        with tempfile.TemporaryDirectory() as td:
            broken = Path(td) / "broken.wav"
            broken.write_bytes(b"not a wav file")
            with mock.patch("sys.stderr"):
                hyp, scores = se.classify(
                    "u", str(broken),
                    lambda y: [{"scores": _scores("happy")}])
            self.assertEqual((hyp, scores), ("unk", None))

    def test_failed_item_is_scored_missing_wav_is_not(self):
        with tempfile.TemporaryDirectory() as td:
            present = Path(td) / "a.wav"
            present.write_bytes(b"")
            items = [("a", "sad", "low"), ("b", "sad", "low")]
            paths = {"a": str(present), "b": str(Path(td) / "b.wav")}

            def boom(y):
                raise ValueError("empty")
            with mock.patch("sys.stderr"):
                rows = se.run(items, paths, boom, load=lambda p: None)
            self.assertEqual(rows, [("a", "sad", "unk", "low", None)])


class TestRender(unittest.TestCase):
    ROWS = [
        ("emotion_en_0000", "angry", "angry", "high", _scores("angry", 0.91)),
        ("emotion_en_0001", "angry", "neutral", "low", _scores("neutral", 0.6)),
        ("emotion_en_0002", "happy", "happy", "high", _scores("happy", 0.8)),
        ("emotion_en_0003", "sad", "unk", "low", None),
    ]

    def setUp(self):
        self.text = se.render(self.ROWS, n_expected=5, levels=("high", "low"))
        self.lines = self.text.splitlines()

    def _footer(self, key):
        return [ln.split()[1:] for ln in self.lines if ln.split()[0] == key]

    def test_item_lines(self):
        self.assertEqual(self.lines[0], "emotion_en_0000 1 angry angry high 0.9100")
        self.assertEqual(self.lines[1], "emotion_en_0001 0 angry neutral low 0.6000")
        self.assertEqual(self.lines[3], "emotion_en_0003 0 sad unk low nan")
        for ln in self.lines[:4]:
            parts = ln.split()
            self.assertEqual(len(parts), 6)
            self.assertIn(parts[1], ("0", "1"))
            self.assertIn(parts[2], se.LABELS)
            self.assertIn(parts[3], se.LABELS)
            float(parts[5])

    def test_footer(self):
        self.assertIn("avg 0.5000", self.lines)
        self.assertIn("#N_SCORED: 4", self.lines)
        self.assertIn("#N_EXPECTED: 5", self.lines)
        self.assertIn("#LEVEL: high 1.0000 2/2", self.lines)
        self.assertIn("#LEVEL: low 0.0000 0/2", self.lines)

    def test_classes_are_sklearns_report_over_all_items(self):
        classes = {c[0]: c[1:] for c in self._footer("#CLASS:")}
        # every label in refs or hyps, as classification_report lists them
        self.assertEqual(sorted(classes),
                         ["angry", "happy", "neutral", "sad", "unk"])
        self.assertEqual(classes["angry"], ["1.0000", "0.5000", "0.6667", "2"])
        self.assertEqual(classes["happy"], ["1.0000", "1.0000", "1.0000", "1"])
        self.assertEqual(classes["sad"], ["0.0000", "0.0000", "0.0000", "1"])
        self.assertEqual(classes["unk"], ["0.0000", "0.0000", "0.0000", "0"])
        # weighted by support: (2*0.6667 + 1*1 + 1*0) / 4
        self.assertEqual(self._footer("#WEIGHTED_F1:"), [["0.5833"]])

    def test_per_level_reports(self):
        by = {}
        for level, lab, *vals in self._footer("#BY_LEVEL_CLASS:"):
            by.setdefault(level, {})[lab] = vals
        self.assertEqual(sorted(by["high"]), ["angry", "happy"])
        self.assertEqual(sorted(by["low"]), ["angry", "neutral", "sad", "unk"])
        self.assertEqual(dict((f[0], f[1:]) for f in self._footer("#BY_LEVEL_F1:")),
                         {"high": ["1.0000", "1.0000"],
                          "low": ["0.0000", "0.0000"]})

    def test_scores_jsonl_has_all_nine_classes(self):
        recs = [json.loads(ln) for ln in se.render_scores(self.ROWS).splitlines()]
        self.assertEqual([r["uttid"] for r in recs],
                         [r[0] for r in self.ROWS])
        self.assertEqual(list(recs[0]["scores"]), se.LABELS)
        self.assertTrue(math.isclose(recs[0]["scores"]["angry"], 0.91))
        self.assertIsNone(recs[3]["scores"])
        self.assertEqual(recs[3]["hyp_emotion"], "unk")

    def test_empty(self):
        self.assertEqual(se.render([], 3, levels=("high", "low")).splitlines(),
                         ["avg 0.0000", "#N_SCORED: 0", "#N_EXPECTED: 3"])

    def test_dialogue_levels_are_carry_and_shift(self):
        rows = [("dialogue_en_0001", "sad", "sad", "carry", _scores("sad")),
                ("dialogue_en_0002", "neutral", "happy", "shift", _scores("happy"))]
        lines = se.render(rows, 2, ("carry", "shift")).splitlines()
        self.assertIn("#LEVEL: carry 1.0000 1/1", lines)
        self.assertIn("#LEVEL: shift 0.0000 0/1", lines)
        self.assertFalse(any(ln.startswith("#LEVEL: high") for ln in lines))


if __name__ == "__main__":
    unittest.main()
