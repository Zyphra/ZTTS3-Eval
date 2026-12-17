"""Behaviour of the runaway-generation label (utils/runaway.py).

Fixtures are tiny generation leaves: low-rate silent wavs whose durations are
what matter, plus the gen_meta.json / harness.json a
real leaf carries. Text is chosen so every normal item runs at the same rate.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import runaway as R  # noqa: E402
from utils.average_wer import main as average_wer  # noqa: E402

SR = 1000                      # 1 kHz keeps the fixtures small; only length matters
TEXT = "abcdefghij"            # 10 text units
NORMAL_S = 4.0                 # every normal item: 0.4 s per unit


def write_wav(path, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(round(seconds * SR)), dtype="float32"), SR)


class Leaf:
    """A generation leaf under a temp results/ tree."""

    def __init__(self, root, name="zonos2/set_clean/en", max_tokens=None, meta=None):
        self.dir = Path(root) / name
        (self.dir / "wavs").mkdir(parents=True)
        meta = dict(meta or {"model": "zonos2"})
        if max_tokens:
            meta["max_tokens"] = max_tokens
        (self.dir / "gen_meta.json").write_text(json.dumps(meta))
        self.refs = {}

    def add(self, uid, seconds, text=TEXT):
        write_wav(self.dir / "wavs" / f"{uid}.wav", seconds)
        self.refs[uid] = text


def normal_leaf(root, n=20, **kw):
    leaf = Leaf(root, **kw)
    for i in range(n):
        leaf.add(f"u{i:03d}", NORMAL_S)
    return leaf


class TestItemRule(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def verdict(self, leaf, uid):
        return R.compute(leaf.dir, leaf.refs)["items"][uid]

    def test_far_longer_than_its_text_is_a_runaway(self):
        leaf = normal_leaf(self.tmp.name)
        leaf.add("x", NORMAL_S * 4)                     # 16 s, 4x
        self.assertTrue(self.verdict(leaf, "x")["runaway"])
        self.assertFalse(self.verdict(leaf, "u000")["runaway"])

    def test_a_slow_but_short_reading_is_not(self):
        # 3x but only 12 s: the band where legitimately slow readings live.
        leaf = normal_leaf(self.tmp.name)
        leaf.add("slow", NORMAL_S * 3)
        self.assertFalse(self.verdict(leaf, "slow")["runaway"])

    def test_a_long_excess_at_a_lower_ratio_is_a_runaway(self):
        # 2.6x of a longer text, 26 s: a fragment plus non-speech.
        leaf = normal_leaf(self.tmp.name)
        leaf.add("frag", 26.0, text=TEXT * 2 + "abcde")   # 25 units, expects 10 s
        self.assertTrue(self.verdict(leaf, "frag")["runaway"])

    def test_the_short_floor_holds_even_at_a_high_ratio(self):
        # 5x of a 1-unit text is 2 s: too short to call.
        leaf = normal_leaf(self.tmp.name)
        leaf.add("tiny", 2.0, text="a")
        self.assertFalse(self.verdict(leaf, "tiny")["runaway"])


class TestLengthCap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_cap_with_a_short_text_is_a_runaway_cap_with_a_long_one_a_truncation(self):
        # cap = 60 frames x 512 samples / 1000 Hz = 30.72 s
        leaf = normal_leaf(self.tmp.name, max_tokens=60)
        leaf.add("ran", 30.6, text=TEXT * 2)            # needs 8 s, stopped at the cap
        leaf.add("cut", 30.6, text=TEXT * 9)            # needs 36 s, more than the cap
        rep = R.compute(leaf.dir, leaf.refs)
        self.assertEqual(rep["cap_s"], 30.72)
        self.assertTrue(rep["items"]["ran"]["runaway"])
        self.assertFalse(rep["items"]["cut"]["runaway"])
        self.assertTrue(rep["items"]["cut"]["truncated_at_cap"])
        self.assertEqual((rep["n_runaway"], rep["n_truncated_at_cap"]), (1, 1))

    def test_sesame_cap_comes_from_max_new_tokens(self):
        # generate_sesame.py's gen_meta: cap = 10 Mimi frames x 1920 samples / 1000 Hz
        leaf = normal_leaf(self.tmp.name, name="sesame_csm1b/set_clean/en",
                           meta={"model": "sesame/csm-1b", "max_new_tokens": 10})
        leaf.add("ran", 19.1, text=TEXT * 2)            # needs 8 s, stopped at the cap
        rep = R.compute(leaf.dir, leaf.refs)
        self.assertEqual(rep["cap_s"], 19.2)
        self.assertTrue(rep["items"]["ran"]["runaway"])


class TestLeafKinds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_harnessed_items_are_judged_per_unit(self):
        # One runaway sentence inside a long item: 1 of 12 units at 4x is a
        # small share of the item's length, so only a per-unit judge sees it.
        d = Path(self.tmp.name) / "zonos2" / "oration_clean" / "en"
        (d / "wavs").mkdir(parents=True)
        items = {}
        for i in range(10):
            units = [{"k": k, "text": TEXT, "n_chars": 10, "start_s": 0.0,
                      "duration_s": NORMAL_S * (4 if (i, k) == (3, 7) else 1)}
                     for k in range(12)]
            items[f"o{i}"] = {"n_units": 12, "sr": SR, "duration_s": 0.0, "units": units}
        (d / "harness.json").write_text(json.dumps(
            {"spec": {}, "items": items, "generator_meta": {"model": "zonos2"}}))
        rep = R.compute(d, {u: "ignored" for u in items})
        self.assertEqual(rep["unit"], "harness sentence unit")
        self.assertEqual([u for u, r in rep["items"].items() if r["runaway"]], ["o3"])
        self.assertEqual([x["k"] for x in rep["items"]["o3"]["units"]], [7])

    def test_a_leaf_without_a_generation_gets_no_report(self):
        d = Path(self.tmp.name) / "gt_clean" / "en"
        write_wav(d / "wavs" / "u.wav", 40.0)
        self.assertIsNone(R.compute(d, {"u": "a"}))


def reference_dir(root, n=30, seconds=NORMAL_S, text=TEXT, name="data/set_clean/en"):
    """A data/<set>/<lang> directory with `n` human reference recordings."""
    d = Path(root) / name
    (d / "waveform").mkdir(parents=True)
    with open(d / "prompt_text", "w", encoding="utf-8") as pt, \
            open(d / "prompt_wav.scp", "w", encoding="utf-8") as scp:
        for i in range(n):
            wav = d / "waveform" / f"p{i:03d}.wav"
            write_wav(wav, seconds)
            pt.write(f"p{i:03d} {text}\n")
            scp.write(f"p{i:03d} {wav}\n")
    return d


class TestObvious(unittest.TestCase):
    """The pre-ASR rule: >= 60 s and >= 4x the text's length at the human rate."""

    def test_minutes_of_audio_for_a_sentence_is_obvious(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaf, ref = normal_leaf(tmp), reference_dir(tmp)
            leaf.add("ran", 164.0)
            rep = R.obvious(leaf.dir, leaf.refs, ref)
            self.assertIsNone(rep["abstained"])
            self.assertEqual(list(rep["items"]), ["ran"])
            self.assertEqual(rep["items"]["ran"]["expected_s"], NORMAL_S)
            self.assertEqual(rep["n_reference"], 30)

    def test_judged_against_humans_not_against_a_leaf_of_runaways(self):
        # 15 of 20 items at the cap: the leaf's own median is a runaway, so the
        # per-leaf rule calls none of them one. The human rate still does.
        with tempfile.TemporaryDirectory() as tmp:
            leaf, ref = Leaf(tmp), reference_dir(tmp)
            for i in range(20):
                leaf.add(f"u{i:02d}", 164.0 if i < 15 else NORMAL_S)
            per_leaf = R.compute(leaf.dir, leaf.refs)
            self.assertEqual(per_leaf["n_runaway"], 0)
            self.assertEqual(len(R.obvious(leaf.dir, leaf.refs, ref)["items"]), 15)

    def test_long_or_slow_alone_is_not_obvious(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaf, ref = normal_leaf(tmp), reference_dir(tmp)
            leaf.add("longtext", 90.0, TEXT * 10)   # 90 s for a text that needs 40 s
            leaf.add("slow", 59.0)                  # 14x its text, but under the floor
            leaf.add("edge", 61.0, TEXT * 4)        # over the floor, 3.8x its text
            self.assertEqual(R.obvious(leaf.dir, leaf.refs, ref)["items"], {})

    def test_abstains_without_a_usable_human_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaf = normal_leaf(tmp)
            leaf.add("ran", 164.0)
            few = reference_dir(tmp, n=R.OBVIOUS_MIN_REF - 1, name="data/few/en")
            other = reference_dir(tmp, text="абвгдежзик", name="data/xling/en")
            for ref, why in ((few, "human reference clips"), (other, "CYRILLIC"),
                             (Path(tmp) / "data/none/en", "human reference clips")):
                rep = R.obvious(leaf.dir, leaf.refs, ref)
                self.assertEqual(rep["items"], {}, why)
                self.assertIn(why, rep["abstained"])

    def test_abstains_on_leaves_that_are_not_plain_generations(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = reference_dir(tmp)
            human = normal_leaf(tmp, name="gt/set_clean/en")
            human.add("long", 164.0)
            (human.dir / "gen_meta.json").unlink()            # a ground-truth leaf
            stitched = normal_leaf(tmp, name="sys/oration_clean/en")
            stitched.add("long", 164.0)
            (stitched.dir / "harness.json").write_text("{}")  # judged unit by unit
            for leaf in (human, stitched):
                rep = R.obvious(leaf.dir, leaf.refs, ref)
                self.assertEqual(rep["items"], {})
                self.assertEqual(rep["abstained"], "not a plain generation leaf")

    def test_script_of(self):
        self.assertEqual(R.script_of("Hello world 123"), "LATIN")
        self.assertEqual(R.script_of(["你好世界", "ok"]), "CJK")
        self.assertIsNone(R.script_of("123 ... 456"))


class TestWerFooter(unittest.TestCase):
    def test_reaggregation_adds_the_counts_and_moves_no_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaf = normal_leaf(tmp)
            leaf.add("x", NORMAL_S * 4)
            raw = leaf.dir / "wav_res_ref_text.wer.raw"
            rows = [f"{leaf.dir / 'wavs' / (u + '.wav')}\t0.1\t{t}\t{t}\t0.0\t0.0\t0.1\n"
                    for u, t in leaf.refs.items()]
            raw.write_text("".join(rows))
            out = Path(tmp) / "w.wer"
            average_wer(str(raw), str(out))
            lines = out.read_text().splitlines()
            self.assertIn("N_RUNAWAY: 1", lines)
            self.assertIn("N_TRUNCATED_AT_CAP: 0", lines)
            self.assertTrue((leaf.dir / R.REPORT).is_file())
            # The WER line is still where the 512-byte tail parsers find it.
            tail = out.read_bytes()[-512:].decode()
            self.assertIn("WER: 10.0, WER_L50: 10.0, WER_CLIP: 10.0", tail)


if __name__ == "__main__":
    unittest.main()
