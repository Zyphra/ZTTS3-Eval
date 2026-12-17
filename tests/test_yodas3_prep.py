"""Unit tests for scripts/prep/prepare_yodas3.py's pure caption/pairing/gate logic.

No GPU, no network. Run from the repo root with:
    .venv/bin/python -m unittest tests.test_yodas3_prep
"""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep import prepare_yodas3 as y3  # noqa: E402


def seg(start, dur, text):
    return {"start": start, "duration": dur, "text": text}


class BuildUtterancesTest(unittest.TestCase):
    def test_rolling_captions_end_at_next_start(self):
        # ASR "rolling" captions: each nominal span runs ~6 s into the next segment.
        segs = [seg(120, 6159, "one two three"), seg(3000, 6000, "four five six"),
                seg(6100, 5000, "seven eight nine"), seg(9500, 4000, "ten eleven")]
        utts = y3.build_utterances(segs, "en")
        self.assertEqual(len(utts), 1)
        self.assertEqual((utts[0]["start"], utts[0]["end"]), (120, 13500))
        self.assertEqual(utts[0]["text"], "one two three four five six seven eight nine ten eleven")

    def test_bracket_and_music_only_segments_dropped(self):
        segs = [seg(0, 2000, "[Muusika]"), seg(2000, 2000, "♪ ♫"),
                seg(4000, 4000, "real words here\nand more"), seg(8000, 4000, "[Aplaus] fine")]
        utts = y3.build_utterances(segs, "en")
        self.assertEqual(len(utts), 1)
        self.assertEqual(utts[0]["start"], 4000)
        self.assertEqual(utts[0]["text"], "real words here and more fine")

    def test_punctuated_candidates_end_at_eos_and_respect_15s(self):
        segs = [seg(0, 2000, "This is the"), seg(2000, 2000, "first sentence."),
                seg(4000, 2000, "Then a second"), seg(6000, 2000, "one that"),
                seg(8000, 1000, "trails"),
                # 16 s sentence: no candidate
                seg(9000, 8000, "A very long"), seg(17000, 8000, "sentence indeed."),
                seg(25000, 4000, "Short but fine!")]
        utts = y3.build_utterances(segs, "en")
        texts = [u["text"] for u in utts]
        self.assertEqual(texts, ["This is the first sentence.", "Short but fine!"])
        for u in utts:
            self.assertRegex(u["text"], y3.EOS)
            self.assertLessEqual(u["end"] - u["start"], 15000)

    def test_unpunctuated_greedy_chunks(self):
        segs = [seg(i * 2000, 2000, f"w{i}") for i in range(10)]           # 0-20 s
        segs += [seg(20500, 2000, "tail")]                 # own block (0.5 s gap), 2 s
        utts = y3.build_utterances(segs, "en")
        self.assertEqual([(u["start"], u["end"]) for u in utts], [(0, 14000), (14000, 20000)])
        # a greedy remainder under 3 s is dropped
        utts2 = y3.build_utterances([seg(i * 2000, 2000, f"w{i}") for i in range(8)], "en")
        self.assertEqual([(u["start"], u["end"]) for u in utts2], [(0, 14000)])
        for u in utts + utts2:
            self.assertLessEqual(u["end"] - u["start"], 15000)
            self.assertGreaterEqual(u["end"] - u["start"], 3000)

    def test_no_space_join_for_chinese(self):
        utts = y3.build_utterances([seg(0, 2000, "你好"), seg(2000, 2000, "世界")], "zh")
        self.assertEqual(utts[0]["text"], "你好世界")


class MakePairsTest(unittest.TestCase):
    SENTENCES = ["The weather was cold all week.", "My brother bought a red bicycle.",
                 "Please close the kitchen window.", "Rivers flood every spring here.",
                 "She plays piano on Sundays.", "Our train left two hours late.",
                 "Bees make honey from flower nectar.", "He forgot his umbrella again.",
                 "That museum opens at nine.", "Elephants remember old friends."]

    def utts(self, n, gap=2000, dur=4000):
        return [{"start": i * (dur + gap), "end": i * (dur + gap) + dur,
                 "text": self.SENTENCES[i]} for i in range(n)]

    def test_deterministic_capped_and_disjoint(self):
        u = self.utts(10)
        a = y3.make_pairs(u, "en", "vid", 0)
        self.assertEqual(a, y3.make_pairs(u, "en", "vid", 0))
        self.assertEqual(len(a), 3)
        used = [p["prompt"]["start"] for p in a] + [p["target"]["start"] for p in a]
        self.assertEqual(len(used), len(set(used)))
        self.assertEqual([p["pair_id"] for p in a], ["vid_0", "vid_1", "vid_2"])

    def test_gap_under_one_second_never_paired(self):
        u = self.utts(2, gap=900)
        self.assertEqual(y3.make_pairs(u, "en", "v", 0), [])
        self.assertEqual(len(y3.make_pairs(self.utts(2, gap=1000), "en", "v", 0)), 1)

    def test_near_duplicates_never_paired(self):
        u = [{"start": 0, "end": 4000, "text": "Hello there, how are you today?"},
             {"start": 10000, "end": 14000, "text": "hello there how are you today"}]
        self.assertEqual(y3.make_pairs(u, "en", "v", 0), [])


class GateCerTest(unittest.TestCase):
    def test_spacing_case_and_punctuation_are_free(self):
        self.assertEqual(y3.gate_cer("Hello, World!", "helloworld", "en"), 0.0)

    def test_empty_hypothesis_is_max_error(self):
        self.assertEqual(y3.gate_cer("some words", "", "en"), 1.0)


class LidOkTest(unittest.TestCase):
    def test_confusable_top2(self):
        self.assertTrue(y3.lid_ok("ms", "ind", "zlm"))
        self.assertFalse(y3.lid_ok("ms", "eng", "zlm"))
        self.assertTrue(y3.lid_ok("zh", "cmn", "yue"))


class LazyGatingTest(unittest.TestCase):
    """One video, three ranked pairs: rank 0 fails the pre-ASR gate, rank 1 fails the
    caption ASR gate on every backend, rank 2 passes once omniASR agrees -- the video's
    selected pair must be rank 2, and only still-open clips go to the next backend."""

    def setUp(self):
        import os
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.env = os.environ.get("YODAS3_WORK")
        os.environ["YODAS3_WORK"] = self.tmp.name
        d = Path(self.tmp.name) / "en"
        d.mkdir()
        cands, clips, gates = [], [], []
        for r in range(3):
            pid = f"vid_{r}"
            cands.append({"pair_id": pid, "lang": "en", "video": "vid", "shard": "0000",
                          "rank": r, "prompt_start_ms": 0, "prompt_end_ms": 4000,
                          "prompt_text": f"prompt words number {r}", "target_start_ms": 9000,
                          "target_end_ms": 13000, "target_text": f"target words number {r}",
                          "bandwidth_hz": 44100})
            for kind in ("prompt", "target"):
                clips.append({"pair_id": pid, "kind": kind, "start_ms": 0, "end_ms": 1,
                              "path": str(d / f"{pid}.{kind}.wav")})
            gates.append({"pair_id": pid, "lid_prompt": "eng,deu", "lid_target": "eng,deu",
                          "lid_ok": "1", "spk_cos": "0.30" if r == 0 else "0.85",
                          "mos_prompt": "2.5"})
        y3.write_tsv(str(d / "candidates.tsv"), y3.CAND_COLS, cands)
        y3.write_tsv(str(d / "clips.tsv"), y3.CLIP_COLS, clips)
        y3.write_tsv(str(d / "gates.tsv"), y3.GATE_COLS, gates)
        self.d = d

    def tearDown(self):
        import os
        if self.env is None:
            os.environ.pop("YODAS3_WORK", None)
        else:
            os.environ["YODAS3_WORK"] = self.env
        self.tmp.cleanup()

    def raw(self, backend, n, hyps):
        rows = [f"{self.d}/{wav}\t0\t{hyp}\n" for wav, hyp in hyps.items()]
        (self.d / f"asr_gate.{backend}.{n}.tsv").write_text("".join(rows), encoding="utf-8")

    def test_lowest_passing_rank_and_open_clips(self):
        self.raw("whisper", 1, {"vid_1.prompt.wav": "nothing alike", "vid_1.target.wav": "zzz",
                                "vid_2.prompt.wav": "prompt words number 2",
                                "vid_2.target.wav": "garbled"})
        st = y3.LangState("en")
        self.assertEqual(st.pair_status("vid_0"), "prefail")
        self.assertEqual(list(st.next_pairs()), [("vid", "vid_1", "open")])
        self.raw("omniasr", 1, {"vid_1.prompt.wav": "still wrong", "vid_1.target.wav": "no"})
        st = y3.LangState("en")
        self.assertEqual(st.pair_status("vid_1"), "asrfail")
        self.assertEqual(list(st.next_pairs()), [("vid", "vid_2", "open")])
        # only vid_2's target is still open for omniASR (whisper passed its prompt)
        self.assertEqual(st.clip_status(("vid_2", "prompt")), "pass")
        self.raw("omniasr", 2, {"vid_2.target.wav": "target words number 2"})
        st = y3.LangState("en")
        self.assertEqual(list(st.next_pairs()), [("vid", "vid_2", "pass")])


if __name__ == "__main__":
    unittest.main()
