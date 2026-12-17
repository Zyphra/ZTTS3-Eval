"""duet (scripts/prep/families/duet.py) and its grader scripts/score/score_duet.py: scripts hold only plain
5-40-word turns of common words, both forms of a dialogue read the same words with the same two voices, voice pairs
are disjoint and same-gender pairs distinct; the grader cuts a clip into its turns (generator offsets or aligned
words), attributes each long-enough turn to the closer reference and passes an item only when every scored turn is
its scripted speaker's, both speakers are heard and the clip is intact."""
import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.families import duet as D  # noqa: E402
from scripts.score import score_duet as S  # noqa: E402

COMMON = lambda tok: True  # noqa: E731
SR2 = 16000
LINES = ["Could you find me a quiet table for dinner tonight somewhere close to the old river park please?",
         "Sure, what kind of food would you like to have, and should the place be casual or a little more formal?",
         "Something light, maybe a salad place near the park where we can sit outside if the weather stays nice.",
         "There is a nice cafe right by the north gate of the park, and people say their garden is very pretty.",
         "That sounds lovely, can you book it for two people and ask them for a table near the garden?",
         "Done, your table is ready and they will hold it for you until a quarter past the hour this evening.",
         "Thank you so much, that was really helpful and I think my sister is going to love that place.",
         "You are welcome, enjoy your dinner and have a good night, and let me know if you need anything else."]


def conv(cid, lines, parties=("USER", "ASSISTANT")):
    return {"conversation_id": cid,
            "utterances": [{"speaker": parties[i % 2], "text": t} for i, t in enumerate(lines)]}


class TurnRuleTest(unittest.TestCase):
    def test_clean_turn(self):
        self.assertEqual(D.clean_turn("ok  i think so. i'm sure it is."), "Ok I think so. I'm sure it is.")

    def test_turn_ok(self):
        self.assertTrue(D.turn_ok("Sure, what kind of food would you like?", COMMON))
        for bad in ("Okay then.",                                   # under five words
                    "The flight leaves at 9 tonight, is that fine?",  # digit
                    "Um, I would like a table for two.",             # filler
                    "Can you book the AMC theater for me?",          # acronym
                    "I want to see Tom and Jerry with Anna tonight.",  # three names
                    "Well... I guess that would work for me.",       # ellipsis
                    "I would like that one - the cheaper one.",      # dash
                    "I dont think that works for me tonight.",     # contraction without apostrophe
                    "Is there a table for us tonight"):              # no sentence end
            self.assertFalse(D.turn_ok(bad, COMMON), bad)
        self.assertFalse(D.turn_ok("Can you book a table for me?", lambda t: t != "book"))

    def test_merged_turns(self):
        turns = D.merged_turns([{"speaker": "user", "text": "hi there."}, {"speaker": "USER", "text": "i need help."},
                                {"speaker": "assistant", "text": "sure."}])
        self.assertEqual(turns, [("USER", "Hi there. I need help."), ("ASSISTANT", "Sure.")])

    def test_windows(self):
        turns = [("A" if i % 2 == 0 else "B", t) for i, t in enumerate(LINES * 2)]
        rate = D.LENGTHSWEEP_CHAR_RATE["en"]
        wins = D.dialogue_windows(turns, lambda t: D.turn_ok(t, COMMON))
        self.assertTrue(wins)
        for st, en in wins:
            self.assertTrue(D.TURNS[0] <= en - st <= D.TURNS[1])
            s = sum(D.text_units(t) for _, t in turns[st:en]) / rate
            self.assertTrue(D.DIALOGUE_S[0] <= s <= D.DIALOGUE_S[1])
        broken = list(turns)
        broken[3] = ("B", "Okay.")
        self.assertTrue(all(not (st <= 3 < en) for st, en in D.dialogue_windows(broken, lambda t: D.turn_ok(t, COMMON))))


def synthetic_dialogues(seed=0):
    rng = random.Random(seed)
    convs = {}
    for source, n in D.PER_SOURCE.items():
        convs[source] = [conv(f"{source}-{i:03d}", rng.sample(LINES, len(LINES)) + LINES) for i in range(n + 3)]
        convs[source].append(conv(f"{source}-bad", ["Okay."] * 12))
    return D.pick_dialogues(convs, lambda t: D.turn_ok(t, COMMON), seed)


def synthetic_pairs():
    pairs = []
    for cls, n in D.PAIRS.items():
        for i in range(n):
            g = {"cross": "FM", "ff": "FF", "mm": "MM"}[cls]
            pairs.append({"speakers": [f"{cls}{i}a", f"{cls}{i}b"], "gender_class": cls, "genders": g,
                          "ref_cos": 0.1})
    voices = {s: (f"/abs/{s}.wav", f"reference of {s}.") for p in pairs for s in p["speakers"]}
    return pairs, voices


class ItemTest(unittest.TestCase):
    def setUp(self):
        self.dialogues = synthetic_dialogues()
        pairs, voices = synthetic_pairs()
        self.items = D.make_items(self.dialogues, pairs, voices, 7)

    def test_pick(self):
        self.assertEqual(len(self.dialogues), D.N_DIALOGUES)
        ids = [d["conversation_id"] for d in self.dialogues]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertNotIn("bad", " ".join(ids))
        self.assertEqual(self.dialogues, synthetic_dialogues())

    def test_items(self):
        items = self.items
        self.assertEqual(len(items), D.FAMILY_N["duet"])
        self.assertEqual([it["uttid"] for it in items], [f"uttid_{i}" for i in range(1, len(items) + 1)])
        by_d = {}
        for it in items:
            by_d.setdefault(it["dialogue_id"], []).append(it)
            self.assertNotIn("[", it["text"])
            self.assertEqual(it["text"], " ".join(it["turn_texts"]))
            self.assertEqual(it["turn_speakers"], [1 + i % 2 for i in range(it["n_turns"])])
            self.assertEqual(len(it["voice_wavs"]), 2)
            self.assertEqual(len(set(it["voice_speakers"])), 2)
            if it["form"] == "turns":
                self.assertEqual(it["gen"]["mode"], "turns")
                self.assertEqual(" ".join(t["text"] for t in it["gen"]["turns"]), it["text"])
                self.assertEqual([t["speaker"] for t in it["gen"]["turns"]], it["turn_speakers"])
            else:
                g = it["gen"]["text"]
                self.assertEqual(re.findall(r"\[speaker:(\d)\]", g), [str(s) for s in it["turn_speakers"]])
                self.assertEqual(re.sub(r"\[speaker:\d\]", "", g), it["text"])
        self.assertEqual(len(by_d), D.N_DIALOGUES)
        for d, pair in by_d.items():
            self.assertEqual(sorted(it["form"] for it in pair), sorted(D.FORMS))
            a, b = pair
            for k in ("text", "voice_wavs", "voice_texts", "turn_speakers", "gender_class", "pair_genders"):
                self.assertEqual(a[k], b[k], k)
        spk = [s for d in by_d.values() for s in d[0]["voice_speakers"]]
        self.assertEqual(len(spk), len(set(spk)))
        classes = [d[0]["gender_class"] for d in by_d.values()]
        self.assertEqual(classes.count("cross"), D.PAIRS["cross"])
        self.assertEqual(self.items, D.make_items(self.dialogues, *synthetic_pairs(), 7))


class VoiceTest(unittest.TestCase):
    def test_trim_silence(self):
        sr = 16000
        rng = np.random.default_rng(0)
        x = (rng.standard_normal(sr * 3) * 1e-3).astype(np.float32)
        x[sr:2 * sr] += 0.3 * np.sin(np.arange(sr) * 2 * np.pi * 200 / sr).astype(np.float32)
        y = D.trim_silence(x, sr)
        pad = D.TRIM_PAD_S * sr
        self.assertAlmostEqual(len(y), sr + 2 * pad, delta=D.TRIM_FRAME_S * sr)
        self.assertEqual(len(D.trim_silence(x[:10], sr)), 10)

    def test_plan_reference(self):
        sents = [(f"p1_{i:03d}", "x") for i in range(30, 80)]
        dur = {u: 3.0 for u, _ in sents}
        dur["p1_031"] = 9.5
        ref, held = D.plan_reference(sents, dur)
        self.assertEqual(ref, ["p1_030", "p1_032", "p1_033"])
        self.assertEqual(len(held), D.HELDOUT_N)
        self.assertTrue(set(held).isdisjoint(ref) and "p1_031" not in held)
        self.assertIsNone(D.plan_reference(sents[:2], dur))

    def test_match_pairs(self):
        rng = random.Random(1)
        spk = [f"f{i}" for i in range(40)] + [f"m{i}" for i in range(40)]
        genders = {s: s[0].upper() for s in spk}
        cos = {}
        for i, a in enumerate(spk):
            for b in spk[i + 1:]:
                cos[(a, b)] = cos[(b, a)] = rng.uniform(0, 0.6)
        pairs = D.match_pairs(cos, spk, genders, 3)
        used = [s for p in pairs for s in p["speakers"]]
        self.assertEqual(len(used), len(set(used)))
        for cls, n in D.PAIRS.items():
            got = [p for p in pairs if p["gender_class"] == cls]
            self.assertEqual(len(got), n)
            for p in got:
                g = "".join(genders[s] for s in p["speakers"])
                self.assertEqual(g, p["genders"])
                if cls == "cross":
                    self.assertEqual(sorted(g), ["F", "M"])
                else:
                    self.assertEqual(g, cls.upper())
                    self.assertLessEqual(p["ref_cos"], D.SAME_MAX_COS)

    def test_frozen_voices(self):
        path = REPO / D.VOICES
        if not path.is_file():
            self.skipTest("voices not frozen")
        v = json.loads(path.read_text())
        used = [s for p in v["pairs"] for s in p["speakers"]]
        self.assertEqual(len(used), len(set(used)))
        self.assertEqual(len(v["pairs"]), D.N_DIALOGUES)
        for p in v["pairs"]:
            if p["gender_class"] != "cross":
                self.assertLessEqual(p["ref_cos"], D.SAME_MAX_COS)
            for s in p["speakers"]:
                sp = v["speakers"][s]
                self.assertTrue(set(sp["ref_utts"]).isdisjoint(sp["heldout_utts"]))
                self.assertTrue(D.REF_S[0] <= sp["ref_s"] <= D.REF_S[1])


class SegmentTest(unittest.TestCase):
    TURNS = ["one two three", "four five", "six seven eight nine"]

    def words(self, conf=0.99):
        out, t = [], 0.0
        for w in " ".join(self.TURNS).split():
            out.append([w, t, t + 0.4, conf])
            t += 0.5
        return out

    def test_from_words(self):
        self.assertEqual(S.spans_from_words(self.words(), self.TURNS), [(0.0, 1.4), (1.5, 2.4), (2.5, 4.4)])
        self.assertIsNone(S.spans_from_words(self.words()[:-1], self.TURNS))
        self.assertEqual(S.spans_from_words(self.words(conf=0.05), self.TURNS)[1], (1.5, 2.4))
        self.assertIsNone(S.spans_from_words([[w, 1.0, 1.0, 0.9] for w, *_ in self.words()], self.TURNS))
        backward = self.words()
        backward[3][1] = backward[0][1] - 0.1
        self.assertIsNone(S.spans_from_words(backward, self.TURNS))
        self.assertIsNone(S.spans_from_words(None, self.TURNS))

    def test_from_samples(self):
        self.assertEqual(S.spans_from_samples([[0, 44100], [44100, 132300]], 2), [(0.0, 1.0), (1.0, 3.0)])
        self.assertIsNone(S.spans_from_samples([[0, 44100]], 2))
        self.assertIsNone(S.spans_from_samples(None, 2))


class AttributionTest(unittest.TestCase):
    SPK = [1, 2, 1, 2]

    def test_correct(self):
        a = S.attribute_turns(self.SPK, [(0.7, 0.2), (0.1, 0.6), None, (0.3, 0.5)])
        self.assertEqual(a["attributed"], [1, 2, None, 2])
        self.assertTrue(a["attr_ok"])
        self.assertEqual((a["n_scored_turns"], a["n_correct_turns"]), (3, 3))

    def test_wrong_turn(self):
        a = S.attribute_turns(self.SPK, [(0.7, 0.2), (0.6, 0.1), (0.7, 0.2), (0.3, 0.5)])
        self.assertFalse(a["attr_ok"])
        self.assertEqual(a["turn_attr_acc"], 0.75)
        self.assertFalse(a["collapsed"])

    def test_collapsed(self):
        a = S.attribute_turns(self.SPK, [(0.7, 0.2)] * 4)
        self.assertTrue(a["collapsed"])
        self.assertFalse(a["attr_ok"])

    def test_one_speaker_unheard(self):
        a = S.attribute_turns(self.SPK, [(0.7, 0.2), None, (0.6, 0.2), None])
        self.assertEqual(a["n_correct_turns"], 2)
        self.assertFalse(a["attr_ok"])


def fake_embed(wav):
    """A 2-d 'speaker' embedding: the clip's mean level against its complement."""
    import torch
    m = float(wav.mean())
    return torch.tensor([m, 1.0 - m])


class LeafTest(unittest.TestCase):
    """End to end on a two-item leaf: speaker 1 is a constant level of 0.9, speaker 2 of 0.1."""

    def test_score_leaf(self):
        import soundfile as sf
        turn_texts = ["alpha beta gamma delta epsilon", "zeta eta theta iota kappa", "lambda mu nu xi omicron"]
        text = " ".join(turn_texts)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, dec = tmp / "data", tmp / "dec"
            (dec / "wavs").mkdir(parents=True)
            (dec / "gen").mkdir()
            data.mkdir()
            sf.write(str(tmp / "r1.wav"), np.full(SR2 * 3, 0.9, dtype=np.float32), SR2)
            sf.write(str(tmp / "r2.wav"), np.full(SR2 * 3, 0.1, dtype=np.float32), SR2)
            items = []
            for k, form in enumerate(("turns", "labels", "labels", "turns"), start=1):
                items.append({"uttid": f"uttid_{k}", "form": form, "text": text, "turn_texts": turn_texts,
                              "turn_speakers": [1, 2, 1], "n_turns": 3, "dialogue_id": "d01",
                              "gender_class": "cross", "voice_wavs": [str(tmp / "r1.wav"), str(tmp / "r2.wav")]})
            (data / "provenance.json").write_text(json.dumps({"lang": "en", "items": items}))
            levels = {1: [0.9, 0.1, 0.9], 2: [0.9, 0.1, 0.9], 3: [0.9, 0.1, 0.9], 4: [0.9, 0.9, 0.9]}
            for k, lv in levels.items():
                sf.write(str(dec / "wavs" / f"uttid_{k}.wav"),
                         np.concatenate([np.full(SR2 * 2, v, dtype=np.float32) for v in lv]), SR2)
            for k in (1, 4):
                (dec / "gen" / f"uttid_{k}.json").write_text(json.dumps(
                    {"mode": "turns", "hit_max_tokens": False,
                     "turn_samples": [[i * 2 * 44100, (i + 1) * 2 * 44100] for i in range(3)]}))
            (dec / "wav_res_ref_text.wer.raw").write_text("".join(
                f"{dec}/wavs/uttid_{k}.wav\t0.0\t{text}\t{text}\t0\t0\t0\n" for k in (1, 2, 3, 4)))

            def align(jobs):
                self.assertEqual([j["turns"] for j in jobs], [turn_texts, turn_texts])
                good = [[w, 2.0 * (i // 5) + 0.35 * (i % 5), 2.0 * (i // 5) + 0.35 * (i % 5) + 0.3, 0.99]
                        for i, w in enumerate(text.split())]
                return [{"words": good}, {"error": "RuntimeError('no path')"}]

            rows, n = S.score_leaf(data, dec, embed_fn=fake_embed, align_fn=align)
            self.assertEqual(n, 4)
            got = {r["uttid"]: r for r in rows}
            self.assertTrue(got["uttid_1"]["ok"])
            self.assertEqual(got["uttid_1"]["attributed"], [1, 2, 1])
            self.assertTrue(got["uttid_2"]["ok"], got["uttid_2"])
            self.assertEqual(got["uttid_2"]["seg"], "aligned")
            self.assertFalse(got["uttid_3"]["ok"])
            self.assertEqual(got["uttid_3"]["seg"], "align_failed")
            self.assertFalse(got["uttid_4"]["ok"])
            self.assertTrue(got["uttid_4"]["collapsed"])
            txt = S.render_duet(rows, n)
            self.assertIn("#DUET_PASS_PCT: 50.00", txt)
            self.assertIn("#TURN_ATTR_PCT: 88.89", txt)
            self.assertIn("#SEG_FAIL_PCT: 25.00", txt)
            self.assertIn("#FORM: labels pass=50.00% ", txt)


class IntactTest(unittest.TestCase):
    ITEM = {"uttid": "u", "form": "turns", "turn_speakers": [1, 2], "n_turns": 2, "gender_class": "same"}
    REF = "please book a quiet table for two people near the window tonight"

    def test_intact(self):
        spans, cos = [(0, 2), (2, 4)], [(0.6, 0.2), (0.2, 0.6)]
        self.assertTrue(S.grade(self.ITEM, spans, cos, 0.0, self.REF, self.REF, {})["ok"])
        self.assertFalse(S.grade(self.ITEM, spans, cos, 0.0, self.REF, self.REF, {"hit_max_tokens": True})["ok"])
        short = "please book a quiet table"
        r = S.grade(self.ITEM, spans, cos, 0.4, short, self.REF, {})
        self.assertFalse(r["intact"])
        self.assertGreaterEqual(r["miss_run"], S.MAX_RUN)
        self.assertFalse(S.grade(self.ITEM, None, None, 0.0, self.REF, self.REF, {})["ok"])


if __name__ == "__main__":
    unittest.main()
