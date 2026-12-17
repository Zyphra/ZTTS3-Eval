"""instruct (scripts/prep/families/instruct.py) and its grader scripts/score/score_instruct.py: every base is one
neutral take plus one take per category with the same words and voice, phrasings rotate evenly, and each instructed
take passes or fails by its category's measure against its own base's neutral take."""
import collections
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.families import instruct as I  # noqa: E402
from scripts.score import score_instruct as S  # noqa: E402

GEMINI_VOICES = ("zephyr puck charon kore fenrir leda orus aoede callirrhoe autonoe enceladus iapetus umbriel algieba "
                 "despina erinome algenib rasalgethi laomedeia achernar alnilam schedar gacrux pulcherrima achird "
                 "zubenelgenubi vindemiatrix sadachbia sadaltager sulafat").split()


class BuilderTest(unittest.TestCase):
    items = I.make_items()

    def test_counts_and_ids(self):
        self.assertEqual(len(self.items), I.FAMILY_N["instruct"])
        self.assertEqual([it["uttid"] for it in self.items], [f"uttid_{k}" for k in range(1, len(self.items) + 1)])

    def test_each_base_is_one_neutral_and_every_category_on_the_same_text(self):
        by_base = collections.defaultdict(list)
        for it in self.items:
            by_base[it["base_id"]].append(it)
        self.assertEqual(len(by_base), len(I.BASES))
        for its in by_base.values():
            self.assertEqual([it["category"] for it in its], ["neutral", *I.CATEGORIES])
            self.assertEqual(len({it["text"] for it in its}), 1)
            self.assertNotIn("gen", its[0])
            for it in its[1:]:
                self.assertEqual(it["gen"], {"instructions": it["instruction"]})
                self.assertIn(it["instruction"], I.PHRASINGS[it["category"]])

    def test_phrasings_rotate_evenly(self):
        c = collections.Counter((it["category"], it["phrasing_style"]) for it in self.items if it["instruction"])
        self.assertEqual(set(c.values()), {len(I.BASES) // len(I.PHRASING_STYLES)})
        self.assertEqual(len(c), len(I.CATEGORIES) * len(I.PHRASING_STYLES))
        for b in range(len(I.BASES)):
            styles = {it["phrasing_style"] for it in self.items
                      if it["base_id"] == f"b{b + 1:02d}" and it["instruction"]}
            self.assertEqual(styles, set(I.PHRASING_STYLES))

    def test_texts_are_plain_words_of_the_target_length(self):
        for text in I.BASES:
            self.assertIsNone(re.search(r"[0-9\[\]*_|#@&/\\<>{}=+%$]", text), text)
            s = I.text_units(text) / I.LENGTHSWEEP_CHAR_RATE["en"]
            self.assertTrue(I.EXPECTED_S[0] <= s <= I.EXPECTED_S[1], (s, text))
        self.assertEqual(len(set(I.BASES)), len(I.BASES))

    def test_phrasings_pass_the_training_description_filter(self):
        for cat, ph in I.PHRASINGS.items():
            self.assertEqual(len(ph), len(I.PHRASING_STYLES))
            for t in ph:
                self.assertFalse(set(re.findall(r"[a-z]+", t.lower())) & set(GEMINI_VOICES), t)
                self.assertIsNone(re.search(r"\d|[\[{]", t), t)


class BuilderV2Test(unittest.TestCase):
    items = I.make_items_v2()

    def test_counts_arms_and_no_voice_flags(self):
        self.assertEqual(len(self.items), I.FAMILY_N["instruct_v2"])
        cloned = [it for it in self.items if it["voice_mode"] == "cloned"]
        vd = [it for it in self.items if it["voice_mode"] == "voice_design"]
        self.assertEqual(len(cloned), len(self.items) // 2)
        self.assertEqual(len(vd), len(self.items) // 2)
        for it in cloned:
            self.assertFalse((it.get("gen") or {}).get("no_voice"))
        for it in vd:
            self.assertTrue((it.get("gen") or {}).get("no_voice"))

    def test_v2_texts_are_plain_words_and_target_length(self):
        self.assertEqual(len(set(I.BASES_V2)), len(I.BASES_V2))
        for text in I.BASES_V2:
            self.assertIsNone(re.search(r"[0-9\[\]*_|#@&/\\<>{}=+%$]", text), text)
            s = I.text_units(text) / I.LENGTHSWEEP_CHAR_RATE["en"]
            self.assertTrue(I.EXPECTED_S[0] <= s <= I.EXPECTED_S[1], (s, text))


def feat(**kw):
    f = {"voiced_frac": 0.5, "voicing": 0.47, "lufs": -23.0, "f0_med_hz": 160.0, "hf_tilt_db": -12.0,
         "speech_s": 10.0}
    f.update(kw)
    return f


def emo(**kw):
    s = {k: 0.0 for k in ("angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unk")}
    s.update(kw)
    return s


class GradeTest(unittest.TestCase):
    def test_rate(self):
        n = feat(speech_s=10.0)
        self.assertTrue(S.grade_item("fast", feat(speech_s=10.0 * S.FAST_MAX_RATIO), n)[0])
        self.assertFalse(S.grade_item("fast", feat(speech_s=10.0 * S.FAST_MAX_RATIO + 0.05), n)[0])
        self.assertTrue(S.grade_item("slow", feat(speech_s=10.0 * S.SLOW_MIN_RATIO), n)[0])
        self.assertFalse(S.grade_item("slow", feat(speech_s=10.0 * S.SLOW_MIN_RATIO - 0.05), n)[0])
        self.assertEqual(S.grade_item("fast", feat(speech_s=7.5), n)[1:], (0.75, "duration_ratio"))

    def test_pitch(self):
        n = feat(f0_med_hz=150.0)
        up = 150.0 * 2 ** ((S.HIGH_MIN_ST + 0.01) / 12)
        down = 150.0 * 2 ** (-(S.LOW_MIN_ST + 0.01) / 12)
        self.assertTrue(S.grade_item("high_pitch", feat(f0_med_hz=up), n)[0])
        self.assertFalse(S.grade_item("high_pitch", feat(f0_med_hz=150.0), n)[0])
        self.assertFalse(S.grade_item("high_pitch", feat(f0_med_hz=down), n)[0])
        self.assertTrue(S.grade_item("low_pitch", feat(f0_med_hz=down), n)[0])
        self.assertFalse(S.grade_item("low_pitch", feat(f0_med_hz=up), n)[0])
        self.assertAlmostEqual(S.grade_item("high_pitch", feat(f0_med_hz=300.0), n)[1], 12.0)
        # a take without voiced frames cannot have followed a pitch instruction
        self.assertIs(S.grade_item("low_pitch", feat(f0_med_hz=None), n)[0], False)

    def test_whisper_uses_the_stylechan_rule(self):
        n = feat()
        self.assertTrue(S.grade_item("whisper", feat(voiced_frac=0.1, voicing=0.2, lufs=-35.0), n)[0])
        self.assertFalse(S.grade_item("whisper", feat(), n)[0])

    def test_loud_is_a_level_rise_or_both_effort_markers(self):
        n = feat()
        self.assertTrue(S.grade_item("loud", feat(lufs=-23.0 + S.LOUD_MIN_LUFS_RISE + 0.01), n)[0])
        self.assertFalse(S.grade_item("loud", feat(lufs=-23.0 + S.LOUD_MIN_LUFS_RISE - 0.1), n)[0])
        up = 160.0 * 2 ** ((S.SHOUT_F0_RISE_ST + 0.1) / 12)
        self.assertTrue(S.grade_item("loud", feat(hf_tilt_db=-12.0 + S.LOUD_EFFORT_TILT_DB, f0_med_hz=up), n)[0])
        # one effort marker alone is not enough: a whisper raises the tilt, a higher pitch raises F0
        self.assertFalse(S.grade_item("loud", feat(hf_tilt_db=-2.0, lufs=-35.0), n)[0])
        self.assertFalse(S.grade_item("loud", feat(f0_med_hz=up), n)[0])
        self.assertEqual(S.grade_item("loud", feat(lufs=-17.0), n)[1:], (6.0, "lufs_rise_db"))

    def test_emotion_gain_over_the_neutral_take(self):
        for cat in ("happy", "sad", "angry"):
            t = S.EMO_MIN_GAIN[cat]
            n = feat(emo=emo(neutral=0.8, **{cat: 0.1}))
            self.assertTrue(S.grade_item(cat, feat(emo=emo(**{cat: 0.1 + t + 0.01})), n)[0])
            self.assertFalse(S.grade_item(cat, feat(emo=emo(**{cat: 0.1 + t - 0.01})), n)[0])
            # the neutral take already carrying the emotion leaves no gain
            n2 = feat(emo=emo(**{cat: 0.9}))
            self.assertFalse(S.grade_item(cat, feat(emo=emo(**{cat: 0.9})), n2)[0])

    def test_missing_inputs(self):
        for cat in I.CATEGORIES:
            self.assertEqual(S.grade_item(cat, feat(emo=emo()), None)[0], None, cat)
            self.assertIs(S.grade_item(cat, None, feat(emo=emo()))[0], False, cat)
        self.assertIsNone(S.grade_item("fast", feat(), feat(speech_s=None))[0])
        self.assertIs(S.grade_item("fast", feat(speech_s=None), feat())[0], False)
        self.assertIsNone(S.grade_item("happy", feat(emo=emo()), feat(emo=None))[0])


class LeafTest(unittest.TestCase):
    """score_leaf on a two-base leaf with stubbed measures: each take is graded against its own base's neutral."""

    def test_leaf(self):
        items = I.make_items(I.BASES[:2])
        by = {(it["base_id"], it["category"]): it["uttid"] for it in items}
        speech = {by[("b01", "neutral")]: 10.0, by[("b01", "fast")]: 6.0,
                  by[("b02", "neutral")]: 5.0, by[("b02", "fast")]: 6.0}
        with tempfile.TemporaryDirectory() as d:
            data, dec = Path(d, "data"), Path(d, "dec")
            (dec / "wavs").mkdir(parents=True)
            data.mkdir()
            (data / "provenance.json").write_text(json.dumps({"lang": "en", "items": items}))
            (data / "prompt_wav.scp").write_text("".join(f"{it['uttid']} {d}/p.wav\n" for it in items))
            missing = by[("b02", "neutral")]
            for it in items:
                if it["uttid"] != missing:
                    (dec / "wavs" / f"{it['uttid']}.wav").write_bytes(b"")
            lost = by[("b01", "fast")]
            (dec / "wav_res_ref_text.wer.raw").write_text("".join(
                f"{it['uttid']}.wav\t{0.6 if it['uttid'] == lost else 0.0}\t{it['text']}\t"
                f"{'the library' if it['uttid'] == lost else it['text']}\t0\t0\t0\n" for it in items))

            def acoustics(paths):
                return [feat() for _ in paths]

            def seconds(paths, workers=1):
                return [speech.get(Path(p).stem, 10.0) for p in paths]
            seen = []

            def emo_fn(paths):
                seen.extend(Path(p).stem for p in paths)
                return {p: emo(neutral=1.0) for p in paths}
            with mock.patch.object(S, "extract_style_acoustics_batch", acoustics), \
                    mock.patch.object(S, "speech_seconds", seconds):
                rows, n = S.score_leaf(data, dec, load_embedder=None, emo_fn=emo_fn)
        self.assertEqual(n, len(items))
        self.assertEqual(len(rows), len(items) - 1)
        r = {x["uttid"]: x for x in rows}
        self.assertIsNone(r[by[("b01", "neutral")]]["ok"])
        self.assertEqual(r[lost]["value"], 0.6)
        self.assertTrue(r[lost]["ok"])
        self.assertFalse(r[lost]["words_ok"])
        self.assertFalse(r[lost]["strict"])
        # b02's neutral take is missing: its takes are not graded
        self.assertIsNone(r[by[("b02", "fast")]]["ok"])
        self.assertEqual(set(seen), {by[(b, c)] for b in ("b01", "b02") for c in ("happy", "sad", "angry")}
                         | {by[("b01", "neutral")]})
        txt = S.render_instruct(rows, n)
        graded = [x for x in rows if x["ok"] is not None]
        self.assertIn(f"#INSTRUCT_PCT: {100.0 * sum(x['ok'] for x in graded) / len(graded):.2f}", txt)
        self.assertIn("#CATEGORY: fast pass=100.00% strict=0.00%", txt)
        self.assertIn(f"#N_SCORED: {len(rows)}", txt)


if __name__ == "__main__":
    unittest.main()
