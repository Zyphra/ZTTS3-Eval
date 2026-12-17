"""The item-bank families (`irregular`, `pseudoword`, `phoneseq`, `repetition`,
`lengthsweep`, `punctprosody`, `stylechan`): item banks, built sets, scorer graders."""
import glob
import json
import os
import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.build_eval_sets import (  # noqa: E402
    BANK_FAMILIES,
    SEED_DEFAULT,
    all_targets,
    bank_items,
    family_n,
    read_pairs,
    set_dir,
)
from scripts.prep.suite_family_items import (  # noqa: E402
    STYLECHAN_TARGETS,
    make_irregular_items,
    make_lengthsweep_passages,
    make_phoneseq_items,
    make_punctprosody_items,
    make_pseudoword_items,
    make_repetition_items,
)
from scripts.score.score_irregular import candidates, grade_choice  # noqa: E402
from scripts.score.score_lengthsweep import quarter_error_rates  # noqa: E402
from scripts.score.score_punctprosody import PAUSE_GATE_MS, grade_pair  # noqa: E402
from scripts.score.score_repetition import classify_repetition, count_unit_occurrences  # noqa: E402
from scripts.score.score_stylechan import grade_style_pair  # noqa: E402
from utils.alignment import gate_readable  # noqa: E402
from utils.pron_span import edit_distance  # noqa: E402


class ItemBankTest(unittest.TestCase):
    def test_irregular_spans_and_distinct_foils(self):
        items = make_irregular_items()
        self.assertGreaterEqual(len(items), 200)
        for it in items:
            a, b = it["span"]
            self.assertEqual(it["text"][a:b], it["word"])
            self.assertEqual(it["accepted_ipa"][0], it["canonical_ipa"])
            if not it.get("ungraded"):
                self.assertNotIn(it["foil_ipa"], it["accepted_ipa"], it["word"])

    def test_irregular_items_left_ungraded(self):
        by_word = {it["word"]: it for it in make_irregular_items()}
        self.assertIn("mɔv", by_word["mauve"]["accepted_ipa"])
        self.assertTrue(by_word["mauve"]["ungraded"])
        self.assertTrue(by_word["cello"]["ungraded"])           # IRREGULAR_UNGRADED
        # the rest: the words the known-answer check found not gradable (none when it has not been run)
        from scripts.prep.suite_family_items import irregular_not_gradable
        self.assertEqual({w for w, it in by_word.items() if it.get("ungraded")},
                         {"mauve", "cello"} | (irregular_not_gradable() & set(by_word)))
        for word in ("croissant", "dilettante"):
            self.assertEqual(len(by_word[word]["accepted_ipa"]), 2)
            self.assertNotIn("ungraded", by_word[word])

    def test_pseudoword_arms_and_zero_overlap_with_seen_vocab(self):
        seen = {"basket", "blasket", "drimpet"}
        items = make_pseudoword_items(seen_vocab=seen, n_per_arm=60, seed=0)
        reg = [x for x in items if x["arm"] == "regular"]
        pw = [x for x in items if x["arm"] == "pseudoword"]
        self.assertEqual(len(reg), 60)
        self.assertEqual(len(pw), 60)
        for it in pw:
            self.assertNotIn(it["word"], seen)
            self.assertEqual(it["count_sub10"], 0.0)
            a, b = it["span"]
            self.assertEqual(it["text"][a:b], it["word"])

    def test_phoneseq_tiers_and_spans(self):
        items = make_phoneseq_items()
        tiers = {x["tier"] for x in items}
        self.assertEqual(tiers, {"common", "mid", "rare"})
        for it in items:
            a, b = it["span"]
            self.assertEqual(it["text"][a:b], it["word"])

    def test_repetition_items_match_their_declared_target_count(self):
        items = make_repetition_items()
        self.assertEqual(len(items), 150)
        for it in items:
            got = count_unit_occurrences(it["text"], it["target_unit"], "en")
            self.assertEqual(got, it["target_count"], f"mismatch on {it['uttid']}: {it['text']}")

    def test_punctprosody_pairs_differ_only_in_punctuation(self):
        items = make_punctprosody_items()
        self.assertEqual(len(items), 180)
        by_pair = {}
        for it in items:
            by_pair.setdefault(it["pair_id"], {})[it["arm"]] = it
        self.assertEqual(len(by_pair), 90)
        strip_p = lambda s: re.sub(r"[^\w\s']", " ", s.lower()).split()
        for pid, pm in by_pair.items():
            self.assertNotEqual(pm["a"]["text"], pm["b"]["text"], pid)
            self.assertEqual(strip_p(pm["a"]["text"]), strip_p(pm["b"]["text"]), pid)

    def test_lengthsweep_targets_buckets(self):
        prose = [
            f"Sentence number {i} describes a calm harbor morning with steady wind across the bay."
            for i in range(400)
        ]
        items = make_lengthsweep_passages(prose, "en", 15.5, per_bucket=3, buckets_s=(3, 8, 15, 25))
        got_buckets = sorted({it["target_bucket_s"] for it in items})
        self.assertEqual(got_buckets, [3, 8, 15, 25])


class ScorerGradingTest(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance([1, 2, 3], [1, 2, 3]), 0)
        self.assertEqual(edit_distance([1, 2, 3], [1, 4, 3]), 1)
        self.assertEqual(edit_distance([1, 2], [1, 2, 3, 4]), 2)

    def test_irregular_passes_on_any_accepted_reading_beating_the_foil(self):
        it = {"canonical_ipa": "dɪlətɑnti", "accepted_ipa": ["dɪlətɑnti", "dɪlətɑnt"],
              "foil_ipa": "dɪlətænt"}
        self.assertEqual([c["wordid"] for c in candidates(it)], ["canonical", "variant_1", "foil"])
        # the variant beats the foil while the established reading does not: pass
        g = grade_choice({"canonical": -60.0, "variant_1": -40.0, "foil": -48.0}, pmr=0.0)
        self.assertEqual((g["pred"], g["reading"]), ("canonical", "variant_1"))
        self.assertAlmostEqual(g["margin"], 8.0)
        # the foil beats every accepted reading: fail, margin against the best one
        g = grade_choice({"canonical": -60.0, "variant_1": -50.0, "foil": -48.0}, pmr=0.0)
        self.assertEqual(g["pred"], "foil")
        self.assertAlmostEqual(g["margin"], -2.0)
        # an item without variants is the plain canonical-vs-foil choice
        plain = {"canonical_ipa": "ki", "foil_ipa": "kweɪ"}
        self.assertEqual([c["ipa"] for c in candidates(plain)], ["ki", "kweɪ"])
        self.assertEqual(grade_choice({"canonical": -75.3, "foil": -57.5}, pmr=None)["pred"], "foil")

    def test_repetition_classification(self):
        self.assertEqual(classify_repetition(3, 3, False), "exact")
        self.assertEqual(classify_repetition(2, 3, False), "undercount")
        self.assertEqual(classify_repetition(4, 3, False), "overcount")
        self.assertEqual(classify_repetition(8, 3, False), "runaway")
        self.assertEqual(classify_repetition(3, 3, True), "runaway")

    def test_lengthsweep_onset_vs_tail_drop(self):
        ref = "one two three four five six seven eight nine ten eleven twelve"
        hyp_tail_drop = "one two three four five six seven eight"
        onset, tail = quarter_error_rates(ref, hyp_tail_drop, "en")
        self.assertEqual(onset, 0.0)
        self.assertEqual(tail, 100.0)

    def test_punctprosody_pause_gate_and_grading(self):
        self.assertTrue(gate_readable("median", PAUSE_GATE_MS, "read").readable)
        fa = {"term_slope_st_s": -3.0, "f0_range_st": 4.0, "max_pause_ms": 20.0, "peak_boost_db": 6.0}
        fb = {"term_slope_st_s": 5.5, "f0_range_st": 6.2, "max_pause_ms": 140.0, "peak_boost_db": 9.0}
        self.assertTrue(grade_pair(fa, fb, "question_vs_decl")[0])
        self.assertFalse(grade_pair(fb, fa, "question_vs_decl")[0])
        self.assertTrue(grade_pair(fa, fb, "comma_boundary")[0])
        self.assertTrue(grade_pair(fa, fb, "exclaim_vs_decl")[0])

    def test_stylechan_whisper_and_shout_grading(self):
        neutral = {"voiced_frac": 0.57, "voicing": 0.53, "lufs": -38.0, "f0_med_hz": 150.0, "hf_tilt_db": -13.0}
        whisper = {"voiced_frac": 0.01, "voicing": 0.03, "lufs": -52.0, "f0_med_hz": 140.0, "hf_tilt_db": -3.0}
        shout = {"voiced_frac": 0.68, "voicing": 0.64, "lufs": -29.0, "f0_med_hz": 220.0, "hf_tilt_db": -7.0}
        self.assertTrue(grade_style_pair("whisper", whisper, neutral)[0])
        self.assertFalse(grade_style_pair("whisper", neutral, neutral)[0])
        self.assertTrue(grade_style_pair("shout", shout, neutral)[0])
        self.assertFalse(grade_style_pair("shout", neutral, neutral)[0])


class BankSetsTest(unittest.TestCase):
    """The built sets are what scripts/prep/build_eval_sets.py builds from the item
    banks: systems were generated on these uttids, so a bank or builder change that
    would rebuild a different set must fail here."""

    def _built(self):
        """`(family, cond, lang, dir)` of every item-bank build target on disk."""
        for fam, cond, lang in all_targets():
            d = set_dir(fam, cond, lang)
            if fam in BANK_FAMILIES and os.path.isdir(d):
                yield fam, cond, lang, d

    def test_every_built_set_is_a_build_target(self):
        targets = {set_dir(*t) for t in all_targets()}
        for fam in BANK_FAMILIES:
            for p in glob.glob(os.path.join(REPO, "data", f"{fam}_*", "*", "provenance.json")):
                with self.subTest(set=os.path.relpath(os.path.dirname(p), REPO)):
                    self.assertIn(os.path.dirname(p), targets)

    def test_disk_matches_a_fresh_build(self):
        built = list(self._built())
        if not built:
            self.skipTest("no item-bank set is built")
        for fam, cond, lang, d in built:
            with self.subTest(set=f"{fam}_{cond}", lang=lang):
                text = read_pairs(os.path.join(d, "text"))
                if fam == "stylechan":
                    want = [(f"uttid_{i + 1}", STYLECHAN_TARGETS[i % len(STYLECHAN_TARGETS)])
                            for i in range(family_n(fam, lang))]
                else:
                    try:
                        items = bank_items(fam, lang, SEED_DEFAULT)
                    except SystemExit as e:   # the internal corpus_10pct tables are absent
                        self.skipTest(str(e))
                    want = [(it["uttid"], it["text"]) for it in items]
                self.assertEqual(text, want)
                with open(os.path.join(d, "provenance.json"), encoding="utf-8") as f:
                    prov = json.load(f)
                self.assertEqual((prov["family"], prov["ref_cond"], prov["lang"]),
                                 (fam, cond, lang))
                self.assertEqual([it["uttid"] for it in prov["items"]], [u for u, _ in text])

    def test_frequency_bands_on_disk_come_from_the_full_table(self):
        """A built word-bank item carries the corpus-frequency fields of a fresh build, which
        reads the full corpus_10pct table before the eval-vocabulary one (that one lacks most bank
        words and reads them as count 0), and no real word tagged unseen is in the full table."""
        from scripts.prep.build_eval_sets import FREQ_FULL, nonce_seen_vocab

        if not os.path.isfile(FREQ_FULL) or os.environ.get("ZTTS3_FREQ_TABLE"):
            self.skipTest("needs the full corpus_10pct table and no ZTTS3_FREQ_TABLE override")
        vocab = nonce_seen_vocab()
        for fam in ("irregular", "irregular_hard", "pseudoword", "phoneseq"):
            d = set_dir(fam, "clean", "en")
            if not os.path.isfile(os.path.join(d, "provenance.json")):
                continue
            with open(os.path.join(d, "provenance.json"), encoding="utf-8") as f:
                on_disk = json.load(f)["items"]
            fresh = bank_items(fam, "en", SEED_DEFAULT)
            self.assertEqual(len(on_disk), len(fresh))
            for it, fr in zip(on_disk, fresh):
                with self.subTest(set=f"{fam}_clean", word=it["word"]):
                    self.assertEqual((it["freq_band"], it["count_sub10"]),
                                     (fr["freq_band"], fr["count_sub10"]))
                    if it["freq_band"] == "unseen" and it.get("arm") != "pseudoword":
                        self.assertNotIn(it["word"].lower(), vocab)

    def test_stylechan_conditions_pair_one_speaker_with_its_clean_prompt(self):
        clean = set_dir("stylechan", "clean", "en")
        if not os.path.isdir(clean):
            self.skipTest("stylechan_clean/en is not built")
        with open(os.path.join(clean, "provenance.json"), encoding="utf-8") as f:
            speaker = {it["uttid"]: it["speaker"] for it in json.load(f)["items"]}
        clean_wav = dict(read_pairs(os.path.join(clean, "prompt_wav.scp")))
        for fam, cond, lang, d in self._built():
            if fam != "stylechan" or cond == "clean":
                continue
            with self.subTest(cond=cond):
                self.assertEqual(dict(read_pairs(os.path.join(d, "ref_wav.scp"))), clean_wav)
                with open(os.path.join(d, "provenance.json"), encoding="utf-8") as f:
                    got = {it["uttid"]: it["speaker"] for it in json.load(f)["items"]}
                self.assertEqual(got, speaker)


if __name__ == "__main__":
    unittest.main(verbosity=2)
