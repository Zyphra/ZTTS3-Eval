import os
"""Unit tests of the pieces added by the 2026-12-12 audit of the pronunciation sets: the names pronunciation
contract, the scorer's `--contract` mode, the far-neighbour family of the detector prototype and the hardness
table's sentence-medial rule. No model, no audio."""
import json
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

from scripts.analysis import bench_span_per as B
from scripts.analysis.homograph_hardness import medial
from scripts.prep.suite_family_items import names_pron
from scripts.score import score_irregular as S


class NamesContract(unittest.TestCase):
    ITEM = {"uttid": "names_en_0001", "text": "We met Michel Foucault at the station.", "name": "Michel Foucault",
            "span": [7, 22], "name_type": "person"}
    READING = {"Michel Foucault": {"name": "Michel Foucault", "focus": "Foucault", "canonical_ipa": "fukoʊ",
                                   "variants": ["fukɔ"], "foil_ipa": "foʊkɔlt", "stress": 1, "foil_stress": 0,
                                   "note": "ou = /u/", "gradable": True}}

    def test_contract_points_at_the_focus_token_inside_the_name(self):
        c = names_pron(self.ITEM, self.READING)
        self.assertEqual(self.ITEM["text"][c["span"][0]:c["span"][1]], "Foucault")
        self.assertEqual(c["accepted_ipa"], ["fukoʊ", "fukɔ"])
        self.assertEqual((c["word"], c["foil_ipa"], c["category"]), ("Foucault", "foʊkɔlt", "person"))

    def test_a_name_without_a_reading_has_no_contract(self):
        self.assertIsNone(names_pron({**self.ITEM, "name": "Anna Lind"}, self.READING))

    def test_a_focus_that_is_not_a_whole_token_of_the_name_gives_no_contract(self):
        r = {"Michel Foucault": {**self.READING["Michel Foucault"], "focus": "Fouc"}}
        self.assertIsNone(names_pron(self.ITEM, r))

    def test_scorer_lays_the_contract_over_the_item_and_ungrades_the_rest(self):
        items = [{**self.ITEM, "pron": names_pron(self.ITEM, self.READING)},
                 {"uttid": "names_en_0002", "text": "Anna Lind spoke first.", "name": "Anna Lind", "span": [0, 9]}]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "provenance.json").write_text(json.dumps({"items": items}), encoding="utf-8")
            old = S.CONTRACT
            try:
                S.CONTRACT = "pron"
                got = S.set_items(Path(d))
                S.CONTRACT = None
                plain = S.set_items(Path(d))
            finally:
                S.CONTRACT = old
        self.assertEqual(got[0]["word"], "Foucault")
        self.assertEqual(got[0]["text"][got[0]["span"][0]:got[0]["span"][1]], "Foucault")   # the token, not the name
        self.assertTrue(got[1]["ungraded"])
        self.assertEqual(plain[0]["span"], [7, 22])                                         # untouched without it


class FarNeighbours(unittest.TestCase):
    def test_near_changes_are_schwa_voicing_cot_caught_and_r_colouring(self):
        for p, q in (("ʌ", "ə"), ("ə", "ɪ"), ("b", "p"), ("z", "s"), ("d͡ʒ", "t͡ʃ"), ("ɑ", "ɔ"), ("ɜ˞", "ə˞")):
            self.assertTrue(B.near_change(p, q), (p, q))
        for p, q in (("i", "ɑ"), ("t", "k"), ("s", "ʃ"), ("m", "n"), ("ɛ", "æ")):
            self.assertFalse(B.near_change(p, q), (p, q))

    def test_far_family_is_the_full_family_minus_the_near_substitutions(self):
        full, far = set(B.one_edit_neighbours("bʌtək")), set(B.one_edit_neighbours("bʌtək", far=True))
        self.assertLess(far, full)
        self.assertIn("pʌtək", full - far)          # voicing
        self.assertIn("bətək", full - far)          # full vowel against schwa
        self.assertIn("bʌtɪk", full - far)          # schwa against a full vowel
        self.assertIn("bʌkək", far)                 # a place change stays
        self.assertIn("bʌək", far)                  # a dropped consonant stays
        self.assertIn("bitək", far)                 # a far vowel stays


class FarRuleSwitch(unittest.TestCase):
    def test_rule_is_off_without_a_number_and_then_asks_for_a_margin(self):
        from utils import pron_span as PS
        row = {"span_per": 0.2, "flagged": False}
        self.assertTrue(PS.span_passes(row, 0.25))                              # off: as before
        self.assertFalse(PS.span_passes(row, 0.25, -5.0))                       # on, margin not measured
        self.assertTrue(PS.span_passes({**row, "far_margin": -4.9}, 0.25, -5.0))
        self.assertFalse(PS.span_passes({**row, "far_margin": -5.1}, 0.25, -5.0))
        self.assertFalse(PS.span_passes({"span_per": 0.3, "flagged": False, "far_margin": 3.0}, 0.25, -5.0))
        self.assertEqual((PS.far_tag(None), PS.far_tag(-5.0)), ("", "far=-5"))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "rule.json"
            self.assertIsNone(PS.far_min(str(f)))                               # no file
            f.write_text(json.dumps({"far_margin_min": None}), encoding="utf-8")
            self.assertIsNone(PS.far_min(str(f)))
            f.write_text(json.dumps({"far_margin_min": -5}), encoding="utf-8")
            self.assertEqual(PS.far_min(str(f)), -5.0)

    def test_the_shipped_rule_file_has_the_rule_on_at_the_value_picked_on_dev(self):
        """Adopted 2026-12-13 (assets/gop/span_rule_en.json): the value is the one the bench picked on dev."""
        from utils import pron_span as PS
        rule = json.loads(Path(PS.SPAN_RULE_PATH).read_text(encoding="utf-8"))
        self.assertEqual(PS.far_min(), rule["candidate"])
        self.assertEqual({v["picked_on_dev"] for v in rule["evidence"].values()}, {rule["candidate"]})

    def test_refold_with_the_rule_on_needs_the_margin_and_uses_it(self):
        """A leaf scored before the rule holds no margin: the refold refuses it; with margins it applies them."""
        import importlib.util
        import sys
        from unittest import mock
        spec = importlib.util.spec_from_file_location("score_phoneseq", REPO / "scripts/score/score_phoneseq.py")
        base = {"ok": False, "pn_maxlogit": 1.0, "logit_margin": 1.0, "flagged": False, "n_phones": 3, "k_flagged": 0,
                "span_per": 0.0, "decoded_ipa": "bæt", "target_ipa": "bæt", "tier": "mid", "cluster": "t", "word": "bat"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch("utils.pron_span.far_min", lambda *a, **k: -5.0):
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            data, dec = Path(tmp, "data"), Path(tmp, "dec")
            data.mkdir()
            (dec / "wavs").mkdir(parents=True)
            (data / "provenance.json").write_text(json.dumps({"items": [{}] * 2}))
            from utils.pron_span import context_tag
            _ctx = f" {context_tag()}" if context_tag() else ""
            (dec / "phoneseq.txt").write_text(f"avg 0\n#CONFIG: config=c max_per=0.25 recognizer=r span_metrics=v2{_ctx}\n")
            argv = ["x", "--data", str(data), "--decode", str(dec), "--refold"]
            (dec / "phoneseq.jsonl").write_text(json.dumps({**base, "uttid": "u1"}) + "\n")
            with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                mod.main()
            (dec / "phoneseq.jsonl").write_text(json.dumps({**base, "uttid": "u1", "far_margin": 2.0}) + "\n"
                                                + json.dumps({**base, "uttid": "u2", "far_margin": -9.0}) + "\n")
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(mod.main(), 0)
            rows = [json.loads(ln) for ln in (dec / "phoneseq.jsonl").read_text().splitlines()]
            self.assertEqual([r["ok"] for r in rows], [True, False])
            self.assertIn("far=-5", (dec / "phoneseq.txt").read_text())

    def test_shortlist_keeps_the_gold_reading_and_the_best_fitting_ones(self):
        from unittest import mock
        from utils import pron_neighbours as PN
        from utils import pron_span as PS
        self.assertEqual(PS.shortlist_tag([{"accepted_ipa": ["a"] * PS.MAX_FULL_READINGS}]), "")
        self.assertEqual(PS.shortlist_tag([{"accepted_ipa": ["a"] * (PS.MAX_FULL_READINGS + 1)}]),
                         f"shortlist={PS.MAX_FULL_READINGS}")
        acc = ["gold", "r1", "r2", "r3", "r4"]
        self.assertEqual(PN.shortlist_readings(None, None, "t", [0, 1], acc[:3], 4), acc[:3])     # few: untouched
        with mock.patch.object(PN, "word_window", lambda *a: ("win", None)), \
                mock.patch.object(PN, "window_loglik", lambda sc, win, rs: [-9.0, -5.0, -1.0, None, -3.0]):
            self.assertEqual(PN.shortlist_readings(None, None, "t", [0, 1], acc, 3), ["gold", "r2", "r4"])
        with mock.patch.object(PN, "word_window", lambda *a: (None, "no_span")):
            self.assertEqual(PN.shortlist_readings(None, None, "t", [0, 1], acc, 3), acc[:3])

    def test_refold_applies_the_rule_only_when_asked(self):
        from utils import pron_span as PS
        e = {"span_per": 0.0, "span_per_strict": 0.0, "flagged": False, "decoded_ipa": "bæt", "target_ipa": "bæt",
             "far_margin": -7.0}
        self.assertTrue(PS.refold_accepted(dict(e), 0.25)["ok"])
        self.assertFalse(PS.refold_accepted(dict(e), 0.25, -5.0)["ok"])


class RebuiltInventedWords(unittest.TestCase):
    def test_foreign_readings_keep_the_given_ones_first_and_add_every_vowel_choice(self):
        from scripts.prep.suite_family_items import foreign_readings
        self.assertEqual(foreign_readings(["dæfdæf"]), ["dæfdæf", "dæfdɑf", "dɑfdæf", "dɑfdɑf"])
        r = foreign_readings(["dɹɪmnəs", "dɹɪmnʌs"])
        self.assertEqual(r[:2], ["dɹɪmnəs", "dɹɪmnʌs"])               # the given readings, in order
        self.assertEqual(len(r), len(set(r)))
        self.assertIn("dɹimnus", r)                                    # both vowels at their foreign value
        self.assertNotIn("dɹɪmnɑs", r)                                 # schwa has no foreign value
        self.assertEqual(foreign_readings(["blt"]), ["blt"])           # nothing to vary

    def test_items_put_regular_words_first_and_walk_the_frames_per_stratum(self):
        from scripts.prep.suite_family_items import (NONCE_FRAMES, REGULAR_WORDS, make_nonce_v2_items,
                                                     nonce_frame_position)
        self.assertEqual(len(set(NONCE_FRAMES)), 40)
        self.assertTrue(all(f.count("{}") == 1 for f in NONCE_FRAMES))
        pos = [nonce_frame_position(f) for f in NONCE_FRAMES]
        self.assertTrue(all(pos.count(k) >= 12 for k in ("early", "middle", "late")))
        w0 = REGULAR_WORDS[0][0]
        bank = [{"word": "zopzop", "canonical_ipa": "zɑpzɑp", "stratum": "repeat", "accepted_ipa": ["zɑpzɑp"]},
                {"word": "plimdop", "canonical_ipa": "plɪmdɑp", "stratum": "plain", "accepted_ipa": ["plɪmdɑp"]},
                {"word": "trankel", "canonical_ipa": "tɹæŋkəl", "stratum": "plain", "accepted_ipa": ["tɹæŋkəl"]}]
        items = make_nonce_v2_items(bank, [{"word": w0, "text": f"{w0.capitalize()} came first, as always."}])
        self.assertEqual([it["uttid"] for it in items], [f"uttid_{k}" for k in range(1, 5)])
        self.assertEqual([it["arm"] for it in items], ["regular", "pseudoword", "pseudoword", "pseudoword"])
        self.assertEqual([it.get("stratum") for it in items], [None, "plain", "plain", "repeat"])
        for it in items:
            a, b = it["span"]
            self.assertEqual(it["text"][a:b], it["word"])
            self.assertEqual(it["accepted_ipa"][0], it["canonical_ipa"])
        self.assertEqual(items[0]["word"], w0.capitalize())             # as written in its sentence
        self.assertEqual(items[1]["text"], NONCE_FRAMES[0].format("Plimdop"))
        self.assertEqual(items[2]["text"], NONCE_FRAMES[1].format("Trankel"))
        self.assertEqual(items[3]["text"], NONCE_FRAMES[0].format("Zopzop"))   # each stratum from the first frame
        self.assertIn("zoʊpzoʊp", items[3]["accepted_ipa"])
        self.assertEqual(items[0]["accepted_ipa"], [items[0]["canonical_ipa"]])

    def test_registered_set_follows_the_checked_assets(self):
        if not (REPO / "assets/freq/corpus_10pct_eval_vocab.tsv.gz").is_file() and not os.environ.get("ZTTS3_FREQ_TABLE"):
            self.skipTest("corpus frequency table not present in fresh checkout")
        from scripts.prep.suite_family_items import NONCE_STRATA, nonce_v2_rows
        bank, regular = nonce_v2_rows()
        if not bank:
            self.skipTest("assets/pseudoword/nonce_bank_v2_en.jsonl is not built")
        import scripts.prep.build_eval_sets as B
        self.assertEqual(B.family_n("pseudoword_v2", "en"), len(bank) + len(regular))
        self.assertTrue(all(r["check"] and r["stratum"] in NONCE_STRATA for r in bank))
        self.assertEqual(len({r["word"] for r in bank}), len(bank))
        items = B.bank_items("pseudoword_v2", "en", 0)
        self.assertEqual(len(items), len(bank) + len(regular))
        for it in items:
            a, b = it["span"]
            self.assertEqual(it["text"][a:b], it["word"])
            self.assertEqual(it["text"].count(it["word"]), 1)
        built = REPO / "data" / "pseudoword_v2_clean" / "en" / "provenance.json"
        if built.is_file():                                   # the built set is what the builder gives now
            prov = json.loads(built.read_text(encoding="utf-8"))["items"]
            self.assertEqual([(p["uttid"], p["text"], p["accepted_ipa"]) for p in prov],
                             [(it["uttid"], it["text"], it["accepted_ipa"]) for it in items])

    def test_word_gate_reader_follows_the_variant_in_force(self):
        from unittest import mock
        from scripts.prep import suite_family_items as F
        gate = {"date": "2026-12-12", "min_pairs": 20, "min_rate": 0.9, "variant": "all_pairs", "words": {
            "bow": {"pairs": 48, "graded": False, "graded_all_pairs": True,
                    "hears_gold_all_pairs": 1.0, "catches_wrong_all_pairs": 0.92},
            "upset": {"pairs": 48, "graded": True, "graded_all_pairs": False,
                      "hears_gold_all_pairs": 0.9, "catches_wrong_all_pairs": 0.5},
            "ravel": {"pairs": 0, "graded": False, "graded_all_pairs": False,
                      "hears_gold_all_pairs": None, "catches_wrong_all_pairs": None}}}
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "gate.json"
            with mock.patch.object(F, "HOMOGRAPH_WORD_GATE_PATH", f):
                self.assertEqual(F.homograph_word_gate(), {})                      # no file: nothing excluded
                f.write_text(json.dumps(gate), encoding="utf-8")
                got = F.homograph_word_gate()
                self.assertEqual(set(got), {"upset", "ravel"})
                self.assertIn("0.50", got["upset"])
                self.assertIn("no scored pair", got["ravel"])
                f.write_text(json.dumps({**gate, "variant": "as_written"}), encoding="utf-8")
                self.assertEqual(set(F.homograph_word_gate()), {"bow", "ravel"})

    def test_relabel_marks_gated_words_and_keeps_a_sentence_exclusion(self):
        from unittest import mock
        import scripts.prep.build_eval_sets as B
        items = [{"uttid": "a", "homograph": "bow", "wordid": "bow_x", "whd_sentence_id": "s1", "pair_id": "p1"},
                 {"uttid": "b", "homograph": "bow", "wordid": "bow_y", "whd_sentence_id": "s2", "pair_id": "p1"},
                 {"uttid": "c", "homograph": "read", "wordid": "read_x", "whd_sentence_id": "s3", "pair_id": "p2"},
                 {"uttid": "d", "homograph": "read", "wordid": "read_y", "whd_sentence_id": "s4", "pair_id": "p2"}]
        with mock.patch.object(B, "SENTENCE_DROPS", {"s1": "mentioned, not used"}), \
                mock.patch.object(B, "SENTENCE_FIXES", {}):
            out = B.relabel_homograph_items([dict(it) for it in items], {}, {"bow": "word gate: misheard"})
            plain = B.relabel_homograph_items([dict(it) for it in items], {})
        self.assertEqual([it.get("excluded") for it in out],
                         ["mentioned, not used", "word gate: misheard", None, None])
        self.assertEqual([it.get("excluded") for it in plain], ["mentioned, not used", None, None, None])
        self.assertTrue(all("pair_id" in it for it in out))


class SpanCeiling(unittest.TestCase):
    def test_payload_ceiling_is_clip_weighted_over_the_metric_groups(self):
        from scripts.results_doc import build_families as F
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ceiling.json"
            f.write_text(json.dumps({"sets": {"phoneseq_clean": {"groups": {
                "common": {"pass": 98.0, "clips": 100}, "mid": {"pass": 80.0, "clips": 100},
                "rare": {"pass": 90.0, "clips": 300}}}}}), encoding="utf-8")
            self.assertEqual(F.span_ceiling("phoneseq_clean", ("mid", "rare"), str(f)), 87.5)
            self.assertEqual(F.span_ceiling("phoneseq_clean", ("common",), str(f)), 98.0)
            self.assertIsNone(F.span_ceiling("phoneseq_clean", ("mid", "absent"), str(f)))
            self.assertIsNone(F.span_ceiling("other_clean", ("mid",), str(f)))
            self.assertIsNone(F.span_ceiling("phoneseq_clean", ("mid",), str(Path(d) / "none.json")))


class Medial(unittest.TestCase):
    def test_medial_needs_a_word_on_each_side(self):
        t = "They read the letter twice."
        self.assertTrue(medial(t, [5, 9]))
        self.assertFalse(medial("Read the letter twice.", [0, 4]))
        self.assertFalse(medial("The letter was read.", [15, 19]))


if __name__ == "__main__":
    unittest.main()


class ContextLexicon(unittest.TestCase):
    """Context words read from a dictionary (utils.pron_span, 2026-12-14)."""

    def _write(self, d, weak):
        p = Path(d) / "lex.json"
        p.write_text(json.dumps({"weak_forms_on": weak, "weak_forms": {"at": "ət"},
                                 "entries": {"at": "æt", "coat": "koʊt"}}), encoding="utf-8")
        return str(p)

    def test_weak_forms_switch_and_tag(self):
        from utils import pron_span as P
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, False)
            self.assertEqual(P.context_lexicon(p)["at"], "æt")
            strong = P.context_tag(p)
            P._CTX_CACHE.clear()
            p = self._write(d, True)
            self.assertEqual(P.context_lexicon(p)["at"], "ət")
            self.assertTrue(strong.startswith("ctx=") and strong != P.context_tag(p))
            P._CTX_CACHE.clear()

    def test_no_file_means_model_only(self):
        import os
        from unittest import mock
        from utils import pron_span as P
        with mock.patch.dict(os.environ, {"ZTTS3_CONTEXT_LEXICON": "none"}):
            self.assertIsNone(P.context_lexicon_path())
            self.assertEqual(P.context_tag(), "")

    def test_seed_replaces_the_cache_and_the_target_keeps_its_reading(self):
        if not (REPO / "vendor/phoneticxeus/ipa_vocab.json").is_file():
            self.skipTest("vendor/phoneticxeus/ipa_vocab.json not fetched")
        from utils import pron_span as P
        from utils.pron import IpaTokenizer, build_canonical, load_vocab

        class G2P:                                   # a model that spells "at" out, as CharsiuG2P does
            def __init__(self):
                self.cache = {}

            def __call__(self, words, code):
                return [self.cache.get((code, w), {"at": "eɪtieɪt", "left": "lɛft"}.get(w, "")) for w in words]

        class Sc:
            code = "eng-us"
            g2p = G2P()

        sc, tok = Sc(), IpaTokenizer(load_vocab())
        text, span = "I left my coat at Banzal and went home.", (21, 27)
        before = build_canonical(text, sc.g2p, sc.code, tok, span, "bænzəl")
        P.seed_context(sc, {"at": "æt", "coat": "koʊt"})
        after = build_canonical(text, sc.g2p, sc.code, tok, span, "bænzəl")
        self.assertEqual(len(before.labels) - len(after.labels),          # at spelled out -> æt; coat unread -> koʊt
                         len(tok("eɪtieɪt")) - len(tok("æt")) - len(tok("koʊt")))
        self.assertFalse(after.wild[-1] and before.wild == after.wild)
        ids = [after.labels[i] for i in after.span_idx]
        self.assertEqual(ids, tok("bænzəl"))
        P.seed_context(sc, None)
        self.assertEqual(sc.g2p.cache, {})
