"""Plain-phoneme folding (utils.phone_fold) and the pseudoword/phoneseq scorers' CPU regrade (--refold)."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.phone_fold import PHONE_FOLD_TAG, apply_fold, fold_per, fold_phones  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "score" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FoldTest(unittest.TestCase):
    def test_diacritics_dropped(self):
        # aspiration + nasalization (qual-itembank: print -> pʰɹɪ̃nt, strict PER 0.40)
        self.assertEqual(fold_per("pʰɹɪ̃nt", "pɹɪnt"), 0.0)
        self.assertEqual(fold_phones("l̴ɛ̃mː"), ["l", "ɛ", "m"])
        self.assertEqual(fold_phones("ɫn̩"), ["l", "n"])

    def test_affricates_one_phoneme(self):
        for dec in ("bɹɪdʒd", "bɹɪd͡ʒd", "bɹɪʤd"):
            self.assertEqual(fold_phones(dec), ["b", "ɹ", "ɪ", "dʒ", "d"], dec)
        self.assertEqual(fold_per("flɪ̃ntʃ", "flɪnt͡ʃ"), 0.0)
        self.assertEqual(fold_phones("t͡ʃʰɪp"), ["tʃ", "ɪ", "p"])
        # other tie-bar pairs are English clusters
        self.assertEqual(fold_phones("t͡sunɑmi")[:2], ["t", "s"])

    def test_broad_equivalences(self):
        self.assertEqual(fold_phones("ɡrʌnt"), ["g", "ɹ", "ʌ", "n", "t"])
        self.assertEqual(fold_phones("wɜ˞d"), fold_phones("wə˞d"))
        self.assertEqual(fold_phones("wɝd"), ["w", "ɚ", "d"])
        self.assertNotEqual(fold_phones("bʌɾɚ"), fold_phones("bʌɹɚ"))  # flap is a /t d/ allophone

    def test_diphthongs_one_phoneme(self):
        self.assertEqual(fold_phones("floʊkəm"), ["f", "l", "oʊ", "k", "ə", "m"])
        self.assertEqual(fold_phones("moltɛl")[1], "oʊ")
        self.assertEqual(fold_phones("meɪsən"), fold_phones("mesən"))
        self.assertAlmostEqual(fold_per("floʊkəm", "flɑkəm"), 1 / 6)

    def test_initial_lenis_decode_only(self):
        # English initial /b d ɡ/ are voiceless unaspirated; the recognizer writes p t k
        self.assertEqual(fold_per("pæskɪt", "bæskɪt"), 0.0)
        self.assertEqual(fold_per("tʃʌdʒd", "d͡ʒʌd͡ʒd"), 0.0)
        self.assertEqual(fold_per("kʰæp", "kæp"), 0.0)
        # an unaspirated initial is the lenis stop, so it no longer matches a gold /p/
        self.assertGreater(fold_per("pæt", "pæt"), 0.0)
        # voicing elsewhere is still an error
        self.assertGreater(fold_per("bæskɪd", "bæskɪt"), 0.0)

    def test_real_errors_survive(self):
        self.assertGreater(fold_per("vɪsk", "vɪskɪk"), 0.25)  # dropped syllable
        self.assertGreater(fold_per("kʰɑv", "kɑɹvd"), 0.25)  # dropped /ɹ/ and /d/
        self.assertEqual(fold_per("", "kæt"), 1.0)
        self.assertEqual(fold_per("kæt", ""), 1.0)

    def test_apply_fold_keeps_strict_once(self):
        m = {"span_per": 0.4, "decoded_ipa": "pʰɹɪ̃nt", "target_ipa": "pɹɪnt"}
        apply_fold(m)
        self.assertEqual((m["span_per"], m["span_per_strict"]), (0.0, 0.4))
        apply_fold(m)
        self.assertEqual(m["span_per_strict"], 0.4)


class RefoldScorerTest(unittest.TestCase):
    @staticmethod
    def _ctx_tag():
        from utils.pron_span import context_tag
        t = context_tag()
        return f' {t}' if t else ''
    """The folding refold, with the far-neighbour rule off (its own tests: tests/test_pron_sets_tools.py)."""

    def setUp(self):
        p = mock.patch("utils.pron_span.far_min", lambda *a, **k: None)   # the scorers bind it when loaded
        p.start()
        self.addCleanup(p.stop)

    def _leaf(self, tmp, fam, items, evid):
        data, dec = Path(tmp, "data"), Path(tmp, "dec")
        data.mkdir()
        (dec / "wavs").mkdir(parents=True)
        (data / "provenance.json").write_text(json.dumps({"items": items}))
        (dec / f"{fam}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evid))
        (dec / f"{fam}.txt").write_text(
            f"avg 0\n#CONFIG: config=config_en.json max_per=0.25 recognizer=pxeus span_metrics=v2{self._ctx_tag()}\n")
        return data, dec

    def _base(self, uttid, dec, tgt, per, flagged=False):
        return {"uttid": uttid, "ok": False, "span_per": per, "pn_maxlogit": 1.0, "logit_margin": 1.0,
                "flagged": flagged, "n_phones": 5, "k_flagged": 0, "decoded_ipa": dec, "target_ipa": tgt}

    def test_pseudoword_refold(self):
        mod = _load("score_pseudoword")
        evid = [
            {**self._base("u1", "pʰɹɪ̃nt", "pɹɪnt", 0.4), "arm": "regular", "word": "print", "freq_band": "x"},
            {**self._base("u2", "vɪsk", "vɪskɪk", 0.3333), "arm": "pseudoword", "word": "viskik", "freq_band": None},
            {**self._base("u3", "kɹɪsp", "kɹɪsp", 0.0, flagged=True), "arm": "regular", "word": "crisp",
             "freq_band": "x"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            data, dec = self._leaf(tmp, "pseudoword", [{}] * 4, evid)
            with mock.patch.object(sys, "argv", ["x", "--data", str(data), "--decode", str(dec), "--refold"]):
                self.assertEqual(mod.main(), 0)
            rows = [json.loads(ln) for ln in (dec / "pseudoword.jsonl").read_text().splitlines()]
            txt = (dec / "pseudoword.txt").read_text()
        self.assertEqual([r["ok"] for r in rows], [True, False, False])
        self.assertEqual(rows[0]["span_per_strict"], 0.4)
        self.assertEqual(rows[0]["phone_fold"], 1)
        self.assertIn("#N_EXPECTED: 4", txt)
        self.assertIn("#ARM: regular acc=0.5000", txt)
        self.assertIn(f"recognizer=pxeus span_metrics=v2 {PHONE_FOLD_TAG}", txt)

    def test_refold_picks_the_closest_accepted_reading(self):
        """An item that accepts several readings passes on any of them: the refold folds every stored
        reading again and keeps the passing one; a leaf scored before the set had accepted readings
        is refused (it has no evidence for them)."""
        mod = _load("score_pseudoword")
        gold = {**self._base("u1", "spoʊkəl", "spɑkɑl", 0.3333), "reading": "spɑkɑl"}
        alt = {**self._base("u1", "spoʊkəl", "spoʊkəl", 0.0), "reading": "spoʊkəl"}
        flagged = {**self._base("u2", "flɑkəm", "floʊkəm", 0.1667, flagged=True), "reading": "floʊkəm"}
        clean = {**self._base("u2", "flɑkəm", "flɑkəm", 0.0), "reading": "flɑkəm"}
        evid = [{**gold, "alts": [gold, alt], "arm": "pseudoword", "word": "spokol", "freq_band": None},
                {**flagged, "alts": [flagged, clean], "arm": "pseudoword", "word": "flokum", "freq_band": None}]
        items = [{"uttid": "u1", "accepted_ipa": ["spɑkɑl", "spoʊkəl"]},
                 {"uttid": "u2", "accepted_ipa": ["floʊkəm", "flɑkəm"]}]
        from utils.pron_span import accepted_tag
        tag = accepted_tag(items)
        self.assertRegex(tag, r"^accepted=[0-9a-f]{8}$")
        self.assertEqual(accepted_tag([{"uttid": "u1", "accepted_ipa": ["a"]}, {"uttid": "u2"}]), "")
        with tempfile.TemporaryDirectory() as tmp:
            data, dec = self._leaf(tmp, "pseudoword", items, evid)
            argv = ["x", "--data", str(data), "--decode", str(dec), "--refold"]
            with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
                mod.main()                                   # scored before the accepted readings
            txt = dec / "pseudoword.txt"
            txt.write_text(txt.read_text().rstrip("\n") + f" {tag}\n")
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(mod.main(), 0)
            rows = [json.loads(ln) for ln in (dec / "pseudoword.jsonl").read_text().splitlines()]
            out = txt.read_text()
        self.assertEqual([(r["ok"], r["reading"]) for r in rows], [(True, "spoʊkəl"), (True, "flɑkəm")])
        self.assertEqual(len(rows[0]["alts"]), 2)
        self.assertIn(tag, out.rsplit("#CONFIG:", 1)[-1])

    def test_phoneseq_refold(self):
        mod = _load("score_phoneseq")
        evid = [
            {**self._base("u1", "pɹɪdʒd", "bɹɪd͡ʒd", 0.6), "tier": "mid", "cluster": "d͡ʒd", "word": "bridged"},
            {**self._base("u2", "ʃmaʊz", "ʃmɔlts", 0.6667), "tier": "rare", "cluster": "lts", "word": "schmaltz"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            data, dec = self._leaf(tmp, "phoneseq", [{}] * 2, evid)
            with mock.patch.object(sys, "argv", ["x", "--data", str(data), "--decode", str(dec), "--refold"]):
                self.assertEqual(mod.main(), 0)
            rows = [json.loads(ln) for ln in (dec / "phoneseq.jsonl").read_text().splitlines()]
            txt = (dec / "phoneseq.txt").read_text()
        self.assertEqual([r["ok"] for r in rows], [True, False])
        self.assertIn("#TIER: mid acc=1.0000", txt)
        self.assertIn("#TIER: rare acc=0.0000", txt)
        self.assertIn(PHONE_FOLD_TAG, txt)


if __name__ == "__main__":
    unittest.main()
