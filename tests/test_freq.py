"""Unit tests for utils/freq.py (tokenizer parity, alignment, frontier fits, tail mass) and the
language-code helpers of the internal extractor `scripts/prep/extract_corpus_freq.py`
(gitignored: those tests skip in a public clone)."""
import gzip
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.plots.tufte_common import ref_token_count  # noqa: E402
from utils.freq import (  # noqa: E402
    CORPUS_BANDS,
    accumulate_utterances,
    align_ref_tokens,
    frequency_order_violations,
    load_freq_table,
    prepare_tokens_fast,
    summarize_binned_axis,
)
from utils.text_norm import prepare, process_one  # noqa: E402

HAS_EXTRACTOR = importlib.util.find_spec("scripts.prep.extract_corpus_10pct_freq") is not None


class TokenizerAndAlignmentTest(unittest.TestCase):
    def test_prepare_tokens_fast_matches_canonical_prepare(self):
        cases = [
            ("en", "Don't stop! 2026 is 1,000x [laugh] better — isn't it?"),
            ("zh", "臺灣的2026年「測試」abc，真好！"),
            ("ja", "えーじぇんと＜ぺんぎんマン＞…？123円"),
            ("ar", "مَرْحَباً بِكُمْ فِي الْعَالَمِ إِنَّهُ جَمِيلٌ"),
            ("fa", "آن‌ها کتاب‌هایشان را خواندند"),
            ("he", "שָׁלוֹם עוֹלָם ךםןףץ"),
            ("sr", "Љубав њих џеп"),
        ]
        for lang, text in cases:
            self.assertEqual(prepare_tokens_fast(text, lang), prepare(text, lang).split(), lang)

    def test_align_ref_tokens_matches_wer_edit_counts(self):
        pairs = [
            ("en", "Sharks do exist however they rarely attack humans",
             "Sharks exist however they rarely eat humans now"),
            ("zh", "今天天气非常好我们去公园散步", "今天天气很好我们去公园跑步了"),
            ("ja", "新しいプロジェクトを進める必要がある", "新しい計画を進める必要がある"),
            ("ar", "مرحبا بكم في العالم", "مرحبا في العالم الكبير"),
        ]
        for lang, ref, hyp in pairs:
            toks, n_ins = align_ref_tokens(ref, hyp, lang)
            _, _, _wer, sub_f, del_f, ins_f = process_one(hyp, ref, lang)
            n = ref_token_count(ref, lang)
            expected_edits = round(sub_f * n) + round(del_f * n) + round(ins_f * n)
            got_edits = sum(not hit for _, hit in toks) + n_ins
            self.assertEqual(len(toks), n, lang)
            self.assertEqual(got_edits, expected_edits, lang)

    @unittest.skipUnless(HAS_EXTRACTOR, "internal extractor scripts/prep/extract_corpus_freq.py "
                                        "is not shipped")
    def test_lang_aliases_and_script_guess(self):
        from scripts.prep.extract_corpus_10pct_freq import normalize_lang_code, script_guess_lang
        self.assertEqual(normalize_lang_code("no"), "nb")
        self.assertEqual(normalize_lang_code("tl"), "fil")
        self.assertEqual(normalize_lang_code("iw"), "he")
        self.assertEqual(normalize_lang_code("zh-TW"), "zh")
        self.assertEqual(normalize_lang_code("und"), None)
        self.assertEqual(script_guess_lang("これは日本語です"), "ja")
        self.assertEqual(script_guess_lang("这是中文测试"), "zh")
        self.assertEqual(script_guess_lang("안녕하세요"), "ko")


class FrequencyMetricsTest(unittest.TestCase):
    def test_logistic_f50_recovery_and_censoring(self):
        # Synthetic logistic curve with true x50 = -5.5, slope = 2.0 across 7 seen bands
        xs = np.array([-7.5, -6.5, -5.5, -4.5, -3.5, -2.5, -1.5])
        true_p = 1.0 / (1.0 + np.exp(-2.0 * (xs - (-5.5))))
        n_utts = 200
        u_tot = np.zeros((n_utts, len(CORPUS_BANDS)), dtype=np.int32)
        u_hits = np.zeros((n_utts, len(CORPUS_BANDS)), dtype=np.int32)
        u_xsum = np.zeros((n_utts, len(CORPUS_BANDS)), dtype=np.float64)
        for b_idx, (x, p) in enumerate(zip(xs, true_p), start=1):
            u_tot[:, b_idx] = 1000
            u_hits[:, b_idx] = round(1000 * p)
            u_xsum[:, b_idx] = 1000 * x
        out = summarize_binned_axis(u_hits, u_tot, u_xsum, CORPUS_BANDS, boot=200, fit_boot=100)
        self.assertIsNotNone(out["x50"])
        self.assertAlmostEqual(out["x50"]["log10"], -5.5, delta=0.15)
        self.assertIsNone(out["x50"]["censored"])
        self.assertEqual(out["order_viol"]["pair_viol_rate"], 0.0)
        self.assertAlmostEqual(out["order_viol"]["kendall_tau"], 1.0, places=3)

        # Censoring check: accuracy 90% even in rarest band -> censored == "below"
        u_hits_hi = (u_tot * 9) // 10
        u_hits_hi[:, 0] = 0
        out_hi = summarize_binned_axis(u_hits_hi, u_tot, u_xsum, CORPUS_BANDS, boot=100, fit_boot=50)
        self.assertEqual(out_hi["x50"]["censored"], "below")

    def test_tail_mass_and_table_loading_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "freq.tsv.gz")
            with gzip.open(p, "wt", encoding="utf-8") as fh:
                fh.write("lang\ttoken\tcount_sub10\tdoc_count_sub10\tfreq_sub10\test_full_count\tfreq_full\n")
                fh.write("en\tthe\t1000000\t500000\t5e-2\t10000000\t5e-2\n")
                fh.write("en\tquixotic\t3\t3\t1.5e-7\t30\t1.5e-7\n")
            with open(os.path.join(tmp, "freq.meta.json"), "w", encoding="utf-8") as fh:
                json.dump({"source": "unit_test", "langs": {"en": {"total_tokens_sub10": 20_000_000}}}, fh)
            tbl = load_freq_table(p)
            self.assertTrue(tbl.has_lang("en"))
            self.assertEqual(tbl.lookup("en", "the")[2], 1000000.0)
            self.assertEqual(tbl.lookup("en", "never_seen")[2], 0.0)

            rows = [
                ([("the", True), ("quixotic", False), ("never_seen", False)], "en"),
                ([("the", True), ("the", True), ("quixotic", False)], "en"),
            ] * 10
            res = accumulate_utterances(rows, tbl, boot=100)
            self.assertEqual(res["n_tokens"], 60)
            self.assertEqual(res["n_errors"], 30)
            # All 30 errors are in unseen (10) + rare <1e-6 (20) -> 100% rare error share
            self.assertAlmostEqual(res["tail_mass"]["err_share_rare"], 100.0, places=2)
            self.assertAlmostEqual(res["tail_mass"]["err_share_unseen"], 33.33, places=1)
            self.assertAlmostEqual(res["tail_mass"]["rare_err_pp"], 50.0, places=2)

    def test_order_violation_detects_inversion(self):
        bands = [
            {"band": "a", "acc": 90.0, "ci": [88.0, 92.0], "n_tok": 100},
            {"band": "b", "acc": 50.0, "ci": [45.0, 55.0], "n_tok": 100},
            {"band": "c", "acc": 95.0, "ci": [93.0, 97.0], "n_tok": 100},
        ]
        ov = frequency_order_violations(bands, min_n=10)
        # Pairs: (a,b) inverted & CI-disjoint, (a,c) ok, (b,c) ok -> 1/3 = 33.33%
        self.assertAlmostEqual(ov["pair_viol_rate"], 33.33, places=1)
        self.assertAlmostEqual(ov["sig_viol_rate"], 33.33, places=1)


if __name__ == "__main__":
    unittest.main()
