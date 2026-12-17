"""Tests for the condition-axis scorers.

Two things are worth testing here and the rest is not:

* the **entity matcher's real decisions** -- the canonicalization, the NATO
  letters, a near-miss that must FAIL, and a formatting variant that must PASS.
  A matcher that is merely "reasonable" is useless; what matters is exactly
  where it draws the line;
* the **report's per-item rules** -- a failed generation counts as wrong and
  shows in `fail %`, a homograph pair is right only when both readings are, an
  unmeasured cell prints as `-`, and a condition effect is a paired Δ with a CI.
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.entity_match import gold_forms, matches, money_value  # noqa: E402
from utils.benchmark import BENCHMARK_VERSION  # noqa: E402
from utils.mect_embedder import embedder_id  # noqa: E402


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


build_conditions = _load("build_conditions",
                         "scripts/results_doc/build_conditions.py")
score_entity_match = _load("score_entity_match", "scripts/score/score_entity_match.py")
score_gop = _load("score_gop", "scripts/score/score_gop.py")


class TestEntityMatcher(unittest.TestCase):
    def test_spoken_digits_canonicalize_to_the_gold_string(self):
        self.assertTrue(matches(
            "4155551212",
            "the callback number is four one five five five five one two one two "
            "thank you", "telephone"))

    def test_gold_is_the_canonical_form_not_the_literal(self):
        self.assertEqual(gold_forms("4155551212"), {"4155551212"})

    def test_nato_letters_are_the_letters_they_name(self):
        self.assertTrue(matches(
            "BQ7781",
            "your confirmation number is bravo quebec seven seven eight one "
            "please hold", "characters"))

    def test_letter_names_are_the_letters_they_name(self):
        # An ASR that writes the spoken letter name instead of the bare letter
        # ("bee" for B) is not a model error.
        self.assertTrue(matches("BQ7781",
                                "code bee cue seven seven eight one", "characters"))

    def test_near_miss_in_the_last_digit_fails(self):
        # The single interesting negative: everything matches except one digit.
        self.assertFalse(matches(
            "BQ7781",
            "your confirmation number is bravo quebec seven seven eight two "
            "please hold", "characters"))

    def test_near_miss_in_a_letter_fails(self):
        self.assertFalse(matches("BQ7781",
                                 "code bravo kilo seven seven eight one",
                                 "characters"))

    def test_oh_is_accepted_as_zero(self):
        # "oh" for 0 in a spelled code is a correct reading, not a misread;
        # the canonicalizer emits both and either may match.
        self.assertTrue(matches("A0B9", "the part code is alpha oh bravo nine",
                                "characters"))
        self.assertTrue(matches("A0B9", "the part code is alpha zero bravo nine",
                                "characters"))

    def test_money_formatting_variant_passes(self):
        # Written with a thousands separator: same amount, different string.
        self.assertTrue(matches("$4567.89", "your balance is $4,567.89 as of today",
                                "money"))

    def test_money_read_aloud_passes_by_value(self):
        # The spoken reading canonicalizes to a different digit string; money is
        # a quantity, so it is compared as one.
        self.assertTrue(matches(
            "$4567.89",
            "your balance is four thousand five hundred sixty seven dollars and "
            "eighty nine cents as of today", "money"))

    def test_wrong_amount_fails(self):
        self.assertFalse(matches(
            "$4567.89",
            "your balance is four thousand five hundred sixty six dollars and "
            "eighty nine cents as of today", "money"))

    def test_money_value_reads_both_notations(self):
        self.assertEqual(money_value("$4,567.89"), (4567, 89))
        self.assertEqual(
            money_value("four thousand five hundred sixty seven dollars and "
                        "eighty nine cents"), (4567, 89))
        self.assertIsNone(money_value("no amount here"))

    def test_money_reads_the_asr_spelling_of_an_amount(self):
        # Real ZONOS2/Kokoro transcripts that the matcher used to fail: the ASR
        # hyphenates compound numbers ("eighty-seven") and the reader puts
        # "and" inside the amount. Both read $1287.45 correctly.
        for hyp in ("Your balance is one thousand two hundred and eighty-seven "
                    "dollars forty-five cents.",
                    "Your balance is one thousand two hundred eighty-seven dollars "
                    "and forty-five cents."):
            self.assertEqual(money_value(hyp), (1287, 45), hyp)
            self.assertTrue(matches("$1287.45", hyp, "money"), hyp)
        self.assertEqual(money_value("It costs forty-five dollars and ten cents."),
                         (45, 10))
        self.assertEqual(money_value("Your balance is 1,287 dollars and 45 cents."),
                         (1287, 45))

    def test_money_still_fails_a_wrong_or_missing_part(self):
        # The fix reads the amount; it must not make a wrong amount pass.
        base = "Your balance is one thousand two hundred and {} dollars {}."
        self.assertFalse(matches("$1287.45", base.format("eighty-seven", "forty-four cents"), "money"))
        self.assertFalse(matches("$1287.45", base.format("seventy-eight", "forty-five cents"), "money"))
        self.assertFalse(matches("$1287.45", base.format("eighty-seven", ""), "money"))

    def test_money_ignores_carrier_words_before_the_amount(self):
        # Only the number run that ends at "dollars" is the amount: a number in
        # the carrier ("the 2 items") must not be glued onto it.
        self.assertEqual(money_value("For the 2 items you owe fifty dollars and five cents."),
                         (50, 5))

    def test_symbol_entity_falls_back_to_its_digits(self):
        # "$4567.89" has no `characters` canonical form; without the fallback the
        # gold set would be empty and every money item would score 0.
        self.assertEqual(gold_forms("$4567.89"), {"456789"})

    def test_unscoreable_sentinel_never_matches(self):
        # run_wer.py imputes untranscribable audio; it must grade 0, not crash.
        self.assertFalse(matches("BQ7781", "<UNSCOREABLE:APITimeoutError>",
                                 "characters"))

    def test_entity_formats_the_real_set_actually_contains(self):
        # The shapes scripts/prep/build_eval_sets.py emits for data/entity_*/en:
        # a parenthesized/hyphenated phone number and a mixed alphanumeric code,
        # each graded against the spoken reading an ASR produces.
        self.assertTrue(matches(
            "(835) 303-5258",
            "you can reach us at eight three five three zero three five two "
            "five eight", "telephone"))
        self.assertTrue(matches(
            "D02N2CBD",
            "the booking reference is delta zero two november two charlie "
            "bravo delta", "characters"))
        self.assertTrue(matches(
            "D02N2CBD",
            "the booking reference is dee oh two en two see bee dee",
            "characters"))
        self.assertFalse(matches(
            "D02N2CBD",
            "the booking reference is delta zero two november two charlie "
            "bravo echo", "characters"))


class TestEntityScorerOutput(unittest.TestCase):
    """The file `scripts/score/score_entity_match.py` writes is read by the same resume
    gates as `spk_simi_scores.txt`, so its footer shape is a contract."""

    def test_render_matches_the_scorer_footer_convention(self):
        rows = [("u1", True, "hyp one", "digits"),
                ("u2", False, "hyp two", "digits"),
                ("u3", True, "hyp three", "money")]
        out = score_entity_match.render(rows, n_expected=4).splitlines()
        self.assertEqual(out[0], "u1 1 hyp one")
        self.assertEqual(out[1], "u2 0 hyp two")
        self.assertEqual(out[3], "avg 0.6667")
        self.assertEqual(out[4], "#N_SCORED: 3")
        self.assertEqual(out[5], "#N_EXPECTED: 4")
        self.assertIn("#CATEGORY: digits 0.5000 1/2", out)
        self.assertIn("#CATEGORY: money 1.0000 1/1", out)

    def test_items_without_a_transcript_are_not_counted_as_scored(self):
        items = [("u1", "text one", "4155551212", "telephone"),
                 ("u2", "text two", "BQ7781", "characters")]
        rows = score_entity_match.grade(
            items, {"u1": "the number is four one five five five five one two one two"})
        self.assertEqual([r[0] for r in rows], ["u1"])
        self.assertIn("#N_SCORED: 1", score_entity_match.render(rows, len(items)))
        self.assertIn("#N_EXPECTED: 2", score_entity_match.render(rows, len(items)))


ROSTER = {"version": 1, "systems": [
    {"name": "sysA", "clone": True, "deterministic": False, "langs": ["en", "zh"]},
    {"name": "sysP", "clone": False, "deterministic": True, "langs": ["en"]}],
    "normalizer_pairs": []}


class TestConditionTable(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="ztts_cond_"))
        self.addCleanup(shutil.rmtree, self.root, True)

    def _set(self, set_name, lang, uids, items=None):
        d = self.root / "data" / set_name / lang
        d.mkdir(parents=True, exist_ok=True)
        (d / "text").write_text("".join(f"{u} text of {u}\n" for u in uids))
        (d / "provenance.json").write_text(json.dumps(
            {"items": items or [{"uttid": u} for u in uids]}))
        return d

    def _leaf(self, system, set_name, lang, wavs, draw=1):
        base = self.root / "results"
        if draw > 1:
            base = base / "_draws" / f"run{draw}"
        leaf = base / system / set_name / lang
        (leaf / "wavs").mkdir(parents=True, exist_ok=True)
        for u in wavs:
            (leaf / "wavs" / f"{u}.wav").write_bytes(b"")
        return leaf

    def _report(self, families):
        return build_conditions.Report(str(self.root / "results"), str(self.root / "data"),
                                       roster=ROSTER, families=families)

    @staticmethod
    def _row(body, heading, first_cell):
        section = body.split(heading, 1)[1].split("\n### ", 1)[0]
        for line in section.splitlines():
            if line.startswith(f"| {first_cell} |"):
                return [c.strip() for c in line.strip().strip("|").split("|")]
        raise AssertionError(f"no row {first_cell} under {heading}:\n{section}")

    def test_set_dir_parsing(self):
        self.assertEqual(build_conditions.parse_set_dir("entity_tel"),
                         ("entity", "tel"))
        self.assertEqual(build_conditions.parse_set_dir("emotion_short"),
                         ("emotion", "short"))
        self.assertIsNone(build_conditions.parse_set_dir("in-the-wild"))
        self.assertIsNone(build_conditions.parse_set_dir("entity_tel__tel5"))

    def test_nan_wer_is_unscored_not_a_number(self):
        leaf = self.root / "leaf"
        leaf.mkdir()
        (leaf / "wav_res_ref_text.wer").write_text(
            "WER: nan, WER_L50: nan, WER_CLIP: nan\nN_SCORED: 0\nN_EXPECTED: 4\n")
        self.assertIsNone(
            build_conditions.parse_wer_clip(leaf / "wav_res_ref_text.wer"))

    def test_crashed_mos_stub_is_unscored(self):
        p = self.root / "sota_mos_mean.txt"
        p.write_text("0.0\n")
        self.assertIsNone(build_conditions.parse_sota_mos(p))

    def test_new_family_set_dirs_parse(self):
        self.assertEqual(build_conditions.parse_set_dir("oration_gsm"),
                         ("oration", "gsm"))
        self.assertEqual(build_conditions.parse_set_dir("emotion_short"),
                         ("emotion", "short"))
        self.assertEqual(build_conditions.parse_set_dir("vbsent_room"),
                         ("vbsent", "room"))
        self.assertIsNone(build_conditions.parse_set_dir("homograph_opus"))

    def test_failure_rule_per_metric_kind(self):
        fails = {"u2": "missing"}
        self.assertEqual(build_conditions.apply_failures({"u1": 1, "u2": 1}, fails, "bin"),
                         {"u1": 1, "u2": 0})
        self.assertEqual(build_conditions.apply_failures({"u1": 3.0}, fails, "wer"),
                         {"u1": 3.0, "u2": 100.0})      # absent from the scorer: still counted
        self.assertEqual(build_conditions.apply_failures({"u1": 70.0, "u2": 10.0}, fails, "cont"),
                         {"u1": 70.0})                   # dropped from similarity / MOS
        self.assertEqual(build_conditions.apply_failures({"u2#0": 1, "u2#1": 1, "u1#0": 1},
                                                         fails, "bin"),
                         {"u2#0": 0, "u2#1": 0, "u1#0": 1})

    def test_clean_and_room_leaves_render_a_paired_delta_with_ci(self):
        uids = [f"vbsent_en_{i:04d}" for i in range(20)]
        for ref, base in (("clean", 60.0), ("room", 50.0)):
            self._set(f"vbsent_{ref}", "en", uids)
            leaf = self._leaf("sysA", f"vbsent_{ref}", "en", uids)
            (leaf / "spk_simi_scores.xrec.txt").write_text(
                "".join(f"{u} 0.00 {base + i % 5:.2f}\n" for i, u in enumerate(uids))
                + "avg 0.00 62.00\n")
        body = self._report(("vbsent",)).render()
        row = self._row(body, "### 1. Speaker identity\n", "`sysA`")
        head = self._row(body, "### 1. Speaker identity\n", "System")
        room = row[head.index("`room` Δ")]
        self.assertRegex(room, r"^-10\.0 \[-10\.0, -10\.0\]\*$")
        self.assertRegex(row[head.index("`clean`")], r"^62\.0 \[\d+\.\d, \d+\.\d\]$")
        self.assertEqual(row[head.index("`tel` Δ")], "-")   # not run: a dash, never 0
        self.assertNotIn("opus", body)

    def test_a_missing_wav_counts_as_wrong_and_shows_in_fail_pct(self):
        uids = [f"entityx_en_{i:04d}" for i in range(4)]
        self._set("entityx_clean", "en", uids)
        leaf = self._leaf("sysA", "entityx_clean", "en", uids[:3])
        (leaf / "entity_match.items.jsonl").write_text("".join(
            json.dumps({"uttid": u, "category": "digits", "ok": 1}) + "\n" for u in uids))
        body = self._report(("entityx",)).render()
        row = self._row(body, "### 4. `entityx`", "`sysA`")
        head = self._row(body, "### 4. `entityx`", "System")
        self.assertEqual(row[head.index("n")], "4")
        self.assertTrue(row[head.index("pass@1")].startswith("75.0 ["), row)
        self.assertEqual(row[head.index("fail %")], "25.0")

    def _homograph(self, draw2=None):
        uids = [f"homograph_en_{i:04d}" for i in range(6)]
        items = [{"uttid": u, "pair_id": f"homograph_en_p{i // 2:04d}"}
                 for i, u in enumerate(uids)]
        self._set("homograph_clean", "en", uids, items)
        grades = {0: "1", 1: "1", 2: "1", 3: "0", 4: "1", 5: "NA"}
        for draw, g in ((1, grades), (2, draw2)):
            if g is None:
                continue
            leaf = self._leaf("sysA", "homograph_clean", "en", uids, draw=draw)
            (leaf / "gop.txt").write_text(
                "".join(f"{uids[i]} {g[i]} exc a b\n" for i in range(6)) + "avg 0.8000\n")
        rep = self._report(("homograph",))
        body = rep.render()
        rec = [r for r in rep.records if r["table"].startswith("7.")]
        return body, rec[0]["stats"]

    def test_a_pair_with_one_wrong_item_is_wrong(self):
        body, st = self._homograph()
        self.assertEqual(st["n"], 2)                       # pairs p0 (right) and p1 (one wrong)
        self.assertEqual(st["pass_at_1"], 0.5)
        self.assertAlmostEqual(st["item_acc"], 0.8)        # 4 of the 5 gradable items
        self.assertIn("k=1 n=2: 50.0 [", body)

    def test_an_na_gop_row_drops_its_pair(self):
        # draw 2 makes p0's second item NA: p0 leaves too, only p1 is left
        _, st = self._homograph(draw2={0: "1", 1: "NA", 2: "1", 3: "1", 4: "1", 5: "1"})
        self.assertEqual((st["n"], st["k"]), (1, 2))
        self.assertEqual(st["pass_at_1"], 0.5)              # p1: wrong in draw 1, right in draw 2
        self.assertEqual((st["pass_at_k"], st["pass_all_k"]), (1.0, 0.0))

    def test_coverage_tells_missing_from_not_applicable(self):
        for lang in ("en", "zh"):
            self._set("vbsent_clean", lang, [f"vbsent_{lang}_0000"])
        self._set("names_clean", "en", ["names_en_0000"])
        leaf = self._leaf("sysA", "names_clean", "en", ["names_en_0000"])
        (leaf / "wav_res_ref_text.wer.raw").write_text(
            "x/names_en_0000.wav\t0.0\ta b\ta b\t0\t0\t0\n")
        body = self._report(("vbsent", "names")).render()
        cov = body.split("## Coverage", 1)[1].split("\n## ", 1)[0]
        self.assertIn("| `vbsent_clean/en` | missing | n/a |", cov)   # sysP: preset voice
        self.assertIn("| `vbsent_clean/zh` | missing | n/a |", cov)   # sysP: no zh
        self.assertIn("| `names_clean/en` | ✓ | missing |", cov)

    def test_emotionx_is_gated_on_recognized_prompts(self):
        uids = [f"emotionx_en_{i:04d}" for i in range(4)]
        for ref in ("clean", "gsm"):
            d = self._set(f"emotionx_{ref}", "en", uids)
            (d / "prompt_emotion.txt").write_text(
                "".join(f"{u} {int(i != 3)} sad sad acted 0.9\n" for i, u in enumerate(uids))
                + "avg 0.7500\n")
            leaf = self._leaf("sysA", f"emotionx_{ref}", "en", uids)
            (leaf / "emotion_scores.jsonl").write_text("".join(
                json.dumps({"uttid": u, "ref_emotion": "sad",
                            "hyp_emotion": "sad" if ref == "clean" or i else "happy"}) + "\n"
                for i, u in enumerate(uids)))
        body = self._report(("emotionx",)).render()
        head = self._row(body, "### 5. Emotion transfer\n", "System")
        row = self._row(body, "### 5. Emotion transfer\n", "`sysA`")
        self.assertEqual(row[head.index("gated n")], "3")
        self.assertTrue(row[head.index("`clean`")].startswith("100.0 ["))
        self.assertTrue(row[head.index("`gsm` Δ")].startswith("-33.3 ["), row)
        self.assertIn("Prompt ceiling (emotion2vec+ on the prompt itself, match %): "
                      "`clean` 75.0 · `tel` - · `gsm` 75.0", body)

    def test_nonverbal_leaf_renders_nvmos_wer_and_human_ceiling(self):
        leaf = self._leaf("drama3", "nonverbal_clean", "en", [])
        (leaf / "wav_res_ref_text.wer").write_text(
            "WER: 4.000, WER_L50: 4.000, WER_CLIP: 4.000\nN_SCORED: 4\nN_EXPECTED: 4\n")
        (leaf / "sota_mos_mean.txt").write_text("3.84\n")
        (leaf / "nvmos.txt").write_text(
            "nonverbal_en_0001 3.2500 3.2500 cough medial seamless 0\n"
            "avg 3.2500\n#MICRO: 3.2500\n#N_SCORED: 1\n")
        ceiling = self._set("nonverbal_clean", "en", ["nonverbal_en_0001"])
        (ceiling / "human_nvmos.txt").write_text("avg 3.9000\n#MICRO: 3.9000\n")
        body = self._report(("nonverbal",)).render()
        self.assertIn("| `drama3` | 3.25 · 4.00 · - · - · 3.84 |", body)
        self.assertIn("**NVMOS 0–5, macro over NV tags (higher better)**", body)
        self.assertIn("Human ceiling (NVMOS on the real recordings, 0–5): `clean` 3.90", body)

    def test_lock_refuses_twice_and_after_protocol_leaves_are_scored(self):
        lock = self.root / "lock.json"
        build_conditions.write_lock(str(self.root / "results"), str(self.root / "data"),
                                    lock_path=str(lock), roster=ROSTER)
        spec = json.loads(lock.read_text())["spec"]
        self.assertEqual((spec["mde_points"], spec["seed"]), (3.0, 20260717))
        with self.assertRaises(SystemExit):
            build_conditions.write_lock(str(self.root / "results"), str(self.root / "data"),
                                        lock_path=str(lock), roster=ROSTER)
        leaf = self._leaf("sysA", "nsw_clean", "de", [])
        (leaf / "wav_res_ref_text.wer").write_text("WER: 1.0, WER_L50: 1.0, WER_CLIP: 1.0\n")
        with self.assertRaises(SystemExit):
            build_conditions.write_lock(str(self.root / "results"), str(self.root / "data"),
                                        lock_path=str(self.root / "lock2.json"), roster=ROSTER)

    def test_cli_help_runs(self):
        out = subprocess.run(
            [sys.executable, str(REPO / "scripts/results_doc/build_conditions.py"),
             "--help"], capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(out.returncode, 0, out.stderr)
        for flag in ("--families", "--results", "--data", "--out", "--langs", "--systems",
                     "--json", "--write-lock"):
            self.assertIn(flag, out.stdout)


class TestCleanRefScript(unittest.TestCase):
    """The clean-ref rescore must delegate to the one embedder, and must refuse a
    set that has no clean reference rather than silently scoring nothing."""

    SCRIPT = REPO / "scripts/score/score_cleanref_sim.sh"

    def test_refuses_a_set_without_ref_wav_scp(self):
        tmp = Path(tempfile.mkdtemp(prefix="ztts_cleanref_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "data" / "en").mkdir(parents=True)
        (tmp / "dec" / "en" / "wavs").mkdir(parents=True)
        out = subprocess.run(
            ["bash", str(self.SCRIPT), "--data", str(tmp / "data" / "en"),
             "--decode", str(tmp / "dec" / "en")],
            capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(out.returncode, 1)
        self.assertIn("ref_wav.scp", out.stderr)

    def test_skips_an_already_scored_decode_dir(self):
        tmp = Path(tempfile.mkdtemp(prefix="ztts_cleanref_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        data, dec = tmp / "data" / "en", tmp / "dec" / "en"
        (data).mkdir(parents=True)
        (dec / "wavs").mkdir(parents=True)
        (data / "ref_wav.scp").write_text("u1 /nonexistent.wav\n")
        (dec / "spk_simi_scores.cleanref.txt").write_text(
            "u1 0.00 70.00\navg 0.00 70.00\n#N_SCORED: 1\n#N_EXPECTED: 1\n"
            f"#BENCHMARK_VERSION: {BENCHMARK_VERSION}\n#EMBEDDER: {embedder_id()}\n")
        out = subprocess.run(
            ["bash", str(self.SCRIPT), "--data", str(data), "--decode", str(dec)],
            capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("already scored", out.stdout)

    def test_rescores_a_decode_dir_scored_by_another_embedder(self):
        # A file from another embedder (no stamps) is not "already scored": the
        # script proceeds to rescore and, with no wavs, stops before any model loads.
        tmp = Path(tempfile.mkdtemp(prefix="ztts_cleanref_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        data, dec = tmp / "data" / "en", tmp / "dec" / "en"
        (data).mkdir(parents=True)
        (dec / "wavs").mkdir(parents=True)
        (data / "ref_wav.scp").write_text("u1 /nonexistent.wav\n")
        (dec / "spk_simi_scores.cleanref.txt").write_text(
            "u1 0.00 70.00\navg 0.00 70.00\n#N_SCORED: 1\n#N_EXPECTED: 1\n")
        out = subprocess.run(
            ["bash", str(self.SCRIPT), "--data", str(data), "--decode", str(dec)],
            capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(out.returncode, 1, out.stderr)
        self.assertNotIn("already scored", out.stdout)
        self.assertIn("no wavs", out.stderr)

    def test_delegates_to_eval_speaker_similarity(self):
        text = self.SCRIPT.read_text()
        self.assertIn("scripts/score/eval_speaker_similarity.py", text)
        self.assertIn("spk_simi_scores.cleanref.txt", text)


class TestGopScorerOutput(unittest.TestCase):
    CFG = "lambda=0.0 norm=1 flag_pct=0.01 calibration=c.json sha256=abc recognizer=r"

    def _row(self, uid, ok, instrument="ctc", pred="a_nou"):
        return {"uttid": uid, "ok": ok, "instrument": instrument, "pred": pred, "gold": "a_nou",
                "detail": "-", "pos": "noun"}

    def test_homograph_na_rows_are_excluded_from_avg_and_scored(self):
        rows = [self._row("u1", True), self._row("u2", False, pred="a_vrb"),
                self._row("u3", None, "na", "-"), self._row("u4", True)]
        body = score_gop.render_homograph(rows, 4, "ctc", self.CFG)
        lines = body.splitlines()
        self.assertIn("u3 NA na - a_nou -", lines)
        self.assertIn("avg 0.6667", lines)                 # 2 of the 3 scoreable, NA not a miss
        self.assertIn("#N_SCORED: 3", lines)
        self.assertIn("#N_EXPECTED: 4", lines)
        self.assertIn("#N_UNSCOREABLE: 1", lines)
        self.assertIn("#INSTRUMENT: exc 0 ctc 3 na 1", lines)


if __name__ == "__main__":
    unittest.main()
