"""Tests for the entity-family instrument: what it must accept, what it must not,
and the statistics read off it.

Worth pinning here, and nothing else:

* **the matcher's new decisions** (v2: date and address read as spoken numbers) --
  a reading that is correct must pass in every way an ASR writes it, and a reading
  that differs from the gold in ONE component (month, day, year, street number,
  street name) must still fail. A matcher that only gets looser is wrong;
* **the ceiling's premise** -- the spelled-out text of every item must itself pass
  the matcher, or the "ceiling" would be measuring the matcher;
* **the statistics** -- an interval that leaves [0, 1], a kappa that calls two
  constant graders "perfect agreement", or a bootstrap that resamples draws instead
  of items would each publish a confident number that is wrong.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.entity_items import CATEGORIES, make_items, spell_out  # noqa: E402
from utils.entity_carriers import (check_carrier, corrupt, draw_entity,  # noqa: E402
                                   draw_written)
from utils.entity_match import char_errors, edit_rate, matches, number_runs  # noqa: E402
from utils.entity_stats import (agreement, bootstrap_pass_metrics, edit_distance,  # noqa: E402
                                pass_metrics, substring_alignment_errors,
                                substring_edit_distance, wilson_interval)


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


score_entity_match = _load("score_entity_match", "scripts/score/score_entity_match.py")
build_entity = _load("build_entity", "scripts/results_doc/build_entity.py")
build_entity_ceiling = _load("build_entity_ceiling", "scripts/prep/build_entity_ceiling.py")


class TestSeparatorsAndLetters(unittest.TestCase):
    def test_a_spoken_separator_reads_like_the_written_one(self):
        # matcher v3: the written gold drops "-", so the spoken one must go too
        for hyp in ("C A T two five six three seven seven four four five eight dash A",
                    "CAT two five six three seven seven four four five eight stroke A",
                    "CAT2563774458-A"):
            with self.subTest(hyp=hyp):
                self.assertTrue(matches("CAT2563774458-A", hyp, "characters"))

    def test_a_wrong_symbol_next_to_a_separator_still_fails(self):
        self.assertFalse(matches("CAT2563774458-A",
                                 "C A T two five six three seven seven four four five eight dash B",
                                 "characters"))

    def test_alignment_charges_substitutions_and_deletions_not_insertions(self):
        self.assertEqual(substring_alignment_errors("BQ7781", "CODEISBQ7782"),
                         (1, [False] * 5 + [True]))
        self.assertEqual(substring_alignment_errors("BQ7781", "CODEISBQ781"),
                         (1, [False, False, True, False, False, False]))
        self.assertEqual(substring_alignment_errors("BQ7781", "CODEISBQ77X81"),
                         (1, [False] * 6))

    def test_char_errors_name_the_misheard_letter(self):
        gold, errs = char_errors("CBPN82", "Please quote CVPN eighty two when you call.",
                                 "characters")
        self.assertEqual([c for c, e in zip(gold, errs) if e], ["B"])

    def test_char_errors_are_clean_exactly_when_matched(self):
        gold, errs = char_errors("BQ7781", "your code is bravo quebec seven seven eight one",
                                 "characters")
        self.assertEqual((gold, errs), ("BQ7781", [False] * 6))


class TestSnucSelection(unittest.TestCase):
    HEADER = ("id,participantId,age,gender,accent_region,number_type,prompt,"
              "transcribed_audio,transcription\n")

    def _csv(self, body):
        tmp = Path(tempfile.mkdtemp(prefix="ztts_snuc_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "t.csv").write_text(self.HEADER + body)
        return tmp / "t.csv"

    def test_a_malformed_row_still_yields_its_prompt(self):
        # the distributed CSV's shape for 3,041 rows: a split accent region and a
        # preprocessed-audio path where the prompt should be
        path = self._csv(
            '3373_AC38149P01,3373,31-40,female,"""Liverpool"," North West""",1,'
            'preprocessed_recordings/3373/3373_AC38149P01.wav,'
            'transcribed_recordings/3373/3373_AC38149P01.wav,A C THREE EIGHT ONE FOUR NINE P OH ONE\n')
        rec = build_entity_ceiling.read_snuc(path)["3373_AC38149P01"]
        self.assertEqual(rec["prompt"], "AC38149P01")
        self.assertEqual(rec["audio"], "transcribed_recordings/3373/3373_AC38149P01.wav")
        self.assertEqual(rec["number_type"], "1")

    def test_a_recording_is_kept_only_when_every_transcription_agrees(self):
        path = self._csv(
            "1_AB12,1,a,m,x,1,AB12,t/1_AB12.wav,A B ONE TWO\n"
            "1_AB12,1,a,m,x,1,AB12,t/1_AB12.wav,A B ONE TWO\n"
            "2_CD34,2,a,m,x,1,CD34,t/2_CD34.wav,C D THREE FOUR\n"
            "2_CD34,2,a,m,x,1,CD34,t/2_CD34.wav,C D THREE FIVE\n")
        kept, misread, empty = build_entity_ceiling.select_snuc(build_entity_ceiling.read_snuc(path))
        self.assertEqual([r["prompt"] for r in kept], ["AB12"])
        self.assertEqual((misread, empty), (1, 0))


class TestSpokenNumberMatcher(unittest.TestCase):
    DATE = "March 4, 1999"
    ADDR = "4935 Main Avenue"

    def test_a_date_passes_however_the_asr_writes_its_numbers(self):
        for hyp in ("it ships on March 4th, 1999.",
                    "it ships on march fourth nineteen ninety nine",
                    "it ships on March fourth, 1999",
                    "it ships on march four nineteen ninety nine",
                    "it ships on March 4 1999"):
            with self.subTest(hyp=hyp):
                self.assertTrue(matches(self.DATE, hyp, "date"))

    def test_a_date_wrong_in_one_component_fails(self):
        for hyp in ("it ships on july fourth nineteen ninety nine",      # month
                    "it ships on march fifth nineteen ninety nine",      # day
                    "it ships on march fourteenth nineteen ninety nine",  # day, shares a word
                    "it ships on march twenty fourth nineteen ninety nine",
                    "it ships on march fourth nineteen ninety eight"):   # year
            with self.subTest(hyp=hyp):
                self.assertFalse(matches(self.DATE, hyp, "date"))

    def test_an_address_passes_as_digits_cardinal_or_digit_pairs(self):
        for hyp in ("deliver to 4935 Main Avenue.",
                    "deliver to 4,935 Main Avenue.",
                    "deliver to four thousand nine hundred and thirty-five Main Avenue.",
                    "deliver to forty nine thirty five Main Avenue."):
            with self.subTest(hyp=hyp):
                self.assertTrue(matches(self.ADDR, hyp, "address"))

    def test_an_address_wrong_in_the_number_or_the_street_fails(self):
        for hyp in ("deliver to four thousand nine hundred thirty six Main Avenue.",
                    "deliver to 4935 Main Road.",
                    "deliver to 4935 Cedar Avenue.",
                    "deliver to main avenue",
                    "deliver to 935 Main Avenue."):
            with self.subTest(hyp=hyp):
                self.assertFalse(matches(self.ADDR, hyp, "address"))

    def test_number_runs_keep_adjacent_digit_tokens_apart(self):
        values = [v for _, _, v, _ in number_runs("march 4 1999")]
        self.assertEqual(values, [4, 1999])      # not 41999

    def test_the_spoken_number_compare_applies_to_its_categories_only(self):
        # a telephone number read as cardinals is NOT rescued: that is a reading
        # the benchmark treats as wrong, not a transcription variant
        self.assertFalse(matches(
            "(835) 303-5258",
            "you can reach us at eight hundred thirty-five, three hundred three "
            "fifty-two fifty-eight.", "telephone"))


class TestWholeNumbers(unittest.TestCase):
    """Matcher v4: a reading that extends the gold is a different number."""

    def test_a_reading_that_extends_the_gold_fails(self):
        for entity, hyp, cat in [
                ("604876", "The reference is 6048762.", "digits"),
                ("$9490.20", "it is nine thousand four hundred ninety dollars and twenty "
                             "three cents.", "money"),
                ("January 4, 2020", "it is January fourth, twenty twenty nine.", "date"),
                ("6606 Union Place", "it is six thousand six hundred sixty six Union "
                                     "Place.", "address"),
                ("(426) 273-5932", "The callback number is 426 273 59322.", "telephone")]:
            with self.subTest(entity=entity):
                self.assertFalse(matches(entity, hyp, cat))

    def test_the_same_readings_without_the_extra_digit_pass(self):
        for entity, hyp, cat in [
                ("604876", "The reference is 604876.", "digits"),
                ("$9490.20", "it is nine thousand four hundred ninety dollars and twenty "
                             "cents.", "money"),
                ("January 4, 2020", "it is January fourth, twenty twenty.", "date"),
                ("6606 Union Place", "it is six thousand six hundred six Union Place.",
                 "address"),
                ("(426) 273-5932", "The callback number is 426 273 5932.", "telephone")]:
            with self.subTest(entity=entity):
                self.assertTrue(matches(entity, hyp, cat))

    def test_a_connective_between_digit_groups_is_still_read_through(self):
        self.assertTrue(matches("(426) 273-5932", "The callback number is four two six, "
                                "two seven three to five nine three two.", "telephone"))

    def test_a_tens_ordinal_is_never_read_as_its_tens_alone(self):
        hyp = "it is December twenty eighth, nineteen ninety four."
        self.assertFalse(matches("December 20, 1994", hyp, "date"))
        self.assertTrue(matches("December 28, 1994", hyp, "date"))

    def test_an_extra_digit_costs_one_edit_and_no_gold_character(self):
        self.assertAlmostEqual(edit_rate("604876", "The reference is 6048762.", "digits"),
                               1 / 6)
        self.assertEqual(char_errors("604876", "The reference is 6048762.", "digits"),
                         ("604876", [False] * 6))


class TestCarrierValidator(unittest.TestCase):
    """What an authored `entityx` carrier may contain: anything the grader could
    hear as part of the entity must be refused, and a plain sentence admitted."""

    def test_a_plain_sentence_is_admitted_in_every_category(self):
        for cat in CATEGORIES:
            with self.subTest(cat=cat):
                self.assertEqual(check_carrier("Just to confirm, we have {} on file.", cat), [])

    def test_words_the_grader_reads_as_numbers_are_refused(self):
        for carrier in ("Give me a second to find {}.",        # ordinal: 2
                        "Please double check {} with me.",     # multiplier: doubles a symbol
                        "Oh, the reference is {}.",            # zero
                        "That makes one more: {}."):
            with self.subTest(carrier=carrier):
                self.assertTrue(check_carrier(carrier, "digits"))

    def test_category_words_are_refused_only_where_the_grader_reads_them(self):
        may = "You may want to write down {} now."
        self.assertTrue(check_carrier(may, "date"))            # the date compare finds "may"
        self.assertEqual(check_carrier(may, "digits"), [])
        dollars = "In dollars, the total is {} today."
        self.assertTrue(check_carrier(dollars, "money"))
        self.assertEqual(check_carrier(dollars, "characters"), [])

    def test_shape_rules(self):
        for carrier in ("Your code is {}2.", "Call us at {}", "Ask Dr. Lee about {}.",
                        "The code is {}{} today.", "Account #{} is open.", "Code {}."):
            with self.subTest(carrier=carrier):
                self.assertTrue(check_carrier(carrier, "characters"))

    def test_drawn_values_read_and_corrupted_values_do_not(self):
        import random
        rng = random.Random(7)
        for cat in CATEGORIES:
            for _ in range(300):
                ent, written = draw_entity(rng, cat)
                wrong = corrupt(ent, cat, rng)
                with self.subTest(cat=cat, entity=ent, wrong=wrong):
                    self.assertNotEqual(ent, wrong)
                    self.assertTrue(matches(ent, f"it is {written}.", cat))
                    self.assertTrue(matches(ent, f"it is {spell_out(ent, cat)}.", cat))
                    self.assertFalse(matches(ent, f"it is {draw_written(wrong, cat)}.", cat))
                    self.assertFalse(matches(ent, f"it is {spell_out(wrong, cat)}.", cat))


class TestCeilingPremise(unittest.TestCase):
    def test_every_spelled_out_item_passes_the_matcher(self):
        items = make_items(150, seed=11)
        self.assertEqual({it["category"] for it in items}, set(CATEGORIES))
        bad = [(it["entity"], spell_out(it["entity"], it["category"]))
               for it in items
               if not matches(it["entity"],
                              it["carrier"].format(spell_out(it["entity"], it["category"])),
                              it["category"])]
        self.assertEqual(bad, [])

    def test_spelled_out_forms(self):
        self.assertEqual(spell_out("$1.01", "money"), "one dollar and one cent")
        self.assertEqual(spell_out("$20.00", "money"), "twenty dollars")
        self.assertEqual(spell_out("July 22, 2004", "date"),
                         "July twenty second, two thousand four")
        self.assertEqual(spell_out("March 30, 1999".replace("30", "20"), "date"),
                         "March twentieth, nineteen ninety nine")
        self.assertEqual(spell_out("7 Oak Road", "address"), "seven Oak Road")


class TestEditRate(unittest.TestCase):
    def test_zero_exactly_when_matched(self):
        self.assertEqual(edit_rate("BQ7781", "your code is bravo quebec seven seven eight one",
                                   "characters"), 0.0)

    def test_one_wrong_character_of_six_is_a_sixth(self):
        self.assertAlmostEqual(
            edit_rate("BQ7781", "your code is bravo quebec seven seven eight two", "characters"),
            1 / 6)

    def test_an_absent_entity_is_far_from_recovered(self):
        self.assertGreater(edit_rate("BQ7781", "your code is", "characters"), 0.8)

    def test_money_is_compared_as_a_value_not_as_digit_groups(self):
        self.assertAlmostEqual(
            edit_rate("$45.07", "you will be charged forty five dollars and eight cents", "money"),
            1 / 4)


class TestStats(unittest.TestCase):
    def test_wilson_stays_inside_the_unit_interval_at_the_extremes(self):
        lo, hi = wilson_interval(20, 20)
        self.assertLess(lo, 1.0)
        self.assertEqual(hi, 1.0)
        lo, hi = wilson_interval(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.1611, places=3)

    def test_wilson_is_centred_for_a_half(self):
        lo, hi = wilson_interval(60, 120)
        self.assertAlmostEqual(lo + hi, 1.0)
        self.assertAlmostEqual(hi, 0.5881, places=3)

    def test_wilson_without_items_has_no_interval(self):
        self.assertEqual(wilson_interval(0, 0), (None, None))

    def test_substring_distance_finds_the_entity_inside_the_sentence(self):
        self.assertEqual(substring_edit_distance("BQ7781", "YOURCODEISBQ7781"), 0)
        self.assertEqual(substring_edit_distance("BQ7781", "YOURCODEISBQ7782"), 1)
        self.assertEqual(substring_edit_distance("", "ANYTHING"), 0)

    def test_edit_distance_is_symmetric(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("sitting", "kitten"), 3)

    def test_two_constant_graders_have_no_kappa_not_a_perfect_one(self):
        a = agreement([1, 1, 1, 1], [1, 1, 1, 1])
        self.assertEqual(a["agree"], 1.0)
        self.assertIsNone(a["kappa"])

    def test_kappa_discounts_agreement_that_chance_would_produce(self):
        # 8 of 10 raw agreement, both graders pass 9 of 10: that is worse than chance
        a = agreement([1] * 9 + [0], [1] * 8 + [0, 1])
        self.assertAlmostEqual(a["agree"], 0.8)
        self.assertLess(a["kappa"], 0.0)
        self.assertEqual((a["only_a"], a["only_b"]), (1, 1))

    def test_agreement_refuses_unaligned_gradings(self):
        with self.assertRaises(ValueError):
            agreement([1, 0], [1])

    def test_pass_metrics_order_and_values(self):
        m = pass_metrics([[1, 1, 1], [1, 0, 1], [0, 0, 0], [0, 1, 0]])
        self.assertAlmostEqual(m["pass_at_1"], 6 / 12)
        self.assertAlmostEqual(m["pass_at_k"], 3 / 4)
        self.assertAlmostEqual(m["pass_all_k"], 1 / 4)
        self.assertLessEqual(m["pass_all_k"], m["pass_at_1"])
        self.assertLessEqual(m["pass_at_1"], m["pass_at_k"])

    def test_pass_metrics_refuse_ragged_draws(self):
        with self.assertRaises(ValueError):
            pass_metrics([[1, 1], [1]])

    def test_bootstrap_is_seeded_and_brackets_the_estimate(self):
        trials = [[1, 1, 1]] * 30 + [[1, 0, 1]] * 10 + [[0, 0, 0]] * 5
        a = bootstrap_pass_metrics(trials, n_boot=300, seed=3)
        b = bootstrap_pass_metrics(trials, n_boot=300, seed=3)
        self.assertEqual(a, b)
        for key in ("pass_at_1", "pass_at_k", "pass_all_k"):
            lo, hi = a[key + "_ci"]
            self.assertLessEqual(lo, a[key])
            self.assertLessEqual(a[key], hi)

    def test_bootstrap_resamples_items_not_draws(self):
        # Every item is all-pass or all-fail: its draws are perfectly correlated.
        # Resampling draws independently would make pass^k look far more certain
        # than 20 items allow; resampling items keeps pass_at_1 == pass_all_k.
        trials = [[1, 1, 1, 1]] * 10 + [[0, 0, 0, 0]] * 10
        m = bootstrap_pass_metrics(trials, n_boot=400, seed=0)
        lo, hi = m["pass_all_k_ci"]
        self.assertGreater(hi - lo, 0.3)


class TestScorerFooters(unittest.TestCase):
    ROWS = [("u1", True, "hyp one", "digits"), ("u2", False, "hyp two", "digits"),
            ("u3", True, "hyp three", "money")]

    def test_new_footers_follow_the_old_ones_and_leave_them_untouched(self):
        plain = score_entity_match.render(self.ROWS, n_expected=3).splitlines()
        full = score_entity_match.render(
            self.ROWS, n_expected=3, edits={"u1": 0.0, "u2": 0.5, "u3": 0.0},
            asr="qwen:Qwen/Qwen3-ASR-1.7B").splitlines()
        self.assertEqual(full[:len(plain) - 1], plain[:-1])     # all but #MATCHER
        self.assertIn("#CATEGORY: digits 0.5000 1/2", full)
        self.assertIn("#EDIT_RATE: 0.1667", full)
        self.assertIn("#CATEGORY_EDIT: digits 0.2500", full)
        self.assertIn("#ASR: qwen:Qwen/Qwen3-ASR-1.7B", full)
        ci = [l for l in full if l.startswith("#CI95:")][0].split()
        self.assertLess(float(ci[1]), 2 / 3)
        self.assertGreater(float(ci[2]), 2 / 3)


class TestEntityReport(unittest.TestCase):
    def _leaf(self, root, path, rows):
        leaf = Path(root) / path
        leaf.mkdir(parents=True)
        (leaf / "entity_match.items.jsonl").write_text(
            "".join(json.dumps({"uttid": f"u{i}", "category": cat, "entity": "x",
                                "ok": ok, "edit": 0.0 if ok else 1.0, "hyp": ""}) + "\n"
                    for i, (cat, ok) in enumerate(rows)))
        return leaf

    def test_report_reads_a_tree_and_prints_missing_as_a_dash(self):
        tmp = tempfile.mkdtemp(prefix="ztts_entity_")
        self.addCleanup(shutil.rmtree, tmp, True)
        rows = [("digits", 1)] * 8 + [("money", 0)] * 2
        self._leaf(tmp, "sysA/entity_clean/en", rows)
        # a retired condition leaf (`entity_*` is built clean only) is not read
        self._leaf(tmp, "sysA/entity_tel/en", rows[:5])
        # a repeated draw of sysA/clean: the same items, two of them flipped
        flipped = [("digits", 1)] * 6 + [("digits", 0)] * 2 + [("money", 0)] * 2
        self._leaf(tmp, "_draws/run2/sysA/entity_clean/en", flipped)
        tree = build_entity.collect(tmp)
        self.assertEqual(sorted(tree["published"]), [("sysA", "clean")])
        self.assertEqual(len(tree["draws"]["sysA"]), 2)
        body = build_entity.render(tree)
        self.assertIn("80.0 (49.0–94.3)", body)          # 8/10, Wilson
        self.assertIn("No leaf has a second recogniser's transcripts yet.", body)
        self.assertIn("Not scored yet.", body)             # no ceiling leaf
        # pass@1 over 2 draws of 10 items: (8 + 6) / 20 = 70 %
        self.assertIn("| `sysA` | 2 | 70.0 (", body)
        # per category over the 2 draws: digits 6 always + 2 sometimes, money 2 never;
        # a category with no items is a dash, not 0 / 0 / 0
        self.assertIn("| digits | 0 / 2 / 6 |", body)
        self.assertIn("| money | 2 / 0 / 0 |", body)
        self.assertIn("| telephone | - |", body)

    def test_letter_errors_are_counted_by_class(self):
        items = {"u1": {"uttid": "u1", "category": "characters", "entity": "BD12",
                        "ok": 0, "edit": 0.25, "hyp": "bee dee one three"},
                 "u2": {"uttid": "u2", "category": "money", "entity": "$1.00",
                        "ok": 0, "edit": 1.0, "hyp": "nothing"}}
        acc = build_entity.letter_errors([items])
        self.assertEqual(acc["confusable"], [0, 2])
        self.assertEqual(acc["digits"], [1, 2])
        self.assertNotIn("other letters", acc)

    def test_an_empty_tree_says_so(self):
        tmp = tempfile.mkdtemp(prefix="ztts_entity_")
        self.addCleanup(shutil.rmtree, tmp, True)
        self.assertIn("No scored `entity_*` leaves", build_entity.render(build_entity.collect(tmp)))


if __name__ == "__main__":
    unittest.main()
