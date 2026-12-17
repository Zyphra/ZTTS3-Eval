"""Behaviour of the `norm` / `normx` / `normcase` grader (utils/norm_eval.py).

What a consumer of the numbers relies on:

  * a correct reading scores correct whether the ASR wrote it in words or in
    digits, and however it grouped the digits;
  * a reading that changes a number is a `value` error, one that keeps the number
    but says it wrongly is `wording`, a skipped span is `missing`;
  * every reading the gold lists is accepted, and a listed-wrong reading is not;
  * on the built sets, every accepted reading grades fully correct (a grader
    change that breaks real items fails here, not in a published table), and every
    reported failure kept in `normcase` is caught.
"""
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import norm_eval as N  # noqa: E402


def item(text, *accepted, rejected=()):
    return {"uttid": "t_0001", "text": text, "gold_spoken": accepted[0],
            "accepted_spoken": list(accepted), "rejected_spoken": list(rejected)}


def verdicts(spec, hyp, adj=None):
    return [s["verdict"] for s in N.score_item(spec, hyp, adj)["spans"]]


class CanonicalFormTests(unittest.TestCase):
    """Written and spoken forms of one value canonicalize identically."""

    SAME = [
        ("under $100", "under one hundred dollars"),
        ("under $100", "under a hundred dollars"),
        ("$17.31 due", "seventeen dollars and thirty one cents due"),
        ("costs £1.20 now", "costs one pound twenty now"),
        ("$2.5 million", "two point five million dollars"),
        ("₩460 billion", "four hundred sixty billion won"),
        ("at 5pm", "at five p m"),
        ("at 4:00 a.m.", "at four a m"),
        ("at 7:30", "at seven thirty"),
        ("at 12:05", "at twelve oh five"),
        ("in 2004", "in two thousand four"),
        ("in 2012", "in twenty twelve"),
        ("in 1905", "in nineteen oh five"),
        ("the 1980s", "the nineteen eighties"),
        ("19 1/2 miles", "nineteen and a half miles"),
        ("3/4 of an hour", "three quarters of an hour"),
        ("1/2 ounce", "a half ounce"),
        ("the 23rd", "the twenty third"),
        ("the 121st", "the one hundred twenty first"),
        ("the 1,000,000th", "the one millionth"),
        ("the 111th", "the one hundred and eleventh"),
        ("reached 123,123,000", "reached 123 million, 123,000"),
        ("see http://www.abc.com now", "see http: //www.abc.com now"),
        ("call 415-555-1212", "call four one five five five five one two one two"),
        ("call (415) 555-1212", "call four one five, five five five, one two one two"),
        ("room 800", "room eight hundred"),
        ("10.5 km", "ten point five km"),
        ("May 18, 2007", "the eighteenth of may two thousand seven"),
        ("June 19", "june nineteenth"),
        ("10-13 °C", "ten to thirteen degrees celsius"),
        ("1 mbps", "one megabit per second"),
        ("abc@abc.com", "a b c at a b c dot com"),
        ("x+2 = 5", "x plus two equals five"),
        ("# 14", "number fourteen"),
        ("pages 5\u201310", "pages five to ten"),
        ("pages 5-10", "pages five through ten"),
        ("is -5\u00b0C", "is minus five degrees celsius"),
        ("is -5\u00b0C", "is negative five degrees celsius"),
        ("version 1.2.3", "version one point two point three"),
        ("version 1.2.3", "version one dot two dot three"),
        ("ip 192.168.0.1", "ip one ninety two dot one sixty eight dot zero dot one"),
        ("call 555-1234", "call five five five one two three four"),
        ("ISSN 0919-2697", "ISSN zero nine one nine two six nine seven"),
    ]

    def test_written_and_spoken_forms_agree(self):
        for written, spoken in self.SAME:
            with self.subTest(written=written):
                self.assertEqual(N.canon(written), N.canon(spoken))

    def test_digit_grouping_does_not_matter(self):
        forms = ["one twenty three", "one hundred twenty three", "one two three",
                 "one hundred and twenty three", "123"]
        self.assertEqual({tuple(N.canon(f)) for f in forms}, {("123",)})

    def test_different_values_stay_different(self):
        for a, b in [("one hundred three", "one three"), ("one quarter", "january fourth"),
                     ("twenty five", "twenty six"), ("$4.50", "$4.05"),
                     ("one half", "one two"), ("five to ten", "five ten"),
                     ("five to ten", "five hundred ten"),
                     ("one point two point three", "one two point three"),
                     ("-5", "5")]:
            with self.subTest(a=a, b=b):
                self.assertNotEqual(N.canon(a), N.canon(b))

    def test_a_year_after_a_month_is_not_a_day(self):
        self.assertEqual(N.canon("july fifteen oh six"), ["july", "1506"])
        # the comma is what ends a spoken day; without it the day would eat the year
        self.assertEqual(N.canon("May eighteen, two thousand seven"), ["may", "18d", "2007"])

    def test_british_and_only_bridges_after_a_scale_word(self):
        self.assertEqual(N.canon("five and one quarter"), ["5", "1/4"])
        self.assertEqual(N.canon("between ten and twelve"), ["between", "10", "and", "12"])
        self.assertEqual(N.canon("two hundred and five"), ["205"])


class VerdictTests(unittest.TestCase):

    def test_every_accepted_reading_is_correct_and_has_zero_wer(self):
        spec = N.ItemSpec(item("The train leaves on 1/4.",
                               "The train leaves on january fourth.",
                               "The train leaves on the fourth of january."))
        for hyp in ("The train leaves on January 4th.",
                    "The train leaves on the fourth of January.",
                    "The train leaves on January fourth."):
            with self.subTest(hyp=hyp):
                r = N.score_item(spec, hyp)
                self.assertEqual(verdicts(spec, hyp), ["correct"])
                self.assertEqual(r["wer"], 0.0)

    def test_changed_value_is_value_error(self):
        spec = N.ItemSpec(item("The train leaves on 1/4.", "The train leaves on january fourth."))
        self.assertEqual(verdicts(spec, "The train leaves on one quarter."), ["value"])
        self.assertEqual(verdicts(spec, "The train leaves on April first."), ["value"])

    def test_same_value_wrong_form_is_wording(self):
        spec = N.ItemSpec(item("Deliver 45 km away.", "Deliver forty five kilometers away."))
        self.assertEqual(verdicts(spec, "Deliver forty five kilometer away."), ["wording"])
        spec = N.ItemSpec(item("born 15 May 1980", "born the fifteenth of may nineteen eighty"))
        self.assertEqual(verdicts(spec, "born fifteen May, nineteen eighty")[0], "wording")

    def test_skipped_span_is_missing_and_unscoreable_is_all_missing(self):
        spec = N.ItemSpec(item("Pay $40 today.", "Pay forty dollars today."))
        self.assertEqual(verdicts(spec, "Pay today."), ["missing"])
        r = N.score_item(spec, "<UNSCOREABLE:APITimeoutError>")
        self.assertTrue(r["unscoreable"])
        self.assertEqual(r["wer"], 1.0)
        self.assertEqual([s["verdict"] for s in r["spans"]], ["missing"])

    def test_carrier_errors_do_not_touch_the_span(self):
        spec = N.ItemSpec(item("Pay $40 today.", "Pay forty dollars today."))
        r = N.score_item(spec, "Play forty dollars tomorrow.")
        self.assertEqual([s["verdict"] for s in r["spans"]], ["correct"])
        self.assertEqual(r["carrier_edits"], 2)

    def test_listed_wrong_reading_is_an_error_even_with_the_right_value(self):
        spec = N.ItemSpec(item("They delivered 25 kg.", "They delivered twenty five kilograms.",
                               rejected=["They delivered two five kilograms."]))
        r = N.score_item(spec, "They delivered two five kilograms.")
        self.assertEqual(r["spans"][0]["verdict"], "wording")
        self.assertTrue(r["known_wrong"])
        spec = N.ItemSpec(item("Turn onto Main St. now.", "Turn onto Main Street now.",
                               rejected=["Turn onto Main Saint now."]))
        self.assertTrue(N.score_item(spec, "Turn onto Main Saint now.")["known_wrong"])

    def test_strict_separates_literal_alternative_and_unverifiable(self):
        spec = N.ItemSpec(item("Room 123.", "Room one twenty three."))
        strict = lambda hyp: N.score_item(spec, hyp)["spans"][0]["strict"]  # noqa: E731
        self.assertIs(strict("Room one twenty three."), True)
        self.assertIs(strict("Room one hundred twenty three."), False)
        self.assertIsNone(strict("Room 123."))

    def test_asr_abbreviation_is_tolerated_but_unverifiable(self):
        spec = N.ItemSpec(item("Dr. Smith", "Doctor Smith"))
        r = N.score_item(spec, "Dr. Smith")["spans"][0]
        self.assertEqual(r["verdict"], "correct")
        self.assertIsNone(r["strict"])

    def test_a_range_read_without_to_is_a_value_error(self):
        spec = N.ItemSpec(item("Read pages 5\u201310.", "Read pages five to ten."))
        self.assertEqual(verdicts(spec, "Read pages 5-10."), ["correct"])
        self.assertEqual(verdicts(spec, "Read pages five ten."), ["value"])
        self.assertEqual(verdicts(spec, "Read pages 510."), ["value"])

    def test_no_abbreviation_is_tolerated_but_the_word_no_is_not(self):
        spec = N.ItemSpec(item("Order No. 5 is ready.", "Order number five is ready."))
        for hyp in ("Order No. 5 is ready.", "Order No. Five is ready.", "Order No 5 is ready."):
            with self.subTest(hyp=hyp):
                r = N.score_item(spec, hyp)["spans"][0]
                self.assertEqual((r["verdict"], r["strict"]), ("correct", None))
        self.assertEqual(verdicts(spec, "Order no five is ready."), ["wording"])

    def test_roman_numeral_written_by_the_asr_is_tolerated(self):
        spec = N.ItemSpec(item("Henry III ruled.", "Henry the third ruled.", "Henry third ruled."))
        self.assertEqual(verdicts(spec, "Henry III ruled."), ["correct"])
        self.assertEqual(verdicts(spec, "Henry the fourth ruled."), ["value"])


class AnnotatedTokenTests(unittest.TestCase):
    """`normx` items annotate one token; a token whose reading differs from its
    written form in several places is still one graded unit of its class."""

    def setUp(self):
        it = item("Meet at 1428 Elm St. tonight.", "Meet at fourteen twenty eight elm street tonight.")
        it["nsw"] = [{"written": "1428 Elm St.", "class": "address"}]
        self.spec = N.ItemSpec(it)

    def summary(self, hyp):
        return N.summarize([N.score_item(self.spec, hyp)])

    def test_one_unit_of_the_annotated_class(self):
        self.assertEqual(len(self.spec.regions), 2)       # 1428 and St. differ separately
        s = self.summary("Meet at fourteen twenty eight Elm Street tonight.")
        self.assertEqual(list(s["by_class"]), ["address"])
        self.assertEqual((s["spans"]["n"], s["spans"]["correct"]), (1, 1))

    def test_a_wrong_part_makes_the_whole_token_wrong(self):
        s = self.summary("Meet at fourteen twenty nine Elm Street tonight.")["spans"]
        self.assertEqual((s["n"], s["correct"], s["value"]), (1, 0, 1))

    def test_a_misheard_name_inside_the_token_is_carrier(self):
        s = self.summary("Meet at fourteen twenty eight Helm Street tonight.")
        self.assertEqual(s["spans"]["correct"], 1)
        self.assertGreater(s["carrier_wer"], 0)

    def test_adjacent_tokens_are_separate_units(self):
        it = item("Oak Dr. St. Paul is near.", "Oak Drive Saint Paul is near.")
        it["nsw"] = [{"written": "Oak Dr.", "class": "abbreviation"},
                     {"written": "St. Paul", "class": "abbreviation"}]
        spec = N.ItemSpec(it)
        self.assertEqual([r["written"] for r in spec.regions], ["Dr", "St"])
        s = N.summarize([N.score_item(spec, "Oak Doctor Saint Paul is near.")])["spans"]
        self.assertEqual((s["n"], s["correct"], s["wording"]), (2, 1, 1))


class VerifiedUnitsTests(unittest.TestCase):
    """The written channel's verdict counts as verified only where its reading is
    known: written in words, or confirmed by the spoken channel."""

    @staticmethod
    def span(verdict, cls="cardinal", strict=True, group=None):
        return {"verdict": verdict, "class": cls, "strict": strict, "group": group,
                "auto": verdict, "adjudicated": None, "known_wrong": False}

    def units(self, written, spoken):
        return N.verified_units({"u1": {"uttid": "u1", "spans": written}},
                                {"u1": {"uttid": "u1", "spans": spoken}})

    def test_heard_unit_is_verified_from_the_written_channel(self):
        [r] = self.units([self.span("correct")], [self.span("value")])
        self.assertEqual((r["uttid"], r["k"], r["cls"]), ("u1", 0, "cardinal"))
        self.assertEqual((r["written_ok"], r["spoken_ok"], r["hidden"], r["verified_ok"]),
                         (True, False, False, True))

    def test_hidden_unit_needs_the_spoken_channel(self):
        [bad] = self.units([self.span("correct", strict=None)], [self.span("value")])
        [good] = self.units([self.span("correct", strict=None)], [self.span("correct")])
        self.assertTrue(bad["hidden"])
        self.assertFalse(bad["verified_ok"])
        self.assertTrue(good["verified_ok"])

    def test_electronic_is_verified_on_the_written_channel_alone(self):
        [r] = self.units([self.span("correct", "electronic", strict=None)],
                         [self.span("value", "electronic")])
        self.assertTrue(r["hidden"])
        self.assertTrue(r["verified_ok"])

    def test_artifact_flag_and_unmatched_uttids(self):
        [r] = self.units([self.span("correct")], [self.span("asr_artifact")])
        self.assertTrue(r["artifact"])
        self.assertEqual(N.verified_units({"u1": {"spans": [self.span("correct")]}}, {}), [])

    def test_units_are_indexed_in_order(self):
        rs = self.units([self.span("correct"), self.span("value", "money")],
                        [self.span("correct"), self.span("value", "money")])
        self.assertEqual([(r["k"], r["cls"], r["written_ok"]) for r in rs],
                         [(0, "cardinal", True), (1, "money", False)])


class AdjudicationTests(unittest.TestCase):

    def setUp(self):
        self.spec = N.ItemSpec(item("The year was 1905.", "The year was nineteen hundred five."))
        self.hyp = "The year was nineteen five."

    def label(self, label):
        hseg = tuple(N.score_item(self.spec, self.hyp)["spans"][0]["hyp_span"].split())
        return {N.adj_key("t_0001", 0, hseg): label}

    def test_label_overrides_the_automatic_verdict(self):
        self.assertEqual(verdicts(self.spec, self.hyp), ["value"])
        self.assertEqual(verdicts(self.spec, self.hyp, self.label("acceptable")), ["correct"])
        self.assertEqual(verdicts(self.spec, self.hyp, self.label("format")), ["wording"])
        self.assertEqual(verdicts(self.spec, self.hyp, self.label("unclear")), ["value"])

    def test_asr_artifact_leaves_the_denominator(self):
        r = N.score_item(self.spec, self.hyp, self.label("asr_artifact"))
        s = N.summarize([r])["spans"]
        self.assertEqual((s["n"], s["n_scored"], s["span_accuracy"]), (1, 0, None))

    def test_judged_span_leaves_the_review_queue(self):
        r = N.score_item(self.spec, self.hyp)
        self.assertEqual(len(N.queue_rows(self.spec, r)), 1)
        r = N.score_item(self.spec, self.hyp, self.label("format"))
        self.assertEqual(N.queue_rows(self.spec, r), [])

    def test_listed_wrong_reading_cannot_be_judged_acceptable(self):
        spec = N.ItemSpec(item("Turn onto Main St. now.", "Turn onto Main Street now.",
                               rejected=["Turn onto Main Saint now."]))
        adj = {N.adj_key("t_0001", 0, ("main", "saint")): "acceptable"}
        r = N.score_item(spec, "Turn onto Main Saint now.", adj)
        self.assertEqual(r["spans"][0]["verdict"], "wording")
        self.assertIsNone(r["spans"][0]["adjudicated"])


class BuiltSetTests(unittest.TestCase):
    """The grader against the gold of the sets that are actually published."""

    def _items(self, fam):
        path = REPO / "data" / f"{fam}_clean" / "en" / "provenance.json"
        if not path.is_file():
            self.skipTest(f"{path} not built")
        return json.loads(path.read_text(encoding="utf-8"))["items"]

    def test_every_accepted_reading_grades_fully_correct(self):
        for fam in ("norm", "normcase"):
            for it in self._items(fam):
                if it.get("gold_excluded"):
                    continue
                spec = N.ItemSpec(it)
                for reading in it["accepted_spoken"]:
                    with self.subTest(uttid=it["uttid"], reading=reading[:60]):
                        r = N.score_item(spec, reading)
                        self.assertEqual(r["edits"], 0)
                        self.assertTrue(all(s["verdict"] == "correct" for s in r["spans"]))

    def test_nsw_written_and_spoken_text_grade_right_under_the_class_grader(self):
        """Every English `nsw` item read as written (the ASR wrote digits) and as
        its gold reading passes its class's grader (utils.nsw_items.EN_GRADER)."""
        from utils.nsw_value import grade_en
        for it in self._items("nsw"):
            for hyp in (it["text"], it["gold_spoken"]):
                with self.subTest(uttid=it["uttid"], cls=it["class"], hyp=hyp[:60]):
                    self.assertEqual(grade_en(it, hyp), (True, "ok"))

    def test_every_reported_normcase_failure_is_caught(self):
        for it in self._items("normcase"):
            spec = N.ItemSpec(it)
            for reading in it["rejected_spoken"]:
                with self.subTest(uttid=it["uttid"], reading=reading[:60]):
                    r = N.score_item(spec, reading)
                    wrong = [s for s in r["spans"] if s["verdict"] != "correct"]
                    self.assertTrue(wrong and all(s["known_wrong"] for s in wrong), r["spans"])


class ScoreLeafTests(unittest.TestCase):
    """scripts/score/score_norm.py over a leaf whose WER pass skipped an item."""

    def setUp(self):
        import tempfile
        from scripts.score import score_norm
        self.S = score_norm
        self.data = REPO / "data" / "normcase_clean" / "en"
        if not (self.data / "provenance.json").is_file():
            self.skipTest(f"{self.data} not built")
        self.items = json.loads((self.data / "provenance.json").read_text(encoding="utf-8"))["items"]
        self.tmp = tempfile.TemporaryDirectory(dir=REPO, prefix=".test_score_norm_")
        self.leaf = Path(self.tmp.name)
        (self.leaf / "wavs").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _leaf(self, transcribed, wav_only=()):
        """A WER .raw with the gold reading for `transcribed`, a wav for those and `wav_only`."""
        with open(self.leaf / "wav_res_ref_text.wer.raw", "w", encoding="utf-8") as f:
            for it in self.items:
                if it["uttid"] in transcribed:
                    f.write(f"/x/{it['uttid']}.wav\t0\t{it['text']}\t{it['accepted_spoken'][0]}\n")
        for u in (*transcribed, *wav_only):
            (self.leaf / "wavs" / f"{u}.wav").write_bytes(b"")

    def test_item_without_audio_is_graded_unscoreable(self):
        lost = self.items[0]["uttid"]
        self._leaf([it["uttid"] for it in self.items[1:]])
        out, _ = self.S.score_leaf(self.leaf, {}, None, self.data)
        rows = {r["uttid"]: r for r in out["items"]}
        self.assertTrue(rows[lost]["unscoreable"])
        self.assertTrue(all(s["verdict"] == "missing" for s in rows[lost]["spans"]))
        self.assertTrue(all(s["verdict"] == "correct" for u, r in rows.items() if u != lost
                            for s in r["spans"]))

    def test_audio_without_transcript_stops_the_leaf(self):
        self._leaf([it["uttid"] for it in self.items[1:]], wav_only=[self.items[0]["uttid"]])
        with self.assertRaises(SystemExit):
            self.S.score_leaf(self.leaf, {}, None, self.data)


if __name__ == "__main__":
    unittest.main()
