"""The `nsw` family's values, value grader and carrier validator."""
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from utils import norm_eval as N
from utils import nsw_carriers as K
from utils import nsw_items as I
from utils import nsw_value as V

#: Small hand-written carriers per language (slot at the start, middle and end):
#: test fixtures, not the authored set.
FIXTURES = {
    "en": ["Please note that {} is what we have on file today.",
           "{} is the figure shown on your statement.",
           "We have recorded {} for your account."],
    "de": ["Bitte notieren Sie {} für Ihre Unterlagen.",
           "{} steht in Ihrer Bestätigung.",
           "Laut unserem System lautet der Eintrag {} für diesen Vorgang."],
    "es": ["Por favor anote {} en su ficha.",
           "En su confirmación aparece {}.",
           "Nuestro sistema registra {} para este pedido."],
    "fr": ["Merci de noter {} dans votre dossier.",
           "Votre confirmation indique {}, comme prévu.",
           "Notre système enregistre {} pour cette demande."],
    "it": ["La preghiamo di annotare {} nella sua pratica.",
           "{} risulta nella sua conferma.",
           "Il nostro sistema riporta {} per questa richiesta."],
    "ru": ["Пожалуйста, запишите {} в вашу карточку.",
           "В вашем подтверждении указано: {}.",
           "Наша система показывает {} для этого заказа."],
    "ja": ["お客様の記録は{}となっております。",
           "{}と確認されました。",
           "システムには{}と登録されています。"],
    "zh": ["请您记下{}，以便后续查询。",
           "系统显示的信息是{}，请核对。",
           "根据记录，您的登记内容为{}。"],
    "ko": ["고객님의 기록은 {} 으로 확인됩니다.",
           "시스템에 등록된 내용은 {} 입니다.",
           "확인 결과 {} 항목이 조회되었습니다."],
}
N_VALUES = 50


def _ok(lang, cls, carrier, value, text):
    """Graded right; an English norm_eval class also needs every unit `correct`."""
    if lang != "en":
        return V.grade(lang, cls, value, text)[0]
    item = {"class": cls, "value": value, "carrier": carrier,
            **I.en_norm_fields(carrier, cls, value)}
    return V.grade_en(item, text)[0]


def _all_correct(carrier, cls, value, text):
    item = {"uttid": "t", **I.en_norm_fields(carrier, cls, value)}
    units = N._units(N.score_item(N.ItemSpec(item), text)["spans"])
    return all(u["verdict"] == "correct" for u in units)


class ValueTests(unittest.TestCase):
    def test_classes_and_languages(self):
        self.assertEqual(I.CLASSES, ("digits", "characters", "telephone", "money", "date",
                                     "address", "cardinal", "ordinal", "decimal", "percent",
                                     "time", "measure"))
        self.assertEqual(set(I.LANGS), {"en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru"})
        self.assertEqual(set(I.EN_GRADER), set(I.CLASSES))
        self.assertLessEqual(set(I.EN_GRADER.values()),
                             {"norm_eval", "entity_match", "norm_eval+unit"})

    def test_draw_is_seeded_and_json_serializable(self):
        for lang in I.LANGS:
            for cls in I.CLASSES:
                a = I.draw_value(random.Random(f"s|{lang}|{cls}"), cls, lang)
                b = I.draw_value(random.Random(f"s|{lang}|{cls}"), cls, lang)
                self.assertEqual(a, b)
                self.assertEqual(json.loads(json.dumps(a[0])), a[0])
                self.assertEqual(I.written_form(lang, cls, a[0]), a[1])

    def test_value_ranges(self):
        rng = random.Random(7)
        for _ in range(300):
            self.assertTrue(1 <= I.draw_value(rng, "cardinal", "de")[0] <= 9_999_999)
            self.assertTrue(1 <= I.draw_value(rng, "ordinal", "fr")[0] <= 100)
            d = I.draw_value(rng, "decimal", "it")[0]
            self.assertTrue(0.1 <= float(d) <= 999.999 and 1 <= len(d.split(".")[1]) <= 3)
            self.assertNotEqual(d[-1], "0")
            self.assertTrue(1 <= float(I.draw_value(rng, "percent", "es")[0]) <= 100)
            self.assertTrue(100 <= int(I.draw_value(rng, "money", "ja")[0]) <= 999_999)
            self.assertTrue(1000 <= int(I.draw_value(rng, "money", "ko")[0]) <= 9_999_999)
            self.assertTrue(1.0 <= float(I.draw_value(rng, "money", "ru")[0]) <= 9999.99)
            y, m, d = I.draw_value(rng, "date", "zh")[0]
            self.assertTrue(1990 <= y <= 2030 and 1 <= m <= 12 and 1 <= d <= 31)
            self.assertIn(I.draw_value(rng, "measure", "ko")[0]["unit"], I.UNITS)
            self.assertTrue(1 <= I.draw_value(rng, "address", "ru")[0]["number"] <= 999)

    def test_written_forms_follow_the_formats_table(self):
        self.assertEqual(I.written_form("de", "money", "1234.56"), "1.234,56 €")
        self.assertEqual(I.written_form("fr", "money", "1234.56"), "1 234,56 €")
        self.assertEqual(I.written_form("ru", "money", "1234.56"), "1 234,56 ₽")
        self.assertEqual(I.written_form("zh", "money", "1234.56"), "1,234.56元")
        self.assertEqual(I.written_form("ja", "money", "1234"), "1,234円")
        self.assertEqual(I.written_form("ko", "money", "12345"), "12,345원")
        self.assertEqual(I.written_form("en", "money", "1234.56"), "$1,234.56")
        self.assertEqual(I.written_form("de", "date", [2024, 3, 3]), "3. März 2024")
        self.assertEqual(I.written_form("es", "date", [2024, 3, 3]), "3 de marzo de 2024")
        self.assertEqual(I.written_form("ru", "date", [2024, 3, 3]), "3 марта 2024")
        self.assertEqual(I.written_form("ko", "date", [2024, 3, 3]), "2024년 3월 3일")
        self.assertEqual(I.written_form("ja", "date", [2024, 3, 3]), "2024年3月3日")
        self.assertEqual(I.written_form("fr", "time", [14, 30]), "14 h 30")
        self.assertEqual(I.written_form("de", "time", [14, 30]), "14:30 Uhr")
        self.assertEqual(I.written_form("en", "time", [14, 30]), "2:30 PM")
        self.assertEqual(I.written_form("ja", "time", [14, 30]), "14時30分")
        self.assertEqual(I.written_form("ko", "time", [14, 30]), "14시 30분")
        self.assertEqual(I.written_form("ru", "telephone", "79123456789"), "+7 912 345-67-89")
        self.assertEqual(I.written_form("fr", "telephone", "0612345678"), "06 12 34 56 78")
        self.assertEqual(I.written_form("es", "cardinal", 1234567), "1.234.567")
        self.assertEqual(I.written_form("fr", "cardinal", 1234567), "1 234 567")
        self.assertEqual(I.written_form("de", "ordinal", 21), "21.")
        self.assertEqual(I.written_form("es", "ordinal", 21), "21.º")
        self.assertEqual(I.written_form("fr", "ordinal", 21), "21e")
        self.assertEqual(I.written_form("ru", "ordinal", 21), "21-й")
        self.assertEqual(I.written_form("ko", "ordinal", 21), "제21")
        self.assertEqual(I.written_form("de", "percent", "25"), "25 %")
        self.assertEqual(I.written_form("it", "percent", "25"), "25%")
        self.assertEqual(I.written_form("de", "measure", {"value": "12.5", "unit": "km"}),
                         "12,5 km")
        self.assertEqual(I.written_form("ru", "measure", {"value": "12.5", "unit": "km"}),
                         "12,5 км")
        self.assertEqual(I.written_form("zh", "measure", {"value": "12.5", "unit": "km"}),
                         "12.5km")
        self.assertEqual(I.written_form("ja", "address", {"number": 12, "street": "桜町"}),
                         "桜町12番地")

    def test_corrupt_changes_the_value(self):
        for lang in I.LANGS:
            for cls in I.CLASSES:
                rng = random.Random(f"c|{lang}|{cls}")
                for _ in range(30):
                    v, _ = I.draw_value(rng, cls, lang)
                    w = I.corrupt(lang, cls, v, rng)
                    self.assertNotEqual(I.written_form(lang, cls, w), I.written_form(lang, cls, v))

    def test_cjk_and_korean_numerals_round_trip(self):
        rng = random.Random(3)
        for n in list(range(0, 3000)) + [rng.randint(0, 99_999_999) for _ in range(2000)]:
            self.assertEqual(I.cjk_to_int(I.int_to_cjk(n, "zh")), n)
            self.assertEqual(I.cjk_to_int(I.int_to_cjk(n, "ja")), n)
            self.assertEqual(I.cjk_to_int(I.ko_to_cjk(I.int_to_sino_ko(n))), n)
        self.assertEqual(I.int_to_cjk(1005), "一千零五")
        self.assertEqual(I.int_to_cjk(1005, "ja"), "千五")
        self.assertEqual(I.int_to_sino_ko(12345), "만이천삼백사십오")
        self.assertEqual(I.cjk_to_int("二〇二四"), 2024)
        with self.assertRaises(ValueError):
            I.cjk_to_int("十二三十四")

    def test_number_words(self):
        self.assertIn("drei", I.number_words("de"))
        self.assertIn("zweite", I.number_words("de"))
        self.assertIn("veinte", I.number_words("es"))
        self.assertIn("третий", I.number_words("ru"))
        self.assertIn("三", I.number_words("zh"))
        self.assertIn("세", I.number_words("ko"))
        self.assertNotIn("un", I.number_words("fr"))          # the article


class GradeTests(unittest.TestCase):
    def test_written_and_spoken_values_grade_ok_and_corrupted_ones_do_not(self):
        for lang, carriers in FIXTURES.items():
            for cls in I.CLASSES:
                rng = random.Random(f"nsw-test|{lang}|{cls}")
                for k in range(N_VALUES):
                    carrier = carriers[k % len(carriers)]
                    value, written = I.draw_value(rng, cls, lang)
                    wrong = I.corrupt(lang, cls, value, rng)
                    for text, want in ((written, True), (I.spoken(lang, cls, value), True),
                                       (I.written_form(lang, cls, wrong), False),
                                       (I.spoken(lang, cls, wrong), False)):
                        hyp = carrier.replace("{}", text)
                        with self.subTest(lang=lang, cls=cls, hyp=hyp, value=value):
                            self.assertEqual(_ok(lang, cls, carrier, value, hyp), want)
                            if want and lang == "en" and I.EN_GRADER[cls] == "norm_eval":
                                self.assertTrue(_all_correct(carrier, cls, value, hyp))

    def test_frozen_carriers_read_right_values_and_refuse_wrong_ones(self):
        """The authored set itself (assets/nsw/carriers_<lang>.jsonl), on more
        values than the four probes that admitted each carrier."""
        from utils.nsw_carriers import load_carriers
        for lang in I.LANGS:
            try:
                carriers = load_carriers(lang)
            except (FileNotFoundError, OSError):
                continue
            for cls in I.CLASSES:
                recs = carriers.get(cls) or []
                if not recs:
                    continue
                rng = random.Random(f"frozen|{lang}|{cls}")
                for _ in range(N_VALUES):
                    carrier = recs[rng.randrange(len(recs))]["carrier"]
                    value, written = I.draw_value(rng, cls, lang)
                    wrong = I.corrupt(lang, cls, value, rng)
                    for text, want in ((written, True), (I.spoken(lang, cls, value), True),
                                       (I.written_form(lang, cls, wrong), False),
                                       (I.spoken(lang, cls, wrong), False)):
                        hyp = carrier.replace("{}", text)
                        with self.subTest(lang=lang, cls=cls, hyp=hyp):
                            self.assertEqual(_ok(lang, cls, carrier, value, hyp), want)

    def test_boundaries(self):
        g = V.grade
        self.assertTrue(g("de", "decimal", "3.5", "Der Wert ist 3,5 heute.")[0])
        self.assertFalse(g("de", "decimal", "35", "Der Wert ist 3,5 heute.")[0])
        self.assertEqual(V.numbers("de", "Der Wert ist 3,5 heute."), [V.Decimal("3.5")])
        self.assertTrue(g("es", "cardinal", 1234, "Son 1.234 en total.")[0])
        self.assertTrue(g("es", "decimal", "3.5", "Son 3,5 en total.")[0])
        self.assertTrue(g("ru", "date", [2024, 3, 3], "Встреча 3 марта 2024 года.")[0])
        self.assertTrue(g("ru", "date", [2024, 3, 3],
                          "Встреча третьего марта две тысячи двадцать четвёртого года.")[0])
        self.assertTrue(g("ja", "time", [14, 30], "14時30分に伺います。")[0])
        self.assertTrue(g("ko", "time", [14, 30], "14시 30분에 방문합니다.")[0])
        self.assertTrue(g("ko", "time", [14, 30], "오후 두 시 삼십 분에 방문합니다.")[0])
        self.assertTrue(g("ko", "ordinal", 3, "고객님은 세 번째 순서입니다.")[0])
        self.assertFalse(g("ko", "ordinal", 4, "고객님은 세 번째 순서입니다.")[0])
        self.assertTrue(g("fr", "time", [14, 30], "Rendez-vous à 14 h 30 demain.")[0])
        self.assertTrue(g("fr", "time", [14, 30], "Rendez-vous à 2 h 30 demain.")[0])
        self.assertFalse(g("fr", "time", [14, 30], "Rendez-vous à 3 h 30 demain.")[0])

    def test_glued_hyphenated_and_inflected_number_words(self):
        n = V.numbers
        self.assertEqual(n("de", "zweihundertvierunddreißigtausendfünfhundertsiebenundsechzig"),
                         [234567])
        self.assertEqual(n("it", "duecentotrentaquattromilacinquecentosessantasette"), [234567])
        self.assertEqual(n("fr", "quatre-vingt-dix-sept"), [97])
        self.assertEqual(n("fr", "soixante et onze"), [71])
        self.assertEqual(n("es", "vigésimo primero"), [21])
        self.assertEqual(n("ru", "двадцать первого"), [21])
        self.assertEqual(n("ko", "총 만 이천삼백사십오 원입니다."), [12345])
        self.assertEqual(n("zh", "三点一四"), [V.Decimal("3.14")])
        self.assertEqual(n("ru", "три целых четырнадцать сотых"), [V.Decimal("3.14")])

    def test_articles_are_numbers_only_in_context(self):
        self.assertEqual(V.numbers("fr", "Vous avez un rendez-vous demain."), [])
        self.assertEqual(V.numbers("fr", "Cela coûte un euro."), [1])
        self.assertEqual(V.numbers("de", "Das ist eine gute Idee."), [])
        self.assertEqual(V.numbers("de", "Es kostet eine Million."), [1_000_000])

    def test_missing(self):
        self.assertEqual(V.grade("de", "cardinal", 5, ""), (False, "missing"))
        self.assertEqual(V.grade("de", "cardinal", 5, "<UNSCOREABLE:missing_wav>"),
                         (False, "missing"))
        self.assertEqual(V.grade("de", "cardinal", 5, "Bitte notieren Sie das."),
                         (False, "missing"))
        self.assertEqual(V.grade("de", "cardinal", 5, "Bitte notieren Sie 6."),
                         (False, "value"))
        with self.assertRaises(ValueError):
            V.grade("pt", "cardinal", 5, "cinco")


#: (class, value, spoken-channel transcript, graded right?): the accepted English
#: wordings and the misreadings the strict grammar refuses.
EN_SPOKEN_CASES = [
    # cardinal: 'and', hyphens, 'a hundred', 'fifteen hundred'; scales strictly decreasing
    ("cardinal", 9799683, "we logged nine million seven hundred ninety-nine thousand six "
     "hundred and eighty-three attempts", True),
    ("cardinal", 9799683, "we logged nine million seven hundred and ninety nine thousand six "
     "hundred eighty three attempts", True),
    ("cardinal", 9799683, "we logged nine thousand seven hundred ninety nine thousand six "
     "hundred eighty three attempts", False),
    ("cardinal", 9799683, "we logged nine thousand seven hundred and ninety nine thousand six "
     "hundred eighty three attempts", False),
    ("cardinal", 512019, "five twelve thousand nineteen", False),
    ("cardinal", 174, "a hundred and seventy-four", True),
    ("cardinal", 1500, "fifteen hundred", True),
    ("cardinal", 3000450, "three million four hundred fifty", True),
    ("cardinal", 12005000, "twelve million five thousand", True),
    ("cardinal", 2006, "two thousand and six", True),
    ("cardinal", 99999999999, "ninety-nine billion nine hundred ninety-nine million nine "
     "hundred ninety-nine thousand nine hundred ninety-nine", True),
    ("cardinal", 94, "ninety-fourth", False),
    # ordinal: first..twelfth, -th / -ieth, hundredth / thousandth
    ("ordinal", 94, "the ninety-fourth visit", True),
    ("ordinal", 94, "the ninety four visit", False),
    ("ordinal", 12, "the twelfth visit", True),
    ("ordinal", 30, "the thirtieth visit", True),
    ("ordinal", 100, "the hundredth visit", True),
    ("ordinal", 101, "the one hundred and first visit", True),
    ("ordinal", 2500, "the two thousand five hundredth visit", True),
    ("ordinal", 10000, "the ten thousandth visit", True),
    # decimal: 'point' + digits ('oh', 'double'), whole part as a cardinal or in groups
    ("decimal", "779.75", "seven hundred seventy-nine point seven five", True),
    ("decimal", "631.33", "six thirty-one point three three", True),
    ("decimal", "304.3", "three oh four point three", True),
    ("decimal", "707.3", "seventy seven point three", False),
    ("decimal", "0.0075", "zero point zero zero seven five", True),
    ("decimal", "0.0075", "point oh oh seven five", True),
    ("decimal", "0.0075", "point double oh seven five", True),
    ("decimal", "4.944", "four point nine four five", False),
    # percent
    ("percent", "36.5", "thirty-six point five percent", True),
    ("percent", "36.5", "thirty-six point five per cent", True),
    ("percent", "0.25", "point two five percent", True),
    ("percent", "250", "two hundred and fifty percent", True),
    ("percent", "36.5", "thirty-six point five", False),
    # money: dollars [and] cents, cents alone, 'a dollar'
    ("money", "1569.04", "one thousand five hundred sixty-nine dollars and four cents", True),
    ("money", "1569.04", "one thousand five hundred sixty nine dollars four", True),
    ("money", "9976.04", "nine thousand nine hundred seventy six dollars zero four cents", True),
    ("money", "0.45", "forty-five cents", True),
    ("money", "3000.05", "three thousand dollars and five cents", True),
    ("money", "3000.00", "three thousand dollars", True),
    ("money", "1.50", "a dollar fifty", True),
    ("money", "1569.04", "one thousand five hundred sixty nine euros and four cents", False),
    ("money", "1569.04", "fifteen sixty nine dollars and four cents", False),
    ("money", "1405.86", "one thousand four hundred and five dollars and eighty cents", False),
    # measure: the unit's spoken name, not its letters
    ("measure", {"value": "174", "unit": "km"}, "a hundred and seventy four kilometres", True),
    ("measure", {"value": "25.8", "unit": "kg"}, "twenty five point eight kilos", True),
    ("measure", {"value": "66.1", "unit": "g"}, "sixty six point one g", False),
    ("measure", {"value": "66.7", "unit": "l"}, "sixty six point seven l long", False),
    ("measure", {"value": "42", "unit": "ml"}, "forty two millilitres", True),
    ("measure", {"value": "42", "unit": "ml"}, "forty two ml", False),
    ("measure", {"value": "42", "unit": "ml"}, "forty two millimeters", False),
    ("measure", {"value": "88.1", "unit": "°C"}, "eighty eight point one degrees celsius", True),
    ("measure", {"value": "88.1", "unit": "°C"}, "eighty eight point one degrees c", True),
    ("measure", {"value": "88.1", "unit": "°C"}, "eighty eight point one degrees", False),
    ("measure", {"value": "88", "unit": "°F"}, "eighty eight degrees fahrenheit", True),
    ("measure", {"value": "88", "unit": "°F"}, "eighty eight degrees celsius", False),
    ("measure", {"value": "88", "unit": "km/h"}, "eighty eight kilometers per hour", True),
    ("measure", {"value": "88", "unit": "km/h"}, "eighty eight k p h", True),
    ("measure", {"value": "88", "unit": "km"}, "eighty eight kilometers per hour", False),
    ("measure", {"value": "88", "unit": "mph"}, "eighty eight miles an hour", True),
    ("measure", {"value": "88", "unit": "mph"}, "eighty eight mph", True),
    ("measure", {"value": "12", "unit": "in"}, "twelve inches", True),
    ("measure", {"value": "12", "unit": "in"}, "twelve in the box", False),
    ("measure", {"value": "1", "unit": "ft"}, "a foot", True),
    ("measure", {"value": "244", "unit": "m"}, "two forty four mil of flour", False),
    # digits / telephone: digit words, 'oh', double / triple, groups
    ("digits", "56044", "five six zero four four", True),
    ("digits", "56044", "five six oh four four", True),
    ("digits", "56044", "fifty six oh forty four", True),
    ("digits", "55044", "double five oh four four", True),
    ("digits", "56044", "five six zero four four four", False),
    ("digits", "506", "fifty six", False),
    ("telephone", "2035652599", "two hundred three five hundred sixty five twenty five "
     "ninety nine", True),
    ("telephone", "3705425449", "three hundred seventy five hundred forty two fifty for "
     "forty nine", True),
    ("telephone", "8305711439", "eight thirty five seven one one four three nine", True),
    ("telephone", "8005550100", "eight hundred five five five oh one hundred", True),
    ("telephone", "8005552000", "eight oh oh five five five two thousand", True),
    ("telephone", "8005550000", "eight hundred five five five double oh double oh", True),
    ("telephone", "7075550000", "seventy seven five five five oh oh oh oh", False),
    ("telephone", "5137573561", "five one three seven five seven dash three five six one", False),
    # time: 'H M', 'oh', o'clock, a.m./p.m., half / quarter / M past|to H, noon, midnight
    ("time", [6, 47], "at six forty-seven a.m.", True),
    ("time", [6, 47], "at six forty seven pm", False),
    ("time", [12, 4], "at twelve o four pm", True),
    ("time", [9, 5], "at nine oh five", True),
    ("time", [9, 0], "at nine o'clock", True),
    ("time", [21, 0], "at nine p m", True),
    ("time", [9, 30], "at half past nine", True),
    ("time", [9, 15], "at quarter past nine", True),
    ("time", [9, 45], "at quarter to ten", True),
    ("time", [8, 50], "at ten to nine", True),
    ("time", [13, 26], "move it to one twenty six pm", True),
    ("time", [12, 0], "at twelve noon", True),
    ("time", [0, 0], "at midnight", True),
    ("time", [9, 47], "at nine forty", False),
    ("time", [9, 0], "at nine zero zero am", False),
    # date: month name, day (ordinal or cardinal), year in pairs or as one number
    ("date", [1984, 5, 14], "on may fourteenth nineteen eighty-four", True),
    ("date", [2024, 5, 14], "on may the fourteenth twenty twenty-four", True),
    ("date", [2006, 5, 14], "on the fourteenth of may two thousand and six", True),
    ("date", [2006, 5, 14], "on may fourteenth twenty oh six", True),
    ("date", [2006, 12, 20], "on december twenty two thousand and six", True),
    ("date", [1999, 7, 2], "since july two of nineteen ninety nine", True),
    ("date", [2006, 5, 14], "on may fifteenth two thousand six", False),
    ("date", [2006, 5, 14], "on june fourteenth two thousand six", False),
    ("date", [2006, 5, 14], "on may fourteenth twenty sixteen", False),
    # address: house number right before the street, as a cardinal or in groups
    ("address", {"number": 947, "street": "Maple Street"}, "at nine forty-seven maple street",
     True),
    ("address", {"number": 947, "street": "Maple Street"}, "at nine four seven maple street",
     True),
    ("address", {"number": 947, "street": "Maple Street"},
     "at nine hundred and forty seven maple street", True),
    ("address", {"number": 12345, "street": "Maple Street"},
     "at twelve thousand three hundred forty five maple street", True),
    ("address", {"number": 707, "street": "Cedar Lane"}, "at seventy seven cedar lane", False),
    ("address", {"number": 947, "street": "Maple Street"}, "at nine forty seven oak avenue",
     False),
]


class EnglishSpokenTests(unittest.TestCase):
    """`grade("en", ...)` on the spoken channel (lowercase words, no digits)."""

    def test_accepted_wordings_and_refused_misreadings(self):
        for cls, value, hyp, want in EN_SPOKEN_CASES:
            with self.subTest(cls=cls, hyp=hyp):
                self.assertEqual(V.grade("en", cls, value, hyp)[0], want)

    def test_spoken_readings_of_both_tiers_on_the_frozen_carriers(self):
        """The canonical reading of drawn values grades right, of corrupted ones wrong."""
        from utils.nsw_carriers import load_carriers
        carriers = load_carriers("en")
        for tier, classes in (("base", I.CLASSES), ("hard", tuple(I.HARD_PER_CLASS))):
            for cls in classes:
                recs = carriers[cls]
                rng = random.Random(f"spoken|{tier}|{cls}")
                for _ in range(N_VALUES):
                    carrier = recs[rng.randrange(len(recs))]["carrier"]
                    value, _ = I.draw_value(rng, cls, "en", tier=tier)
                    wrong = I.corrupt("en", cls, value, rng)
                    for v, want in ((value, True), (wrong, False)):
                        hyp = carrier.replace("{}", I.spoken("en", cls, v)).lower()
                        with self.subTest(tier=tier, cls=cls, hyp=hyp):
                            self.assertEqual(V.grade("en", cls, value, hyp)[0], want)

    def test_missing(self):
        self.assertEqual(V.grade("en", "cardinal", 5, ""), (False, "missing"))
        self.assertEqual(V.grade("en", "cardinal", 5, "please call us today"),
                         (False, "missing"))

    def test_written_channel_unit_mentions(self):
        u = V.unit_mentioned
        self.assertTrue(u("en", "in", "The shelf is 12 in wide."))
        self.assertTrue(u("en", "in", "The shelf is 12in. wide."))
        self.assertTrue(u("en", "in", "The shelf is twelve inches wide."))
        self.assertFalse(u("en", "in", "The shelf in the hall is 12 wide."))
        self.assertTrue(u("en", "km/h", "Drive at 50 km/h here."))
        self.assertTrue(u("en", "mg", "Take 250 mg daily."))
        self.assertTrue(u("en", "°F", "It reached 98.6 °F."))
        self.assertTrue(u("en", "lb", "It weighs 12 lbs."))


class CarrierTests(unittest.TestCase):
    def test_fixture_carriers_are_admitted(self):
        for lang, carriers in FIXTURES.items():
            for carrier in carriers:
                for cls in I.CLASSES:
                    with self.subTest(lang=lang, cls=cls, carrier=carrier):
                        self.assertEqual(K.check_carrier(carrier, lang, cls), [])

    def assertRefused(self, carrier, lang, cls, fragment):
        problems = K.check_carrier(carrier, lang, cls)
        self.assertTrue(any(fragment in p for p in problems), problems)

    def test_a_carrier_with_a_number_word_is_refused(self):
        self.assertRefused("Sie haben drei Termine, und {} ist der nächste.", "de", "cardinal",
                           "number words")
        self.assertRefused("Vos deux dossiers indiquent {} aujourd'hui.", "fr", "cardinal",
                           "number words")
        self.assertRefused("Votre second rendez-vous est {} aujourd'hui.", "fr", "cardinal",
                           "as a number")
        self.assertRefused("We have two records showing {} for you.", "en", "digits",
                           "number words")
        self.assertRefused("고객님 두 분의 기록은 {} 입니다.", "ko", "digits", "number words")
        self.assertRefused("请您记下一{}，以便后续查询。", "zh", "digits", "numeral character")

    def test_shape_and_class_word_rules(self):
        self.assertRefused("Bitte notieren Sie {} und {} heute.", "de", "money", "exactly one {}")
        self.assertRefused("Bitte notieren Sie 5 und {} heute.", "de", "money", "digit")
        self.assertRefused("Bitte notieren Sie{} für Ihre Unterlagen.", "de", "money", "stand alone")
        self.assertRefused("Bitte notieren Sie {} Euro für Ihre Unterlagen.", "de", "money",
                           "words a money grader reads")
        self.assertRefused("Der Termin ist am {} im März.", "de", "date", "words a date grader")
        self.assertRefused("Sie sind der Kunde Nummer {}.", "de", "ordinal", "word right after")
        self.assertRefused("Bitte notieren Sie {} jetzt", "de", "cardinal", "must end")
        self.assertRefused("Notieren Sie {}.", "de", "cardinal", "outside 4-30")
        self.assertRefused("Wir wohnen in der Straße {} seit Jahren.", "de", "address",
                           "words a address grader")
        self.assertRefused("系统显示的是{}元。", "zh", "money", "outside 8-60")

    def test_a_carrier_the_grader_reads_a_number_in_is_refused(self):
        self.assertRefused("Merci de noter {} dans un dossier neuf.", "fr", "cardinal",
                           "number words")
        self.assertRefused("이사 신청 번호는 {} 입니다.", "ko", "cardinal", "as a number")
        self.assertEqual(K.check_carrier("이번 달 청구 내역은 {} 입니다.", "ko", "cardinal"), [])

    def test_cli_check_freeze_load_and_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            drafts = Path(tmp) / "drafts" / "de"
            drafts.mkdir(parents=True)
            good = "Bitte notieren Sie {} für Ihre Unterlagen."
            rows = [{"lang": "de", "class": "money", "carrier": good, "domain": "banking",
                     "author": "money_1"},
                    {"lang": "de", "class": "money", "carrier": "Sie zahlen drei Euro {}.",
                     "domain": "banking", "author": "money_1"},
                    {"lang": "de", "class": "money", "carrier": good.upper().replace("{}", "{}"),
                     "domain": "retail", "author": "money_1"}]
            draft = drafts / "money_1.jsonl"
            draft.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                             encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                code = K.main(["check", str(draft), "--lang", "de", "--class", "money"])
            self.assertEqual(code, 1)
            self.assertIn("PASS 1 / 3", out.getvalue())
            self.assertIn("duplicate of line 1", out.getvalue())
            frozen = Path(tmp) / "carriers_de.jsonl"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(K.main(["freeze", str(drafts), str(frozen), "--lang", "de"]), 0)
            cells = K.load_carriers("de", frozen)
            self.assertEqual([r["carrier"] for r in cells["money"]], [good])
            self.assertEqual(cells["money"][0]["author"], "money_1")
            self.assertEqual(set(cells), set(I.CLASSES))
            sheet = Path(tmp) / "review.jsonl"
            self.assertEqual(K.sample(5, sheet, root=tmp), 1)
            row = json.loads(sheet.read_text(encoding="utf-8"))
            self.assertIn("example_spoken", row)

    def test_author_domains_split_the_ten(self):
        a, b = K.author_domains("de", "money", 1), K.author_domains("de", "money", 2)
        self.assertEqual(len(a), 5)
        self.assertEqual(set(a) | set(b), set(K.DOMAINS))
        self.assertEqual(a, K.author_domains("de", "money", 3))


if __name__ == "__main__":
    unittest.main()
