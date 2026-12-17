"""nsw_units / nsw_magnitude / nsw_money (scripts/prep/families/nsw_ladders.py,
assets/nsw/ladder_carriers_en.jsonl) against the nsw grader: every item's canonical
reading, as the spoken channel hears it, grades right in its carrier, and every
realistic misreading of it (unit dropped or spelled out, scale word dropped, swapped
or repeated, minus or cents dropped, wrong currency ...) grades wrong."""
import re
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.families import nsw_ladders as L  # noqa: E402
from utils import nsw_items as NI  # noqa: E402
from utils import nsw_value as V  # noqa: E402

POOL = [{"source_uttid": f"p{i}", "prompt_text": f"prompt {i}", "clean_source_wav": f"w{i}.wav"}
        for i in range(13)]
BUILT = {}


def build(family, seed=0):
    import scripts.prep.build_eval_sets as B
    with mock.patch.object(B, "_short_prompt_silent", return_value=False):
        return getattr(L, f"texts_{family}")("en", L.FAMILY_N[family], seed, POOL)


def setUpModule():
    for family in L.FAMILY_N:
        BUILT[family] = build(family)


def heard(text):
    """A sentence as the spoken channel's ASR writes it: lowercase words, no punctuation."""
    s = text.lower().replace("-", " ")
    s = re.sub(r"[^\w\s']", " ", s)
    return " ".join(s.split())


def say(item, reading):
    return heard(item["carrier"].replace("{}", reading))


def digit_words(digits):
    return " ".join(NI.cardinal_words("en", int(d)) for d in digits)


#: Wrong spoken names of each unit: its letters, a confusable unit, ASR garbles.
UNIT_FOILS = {
    "kg": ("k g", "grams"), "g": ("g", "kilograms", "jes"), "mg": ("m g", "grams"),
    "lb": ("l b", "kilograms"), "oz": ("o z", "grams"), "km": ("k m", "meters"),
    "m": ("m", "miles"), "cm": ("c m", "meters"), "mm": ("m m", "mill", "meters"),
    "mi": ("m i", "meters"), "ft": ("f t", "fit"), "in": ("in", "i n"), "yd": ("y d", "meters"),
    "l": ("l", "milliliters"), "ml": ("m l", "mill", "liters"), "gal": ("g a l", "liters"),
    "°C": ("degrees", "c", "degrees fahrenheit"), "°F": ("degrees", "f", "degrees celsius",
                                                       "degrees firmhouse"),
    "km/h": ("kilometers", "k m h", "miles per hour"), "mph": ("miles", "kilometers per hour"),
    "m/s": ("meters", "m s"), "m²": ("meters", "m two"), "km²": ("kilometers", "k m two"),
    "sq ft": ("feet", "s q f t"), "kWh": ("kilowatts", "k w h"), "kW": ("kilowatt hours", "k w"),
    "kcal": ("k c a l", "kilograms"), "GB": ("g b", "megabytes"), "MB": ("m b", "gigabytes"),
    "TB": ("t b", "gigabytes"), "Hz": ("h z", "kilohertz"), "kHz": ("k h z", "hertz"),
    "GHz": ("g h z", "megahertz"), "mg/dL": ("milligrams", "m g d l"),
    "mmol/L": ("millimoles", "m m o l l"), "mg/L": ("milligrams", "m g l")}


def unit_foils(item):
    v, unit = item["value"]["value"], item["value"]["unit"]
    a, minus = v.lstrip("-"), "minus " if v.startswith("-") else ""
    num = L.spoken_number(a)
    words = L.UNIT[unit].words[0 if a == "1" else 1]
    out = [minus + num] + [f"{minus}{num} {x}" for x in UNIT_FOILS[unit]]
    if minus:
        out.append(f"{num} {words}")
    if "." in a:
        out.append(f"{minus}{num.replace(' point ', ' ')} {words}")
    elif int(a) >= 10:
        out.append(f"{minus}{digit_words(a)} {words}")
    return out


_NEXT_SCALE = {"thousand": "million", "million": "thousand", "billion": "million",
               "trillion": "billion"}


def magnitude_foils(item):
    said, scale = NI.cardinal_words("en", item["value"]), item["scale"]
    return [said.replace(f" {scale}", "", 1),                       # scale word dropped
            said.replace(f" {scale}", f" {_NEXT_SCALE[scale]}", 1),   # scale word swapped
            said.replace(f" {scale}", f" {scale} {scale}", 1),        # scale word repeated
            digit_words(str(item["value"]))]                          # digit by digit


def money_foils(item):
    value, said = item["value"], item["nsw"][0]["accepted"][0]
    cur = value["currency"]
    _, (one, many), sub = L.CURRENCIES[cur]
    cur_words = {one, many} | (set(sub) if sub else set())
    per = ""
    if " per " in said:
        said, per = said.split(" per ")
        per = " per " + per
    words = said.split()
    out = [" ".join(w for w in words if w not in cur_words) + per,                  # no currency
           " ".join("euros" if cur == "USD" and w in (one, many) else
                    "dollars" if w in (one, many) else
                    "cents" if sub and w in sub else w for w in words) + per,      # wrong one
           " ".join([many] + [w for w in words if w not in (one, many)]) + per]  # symbol first
    if item["cents"]:
        out.append(said.split(" and ")[0] + per)                                 # cents dropped
    if per:
        out.append(said)                                                         # per unit dropped
    if item["magnitude"] == "abbrev":
        word = L.ABBREV[item["scale_suffix"]][0]
        out += [said.replace(f" {word}", f" {item['scale_suffix'].lower()}"),     # letter read
                said.replace(f" {word}", "")]                                     # scale dropped
    else:
        whole = value["amount"].split(".")[0]
        head = said.split(f" {one if whole == '1' else many}")[0]
        rest = said[len(head):]
        if len(whole) >= 3:                                                      # digit dropped
            out.append(NI.cardinal_words("en", int(whole[0] + whole[2:])) + rest + per)
        if len(whole) >= 4:
            out.append(digit_words(whole) + rest + per)                            # digit by digit
        for scale in ("million", "thousand"):
            if f" {scale}" in head:
                out.append(said.replace(f" {scale}", f" {scale} {scale}", 1) + per)  # repeated
                break
    return out


FOILS = {"nsw_units": unit_foils, "nsw_magnitude": magnitude_foils, "nsw_money": money_foils}
#: 'hundred' before the tens / units of its group, where British English says 'and'.
_AND_RE = re.compile(r"\bhundred (?=(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
                     r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
                     r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b)")


class LadderGradingTests(unittest.TestCase):
    def test_canonical_readings_grade_right_in_their_carriers(self):
        for family, (items, _) in BUILT.items():
            for it in items:
                with self.subTest(uttid=it["uttid"], text=it["text"]):
                    hyp = heard(it["gold_spoken"])
                    self.assertEqual(V.grade("en", it["class"], it["value"], hyp), (True, "ok"), hyp)

    def test_reading_variants_grade_right(self):
        for family, (items, _) in BUILT.items():
            for it in items:
                said = it["nsw"][0]["accepted"][0]
                variants = [_AND_RE.sub("hundred and ", said)]
                if family == "nsw_money":
                    cur = it["value"]["currency"]
                    unit = L.CURRENCIES[cur][1]
                    pre = {"USD": "us ", "GBP": "british ", "JPY": "japanese ", "INR": "indian "}
                    if cur in pre:
                        variants.append(re.sub(rf"\b({unit[0]}|{unit[1]})\b", pre[cur] + r"\1",
                                               said, count=1))
                if family == "nsw_units" and said.startswith("minus "):
                    variants.append("negative " + said[len("minus "):])
                for v in variants:
                    with self.subTest(uttid=it["uttid"], reading=v):
                        self.assertTrue(V.grade("en", it["class"], it["value"], say(it, v))[0])

    def test_misreadings_grade_wrong(self):
        for family, (items, _) in BUILT.items():
            for it in items:
                foils = FOILS[family](it)
                self.assertTrue(foils, it["uttid"])
                for foil in foils:
                    with self.subTest(uttid=it["uttid"], text=it["text"], foil=foil):
                        self.assertFalse(V.grade("en", it["class"], it["value"], say(it, foil))[0])

    def test_written_channel_grades_the_gold_reading_right(self):
        """score_norm.py builds `utils.norm_eval.ItemSpec` from every item and score_nsw
        grades it by `utils.nsw_value.grade_en` when there is no spoken transcript."""
        from utils import norm_eval as N
        for family, (items, _) in BUILT.items():
            for it in items:
                with self.subTest(uttid=it["uttid"]):
                    r = N.score_item(N.ItemSpec(it), it["gold_spoken"])
                    self.assertEqual(V.grade_en(it, it["gold_spoken"], units=N._units(r["spans"])),
                                     (True, "ok"))

    def test_written_channel_names_every_unit(self):
        """score_nsw grades every item on the written channel too: the unit check
        (`utils.nsw_value.unit_mentioned`) knows each ladder unit's written form."""
        for it in BUILT["nsw_units"][0]:
            with self.subTest(uttid=it["uttid"]):
                self.assertEqual(V.grade_en(it, it["text"], units=[{"verdict": "correct"}]),
                                 (True, "ok"))
                if "{} in " not in it["carrier"]:    # '42 in its tank': 'in' after a number
                    bare = it["carrier"].replace("{}", it["value"]["value"])
                    self.assertEqual(V.grade_en(it, bare, units=[{"verdict": "correct"}]),
                                     (False, "value"))


class LadderCarrierTests(unittest.TestCase):
    def test_every_carrier_is_admitted(self):
        carriers = L.load_ladder_carriers()
        for family, recs in carriers.items():
            self.assertTrue(recs, family)
            for rec in recs:
                with self.subTest(carrier=rec["carrier"]):
                    self.assertEqual(L.check_ladder_carrier(rec), [])
        keys = Counter(rec["carrier"] for recs in carriers.values() for rec in recs)
        self.assertEqual([c for c, k in keys.items() if k > 1], [])

    def test_refused_carriers(self):
        for family, carrier in (("nsw_units", "Add {} of flour and stir it into the gigabytes."),
                                ("nsw_money", "With the yen this strong, the jacket costs {} here."),
                                ("nsw_magnitude", "{} people came to see the parade in the park."),
                                ("nsw_magnitude", "The show drew {} people, a trillion more than ever.")):
            self.assertTrue(L.check_ladder_carrier({"family": family, "carrier": carrier}), carrier)


class LadderFamilyTests(unittest.TestCase):
    def test_deterministic_sized_and_complete(self):
        for family, (items, src) in BUILT.items():
            again, _ = build(family)
            self.assertEqual(items, again)
            self.assertNotEqual(items, build(family, seed=1)[0])
            self.assertEqual(len(items), L.FAMILY_N[family])
            self.assertEqual(src["n_items"], len(items))
            prefix = family.replace("_", "")
            self.assertEqual([it["uttid"] for it in items],
                             [f"{prefix}_en_{k:04d}" for k in range(1, len(items) + 1)])
            for it in items:
                self.assertEqual(it["text"], it["carrier"].replace("{}", it["written"]))
                self.assertEqual(it["category"], it["class"])
                self.assertEqual(it["semiotic_class"], it["class"])
                self.assertEqual(it["nsw"][0]["written"], it["written"])
                self.assertIn(it["source_uttid"], {p["source_uttid"] for p in POOL})
        with self.assertRaises(SystemExit):
            L.texts_nsw_units("de", L.FAMILY_N["nsw_units"], 0, POOL)

    def test_subclasses_have_curve_sized_counts(self):
        main = {"nsw_units": ("unit_kind", "number_form", "coherent", "negative", "unit_set"),
                "nsw_magnitude": ("scale", "zero_pattern", "comma"),
                "nsw_money": ("currency", "form", "cents", "comma", "magnitude")}
        for family, fields in main.items():
            items = BUILT[family][0]
            for f in fields:
                counts = Counter(str(it[f]) for it in items)
                with self.subTest(family=family, field=f):
                    self.assertGreaterEqual(min(counts.values()), 40, counts)
        units = Counter(it["unit"] for it in BUILT["nsw_units"][0])
        self.assertEqual(set(units), set(L.UNIT))
        self.assertGreaterEqual(min(units.values()), 14)

    def test_prefixes_keep_the_mix(self):
        units = BUILT["nsw_units"][0]
        self.assertEqual({it["unit"] for it in units[:2 * len(L.UNITS)]}, set(L.UNIT))
        mag = BUILT["nsw_magnitude"][0]
        cells = L.magnitude_cells()
        self.assertEqual({(it["scale"], it["zero_pattern"], it["comma"]) for it in mag[:len(cells)]},
                         set(cells))
        money = BUILT["nsw_money"][0]
        self.assertEqual({it["currency"] for it in money[:10]}, set(L.CURRENCIES))
        self.assertEqual({it["magnitude"] for it in money[:60]}, set(L.MONEY_MAGNITUDES))

    def test_unit_twins_differ_only_in_context(self):
        items = BUILT["nsw_units"][0]
        carriers = {r["carrier"]: r for r in L.load_ladder_carriers()["nsw_units"]}
        pairs = defaultdict(list)
        for it in items:
            pairs[it["pair_key"]].append(it)
        self.assertEqual(len(pairs), len(items) // 2)
        for k, (a, b) in ((k, v) for k, v in pairs.items()):
            with self.subTest(pair=k):
                self.assertEqual(abs(int(a["uttid"][-4:]) - int(b["uttid"][-4:])), 1)
                self.assertEqual({a["coherent"], b["coherent"]}, {True, False})
                for f in ("value", "written", "source_uttid", "unit", "number_form", "negative"):
                    self.assertEqual(a[f], b[f])
                coh, inc = (a, b) if a["coherent"] else (b, a)
                kind = L.UNIT[coh["unit"]].kind
                self.assertIn(coh["unit"], carriers[coh["carrier"]]["fits"])
                self.assertFalse(any(L.UNIT[f].kind == kind for f in carriers[inc["carrier"]]["fits"]))

    def test_values_follow_their_subclass(self):
        for it in BUILT["nsw_units"][0]:
            v = it["value"]["value"]
            self.assertEqual(it["negative"], v.startswith("-"))
            self.assertEqual(it["number_form"], "one" if v.lstrip("-") == "1" else
                             "decimal" if "." in v else "integer")
        for it in BUILT["nsw_magnitude"][0]:
            v, e = it["value"], dict(L.SCALES)[it["scale"]]
            self.assertTrue(10 ** e <= v < 10 ** (e + 3))
            groups = f"{v:,}".split(",")[1:]
            low = [int(g) for g in groups]
            pattern = it["zero_pattern"]
            if pattern == "round_top":
                self.assertFalse(any(low))
            elif pattern == "full":
                self.assertTrue(all(g >= 100 for g in low))
            elif pattern == "gap":
                self.assertTrue(low[-1] and (0 in low or low[-1] < 100))
            else:
                self.assertTrue(low[0] and not any(low[1:]))
            self.assertEqual("," in it["written"], it["comma"])
            self.assertEqual(it["n_digits"], len(str(v)))
        money_carriers = {r["carrier"]: r for r in L.load_ladder_carriers()["nsw_money"]}
        for it in BUILT["nsw_money"][0]:
            self.assertIn(it["magnitude"], money_carriers[it["carrier"]]["fits"])
            if it["per_unit"]:
                self.assertIn(it["per_unit"], money_carriers[it["carrier"]]["per"])
            amount = it["value"]["amount"]
            self.assertEqual(it["cents"], "." in amount)
            if it["comma"] is False:
                self.assertGreaterEqual(int(amount.split(".")[0]), 1000)
                self.assertNotIn(",", it["written"])
            if it["form"] != "symbol":
                self.assertIn(it["currency"], it["written"])


if __name__ == "__main__":
    unittest.main()
