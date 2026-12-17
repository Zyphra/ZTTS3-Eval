"""Ladder families of `nsw` (English): `nsw_units` (class `measure`), `nsw_magnitude`
(`cardinal`) and `nsw_money` (`money`), each a grid of the subclasses the Zonos3 final
run's checkpoints keep failing, so every subclass gets its own learning curve.

* `nsw_units`: unit (`UNITS`: 20 base units incl. negative temperatures, 16 compound /
  scientific ones) x number form (`one`, `integer`, `decimal`). Every value is read
  twice, in a COHERENT carrier (a sentence where the quantity makes sense: cooking for
  g / ml, weather for degrees, roads for km/h ...) and in an INCOHERENT twin (the same
  written value in a carrier of another unit kind); the twins share `pair_key` and
  the prompt, so the effect of context is a paired difference.
* `nsw_magnitude`: `scale` (thousand .. trillion) x `zero_pattern` (`full`
  41,286,903; `gap` 98,000,177; `round_two` 3,500,000; `round_top` 39,000,000,000) x
  `comma` (thousands separators or none; trillions only with them), in carriers that
  fit the scale.
* `nsw_money`: `currency` (USD EUR GBP JPY INR) x `form` (symbol, ISO code before or
  after) x `cents` x `comma` x `magnitude` (`under_1k`, `thousands`, `millions`,
  `abbrev` $1.5M / €750K, `unit_price` $3.49/lb).

Carriers are authored in `assets/nsw/ladder_carriers_en.jsonl`, one JSON per line
`{"family", "domain", "fits", "carrier"}` (`fits`: the subclasses the sentence suits:
units, scales or money magnitudes; a `unit_price` carrier also lists the units its
goods are sold by, `per`) and admitted by `check_ladder_carrier`
(`utils.nsw_carriers.check_carrier` plus the ladder rules). Values are drawn here,
seeded; the grader is the `nsw` one (`scripts/score/score_nsw.py`: the spoken channel
`utils.nsw_value.grade`, which reads dict money values in their currency, negative
measures after 'minus', scale words after a decimal and the ladder units)."""
import json
import os
import re
from collections import Counter
from decimal import Decimal

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CARRIERS = "assets/nsw/ladder_carriers_en.jsonl"
FAMILY_CLASS = {"nsw_units": "measure", "nsw_magnitude": "cardinal", "nsw_money": "money"}
WORDS = (8, 20)                       # carrier length in words, slot excluded


# --- units ------------------------------------------------------------------------------
class Unit:
    """`ints`: integer ranges, one per integer drawn (cycled); `dec`: (lowest, highest
    whole part, fraction-digit choices); `neg`: (ints, dec) of the negative values."""
    __slots__ = ("sym", "kind", "set", "words", "ints", "dec", "neg")

    def __init__(self, sym, kind, uset, words, ints, dec, neg=None):
        self.sym, self.kind, self.set, self.words = sym, kind, uset, words
        self.ints, self.dec, self.neg = ints, dec, neg


UNITS = (
    Unit("kg", "mass", "base", ("kilogram", "kilograms"), ((2, 9), (10, 45), (2, 25), (12, 40)), (0, 29, (1,))),
    Unit("g", "mass", "base", ("gram", "grams"), ((5, 95), (100, 500), (10, 99), (150, 450)), (0, 49, (1,))),
    Unit("mg", "mass", "base", ("milligram", "milligrams"), ((5, 95), (100, 900), (10, 80), (200, 1000)), (0, 9, (1, 2))),
    Unit("lb", "mass", "base", ("pound", "pounds"), ((2, 9), (10, 70), (3, 30), (12, 50)), (0, 49, (1,))),
    Unit("oz", "mass", "base", ("ounce", "ounces"), ((2, 9), (10, 24), (3, 16), (10, 32)), (0, 15, (1,))),
    Unit("km", "length", "base", ("kilometer", "kilometers"), ((2, 9), (10, 99), (100, 950), (1000, 4800)), (0, 99, (1,))),
    Unit("m", "length", "base", ("meter", "meters"), ((2, 9), (10, 99), (100, 800), (12, 60)), (0, 49, (1, 2))),
    Unit("cm", "length", "base", ("centimeter", "centimeters"), ((2, 9), (10, 99), (100, 250), (15, 80)), (0, 99, (1,))),
    Unit("mm", "length", "base", ("millimeter", "millimeters"), ((2, 9), (10, 99), (100, 600), (12, 50)), (0, 9, (1,))),
    Unit("mi", "length", "base", ("mile", "miles"), ((2, 9), (10, 99), (100, 900), (1000, 2800)), (0, 49, (1,))),
    Unit("ft", "length", "base", ("foot", "feet"), ((2, 9), (10, 99), (100, 900), (1000, 9500)), (0, 49, (1,))),
    Unit("in", "length", "base", ("inch", "inches"), ((2, 9), (10, 72), (3, 30), (12, 65)), (0, 49, (1, 2))),
    Unit("yd", "length", "base", ("yard", "yards"), ((2, 9), (10, 99), (100, 400), (15, 60)), (0, 29, (1,))),
    Unit("l", "volume", "base", ("liter", "liters"), ((2, 9), (10, 60), (2, 25), (12, 80)), (0, 19, (1, 2))),
    Unit("ml", "volume", "base", ("milliliter", "milliliters"), ((5, 95), (100, 750), (10, 60), (150, 500)), (0, 9, (1,))),
    Unit("gal", "volume", "base", ("gallon", "gallons"), ((2, 9), (10, 25), (3, 15), (12, 60)), (0, 19, (1,))),
    Unit("°C", "temperature", "base", ("degree Celsius", "degrees Celsius"),
         ((2, 9), (10, 38), (10, 30), (15, 42)), (0, 39, (1,)),
         neg=(((2, 9), (10, 30), (3, 15), (10, 40)), (0, 25, (1,)))),
    Unit("°F", "temperature", "base", ("degree Fahrenheit", "degrees Fahrenheit"),
         ((2, 9), (10, 99), (30, 80), (60, 105)), (0, 99, (1,)),
         neg=(((2, 9), (10, 40), (3, 20), (5, 30)), (0, 29, (1,)))),
    Unit("km/h", "speed", "base", ("kilometer per hour", "kilometers per hour"),
         ((10, 99), (100, 130), (20, 90), (30, 120)), (0, 49, (1,))),
    Unit("mph", "speed", "base", ("mile per hour", "miles per hour"),
         ((10, 99), (10, 75), (20, 70), (25, 85)), (0, 49, (1,))),
    Unit("m/s", "speed", "compound", ("meter per second", "meters per second"),
         ((2, 9), (10, 40), (3, 25)), (0, 29, (1,))),
    Unit("m²", "area", "compound", ("square meter", "square meters"), ((10, 99), (100, 450), (15, 95)), (0, 99, (1,))),
    Unit("km²", "area", "compound", ("square kilometer", "square kilometers"),
         ((10, 99), (100, 950), (1000, 9800)), (0, 99, (1,))),
    Unit("sq ft", "area", "compound", ("square foot", "square feet"), ((100, 950), (1000, 4500), (200, 900)), (0, 99, (1,))),
    Unit("kWh", "energy", "compound", ("kilowatt hour", "kilowatt hours"), ((10, 99), (100, 950), (150, 700)), (0, 49, (1,))),
    Unit("kW", "energy", "compound", ("kilowatt", "kilowatts"), ((2, 9), (10, 99), (100, 400)), (0, 49, (1,))),
    Unit("kcal", "energy", "compound", ("kilocalorie", "kilocalories"), ((100, 950), (1000, 2900), (150, 600)), (0, 99, (1,))),
    Unit("GB", "data", "compound", ("gigabyte", "gigabytes"), ((2, 9), (16, 512), (10, 99)), (0, 9, (1,))),
    Unit("MB", "data", "compound", ("megabyte", "megabytes"), ((10, 99), (100, 950), (20, 500)), (0, 99, (1,))),
    Unit("TB", "data", "compound", ("terabyte", "terabytes"), ((2, 9), (10, 20), (2, 16)), (0, 9, (1,))),
    Unit("Hz", "frequency", "compound", ("hertz", "hertz"), ((20, 99), (100, 950), (1000, 9000)), (0, 99, (1,))),
    Unit("kHz", "frequency", "compound", ("kilohertz", "kilohertz"), ((10, 99), (100, 990), (500, 1700)), (0, 99, (1,))),
    Unit("GHz", "frequency", "compound", ("gigahertz", "gigahertz"), ((2, 6), (2, 9), (2, 5)), (0, 5, (1, 2))),
    Unit("mg/dL", "concentration", "compound", ("milligram per deciliter", "milligrams per deciliter"),
         ((60, 99), (100, 300), (70, 180)), (0, 9, (1, 2))),
    Unit("mmol/L", "concentration", "compound", ("millimole per liter", "millimoles per liter"),
         ((2, 9), (10, 25), (3, 15)), (0, 19, (1,))),
    Unit("mg/L", "concentration", "compound", ("milligram per liter", "milligrams per liter"),
         ((2, 9), (10, 99), (2, 50)), (0, 9, (1, 2))),
)
UNIT = {u.sym: u for u in UNITS}
#: Number forms per unit: base units 9 values, compound ones 7; a temperature 8
#: positive and 12 negative ones (the probe's weakest reading), interleaved.
_FORMS = {"base": ("one",) + ("integer", "decimal") * 4,
          "compound": ("one",) + ("integer", "decimal") * 3,
          "positive": ("one",) + ("integer", "decimal") * 3 + ("integer",),
          "negative": ("one",) + ("integer", "decimal") * 5 + ("integer",)}


def unit_plan(unit):
    """`[(number_form, negative)]` of the values of `unit`."""
    if not unit.neg:
        return [(f, False) for f in _FORMS[unit.set]]
    pos, neg = _FORMS["positive"], _FORMS["negative"]
    out = [x for k in range(len(pos)) for x in ((pos[k], False), (neg[k], True))]
    return out + [(f, True) for f in neg[len(pos):]]


def _frac(rng, k):
    """`k` fraction digits, the last one non-zero (the written form is the value)."""
    return "".join(rng.choice("0123456789") for _ in range(k - 1)) + rng.choice("123456789")


def _num_value(rng, form, ints, dec, k):
    """A positive value string of `form`; `k`: the index among the integers drawn."""
    if form == "one":
        return "1"
    if form == "integer":
        lo, hi = ints[k % len(ints)]
        return str(rng.randint(lo, hi))
    lo, hi, places = dec
    return f"{rng.randint(lo, hi)}.{_frac(rng, rng.choice(places))}"


def unit_values(unit, rng):
    """`[(value str, number_form, negative)]` of one unit (`unit_plan`), distinct values."""
    out, seen, k_int = [], set(), {False: 0, True: 0}
    for form, neg in unit_plan(unit):
        ints, dec = unit.neg if neg else (unit.ints, unit.dec)
        while True:
            v = _num_value(rng, form, ints, dec, k_int[neg])
            v = "-" + v if neg else v
            if v not in seen:
                break
        k_int[neg] += form == "integer"
        seen.add(v)
        out.append((v, form, neg))
    return out


def written_number(v):
    """A value string as written: integers from 1,000 grouped, '-' kept."""
    sign, v = ("-", v[1:]) if v.startswith("-") else ("", v)
    if "." in v:
        return sign + v
    return sign + f"{int(v):,}"


def spoken_number(v):
    """A non-negative value string as read ('two point zero five', 'forty-one million ...')."""
    from utils import nsw_items as NI
    return NI.decimal_words("en", v) if "." in v else NI.cardinal_words("en", int(v))


def measure_written(v, unit):
    return f"{written_number(v)} {unit}"


def measure_spoken(v, unit):
    neg = v.startswith("-")
    a = v.lstrip("-")
    one, many = UNIT[unit].words
    return ("minus " if neg else "") + f"{spoken_number(a)} {one if a == '1' else many}"


# --- magnitudes -------------------------------------------------------------------------
SCALES = (("thousand", 3), ("million", 6), ("billion", 9), ("trillion", 12))
ZERO_PATTERNS = ("full", "gap", "round_two", "round_top")
#: Scales written without separators too; a 13-digit run is not read as a number.
NO_COMMA_SCALES = ("thousand", "million", "billion")


def magnitude_cells():
    return [(s, z, c) for s, _ in SCALES for z in ZERO_PATTERNS
            for c in ((True, False) if s in NO_COMMA_SCALES else (True,))]


def magnitude_value(rng, scale, pattern, k):
    """An integer whose top group multiplies `scale` (10^e), lower groups per `pattern`:
    `full` all lower groups 100-999; `gap` the lowest group non-zero and a zero group
    above it (thousands: the lowest group under 100, 7,045); `round_two` the group under
    the top non-zero, the rest zero (thousands: a multiple of a hundred, 41,200);
    `round_top` every lower group zero. The top group has 1, 2 or 3 digits by `k`
    (round_top: 1 digit once in five, there are only nine such values); a one-digit top
    of the thousands is 3-9, so no value reads as a year."""
    e = dict(SCALES)[scale]
    digits = (1, 2, 3, 2, 3) if pattern == "round_top" else (1, 2, 3)
    lo, hi = {1: (3 if e == 3 else 1, 9), 2: (10, 99), 3: (100, 999)}[digits[k % len(digits)]]
    top = rng.randint(lo, hi)
    n = e // 3
    if pattern == "full":
        low = [rng.randint(100, 999) for _ in range(n)]
    elif pattern == "gap":
        if n == 1:
            low = [rng.randint(1, 99)]
        else:
            low = [0 if rng.random() < 0.6 else rng.randint(1, 999) for _ in range(n - 1)] + \
                  [rng.randint(1, 999)]
            if all(low[:-1]):
                low[rng.randrange(n - 1)] = 0
    elif pattern == "round_two":
        low = [rng.randint(1, 9) * 100] if n == 1 else \
            [rng.choice((rng.randint(1, 9) * 100, rng.randint(1, 999)))] + [0] * (n - 1)
    else:
        low = [0] * n
    v = top
    for g in low:
        v = v * 1000 + g
    return v


# --- money ------------------------------------------------------------------------------
CURRENCIES = {
    # code: (symbol, unit (singular, plural), hundredth (singular, plural) or None)
    "USD": ("$", ("dollar", "dollars"), ("cent", "cents")),
    "EUR": ("€", ("euro", "euros"), ("cent", "cents")),
    "GBP": ("£", ("pound", "pounds"), ("penny", "pence")),
    "JPY": ("¥", ("yen", "yen"), None),
    "INR": ("₹", ("rupee", "rupees"), None),
}
#: Items per currency (the yen and the rupee have no cents, ISO-code forms, abbreviated
#: scales or unit prices, so fewer cells).
MONEY_PER_CURRENCY = {"USD": 150, "EUR": 130, "GBP": 130, "JPY": 95, "INR": 95}
MONEY_MAGNITUDES = ("under_1k", "thousands", "millions", "abbrev", "unit_price")
ABBREV = {"K": ("thousand", 3), "M": ("million", 6), "B": ("billion", 9)}
#: Unit prices: per unit -> (written after '/', key of utils.nsw_value.EN_SPOKEN_UNITS).
PER_UNITS = {"USD": ("lb", "oz", "gal"), "EUR": ("kg", "l"), "GBP": ("kg", "l")}
PER_WRITTEN = {"lb": "lb", "oz": "oz", "gal": "gal", "kg": "kg", "l": "L"}
_PER_WORD = {"lb": "pound", "oz": "ounce", "gal": "gallon", "kg": "kilogram", "l": "liter"}


def money_cells(cur):
    """`{magnitude: [cell dict]}` of one currency, in a fixed order."""
    forms = ("symbol", "code_before", "code_after") if cur in ("USD", "EUR", "GBP") else ("symbol",)
    cents = (True, False) if CURRENCIES[cur][2] else (False,)
    cells = {"under_1k": [{"form": f, "cents": c, "comma": "na"} for c in cents for f in forms]}
    big = [{"form": f, "cents": c, "comma": m} for m in (True, False) for c in cents for f in forms]
    cells["thousands"] = big
    if cur != "INR":                  # rupee millions are written in lakh / crore groups
        cells["millions"] = big
    if cur in PER_UNITS:
        cells["abbrev"] = [{"form": "symbol", "cents": False, "comma": "na", "suffix": s, "mantissa": m}
                           for s, m in (("K", "int"), ("M", "dec"), ("M", "int"), ("B", "dec"))]
        cells["unit_price"] = [{"form": "symbol", "cents": c, "comma": "na", "per": p}
                               for c in (True, False) for p in PER_UNITS[cur]]
    return cells


_MONEY_WHOLE = {"under_1k": ((1, 9), (10, 99), (100, 999)), "thousands": ((1000, 9999), (10000, 99999)),
                "millions": ((10 ** 6, 10 ** 7 - 1), (10 ** 7, 10 ** 8 - 1), (10 ** 8, 10 ** 9 - 1)),
                "unit_price": ((1, 19),)}
#: The yen and the rupee have one cell under a thousand: no one-digit amounts (too few).
_MONEY_WHOLE_NO_CENTS = {"under_1k": ((10, 99), (100, 999))}


def money_value(rng, cur, mag, cell, k):
    """`(amount str, written, said)` of one money cell; `k` picks the whole-part range."""
    sym, (one, many), sub = CURRENCIES[cur]
    if mag == "abbrev":
        word, e = ABBREV[cell["suffix"]]
        if cell["mantissa"] == "dec":
            mant = f"{rng.randint(1, 9)}.{rng.randint(1, 9)}"
        else:
            mant = str(rng.randint(100, 999) if e == 3 else rng.randint(2, 99))
        amount = str(int(Decimal(mant) * 10 ** e))
        return amount, f"{sym}{mant}{cell['suffix']}", f"{spoken_number(mant)} {word} {many}"
    ranges = (_MONEY_WHOLE_NO_CENTS if sub is None else {}).get(mag, _MONEY_WHOLE[mag])
    lo, hi = ranges[k % len(ranges)]
    whole = rng.randint(lo, hi)
    cents = rng.randint(1, 99) if cell["cents"] else 0
    amount = f"{whole}.{cents:02d}" if cell["cents"] else str(whole)
    num = (f"{whole:,}" if cell["comma"] is not False else str(whole)) + \
        (f".{cents:02d}" if cell["cents"] else "")
    said = f"{spoken_number(str(whole))} {one if whole == 1 else many}"
    if cents:
        said += f" and {spoken_number(str(cents))} {sub[0] if cents == 1 else sub[1]}"
    if cell["form"] == "code_before":
        written = f"{cur} {num}"
    elif cell["form"] == "code_after":
        written = f"{num} {cur}"
    else:
        written = f"{sym}{num}"
    if mag == "unit_price":
        written += f"/{PER_WRITTEN[cell['per']]}"
        said += f" per {_PER_WORD[cell['per']]}"
    return amount, written, said


# --- carriers ---------------------------------------------------------------------------
def family_subclasses(family):
    """The `fits` a carrier of `family` may name."""
    if family == "nsw_units":
        return set(UNIT)
    if family == "nsw_magnitude":
        return {s for s, _ in SCALES}
    if family == "nsw_money":
        return set(MONEY_MAGNITUDES)
    raise ValueError(f"unknown ladder family {family!r}")


def load_ladder_carriers(path=None):
    """`{family: [record]}` from `CARRIERS`, in file order."""
    out = {f: [] for f in FAMILY_CLASS}
    with open(path or os.path.join(REPO, CARRIERS), encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            bad = set(rec["fits"]) - family_subclasses(rec["family"])
            if bad or not rec["fits"]:
                raise ValueError(f"{path or CARRIERS}:{i}: fits {sorted(bad) or 'nothing'} "
                                 f"outside {rec['family']}")
            if ("unit_price" in rec["fits"]) != bool(rec.get("per")) or \
                    set(rec.get("per", ())) - set(PER_WRITTEN):
                raise ValueError(f"{path or CARRIERS}:{i}: a unit_price carrier (only) names "
                                 f"its units, `per` in {sorted(PER_WRITTEN)}")
            out[rec["family"]].append(rec)
    return out


_WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
#: Words a carrier may not hold besides `utils.nsw_carriers.check_carrier`'s: every
#: currency word and code of `CURRENCIES` (money), scale words (all), and the spoken
#: unit names of every ladder unit (units).
_LADDER_BANNED = {
    "nsw_money": re.compile(r"\b(?:dollars?|cents?|euros?|pounds?|pence|penny|pennies|yen|rupees?|"
                            r"paisa|paise|sterling|quid|bucks?|usd|eur|gbp|jpy|inr)\b", re.I),
    "all": re.compile(r"\b(?:hundreds?|thousands?|millions?|billions?|trillions?|grand|"
                      r"dozens?|half|quarter|minus|negative)\b", re.I)}


def check_ladder_carrier(rec):
    """Every reason `rec` (a carrier record) is not admitted; empty when it is."""
    from utils.nsw_carriers import check_carrier
    from utils.nsw_value import EN_SPOKEN_UNITS
    carrier, family = rec["carrier"], rec["family"]
    problems = list(check_carrier(carrier, "en", FAMILY_CLASS[family]))
    bare = carrier.replace("{}", " ")
    n = len(_WORD_RE.findall(bare))
    if not WORDS[0] <= n <= WORDS[1]:
        problems.append(f"{n} words, outside {WORDS[0]}-{WORDS[1]}")
    if carrier.lstrip().startswith("{}"):
        problems.append("the slot opens the sentence")
    if not carrier.rstrip().endswith("."):
        problems.append("does not end with a full stop")
    for key in (family, "all"):
        rx = _LADDER_BANNED.get(key)
        if rx and rx.search(bare):
            problems.append(f"holds {rx.search(bare).group()!r}")
    if family == "nsw_units":
        folded = bare.casefold()
        for unit, pats in EN_SPOKEN_UNITS.items():
            for p in pats:
                m = re.search(r"(?<![^\W\d_])(?:" + p + r")(?![^\W\d_])", folded)
                if m:
                    problems.append(f"names the unit {unit} ({m.group()!r})")
    return problems


def _deck(recs, rng):
    recs = list(recs)
    rng.shuffle(recs)
    return recs


def _spread(groups):
    """Interleave `{key: [x]}` so each key is spread evenly over the order (item k of a
    key of length L sits at (k + 0.5) / L), keys in their given order on ties."""
    keyed = [((k + 0.5) / len(xs), gi, x) for gi, xs in enumerate(groups.values())
             for k, x in enumerate(xs)]
    return [x for _, _, x in sorted(keyed, key=lambda t: (t[0], t[1]))]


def _counts(items, fields):
    return {f: dict(sorted(Counter(str(it[f]) for it in items).items())) for f in fields}


def _item(family, k, cls, rec, value, written, said, prompt, **fields):
    from utils import nsw_items as NI
    carrier = rec["carrier"]
    it = {"uttid": f"{family.replace('_', '')}_en_{k:04d}", "text": carrier.replace("{}", written),
          "class": cls, "category": cls, "carrier": carrier, "written": written, "value": value,
          "domain": rec.get("domain", ""),
          **{f: prompt[f] for f in ("source_uttid", "prompt_text", "clean_source_wav")}}
    it.update({**NI.en_norm_fields(carrier, cls, value, written=written, said=said),
               "semiotic_class": cls, **fields})
    return it


def _src(family, path, items, fields, carriers, selection):
    from scripts.prep.build_eval_sets import rel, sha256_file
    from utils.nsw_items import EN_GRADER
    cls = FAMILY_CLASS[family]
    return {"kind": "nsw_ladder", "family": family, "class": cls, "carriers": rel(path),
            "carriers_sha256": sha256_file(path), "carriers_available": len(carriers),
            "carriers_used": len({it["carrier"] for it in items}), "n_items": len(items),
            "counts": _counts(items, fields),
            "grader": {"spoken": "utils.nsw_value.grade('en', class, value, spoken transcript)",
                       "written": f"utils.nsw_value.grade_en (utils.nsw_items.EN_GRADER[{cls!r}] "
                                  f"= {EN_GRADER[cls]!r})",
                       "scorer": "scripts/score/score_nsw.py"},
            "selection": selection}


def _setup(family, lang, n):
    if lang != "en":
        raise SystemExit(f"[build] {family}: English only, not {lang!r}")
    if n != FAMILY_N[family]:
        raise SystemExit(f"[build] {family}/{lang}: n={n}, the ladder has {FAMILY_N[family]} items")
    path = os.path.join(REPO, CARRIERS)
    return path, load_ladder_carriers(path)[family]


# --- families ---------------------------------------------------------------------------
def _unit_pairs(lang, seed):
    from scripts.prep.build_eval_sets import rng_for
    return {u.sym: unit_values(u, rng_for("nsw_units", lang, seed, u.sym, "values")) for u in UNITS}


FAMILY_N = {"nsw_units": 2 * sum(len(unit_plan(u)) for u in UNITS),
            "nsw_magnitude": 600,
            "nsw_money": sum(MONEY_PER_CURRENCY.values())}


def texts_nsw_units(lang, n, seed, pool):
    """`nsw_units`: per unit its values (`unit_values`), each read in a coherent carrier
    (one whose `fits` names the unit, dealt from a seeded deck) and in an incoherent
    twin (a carrier whose `fits` holds no unit of the same kind, from its own seeded
    deck). Twins are adjacent, share `pair_key` and the prompt; units are spread evenly
    over the order (`_spread`), so any prefix keeps the unit mix."""
    from scripts.prep.build_eval_sets import pick_prompts_cycled, rng_for
    path, carriers = _setup("nsw_units", lang, n)
    pairs = {}
    for u in UNITS:
        own = [r for r in carriers if u.sym in r["fits"]]
        foreign = [r for r in carriers if not any(UNIT[f].kind == u.kind for f in r["fits"])]
        if not own or not foreign:
            raise SystemExit(f"[build] nsw_units: no {'coherent' if not own else 'incoherent'} "
                             f"carrier for {u.sym}")
        own = _deck(own, rng_for("nsw_units", lang, seed, u.sym, "carriers"))
        foreign = _deck(foreign, rng_for("nsw_units", lang, seed, u.sym, "foreign"))
        pairs[u.sym] = [(u, v, form, neg, own[k % len(own)], foreign[k % len(foreign)])
                        for k, (v, form, neg) in enumerate(_unit_pairs(lang, seed)[u.sym])]
    order = _spread(pairs)
    prompts = pick_prompts_cycled(pool, len(order), rng_for("nsw_units", lang, seed, "prompts"))
    items = []
    for i, ((u, v, form, neg, coh, inc), p) in enumerate(zip(order, prompts)):
        value = {"value": v, "unit": u.sym}
        written, said = measure_written(v, u.sym), measure_spoken(v, u.sym)
        twins = ((True, coh), (False, inc)) if i % 2 == 0 else ((False, inc), (True, coh))
        for coherent, rec in twins:
            items.append(_item("nsw_units", len(items) + 1, "measure", rec, value, written, said, p,
                               unit=u.sym, unit_kind=u.kind, unit_set=u.set, number_form=form,
                               negative=neg, coherent=coherent, pair_key=f"{u.sym}|{v}"))
    src = _src("nsw_units", path, items,
               ("unit", "unit_kind", "unit_set", "number_form", "negative", "coherent"), carriers,
               "per unit: values drawn by nsw_ladders.unit_values (seeded per unit); each value in "
               "a coherent carrier (fits the unit) and an incoherent twin (fits no unit of its "
               "kind), both from seeded decks re-dealt when short; twins adjacent with one "
               "FLEURS-R prompt; units spread evenly over the order")
    return items, src


def texts_nsw_magnitude(lang, n, seed, pool):
    """`nsw_magnitude`: the cells `scale x zero_pattern x comma` (`magnitude_cells`)
    round-robin; per scale, carriers whose `fits` name it, dealt from a seeded deck;
    values by `magnitude_value` from one seeded stream."""
    from scripts.prep.build_eval_sets import pick_prompts_cycled, rng_for
    from utils import nsw_items as NI
    path, carriers = _setup("nsw_magnitude", lang, n)
    cells = magnitude_cells()
    decks = {s: _deck([r for r in carriers if s in r["fits"]],
                      rng_for("nsw_magnitude", lang, seed, s, "carriers")) for s, _ in SCALES}
    vrng = rng_for("nsw_magnitude", lang, seed, "values")
    prompts = pick_prompts_cycled(pool, n, rng_for("nsw_magnitude", lang, seed, "prompts"))
    items, dealt, seen = [], Counter(), set()
    for i in range(n):
        scale, pattern, comma = cells[i % len(cells)]
        while True:
            v = magnitude_value(vrng, scale, pattern, i // len(cells))
            if (v, comma) not in seen:
                break
        seen.add((v, comma))
        deck = decks[scale]
        rec = deck[dealt[scale] % len(deck)]
        dealt[scale] += 1
        written = f"{v:,}" if comma else str(v)
        items.append(_item("nsw_magnitude", i + 1, "cardinal", rec, v, written,
                           NI.cardinal_words("en", v), prompts[i], scale=scale,
                           zero_pattern=pattern, comma=comma, n_digits=len(str(v))))
    src = _src("nsw_magnitude", path, items, ("scale", "zero_pattern", "comma", "n_digits"),
               carriers, "cells scale x zero_pattern x comma round-robin (trillions only with "
               "separators); values by nsw_ladders.magnitude_value from one seeded stream, "
               "distinct; per scale, carriers fitting it in a seeded deck; FLEURS-R prompts in "
               "seeded cycles")
    return items, src


def texts_nsw_money(lang, n, seed, pool):
    """`nsw_money`: per currency `MONEY_PER_CURRENCY` items cycling its magnitudes and,
    within a magnitude, its cells (`money_cells`: form x cents x comma, abbreviation
    suffixes, per units); currencies spread evenly over the order (`_spread`). Per
    magnitude (unit prices: per unit sold by), carriers whose `fits` (`per`) name it,
    dealt from a seeded deck."""
    from scripts.prep.build_eval_sets import pick_prompts_cycled, rng_for
    path, carriers = _setup("nsw_money", lang, n)
    decks = {m: _deck([r for r in carriers if m in r["fits"]],
                      rng_for("nsw_money", lang, seed, m, "carriers"))
             for m in MONEY_MAGNITUDES if m != "unit_price"}
    decks.update({("unit_price", u): _deck([r for r in carriers if u in r.get("per", ())],
                                           rng_for("nsw_money", lang, seed, "unit_price", u,
                                                   "carriers")) for u in PER_WRITTEN})
    plan = {}
    for cur, k_cur in MONEY_PER_CURRENCY.items():
        cells = money_cells(cur)
        mags = [m for m in MONEY_MAGNITUDES if m in cells]
        vrng = rng_for("nsw_money", lang, seed, cur, "values")
        rows, seen = [], set()
        for k in range(k_cur):
            mag = mags[k % len(mags)]
            j = k // len(mags)
            cell = cells[mag][j % len(cells[mag])]
            while True:
                amount, written, said = money_value(vrng, cur, mag, cell, j // len(cells[mag]))
                if written not in seen:
                    break
            seen.add(written)
            rows.append((cur, mag, cell, amount, written, said))
        plan[cur] = rows
    order = _spread(plan)
    prompts = pick_prompts_cycled(pool, n, rng_for("nsw_money", lang, seed, "prompts"))
    items, dealt = [], Counter()
    for (cur, mag, cell, amount, written, said), p in zip(order, prompts):
        key = ("unit_price", cell["per"]) if mag == "unit_price" else mag
        deck = decks[key]
        rec = deck[dealt[key] % len(deck)]
        dealt[key] += 1
        value = {"amount": amount, "currency": cur}
        if "per" in cell:
            value["per"] = cell["per"]
        items.append(_item("nsw_money", len(items) + 1, "money", rec, value, written, said, p,
                           currency=cur, form=cell["form"], cents=cell["cents"],
                           comma=cell["comma"], magnitude=mag,
                           scale_suffix=cell.get("suffix"), per_unit=cell.get("per")))
    src = _src("nsw_money", path, items,
               ("currency", "form", "cents", "comma", "magnitude", "scale_suffix", "per_unit"),
               carriers, "per currency MONEY_PER_CURRENCY items cycling its magnitudes, within a "
               "magnitude its cells (nsw_ladders.money_cells); amounts drawn from one seeded "
               "stream per currency, written forms distinct; currencies spread evenly; per "
               "magnitude, carriers fitting it in a seeded deck; FLEURS-R prompts in seeded cycles")
    return items, src
