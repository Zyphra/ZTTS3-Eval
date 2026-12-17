"""Quanta family `numbers`: one written-number reading rule per quantum, all `check="asr"`.

Each quantum pairs a written number in a neutral carrier with its correct spoken reading and one specific
wrong reading (the foil), both as plain words, so the ASR content gate can tell the two renderings apart.
Where the number is an `utils.nsw_items` class (cardinal, decimal, ordinal, time), the written form and the
correct reading come from `written_form` / `spoken`, and every item is checked against the nsw value grader
(`utils.nsw_value.grade`: correct target accepted, foil target rejected) when it is made. The other quanta
(years, fractions, money scale letters, ranges, negative temperatures) use the small readers below.

Value pools are disjoint across quanta, so no written target or correct reading occurs in two quanta.
Carriers hold no digit, no number word and no 'to' / 'for' next to the slot (the ASR's homophones of
'two' / 'four'), and never start with the slot.
"""
from __future__ import annotations

import random
import re

from num2words import num2words

from scripts.prep.build_lik_probes import cardinal, magnitude_foil
from scripts.prep.quanta import Quantum, place
from utils.nsw_items import spoken, written_form
from utils.nsw_value import grade

FAMILY = "numbers"
DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")

#: Neutral carriers, 12 per kind; the slot `{}` takes the written target.
CARRIERS: dict[str, tuple[str, ...]] = {
    "quantity": (
        "The total on the report was {}.",
        "She wrote {} at the bottom of the form.",
        "The final figure was {} after the audit.",
        "The screen briefly showed {} before going dark.",
        "Our estimate settled at {} after the review.",
        "The spreadsheet listed {} in the last column.",
        "In the end, the tally reached {}.",
        "The analyst circled {} in red ink.",
        "His answer on the quiz was {}.",
        "The counter stopped at {} late last night.",
        "They agreed that {} was a fair estimate.",
        "The official result was {}, according to the board.",
    ),
    "ordinal": (
        "The team finished {} in the standings.",
        "She came {} out of the whole field.",
        "Today marks the {} anniversary of the founding.",
        "He was ranked {} on the final list.",
        "The {} edition of the guide is on the shelf.",
        "They celebrated the {} birthday of the club.",
        "The motion passed on the {} vote.",
        "Our table was {} in line for dinner.",
        "The {} chapter is the longest in the book.",
        "The runner crossed the line {} overall.",
        "This is the {} meeting of the council.",
        "Her entry placed {} in the regional contest.",
    ),
    "year": (
        "The house was built in {}.",
        "In {}, the town opened a new library.",
        "The festival began in {}.",
        "Records from {} were stored in the basement.",
        "The company moved its headquarters in {}.",
        "The treaty was signed in {}.",
        "The photograph dates from {}.",
        "That song topped the charts in {}.",
        "The bridge reopened in {} after repairs.",
        "Her debut novel appeared in {}.",
        "The museum's collection grew rapidly after {}.",
        "The law took effect in {}.",
    ),
    "time": (
        "The train leaves at {} every weekday.",
        "We agreed to meet outside at {}.",
        "The store closes at {} on Fridays.",
        "The bus arrived at {} instead of the usual time.",
        "His shift ended at {} yesterday.",
        "The call is booked at {}.",
        "The clock on the wall read {}.",
        "The ferry departs at {} sharp.",
        "The concert doors open at {}.",
        "The package was delivered at {}.",
        "The lecture begins at {} in the main hall.",
        "Her alarm went off at {} again.",
    ),
    "money": (
        "The startup raised {} in its latest round.",
        "The city approved {} in road repair funds.",
        "The painting fetched {} at auction.",
        "Their annual budget is roughly {}.",
        "The company reported {} in quarterly revenue.",
        "The contract is worth about {}.",
        "Investors put {} into the new fund.",
        "The renovation cost {} in total.",
        "The settlement came in at {}.",
        "The film earned {} during its opening weekend.",
        "The museum received a gift of {} from a donor.",
        "Officials estimated the damage at {}.",
    ),
    "measure": (
        "Add {} of a cup of milk to the batter.",
        "The recipe needs {} of a teaspoon of salt.",
        "We walked {} of a mile before the rain started.",
        "Fill the jar about {} of the way with water.",
        "She trimmed {} of an inch off the board.",
        "He poured {} of a liter into the bowl.",
        "The tank was {} of the way full by evening.",
        "Mix in {} of a pound of butter.",
        "They spent {} of an hour on the final scene.",
        "Only {} of the crowd stayed for the encore.",
        "Roughly {} of the budget went toward rent.",
        "The patch covered {} of the wall.",
    ),
    "temperature": (
        "The overnight low reached {} in the valley.",
        "The thermometer read {} at dawn.",
        "Temperatures dropped below {} by midnight.",
        "The forecast shows {} on Tuesday.",
        "Water in the trough froze at {} last winter.",
        "The freezer holds steady at {}.",
        "It was {} when the race began.",
        "The station recorded {} early in the morning.",
        "Inside the cave it stays near {} all year.",
        "The coldest day of the month hit {}.",
        "Pilots reported {} at cruising altitude.",
        "The lab keeps the samples at {}.",
    ),
}


# ----------------------------------------------------------------------------- readers
def digit_words(s: str) -> str:
    """Digits read one by one: "347" -> "three four seven"."""
    return " ".join(DIGIT_WORDS[int(c)] for c in s)


def year_words(y: int) -> str:
    """A year as read: 1984 -> "nineteen eighty-four", 1905 -> "nineteen oh five", 2008 -> "two thousand
    eight", 2045 -> "twenty forty-five" (num2words' year mode, without "and" and the hyphen after "oh")."""
    return num2words(y, lang="en", to="year").replace(" and ", " ").replace("oh-", "oh ")


_DENOMINATORS = {2: ("half", "halves"), 3: ("third", "thirds"), 4: ("quarter", "quarters"),
                 5: ("fifth", "fifths"), 6: ("sixth", "sixths"), 7: ("seventh", "sevenths"),
                 8: ("eighth", "eighths")}
#: The common fractions 1/2 .. 7/8 in lowest terms.
FRACTIONS = tuple(f"{a}/{b}" for b in range(2, 9) for a in range(1, b)
                  if all(a % p or b % p for p in range(2, a + 1)))


def fraction_words(frac: str) -> str:
    """A common fraction as read: "3/4" -> "three quarters" ("three fourths" is the accepted variant, never
    the foil), "1/2" -> "one half"."""
    a, b = (int(x) for x in frac.split("/"))
    return f"{DIGIT_WORDS[a]} {_DENOMINATORS[b][a != 1]}"


_SCALE_WORDS = {"M": "million", "B": "billion"}


def money_scale_words(value: str) -> tuple[str, str]:
    """"1.5M" -> ("one point five million dollars", "one point five M dollars")."""
    amount, letter = value[:-1], value[-1]
    num = spoken("en", "decimal", amount)
    return f"{num} {_SCALE_WORDS[letter]} dollars", f"{num} {letter} dollars"


# ----------------------------------------------------------------------------- pairs
def _ordinal(n: int) -> str:
    return spoken("en", "ordinal", n).replace(" and ", " ")


def _clock_written(value) -> str:
    """"3:05": the nsw time form without its AM/PM (a letter pair Kokoro may read as a word)."""
    return written_form("en", "time", value).split(" ")[0]


def _clock_said(value) -> str:
    return spoken("en", "time", value).rsplit(" ", 1)[0]


def _temp(value: dict) -> dict:
    return {"value": value["value"].lstrip("-"), "unit": value["unit"]}


#: quantum id -> value -> (written target, correct reading, foil reading).
PAIRS = {
    "num.d2": lambda n: (written_form("en", "cardinal", n), spoken("en", "cardinal", n), digit_words(str(n))),
    "num.d3": lambda n: (written_form("en", "cardinal", n), spoken("en", "cardinal", n), digit_words(str(n))),
    "num.thousands": lambda n: (written_form("en", "cardinal", n), spoken("en", "cardinal", n),
                                f"{cardinal(n // 1000)} {cardinal(n % 1000)}"),
    "num.millions": lambda n: (written_form("en", "cardinal", n), spoken("en", "cardinal", n), magnitude_foil(n)),
    "num.billions": lambda n: (written_form("en", "cardinal", n), spoken("en", "cardinal", n), cardinal(n // 1000)),
    "num.zero_groups": lambda n: (written_form("en", "cardinal", n), spoken("en", "cardinal", n),
                                  cardinal(n // 10 ** 6 * 10 ** 6 + n % 1000 * 1000)),
    "num.decimal": lambda v: (written_form("en", "decimal", v), spoken("en", "decimal", v),
                              f"{cardinal(int(v.split('.')[0]))} {cardinal(int(v.split('.')[1]))}"),
    "num.decimal_lead0": lambda v: (written_form("en", "decimal", v), spoken("en", "decimal", v),
                                    "zero point " + digit_words(v.split(".")[1].lstrip("0"))),
    "num.year19": lambda y: (str(y), year_words(y), cardinal(y)),
    "num.year20": lambda y: (str(y), year_words(y), digit_words(str(y))),
    "num.ordinal_irreg": lambda n: (written_form("en", "ordinal", n), _ordinal(n), cardinal(n)),
    "num.fraction": lambda f: (f, fraction_words(f), " slash ".join(DIGIT_WORDS[int(x)] for x in f.split("/"))),
    "num.clock": lambda v: (_clock_written(v), _clock_said(v), f"{cardinal(v[0])} {cardinal(v[1])}"),
    "num.money_scale": lambda v: (f"${v}", *money_scale_words(v)),
    "num.range": lambda v: (f"{v[0]}\u2013{v[1]}", f"{cardinal(v[0])} to {cardinal(v[1])}",
                            f"{cardinal(v[0])} {cardinal(v[1])}"),
    "num.negative_temp": lambda v: (written_form("en", "measure", v), spoken("en", "measure", v),
                                    spoken("en", "measure", _temp(v))),
}

#: Quanta whose values are an nsw class: the grader must accept the correct target and reject the foil.
NSW_CLASS = {"num.d2": "cardinal", "num.d3": "cardinal", "num.thousands": "cardinal",
             "num.millions": "cardinal", "num.billions": "cardinal", "num.zero_groups": "cardinal",
             "num.decimal": "decimal", "num.decimal_lead0": "decimal", "num.ordinal_irreg": "ordinal",
             "num.clock": "time"}


# ----------------------------------------------------------------------------- value draws
def _sample(rng: random.Random, k: int, pool) -> list:
    """`k` distinct values of a finite pool (all of it, shuffled, when it is smaller)."""
    return rng.sample(list(pool), min(k, len(pool)))


def _distinct(rng: random.Random, k: int, draw) -> list:
    """`k` distinct values of `draw(rng)` over a pool far larger than `k`."""
    out, seen = [], set()
    while len(out) < k:
        v = draw(rng)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _lead(rng: random.Random, digits: int) -> int:
    """A leading digit group of `digits` digits (1-3)."""
    return rng.randint(10 ** (digits - 1), 10 ** digits - 1)


def _thousands(rng):
    """4-6 digits, the low group 100-999 (zeros are `num.zero_groups`), 1,900-1,999 left to the years."""
    while True:
        n = _lead(rng, rng.randint(1, 3)) * 1000 + rng.randint(100, 999)
        if not 1900 <= n <= 1999:
            return n


def _millions(rng):
    return _lead(rng, rng.randint(1, 3)) * 10 ** 6 + rng.randint(1, 999) * 1000 + rng.randint(1, 999)


def _billions(rng):
    return _lead(rng, rng.randint(1, 3)) * 10 ** 9 + rng.randint(1, 999) * 10 ** 6


def _zero_groups(rng):
    return _lead(rng, rng.randint(1, 3)) * 10 ** 6 + rng.randint(1, 999)


def _decimal(rng):
    return f"{rng.randint(1, 99)}.{rng.randint(1, 9)}{rng.randint(1, 9)}"


def _money(rng):
    return f"{rng.randint(1, 99)}.{rng.randint(1, 9)}{rng.choice('MB')}"


ORDINAL_POOL = tuple(n for n in range(1, 1000) if n % 10 in (1, 2, 3) and not 11 <= n % 100 <= 13)
LEAD0_POOL = tuple([f"0.0{a}" for a in range(1, 10)] + [f"0.00{a}" for a in range(1, 10)]
                   + [f"0.0{a}{b}" for a in range(1, 10) for b in range(1, 10)])
CLOCK_POOL = tuple((h, m) for h in range(1, 13) for m in range(1, 10))
RANGE_POOL = tuple((a, b) for b in range(10, 101, 10) for a in sorted(set(range(1, 10)) | set(range(5, b, 5)))
                   if a < b)
TEMP_POOL = tuple({"value": f"-{n}", "unit": u} for u in ("°C", "°F") for n in range(2, 46))
FRACTION_REPEATS = 4   # 21 fractions x 4 carriers = 84 items


def _fraction_draw(rng: random.Random, k: int) -> list[tuple[str, int]]:
    """(fraction, carrier index) pairs: every fraction once per round, each time in another carrier."""
    carriers = {f: rng.sample(range(len(CARRIERS["measure"])), FRACTION_REPEATS) for f in FRACTIONS}
    out = []
    for r in range(FRACTION_REPEATS):
        out += [(f, carriers[f][r]) for f in rng.sample(FRACTIONS, len(FRACTIONS))]
    return out[:k]


# ----------------------------------------------------------------------------- items
def item(qid: str, i: int, template: str, value) -> dict:
    """One asr item of quantum `qid` for `value` in `template`; nsw-class items are graded here."""
    written, said, foil = PAIRS[qid](value)
    text, _ = place(template, written)
    correct_target, foil_target = said.lower(), foil.lower()
    cls = NSW_CLASS.get(qid)
    if cls and not (grade("en", cls, value, correct_target)[0] and not grade("en", cls, value, foil_target)[0]):
        raise AssertionError(f"{qid} {value!r}: nsw grader does not separate {said!r} from {foil!r}")
    return {"uid": f"{qid}_{i:03d}", "text": text,
            "correct_spoken": place(template, said)[0], "foil_spoken": place(template, foil)[0],
            "correct_target": correct_target, "foil_target": foil_target,
            "contrast": f"{written}: {correct_target} -> {foil_target}",
            "value": list(value) if isinstance(value, tuple) else value}


def _maker(qid: str, kind: str, draw):
    """`make(rng, k)`: values from `draw(rng, k)` (or (value, carrier index) pairs), carriers cycled in a
    seeded order so every prefix of the items spreads over the carriers. Draws come from a generator seeded
    by `rng` and the quantum id, so quanta made from equally seeded generators draw uncorrelated values."""
    templates = CARRIERS[kind]

    def make(rng: random.Random, k: int) -> list[dict]:
        rng = random.Random(f"{qid}:{rng.getrandbits(64)}")
        drawn = draw(rng, k)
        order = rng.sample(range(len(templates)), len(templates))
        pairs = drawn if qid == "num.fraction" else [(v, order[i % len(order)]) for i, v in enumerate(drawn)]
        return [item(qid, i, templates[c], v) for i, (v, c) in enumerate(pairs)]

    return make


_NUM = r"(?<![\d.,$:/\u2013-])"          # no digit, separator, currency or dash right before the number
_END = r"(?![\d%/:\u2013-]|[.,]\d)"      # nor right after it
_CARD_END = r"(?![\d%/:\u2013-]|[.,]\d|st\b|nd\b|rd\b|th\b|s\b)"


def _q(qid, title, skill, kind, draw, freq_regex):
    return Quantum(id=qid, family=FAMILY, title=title, skill=skill, make=_maker(qid, kind, draw),
                   check="asr", freq_regex=freq_regex)


QUANTA: tuple[Quantum, ...] = (
    _q("num.d2", "2-digit cardinals", "A two-digit number is read as one cardinal (47: forty-seven), not "
       "digit by digit (four seven).", "quantity", lambda rng, k: _sample(rng, k, range(10, 100)),
       _NUM + r"[1-9]\d" + _CARD_END),
    _q("num.d3", "3-digit cardinals", "A three-digit number is read as a cardinal (347: three hundred "
       "forty-seven), not digit by digit (three four seven).", "quantity",
       lambda rng, k: _sample(rng, k, range(100, 1000)), _NUM + r"[1-9]\d\d" + _CARD_END),
    _q("num.thousands", "Thousands with a comma", "A 4-6 digit number written with a thousands comma is read "
       "with 'thousand' (4,347: four thousand three hundred forty-seven), not as two numbers split at the "
       "comma (four three hundred forty-seven).", "quantity", lambda rng, k: _distinct(rng, k, _thousands),
       _NUM + r"[1-9]\d{0,2},\d{3}" + _END),
    _q("num.millions", "Millions", "A 7-9 digit number is read with 'million' (7,412,305: seven million four "
       "hundred twelve thousand ...), not with its two leading groups read as one thousands number (seven "
       "thousand four hundred twelve thousand ...).", "quantity", lambda rng, k: _distinct(rng, k, _millions),
       _NUM + r"[1-9]\d{0,2}(?:,\d{3}){2}" + _END),
    _q("num.billions", "Billions", "A 10-12 digit number is read with 'billion' (3,200,000,000: three billion "
       "two hundred million), not one scale short (three million two hundred thousand).", "quantity",
       lambda rng, k: _distinct(rng, k, _billions), _NUM + r"[1-9]\d{0,2}(?:,\d{3}){3}" + _END),
    _q("num.zero_groups", "Internal zero groups", "A zero thousands group is skipped (3,000,050: three "
       "million fifty), the next group keeps its own scale (not three million fifty thousand).", "quantity",
       lambda rng, k: _distinct(rng, k, _zero_groups),
       _NUM + r"[1-9]\d{0,2}(?:,\d{3})*,000(?:,\d{3})*,(?!000)\d{3}" + _END),
    _q("num.decimal", "Decimals", "A decimal is read with 'point' and its fraction digit by digit (3.14: "
       "three point one four), not as two numbers (three fourteen).", "quantity",
       lambda rng, k: _distinct(rng, k, _decimal), _NUM + r"[1-9]\d?\.\d\d" + r"(?![\d.,]\d|\d)"),
    _q("num.decimal_lead0", "Decimals with leading zeros", "Zeros right after the decimal point are read "
       "(0.05: zero point zero five), not dropped (zero point five).", "quantity",
       lambda rng, k: _sample(rng, k, LEAD0_POOL), _NUM + r"0\.0+[1-9]\d?" + r"(?![\d.,]\d|\d)"),
    _q("num.year19", "Years 1900-1999", "A 20th-century year is read in pairs (1984: nineteen eighty-four), "
       "not as a cardinal (one thousand nine hundred eighty-four).", "year",
       lambda rng, k: _sample(rng, k, range(1900, 2000)), _NUM + r"19\d\d" + _END),
    _q("num.year20", "Years 2001-2099", "A 21st-century year is read as a year (2008: two thousand eight, "
       "2045: twenty forty-five), not digit by digit (two zero zero eight).", "year",
       lambda rng, k: _sample(rng, k, range(2001, 2100)), _NUM + r"20(?!00)\d\d" + _END),
    _q("num.ordinal_irreg", "Ordinals -st/-nd/-rd", "An ordinal ending in 1st/2nd/3rd is read as an ordinal "
       "(22nd: twenty-second), not as the cardinal (twenty-two).", "ordinal",
       lambda rng, k: _sample(rng, k, ORDINAL_POOL), r"(?<![\d.,])(?:\d*[02-9])?(?:1st|2nd|3rd)\b"),
    _q("num.fraction", "Common fractions", "A common fraction is read as a fraction (3/4: three quarters, "
       "or three fourths), not with the slash spoken (three slash four).", "measure", _fraction_draw,
       r"(?<![\d/.,])(?:" + "|".join(FRACTIONS) + r")(?![\d/])"),
    _q("num.clock", "Clock times h:0m", "A clock time with minutes 01-09 is read with 'oh' (3:05: three oh "
       "five), not without it (three five).", "time", lambda rng, k: _sample(rng, k, CLOCK_POOL),
       r"(?<![\d:.])(?:1[0-2]|0?[1-9]):0[1-9](?![\d:])"),
    _q("num.money_scale", "Money with M/B scale", "A dollar amount with a scale letter is read with the scale "
       "word ($1.5M: one point five million dollars), not the letter (one point five M dollars).", "money",
       lambda rng, k: _distinct(rng, k, _money), r"\$\d{1,3}(?:\.\d{1,2})?\s?[MB]\b"),
    _q("num.range", "Numeric ranges", "A range with an en dash is read with 'to' (5\u201310: five to ten), "
       "not as two bare numbers (five ten).", "quantity", lambda rng, k: _sample(rng, k, RANGE_POOL),
       _NUM + r"\d{1,3}[\u2013-]\d{1,3}" + _END),
    _q("num.negative_temp", "Negative temperatures", "A negative temperature is read with 'minus' (-5 \u00b0C: "
       "minus five degrees Celsius), not without its sign (five degrees Celsius).", "temperature",
       lambda rng, k: _sample(rng, k, TEMP_POOL), r"(?<![\w.])[-\u2212\u2013]\d{1,3}(?:\.\d)?\s?\u00b0\s?[CF]\b"),
)
