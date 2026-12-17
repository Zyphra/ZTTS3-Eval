"""Alphanumeric-entity items: carrier sentences with a digit/letter/money/date/address span.

The point of the family is that these spans are where a TTS front-end decides how
to *read* a string, and where an ASR-based scorer can grade the span alone rather
than the whole sentence: "Your order number is 48102." is scoreable as the five
digits, independent of how the carrier was read.

This module is the live source of the generator. It was extracted verbatim from
``scripts/run_41_alphanumeric.py`` (CARRIERS / CONFUSABLE / NATO / verbalize /
make_items) when that driver was archived, so item text for a given seed is
unchanged from the published runs.

Two conditioning arms, as before:
  ``raw``       the written form goes to the SUT ("$4,567.89") -- the SUT's own
                front-end is under test;
  ``frontend``  the harness expands the span to words first -- a legitimate arm
                only when declared and compared within itself, because shipping
                text normalization in front of the SUT and reporting the result
                as the SUT's number measures the front-end.
"""
import random

#: category -> carrier sentences. `{}` is the entity slot. Three carriers per
#: category so a scorer sees the span in more than one prosodic position.
CARRIERS = {
    "digits": ["Your order number is {}.", "The reference is {}.",
               "Please confirm the code {}."],
    "telephone": ["You can reach us at {}.", "The callback number is {}.",
                  "Please dial {} for support."],
    "characters": ["Your confirmation code is {}.", "The booking reference is {}.",
                   "Please quote {} when you call."],
    "money": ["Your balance is {}.", "The total comes to {}.",
              "You will be charged {}."],
    "date": ["Your appointment is on {}.", "The deadline is {}.",
             "It ships on {}."],
    "address": ["The package goes to {}.", "Our office is at {}.",
                "Please deliver to {}."],
}

#: The six categories, in build order.
CATEGORIES = tuple(CARRIERS)

# B/D/P/T/V/M/N are the confusable set the alphanumeric spec calls for: they
# differ only in a short burst/nasal cue that a codec band-limits away.
CONFUSABLE = "BDPTVMN"

#: NATO spelling alphabet, used by the `frontend` arm. Letter names ("en" for N)
#: collide with English function words and an ASR writes the word instead, which
#: manufactures failures that look like SUT regressions; I and O are omitted
#: because their NATO words are themselves common words.
NATO = {"A": "alpha", "B": "bravo", "C": "charlie", "D": "delta",
        "E": "echo", "F": "foxtrot", "G": "golf", "H": "hotel",
        "J": "juliett", "K": "kilo", "L": "lima", "M": "mike",
        "N": "november", "P": "papa", "Q": "quebec", "R": "romeo",
        "S": "sierra", "T": "tango", "U": "uniform", "V": "victor",
        "W": "whiskey", "X": "xray", "Y": "yankee", "Z": "zulu"}

DIGIT_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
               "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}


def verbalize(entity: str, cat: str, arm: str = "frontend") -> str:
    """Expand an entity to its spoken form -- the `frontend` conditioning arm.

    Expands exactly the normalization-shaped part (digit strings, phone numbers,
    letters) using the same conventions the gold uses. It cannot fix
    confusable-letter articulation, which is acoustic; that is why both arms are
    run. Categories whose written form is already its reading order (money, date,
    address) pass through unchanged.
    """
    if cat in ("digits", "telephone", "characters"):
        toks = []
        for ch in entity:
            if ch.isdigit():
                toks.append(DIGIT_WORDS[ch])
            elif ch.upper() in NATO:
                toks.append(NATO[ch.upper()])
            elif ch in "-()":
                toks.append(",")          # group boundary -> prosodic pause
        out = " ".join(toks).replace(" , ", ", ").strip(" ,")
        return out
    return entity


def make_items(n_per_cat: int, seed: int, arm: str = "raw") -> list[dict]:
    """`n_per_cat` items for each of the six categories, in `CARRIERS` order.

    One `random.Random(seed)` drives every draw in a fixed order, so the same
    seed reproduces the same items -- including the carrier choice, which is
    drawn last for each item.
    """
    rng = random.Random(seed)
    out = []
    for cat in CARRIERS:
        for k in range(n_per_cat):
            if cat == "digits":
                ent = "".join(rng.choice("0123456789")
                              for _ in range(rng.choice([5, 6, 8])))
                spoken = " ".join(ent)
            elif cat == "telephone":
                ent = (f"({rng.randint(200, 989)}) {rng.randint(200, 989)}-"
                       f"{rng.randint(1000, 9999)}")
                spoken = ent
            elif cat == "characters":
                ent = "".join(rng.choice(CONFUSABLE if rng.random() < 0.6
                                         else "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")
                              for _ in range(rng.choice([6, 8, 10])))
                spoken = ent
            elif cat == "money":
                ent = f"${rng.randint(1, 9999)}.{rng.randint(0, 99):02d}"
                spoken = ent
            elif cat == "date":
                ent = (f"{rng.choice(['January', 'March', 'July', 'October'])} "
                       f"{rng.randint(1, 28)}, {rng.randint(1990, 2026)}")
                spoken = ent
            else:
                ent = (f"{rng.randint(1, 9999)} "
                       f"{rng.choice(['Oak', 'Main', 'Cedar', 'Pine'])} "
                       f"{rng.choice(['Street', 'Avenue', 'Road'])}")
                spoken = ent
            carrier = rng.choice(CARRIERS[cat])
            if arm == "frontend":
                spoken = verbalize(ent, cat, arm)
            # `written` is the span exactly as it lands in the sentence, which is
            # not always `entity`: the `raw` arm already spaces digit strings
            # ("109032" -> "1 0 9 0 3 2"), and the `frontend` arm replaces the
            # span wholesale. A scorer grading the span needs the form that was
            # actually sent, and the grader's gold is still `entity`.
            out.append({"item_id": f"{cat}_{k:04d}", "category": cat,
                        "entity": ent, "written": spoken,
                        "text": carrier.format(spoken),
                        "carrier": carrier, "arm": arm})
    return out


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS_WORDS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
               "eighty", "ninety"]
_ORDINAL_ONES = {"one": "first", "two": "second", "three": "third", "five": "fifth",
                 "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}


def _cardinal(n: int) -> str:
    """English cardinal for 0..9999, no "and" ("one hundred twenty three")."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS_WORDS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")
    if n < 1000:
        rest = n % 100
        return f"{_ONES[n // 100]} hundred" + (f" {_cardinal(rest)}" if rest else "")
    rest = n % 1000
    return f"{_ONES[n // 1000]} thousand" + (f" {_cardinal(rest)}" if rest else "")


def _ordinal(n: int) -> str:
    """English ordinal for 1..99 ("fourth", "twentieth", "twenty first")."""
    words = _cardinal(n).split(" ")
    last = words[-1]
    if last in _ORDINAL_ONES:
        words[-1] = _ORDINAL_ONES[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _year(y: int) -> str:
    """A year as it is spoken: 1999 "nineteen ninety nine", 2004 "two thousand four",
    2016 "twenty sixteen"."""
    if 2000 <= y < 2010:
        return "two thousand" + (f" {_ONES[y - 2000]}" if y > 2000 else "")
    return f"{_cardinal(y // 100)} {_cardinal(y % 100)}"


def spell_out(entity: str, cat: str) -> str:
    """Every symbol of `entity` as the words a listener would write down.

    Unlike `verbalize` (the `frontend` arm, which leaves money, date and address
    as written because that arm only expands the normalization-shaped part), this
    expands all six categories: it is the input of the ASR ceiling, where the
    text must leave no reading decision to the TTS. Letters become NATO words, so
    the ceiling bounds what the ASR and the matcher can recover, not the
    articulation of confusable letters (B/D/P/T/V) -- that stays the TTS's to
    get wrong.
    """
    if cat in ("digits", "telephone", "characters"):
        return verbalize(entity, cat, "frontend")
    if cat == "money":
        dollars, cents = entity.lstrip("$").split(".")
        d, c = int(dollars), int(cents)
        out = f"{_cardinal(d)} {'dollar' if d == 1 else 'dollars'}"
        return out + (f" and {_cardinal(c)} {'cent' if c == 1 else 'cents'}" if c else "")
    if cat == "date":
        month, day, year = entity.replace(",", "").split()
        return f"{month} {_ordinal(int(day))}, {_year(int(year))}"
    if cat == "address":
        number, *street = entity.split()
        return " ".join([_cardinal(int(number)), *street])
    raise ValueError(f"unknown entity category {cat!r}")
