"""Whole-transcript entity matching: did the system say the entity at all?

This is the grader for the `entity` text family (alphanumeric entities read
inside a carrier sentence). It is the matcher that used to live inline in
`scripts/run_41_alphanumeric.py`; that script is archived, so this module is the
single live source and every entity scorer imports it from here.

Two decisions define it, and both are deliberate:

**It canonicalizes the whole transcript; it does not extract a span.** The item
is "did the entity survive the synthesis", not "where in the sentence is it", so
the transcript and the gold entity are both reduced to their canonical
alphanumeric readings and compared. A span extractor would add an alignment
failure mode on top of the one being measured.

**Ambiguous spoken forms are accepted, not guessed.** `utils.spans`'s
`characters` canonicalizer emits every reading a spelled code admits -- "oh" is
both `0` and `O`, "double u" is both `W` and `UU`, "four two thirty one" is both
`4231` and `42301` -- and a hypothesis is correct if ANY of its readings matches
any gold reading. The ASR's arbitrary pick between two equally correct spellings
is not evidence about the system under test.

On top of the canonical compare there are three deliberate fallbacks:

* a **digit fallback**: `money`/`date`/`address` entities carry symbols the
  characters canonicalizer drops (`$4567.89` -> `""`), which would make the gold
  set empty and score every item 0 -- a grader gap published as a model failure.
  The digits the entity contains are used instead, which is what those
  categories actually test;
* a **money value compare**: "$4567.89" spoken is "four thousand five hundred
  sixty seven dollars and eighty nine cents", which canonicalizes to a different
  digit string than `456789` while being a perfectly correct reading. Money is a
  quantity, so when the string compare fails the two sides are compared as
  values;
* a **spoken-number value compare** for `date` and `address` (matcher v2): an ASR
  that writes numbers as words ("March fifth, two thousand four", "four thousand
  nine hundred thirty-five Main Avenue") hands the canonicalizer digit groups
  that are not positional, so a correct reading failed the string compare. Both
  categories contain a number, so the number runs of the transcript are read as
  values (`utils.spans._number_value`, which reads "nineteen ninety nine" as 1999)
  and the gold's day, year or street number must be among them, with the month or
  the street name next to it. It only ever turns a miss into a hit, and only for
  a reading whose every component equals the gold;
* **spoken separators and dotted tokens** (matcher v3): "dash", "hyphen", "slash"
  and BrE "stroke" canonicalize to a separator symbol, which the written gold never
  keeps, so a code read with one ("C A T ... dash A") could not match; and the
  canonicalizer drops a dotted token whole ("K.G. two four" -> `24`, "415.555.1212"
  -> nothing), so a code an ASR writes as "T.N.X.B.3P" vanished. Found grading
  SNuC's human codes and candidate second recognisers; moved one published Qwen3-ASR grade
  (qwen3-1.7b, "T.N.X.B.3P"). Money keeps its decimal point (the value compare
  reads it).
* **whole numbers only** (matcher v4): a gold that begins or ends with a digit
  must not be found inside a longer run of digits ("6048762" is not 604876, "nine
  thousand four hundred ninety dollars and twenty three cents" is not $9490.20),
  and the bare-digit form is taken per canonical reading, not from all readings
  strung together (which made digit runs no speaker said). Before v4 a wrong
  reading that extended the gold passed. Moved 31 published grades, all of them
  passes to misses.

    >>> matches("4155551212", "the number is four one five five five five one two one two")
    True
    >>> matches("BQ7781", "your code is bravo quebec seven seven eight one")
    True
    >>> matches("BQ7781", "your code is bravo quebec seven seven eight two")
    False
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.entity_stats import (edit_distance, substring_alignment_errors,  # noqa: E402
                                substring_edit_distance)
from utils.spans import (_BIG, _ORDINALS, _TEENS, _TENS, _UNITS, _ZEROS,  # noqa: E402
                         _number_value, canonical_variants)

#: Categories whose entity text is a quantity rather than a string of symbols.
VALUE_CATEGORIES = ("money",)
#: Bumped when a change to the grading rules can move a published rate. Written
#: into every `entity_match.txt` so a number can be traced to the rules that made it.
MATCHER_VERSION = 4

_MONEY_RE = re.compile(r"\$?\s*([\d,]+)\.(\d{2})")
# Words that can be part of a spoken amount. "and" is not one of them: it joins
# them ("two hundred and eighty-seven") and is handled as a bridge.
_NUMBER_WORDS = set(_ZEROS) | set(_UNITS) | set(_TEENS) | set(_TENS) | set(_BIG) | {"hundred"}
_WORD_RE = re.compile(r"[a-z]+|\d[\d,]*")


def _words(text):
    """Lower-case words, with hyphenated number words split -- an ASR writes
    "eighty-seven", which no number table holds -- and punctuation dropped.
    Digit groups keep their commas; `_number_value` strips them."""
    return _WORD_RE.findall((text or "").lower().replace("-", " "))


def _amount_before(words):
    """Value of the number run that ends at the end of `words` -- the words just
    before a unit word -- or None. The run is read backwards from the unit, so
    carrier words ("your balance is") are never part of it; "and" counts only
    inside the run ("one thousand two hundred and eighty seven") or as the
    link before cents ("dollars and ten cents")."""
    run = []
    for w in reversed(words):
        if w in _NUMBER_WORDS or w[0].isdigit():
            run.append(w)
        elif w == "and" and run:
            run.append(w)
        else:
            break
    toks = [w for w in reversed(run) if w != "and"]
    return _number_value(toks) if toks else None


def money_value(text):
    """Dollars-and-cents value of a written or spoken amount, or None.

    Written: "$1,287.45". Spoken: the number run before "dollar(s)" and, when
    present, the run before "cent(s)" -- "one thousand two hundred and
    eighty-seven dollars forty-five cents" is (1287, 45).
    """
    m = _MONEY_RE.search(text or "")
    if m:
        return (int(m.group(1).replace(",", "")), int(m.group(2)))
    words = _words(text)
    unit = next((i for i, w in enumerate(words) if w in ("dollar", "dollars")), None)
    if unit is None:
        return None
    dollars = _amount_before(words[:unit])
    if dollars is None:
        return None
    cents = 0
    sub = next((i for i in range(unit + 1, len(words)) if words[i] in ("cent", "cents")), None)
    if sub is not None:
        c = _amount_before(words[unit + 1:sub])
        cents = int(c) if c is not None else 0
    return (int(dollars), cents)


def gold_forms(entity):
    """Every canonical reading of the gold entity (upper case, never empty).

    Falls back to the entity's digits (then to the raw entity) for the symbol
    categories whose canonical `characters` form is empty -- see the module
    docstring.
    """
    forms = {v.upper() for v in canonical_variants(entity, "characters") if v}
    if forms:
        return forms
    digits = "".join(c for c in entity if c.isdigit())
    return {digits} if digits else {entity.upper()}


#: Separator symbols a SPOKEN separator canonicalizes to ("dash", "hyphen",
#: "slash", BrE "stroke"). The written gold never keeps one -- `canonical_variants`
#: strips "-" and "/" from written text -- so they are dropped from the transcript
#: side too (matcher v3). Kept, a code read "A B dash C" could never equal its gold.
_SEPARATORS = str.maketrans("", "", "-/")
#: A single letter followed by a period ("K.G.", "T.N.X.B.3P"): `canonical_variants`
#: drops such a token whole, so the period becomes a space first (matcher v3).
_DOTTED_LETTER = re.compile(r"\b([A-Za-z])\.")
#: A period between digits ("415.555.1212"): dropped whole the same way. Undotted
#: for every category but money, where the period is the decimal point and the
#: value compare reads it (matcher v3).
_DOTTED_DIGITS = re.compile(r"(?<=\d)\.(?=\d)")


def _string_category(category):
    return (category or "").strip().lower() not in VALUE_CATEGORIES


def hypothesis_forms(hypothesis, undot_digits=False):
    """Every canonical reading of a transcript, plus each one's bare digit string.

    The digit string is what rescues an entity whose digits a carrier word or a
    spoken connective splits: "two seven three to five nine three two" reads
    `273TO5932`, whose digits hold the gold run `2735932`. It is taken per
    reading (matcher v4): the digits of all readings strung together form runs
    no reading has. Dotted letters are undotted (`_DOTTED_LETTER`), dotted digit
    groups too when `undot_digits` (`_DOTTED_DIGITS`), and spoken separators
    dropped (`_SEPARATORS`).
    """
    text = _DOTTED_LETTER.sub(r"\1 ", hypothesis or "")
    if undot_digits:
        text = _DOTTED_DIGITS.sub(" ", text)
    variants = canonical_variants(text, "characters")
    forms = {v.upper().translate(_SEPARATORS) for v in variants}
    forms |= {"".join(c for c in v if c.isdigit()) for v in variants}
    forms.discard("")
    return forms


def _cuts(gold, form):
    """`(starts, ends)`: the positions of `form` (0..len) a reading of `gold` may
    begin and end at. A gold that begins (ends) with a digit may not begin (end)
    inside a run of digits, so it is never part of a longer number (matcher v4)."""
    inside = [0 < p < len(form) and form[p - 1].isdigit() and form[p].isdigit()
              for p in range(len(form) + 1)]
    lead, trail = gold[:1].isdigit(), gold[-1:].isdigit()
    return [not (lead and x) for x in inside], [not (trail and x) for x in inside]


def _contains(gold, form):
    """`gold` occurs in `form` as a whole: not inside a longer run of digits."""
    starts, ends = _cuts(gold, form)
    at = form.find(gold)
    while at != -1:
        if starts[at] and ends[at + len(gold)]:
            return True
        at = form.find(gold, at + 1)
    return False


_ORDINAL_SUFFIXES = {"st", "nd", "rd", "th"}


def _as_int(value):
    return int(value) if value is not None and float(value).is_integer() else None


def number_runs(text):
    """`[(start, end, value, tokens)]` for every number in `text`, in order.

    `start:end` index `_words(text)`. A run is a maximal stretch of number words
    ("four thousand nine hundred thirty five", "and" bridging only between number
    words), one digit token ("9,916", "2004"), or either one closed by an ordinal
    word or suffix ("twenty first", "4th"). A digit token is a run of its own,
    because "4 2004" is two numbers, not 42004. `value` is an int, or None when
    the words do not read as one number; `tokens` are the number words of a word
    run (empty for a digit run), so a caller can try a split ("four nineteen
    ninety nine" = day 4 + year 1999).
    """
    words = _words(text)
    n = len(words)
    runs, i = [], 0
    while i < n:
        w = words[i]
        if w[0].isdigit():
            j = i + 1
            if j < n and words[j] in _ORDINAL_SUFFIXES:
                j += 1
            runs.append((i, j, _as_int(_number_value([w])), []))
            i = j
            continue
        if w not in _NUMBER_WORDS and w not in _ORDINALS:
            i += 1
            continue
        toks, j, ordinal = [], i, 0
        while j < n:
            t = words[j]
            if t in _NUMBER_WORDS:
                toks.append(t)
                j += 1
            elif t == "and" and toks and j + 1 < n and words[j + 1] in _NUMBER_WORDS | set(_ORDINALS):
                j += 1
            elif t in _ORDINALS:
                ordinal = _ORDINALS[t]
                j += 1
                break
            else:
                break
        base = _number_value(toks) if toks else 0
        value = _as_int(base)
        if ordinal:
            value = None if value is None else value + ordinal
        runs.append((i, j, value, toks))
        i = j
    return runs


def _address_parts(entity):
    m = re.fullmatch(r"\s*(\d+)\s+(.+?)\s*", entity or "")
    return (int(m.group(1)), _words(m.group(2))) if m else (None, [])


def _date_parts(entity):
    m = re.fullmatch(r"\s*([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\s*", entity or "")
    return (m.group(1).lower(), int(m.group(2)), int(m.group(3))) if m else (None, None, None)


def address_value_match(entity, hypothesis):
    """Gold street number as a number run, immediately followed by the street words."""
    number, street = _address_parts(entity)
    if number is None:
        return False
    words = _words(hypothesis)
    return any(value == number and words[end:end + len(street)] == street
               for _, end, value, _ in number_runs(hypothesis))


def date_value_match(entity, hypothesis):
    """Gold month, then the gold day and year as the next one or two numbers."""
    month, day, year = _date_parts(entity)
    if month is None:
        return False
    words = _words(hypothesis)
    runs = number_runs(hypothesis)
    for at, w in enumerate(words):
        if w != month:
            continue
        after = [r for r in runs if r[0] > at][:2]
        if not after:
            continue
        first = after[0]
        if first[2] == day and len(after) == 2 and after[1][2] == year:
            return True
        # day and year read as one run of words: "four nineteen ninety nine"
        toks = first[3]
        for k in range(1, len(toks)):
            if (_as_int(_number_value(toks[:k])) == day
                    and _as_int(_number_value(toks[k:])) == year):
                return True
    return False


def matches(entity, hypothesis, category=None):
    """Did `hypothesis` contain a correct reading of `entity`?

    `category` only selects the extra value compares (money; date and address);
    the string path is category-independent, exactly as it was in the 4.1 grader.
    """
    gold = gold_forms(entity)
    hyps = hypothesis_forms(hypothesis, undot_digits=_string_category(category))
    ok = any(_contains(g, h) for g in gold for h in hyps)
    cat = (category or "").strip().lower()
    if not ok and cat in VALUE_CATEGORIES:
        gv, hv = money_value(entity), money_value(hypothesis)
        ok = gv is not None and gv == hv
    elif not ok and cat == "address":
        ok = address_value_match(entity, hypothesis)
    elif not ok and cat == "date":
        ok = date_value_match(entity, hypothesis)
    return bool(ok)


def edit_rate(entity, hypothesis, category=None):
    """How far `hypothesis` is from a correct reading of `entity`, 0.0 to 1.0.

    0.0 exactly when `matches` is true. Otherwise the least edit distance from
    any canonical reading of the gold to any substring of any canonical reading
    of the transcript (cut as `matches` cuts it: never inside a longer number, so
    an extra digit costs one), over the gold's length: one wrong digit of eight is 0.125,
    an entity that is absent is close to 1.0. It separates a near-miss from a
    failure, which the match bit cannot; it is a diagnostic beside the bit, not a
    replacement for it. The carrier words share the transcript's canonical
    string, so an absent entity can align a few characters by accident and read a
    little under 1.0.

    Money is compared as a value ("dollars cents" digits on both sides) when the
    transcript has one: the canonical digits of "four thousand five hundred
    sixty seven" are not positional, and an edit distance over them would be noise.
    """
    if matches(entity, hypothesis, category):
        return 0.0
    if (category or "").strip().lower() in VALUE_CATEGORIES:
        gv, hv = money_value(entity), money_value(hypothesis)
        if gv is not None and hv is not None:
            g, h = f"{gv[0]}{gv[1]:02d}", f"{hv[0]}{hv[1]:02d}"
            return min(1.0, edit_distance(g, h) / len(g))
    hyps = hypothesis_forms(hypothesis, undot_digits=_string_category(category))
    best = min((substring_edit_distance(g, h, *_cuts(g, h)) / len(g)
                for g in gold_forms(entity) for h in hyps), default=1.0)
    return min(1.0, best)


def char_errors(entity, hypothesis, category=None):
    """`(gold, errors)`: which characters of the gold a transcript got wrong.

    `gold` is a canonical reading of `entity`; `errors[i]` is True when `gold[i]`
    was substituted or dropped in the best substring alignment (cut as `matches`
    cuts it) of any gold reading against any canonical reading of the transcript.
    All False when `matches` is true, and when the only fault is an inserted
    symbol ("6048762" for 604876), which loses no character of the gold.
    Meaningful for the symbol-string categories (characters, digits, telephone),
    where a position is a symbol a listener writes down; a spoken amount or date
    has no such positions.
    """
    golds = sorted(gold_forms(entity))
    if matches(entity, hypothesis, category):
        return golds[0], [False] * len(golds[0])
    best = None
    for g in golds:
        for h in sorted(hypothesis_forms(hypothesis, undot_digits=_string_category(category))):
            dist, errs = substring_alignment_errors(g, h, *_cuts(g, h))
            if best is None or dist < best[0]:
                best = (dist, g, errs)
    if best is None:                    # the transcript has no canonical reading at all
        return golds[0], [True] * len(golds[0])
    return best[1], best[2]
