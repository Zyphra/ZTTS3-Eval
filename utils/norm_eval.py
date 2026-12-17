"""Grader for the `norm` / `normcase` / `nsw` (English) text families: did the system READ the
non-standard words correctly?

Why this exists. `norm` items are written sentences ("under $100", "1/4 at
5pm"). The generic WER scorer compares the ASR transcript with the *written*
text, so a perfect reading ("under one hundred dollars") costs an error on every
digit, and the leaf's number depends on whether the ASR happened to write digits
or words for that audio. That measures the ASR's output format, not the TTS's
reading. docs/norm_eval.md has the literature and the design record.

What this scores instead, per item:

1. **Both sides canonicalized** (`canon`). Spoken number words and digits, money,
   times, ordinals, fractions, decimals, scale words, dates, phone numbers,
   e-mail/URL punctuation and spelled initialisms all map to one written-neutral
   token form, applied identically to reference and hypothesis (Kacprzak & Fras
   2026: WER is lowest, in every cell they tried, when BOTH sides are number
   normalized). Adjacent integers are merged into one token, so the canonical
   form does not depend on how the digits were grouped: "one twenty three",
   "one hundred twenty three" and "123" are one token, as are "four one five
   five five five ..." and "415-555-...".
2. **Multi-reference** (`ItemSpec`). Every `~~1` reading NeMo's EngConf lists for
   the sentence is an accepted reference ("january fourth" / "the fourth of
   january"); sentence WER is the minimum over them. `~~0` readings are known
   wrong.
3. **Span verdicts** (`score_item`). The non-standard-word regions are where the
   accepted readings differ from the written text. The hypothesis is aligned to
   the best reading and each region gets one verdict:
     correct   an accepted reading (canonical form)
     wording   the same numbers in a wrong form ("forty five kilometer",
               "Main Saint", dropping "dollars"): Zhang et al. 2019's
               *recoverable* error
     value     the numbers changed, appeared or vanished ("thirty five" for 45,
               "one quarter" for the date 1/4): the *unrecoverable* error
     missing   nothing aligned to the region
   plus `strict` for a correct region: whether the spoken words were literally
   an accepted reading (True), a different correct form (False), or unknowable
   because the ASR wrote digits, symbols, an abbreviation or a roman numeral
   (None) -- an ASR "Dr." cannot say whether the audio was "doctor" or "drive",
   so abbreviations and roman numerals are *tolerated* against the readings
   they can stand for, and counted as unverifiable rather than guessed.
4. **Carrier WER**: WER over the tokens outside every region, the control for
   generic ASR/TTS noise.
5. **Adjudication**. Verdicts the grader did not accept are review items: the
   accepted set may be incomplete (Zhang et al. 2023: of 692 automatic errors
   264 were real). `queue_rows` + `load_adjudications` let a judge label each
   (item, region, hypothesis span) once; the label overrides the automatic
   verdict for every system that produced that span.

    >>> canon("under $100?") == canon("under one hundred dollars")
    True
    >>> canon("at 5pm") == canon("at five p m")
    True
    >>> canon("in 2004") == canon("in two thousand four")
    True
    >>> canon("19 1/2 miles") == canon("nineteen and a half miles")
    True
"""
import difflib
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import spans as S  # noqa: E402

SCORER_VERSION = "norm-eval-v2"

# ---------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------
_MARK = "\ue000"            # prefixes words this module wrote in place of symbols
_DAY_SEP = "\ue001"         # in rewritten text: the comma after a spoken day
DAY_SEP = "\x00daysep"      # the pretoken it becomes; dropped by `_date_pass`
_DAY_WORDS = ("one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
              "thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
              "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
              "eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|"
              "seventeenth|eighteenth|nineteenth|twentieth|thirtieth")
_APOS_RE = re.compile("['\u2018\u2019\u02bc\u02b9\u2032`]")
_PLAIN_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_INT_RE = re.compile(r"\d+")
_COMMA_NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_DOTTED_RE = re.compile(r"(?:[a-z]\.)+[a-z]?")
_ORD_RE = re.compile(r"(\d+)(st|nd|rd|th)")

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")
_MONTH_ABBR = {"jan": "january", "feb": "february", "apr": "april", "jun": "june",
               "jul": "july", "aug": "august", "sep": "september", "sept": "september",
               "oct": "october", "nov": "november", "dec": "december"}
_SYMBOL_WORD = {"%": "percent", "&": "and", "+": "plus", "@": "at", "=": "equals",
                "#": "number"}
_CURRENCY_SYM = {"$": "usd", "\u00a3": "gbp", "\u20ac": "eur", "\u00a5": "jpy",
                 "\u20a9": "krw", "\u20b9": "inr"}
_CURRENCY_WORD = {"dollar": "usd", "dollars": "usd", "buck": "usd", "bucks": "usd",
                  "usd": "usd", "pound": "gbp", "pounds": "gbp", "gbp": "gbp",
                  "euro": "eur", "euros": "eur", "eur": "eur", "yen": "jpy",
                  "jpy": "jpy", "won": "krw", "krw": "krw", "rupee": "inr",
                  "rupees": "inr", "inr": "inr"}
_CURRENCY_QUALIFIER = (("united", "states"), ("us",), ("u", "s"), ("american",))
_SUBUNIT = {"cent": "usd", "cents": "usd", "penny": "gbp", "pence": "gbp"}
#: Written unit abbreviations with an unambiguous multi-word expansion:
#: (after "1", otherwise).
_EXPAND = {"mph": (("mile", "per", "hour"), ("miles", "per", "hour")),
           "kph": (("kilometer", "per", "hour"), ("kilometers", "per", "hour")),
           "kmh": (("kilometer", "per", "hour"), ("kilometers", "per", "hour")),
           "kbps": (("kilobit", "per", "second"), ("kilobits", "per", "second")),
           "mbps": (("megabit", "per", "second"), ("megabits", "per", "second")),
           "gbps": (("gigabit", "per", "second"), ("gigabits", "per", "second"))}

_ZERO_WORDS = {"zero", "oh", "o", "nought", "naught"}
_BIGX = dict(S._BIG, quadrillion=10 ** 15, quintillion=10 ** 18)
_CORE = set(S._UNITS) | set(S._TEENS) | set(S._TENS) | set(_BIGX) | {"hundred", "zero"}
_DIGIT_WORDS = set(S._UNITS) | set(S._TEENS) | set(S._TENS) | _ZERO_WORDS
#: Ordinal words; the scale ones multiply the number before them ("one
#: hundredth", "nine millionth"), the rest add to a round one ("one hundred
#: twenty first").
_ORDS = dict(S._ORDINALS, zeroth=0, millionth=10 ** 6, billionth=10 ** 9,
             trillionth=10 ** 12)
_SCALE_ORDS = {"hundredth", "thousandth", "millionth", "billionth", "trillionth"}
#: "thirds", "fourths", ... "hundredths": fraction denominators. "seconds" is
#: left out ("thirty seconds" is a duration) except after a numerator.
_PLURAL_ORD = {w + "s": v for w, v in _ORDS.items() if v >= 3}
_PLURAL_ORD["ninths"] = 9
_FRACTION_DENOM = {"half": 2, "halves": 2, "quarter": 4, "quarters": 4}
#: "second" after these is a unit of time, not an ordinal.
_SECOND_UNIT_BEFORE = {"per", "a", "one", "each", "every", "split"}
#: Spoken words that join the two ends of a range: one canonical "to" (a written
#: range dash reads the same, `_RANGE_DASH_RE`). "dash" / "hyphen" between two
#: numbers only separate digit groups ("one two three dash four five six seven").
_RANGE_WORDS = {"to", "through", "thru"}
_DASH_WORDS = {"dash", "hyphen"}
#: British unit spellings, folded to the American ones the golds use: the same
#: word, not a different reading.
_SPELLING = {f"{p}{s}": f"{p.replace('metre', 'meter').replace('litre', 'liter')}{s}"
             for p in ("metre", "kilometre", "centimetre", "millimetre", "litre",
                       "millilitre") for s in ("", "s")}
_SPELLING.update({"gramme": "gram", "grammes": "grams"})
_MONTH_PAT = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
              r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")


def _ord_suffix(v):
    v = int(v)
    if 10 <= v % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(v % 10, "th")


def _ord_tok(v):
    return f"{int(v)}{_ord_suffix(v)}"


def _is_int(t):
    return bool(_INT_RE.fullmatch(t))


# ---------------------------------------------------------------------------
# stage 1: written-form rewrites, then tokens
# ---------------------------------------------------------------------------
_ROMAN_BODY = r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
_ROMAN_RE = re.compile(r"\b([A-Z][A-Za-z]+)\s+(" + _ROMAN_BODY + r")\b(?!['\u2019]\w)")
_ELEC_RE = re.compile(
    r"(?:https?://)?(?:[\w.+-]+@)?(?:www\.)?[\w-]+(?:\.[\w-]+)*"
    r"\.(?:com|org|net|edu|gov|io|co|uk|sm|de|ai|info|biz|us)\b(?:/[\w./-]*)?"
    r"|https?://\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.I)
_PHONE_RE = re.compile(r"(?<![\d(])\(?(\d{3})\)?[-. ]{0,2}(\d{3})[-. ](\d{4})(?!\d)")
_TIME_RE = re.compile(r"(?<![\d.])(\d{1,2}):(\d{2})(?!\d)")
_DOT_TIME_RE = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{2})(?=\s*[ap]\.?\s?m\b)", re.I)
_FRAC_RE = re.compile(r"(?<![\d/])(\d+)\s?/\s?(\d+)(?:st|nd|rd|th|s)?(?![\d/])")
_PER_RE = re.compile(r"(?<=\d)\s?/\s?(?=[A-Za-z])")
_LEAD_DOT_RE = re.compile(r"(?<![\w.])\.(\d+)")
_NEG_RE = re.compile(r"(?<![\w.])-(?=\d)")
#: A minus sign before a temperature ("-5°C"): `_DEG_RE` spaces the number off
#: the sign, so the sign is read before that rewrite runs.
_NEG_DEG_RE = re.compile(r"(?<![\w.])[-\u2212](?=\d+(?:\.\d+)?\s?\u00b0)")
#: A dash between two numbers of at most four digits is a range ("pages 5–10",
#: "1938–1981") and reads "to" (`_range_dash` leaves 3+4 digits, a local phone
#: number, and leading-zero groups, codes such as an ISSN). A group that is part of
#: a longer dash chain, a decimal, a time, a verse or a fraction is not matched.
_RANGE_DASH_RE = re.compile(
    r"(?<![\w/:.,\u2010-\u2015\u2212-])(\d{1,4})\s*[-\u2010-\u2015\u2212]\s*(\d{1,4})"
    r"(?![\w/:\u2010-\u2015\u2212-]|[.,]\d)")
#: "No." (the ASR writes "No. One", "No. 81", "Case No.") and a capitalised "No"
#: before a number ("No 5", "NO-31", "No Nine Nine Three") are the abbreviation,
#: which may stand for "number" or the word "no" (`ABBREV["nr"]`). A lower-case
#: "no" without a full stop is the word, so "order no five" is not "number five".
_NO_ABBR_RE = re.compile(
    r"\b[Nn][Oo]\.|\b(?:No|NO)(?=[\s-]*(?:\d|(?i:one|two|three|four|five|six|seven|"
    r"eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred)\b))")
_BY_RE = re.compile(r"(?<=\d)\s?[x\u00d7]\s?(?=\d)")
_HASH_RE = re.compile(r"#\s?(?=\d)")
_DEG_RE = re.compile(r"(\d+(?:\.\d+)?)?\s?\u00b0\s?([CF](?![A-Za-z]))?")
#: 12" is inches only when a word follows; `NO. 81" (PDF)` is a closing quote.
_INCH_RE = re.compile(r"(\d+(?:\.\d+)?)\s?(?:\"|\u201d|\u2033)(?=\s+[a-z])")
#: A written day next to its month is an ordinal: "May 18, 2007", "18 May".
_DAY_AFTER_RE = re.compile(r"\b(" + _MONTH_PAT + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
                           r"(?![\d:.]\d|\d|\s?[ap]\.?\s?m\b)", re.I)
_DAY_BEFORE_RE = re.compile(r"(?<![\d.,:/$])\b(\d{1,2})(?:st|nd|rd|th)?\s+(of\s+)?("
                            + _MONTH_PAT + r")\b", re.I)
#: A spoken day closed by a comma after its month: "May eighteen, two thousand
#: seven". The comma is the only thing separating the day from the year.
_SPOKEN_DAY_RE = re.compile(r"\b(" + _MONTH_PAT + r"\.?\s+(?:(?:twenty|thirty)[\s-]?)?(?:"
                            + _DAY_WORDS + r"|twenty|thirty))\s*,", re.I)


def _m(*words):
    """Words written in place of a symbol: marked so `strict` knows."""
    return " " + " ".join(_MARK + w for w in words) + " "


_ISO_DATE_RE = re.compile(r"(?<![\d/.-])(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?![\d/.-])")
_NUM_DATE_RE = re.compile(r"(?<![\d/.-])(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})(?![\d/.-])")


def _date_words(month, day, year):
    """'MONTH Dth YYYY' for a valid numeric date, else None."""
    if 1 <= month <= 12 and 1 <= day <= 31:
        return _m(_MONTHS[month - 1]) + f" {_ord_tok(day)} {year} "
    return None


def _iso_date(m):
    return _date_words(int(m.group(2)), int(m.group(3)), m.group(1)) or m.group(0)


def _num_date(m):
    """US month/day first; day/month only when the first field cannot be a month."""
    a, b, y = int(m.group(1)), int(m.group(2)), m.group(3)
    return (_date_words(a, b, y) if a <= 12 else _date_words(b, a, y)) or m.group(0)


def _roman_value(s):
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = vals[a]
        total += -v if b != " " and vals.get(b, 0) > v else v
    return total


def _spell_electronic(m):
    s = m.group(0)
    s = s.replace("://", " colon slash slash ")
    for ch, w in (("@", "at"), (".", "dot"), ("/", "slash"), ("-", "dash"),
                  ("_", "underscore")):
        s = s.replace(ch, f" {w} ")
    return " " + " ".join(_MARK + w for w in s.split()) + " "


def _degrees(m):
    num, scale = m.group(1), m.group(2)
    unit = "degree" if num in ("1", "1.0") else "degrees"
    words = [unit] + ({"C": ["celsius"], "F": ["fahrenheit"]}.get(scale, []))
    return (f" {num} " if num else " ") + _m(*words)


def _range_dash(m):
    a, b = m.group(1), m.group(2)
    if (len(a), len(b)) == (3, 4) or any(len(g) > 1 and g[0] == "0" for g in (a, b)):
        return m.group(0)
    return f" {a}{_m('to')}{b} "


def _day(n, suffix=""):
    v = int(n)
    return f"{v}{_ord_suffix(v)}" if 1 <= v <= 31 else n + suffix


def _rewrite(text):
    t = str(text or "")
    t = re.sub(r"(\w+)\u00b3", r"cubic \1", t)          # before NFKC folds ³ -> 3
    t = re.sub(r"(\w+)\u00b2", r"square \1", t)
    t = _INCH_RE.sub(lambda m: f"{m.group(1)}" + _m("inch" if m.group(1) == "1"
                                                     else "inches"), t)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[<>]", " ", t)
    t = re.sub(r"\b(https?):\s+//", r"\1://", t, flags=re.I)     # ASR's "http: //www..."
    t = _ELEC_RE.sub(_spell_electronic, t)
    t = _ROMAN_RE.sub(lambda m: f"{m.group(1)} {_MARK}rom{_roman_value(m.group(2))}"
                      if m.group(2) else m.group(0), t)
    t = _APOS_RE.sub("", t)
    t = re.sub(r"\bo\s+clock\b", "oclock", t, flags=re.I)
    t = _SPOKEN_DAY_RE.sub(lambda m: f"{m.group(1)} {_DAY_SEP} ", t)
    t = re.sub(r"([\u20a9\u20b9])", r" \1 ", t)          # spans.tokenize splits $£€¥ only
    t = _NEG_DEG_RE.sub(_m("minus"), t)
    t = _DEG_RE.sub(_degrees, t)
    t = re.sub(r"(?<=\d)\(", " (", t)                    # +1(123) 123-5678
    t = _PHONE_RE.sub(lambda m: " " + "".join(m.groups()) + " ", t)
    t = _TIME_RE.sub(lambda m: f" {int(m.group(1))}" +
                     ("" if m.group(2) == "00" else f" {m.group(2)}") + " ", t)
    t = _DOT_TIME_RE.sub(lambda m: f" {int(m.group(1))}" +
                         ("" if m.group(2) == "00" else f" {m.group(2)}") + " ", t)
    t = _ISO_DATE_RE.sub(_iso_date, t)
    t = _NUM_DATE_RE.sub(_num_date, t)
    t = _RANGE_DASH_RE.sub(_range_dash, t)
    t = _DAY_AFTER_RE.sub(lambda m: f"{m.group(1)} {_day(m.group(2))}", t)
    t = _DAY_BEFORE_RE.sub(lambda m: f"{_day(m.group(1))} {m.group(2) or ''}{m.group(3)}", t)
    t = _FRAC_RE.sub(lambda m: f" {m.group(1)}frac{m.group(2)} ", t)
    t = _PER_RE.sub(_m("per"), t)
    t = _LEAD_DOT_RE.sub(r"0.\1", t)
    t = _NEG_RE.sub(_m("minus"), t)
    t = _BY_RE.sub(_m("by"), t)
    t = _HASH_RE.sub(_m("number"), t)
    t = _NO_ABBR_RE.sub(_m("nr"), t)
    t = re.sub(r"(?<=[A-Za-z]):(?=\w)|(?<=\w):(?=[A-Za-z])", " ", t)
    return t


def _split_tok(tok):
    """One tokenizer token -> `[(token, written_flag)]`."""
    if _ROM_TOK_RE.fullmatch(tok):
        return [(tok, True)]
    if _COMMA_NUM_RE.fullmatch(tok):
        return [(tok.replace(",", ""), True)]
    if _PLAIN_NUM_RE.fullmatch(tok):
        return [(tok, True)]
    m = re.fullmatch(r"(\d+)frac(\d+)", tok)
    if m:
        return [(f"{m.group(1)}/{m.group(2)}", True)]
    m = re.fullmatch(r"(\d{1,3}(?:,\d{3})+|\d+)(st|nd|rd|th)", tok)
    if m:
        return [(_ord_tok(m.group(1).replace(",", "")), True)]
    if re.fullmatch(r"\d+s", tok):                       # 1980s
        return [(tok, True)]
    m = re.fullmatch(r"(\d[\d,]*(?:\.\d+)?)([a-z]+)", tok)
    if m:                                                # 5pm 12kg 99.9fm
        return [(m.group(1).replace(",", ""), True)] + _split_tok(m.group(2))
    m = re.fullmatch(r"([a-z]+)\.(\d+)", tok)
    if m:                                                # no.1
        return [(m.group(1), True), (m.group(2), True)]
    if re.fullmatch(r"[a-z0-9]+", tok) and re.search(r"\d", tok):
        return [(p, True) for p in re.findall(r"\d+|[a-z]+", tok)]  # g30 a1b2
    if _DOTTED_RE.fullmatch(tok):                        # a.m  u.s
        return [(tok.replace(".", ""), True)]
    if tok in _MONTH_ABBR:
        return [(_MONTH_ABBR[tok], True)]
    if tok in _SYMBOL_WORD:
        return [(_SYMBOL_WORD[tok], True)]
    tok = _SPELLING.get(tok, tok)
    return [(tok, any(c.isdigit() for c in tok) or tok in ABBREV)]


def pretokens(text):
    """`(tokens, written_flags)` after the written-form rewrites."""
    toks, flags = [], []
    for tok in S.tokenize(_rewrite(text)):
        if tok == _DAY_SEP:
            toks.append(DAY_SEP)
            flags.append(False)
            continue
        marked = tok.startswith(_MARK)
        tok = tok.replace(_MARK, "")
        if not tok:
            continue
        for t, f in _split_tok(tok):
            if t in _EXPAND:
                for w in _EXPAND[t][0 if toks and toks[-1] == "1" else 1]:
                    toks.append(w)
                    flags.append(True)
                continue
            toks.append(t)
            flags.append(f or marked)
    return toks, flags


# ---------------------------------------------------------------------------
# stage 2: spoken numbers -> digits
# ---------------------------------------------------------------------------
def _group(toks, i, chunked):
    """The maximal cardinal starting at `toks[i]` -> `(value, next_index)`.

    `utils.spans._cardinal_group` with two changes: scale words up to
    quintillion, and a British "and" only bridges right after a scale word
    ("one hundred and five"), never between two plain numbers ("five and one
    quarter", "between ten and twelve").
    """
    total = cur = 0
    have_unit = have_tens = after_scale = False
    start, n = i, len(toks)
    while i < n:
        w = toks[i]
        if w in S._UNITS:
            if have_unit or (chunked and after_scale):
                break
            cur += S._UNITS[w]
            have_unit = True
        elif w in S._TEENS:
            if have_unit or have_tens or (chunked and after_scale):
                break
            cur += S._TEENS[w]
            have_unit = True
        elif w in S._TENS:
            if have_unit or have_tens:
                break
            cur += S._TENS[w]
            have_tens = True
            after_scale = False
        elif w == "hundred":
            if cur == 0 or cur >= 100:
                break
            cur *= 100
            have_unit = have_tens = False
            after_scale = True
        elif w in _BIGX:
            if cur == 0 and total == 0:
                break
            total += (cur or 1) * _BIGX[w]
            cur = 0
            have_unit = have_tens = False
            after_scale = True
        elif (w == "and" and after_scale and i + 1 < n
              and (toks[i + 1] in S._UNITS or toks[i + 1] in S._TEENS
                   or toks[i + 1] in S._TENS or toks[i + 1] in _ORDS)):
            after_scale = False
            i += 1
            continue
        else:
            break
        i += 1
    if i == start:
        return None, start
    return total + cur, i


def _marks(toks):
    """Which tokens are spoken-number words; 'oh'/'o' only beside another one,
    'second' not after 'per' / 'a' / 'one' (a unit of time there)."""
    n = len(toks)
    mark = [t in _CORE or t in _ORDS or t in S._DECADES or t in _PLURAL_ORD
            for t in toks]
    for i, t in enumerate(toks):
        if t == "second" and i > 0 and toks[i - 1] in _SECOND_UNIT_BEFORE:
            mark[i] = False
        if t in S._MULT and i + 1 < n and (toks[i + 1] in S._UNITS
                                           or toks[i + 1] in _ZERO_WORDS):
            mark[i] = True
    for _ in range(2):
        for i, t in enumerate(toks):
            if t in _ZERO_WORDS and not mark[i]:
                if (i > 0 and (mark[i - 1] or _is_int(toks[i - 1]))) or \
                        (i + 1 < n and (mark[i + 1] or _is_int(toks[i + 1]))):
                    mark[i] = True
    return mark


def _ordinal(out, w, v, j):
    """Append the ordinal `w` (value `v`), composing it with the number before it
    when that number was spoken as its head: 'one hundred twenty first' (121st),
    'nine millionth' (9000000th)."""
    if out and _is_int(out[-1][0]):
        prev = int(out[-1][0])
        if w in _SCALE_ORDS and prev > 0:
            tok, src = out.pop()
            out.append((_ord_tok(prev * v), src + (j,)))
            return
        if prev >= 100 and (prev % 100 == 0 and v < 100 or prev % 10 == 0 and v < 10):
            tok, src = out.pop()
            out.append((_ord_tok(prev + v), src + (j,)))
            return
    out.append((_ord_tok(v), (j,)))


def _run(toks, mark, i, chunked):
    """Convert the marked run starting at `i`. -> `(pairs, next_index, n_groups)`."""
    out, j, groups, n = [], i, 0, len(toks)
    while j < n and mark[j]:
        w = toks[j]
        if w in S._MULT and j + 1 < n and mark[j + 1] and (
                toks[j + 1] in _ZERO_WORDS or toks[j + 1] in S._UNITS):
            nxt = toks[j + 1]
            d = "0" if nxt in _ZERO_WORDS else str(S._UNITS[nxt])
            out.append((d * S._MULT[w], (j, j + 1)))
            j += 2
            continue
        if w in _ZERO_WORDS:
            out.append(("0", (j,)))
            j += 1
            continue
        nxt = toks[j + 1] if j + 1 < n else None
        if w in S._TENS and _ORDS.get(nxt, 99) < 10 and (nxt != "second" or mark[j + 1]):
            _ordinal(out, nxt, S._TENS[w] + _ORDS[nxt], j + 1)
            out[-1] = (out[-1][0], (j,) + out[-1][1])
            j += 2
            continue
        # "thirty one thirty seconds" is 31/32 -- only after a numerator
        plural_v = _PLURAL_ORD.get(nxt) or (2 if nxt == "seconds" and out else None)
        if w in S._TENS and plural_v is not None and plural_v < 10:
            out.append((_ord_tok(S._TENS[w] + plural_v) + "s", (j, j + 1)))
            j += 2
            continue
        if w in _ORDS:
            _ordinal(out, w, _ORDS[w], j)
            j += 1
            continue
        if w in _PLURAL_ORD:
            out.append((_ord_tok(_PLURAL_ORD[w]) + "s", (j,)))
            j += 1
            continue
        if w in S._DECADES:
            dec = f"{S._DECADES[w]}s"
            if out and _is_int(out[-1][0]) and len(out[-1][0]) == 2:
                tok, src = out.pop()
                out.append((tok + dec, src + (j,)))
            else:
                out.append((dec, (j,)))
            j += 1
            continue
        val, k = _group(toks, j, chunked)
        if val is None:
            break
        out.append((str(val), tuple(range(j, k))))
        groups += 1
        j = k
    return out, j, groups


def _number_pass(toks):
    """`[(token, source_indexes)]` with spoken numbers as digit tokens."""
    # "a hundred dollars", "a thousand": the article is the number one
    toks = ["one" if t in ("a", "an") and i + 1 < len(toks)
            and (toks[i + 1] == "hundred" or toks[i + 1] in _BIGX) else t
            for i, t in enumerate(toks)]
    n = len(toks)
    mark = _marks(toks)
    out, i = [], 0
    while i < n:
        t = toks[i]
        if not mark[i]:
            # "point one six" with no whole part: 0.16
            if (t == "point" and i + 1 < n and toks[i + 1] in _DIGIT_WORDS
                    and not (out and _is_int(out[-1][0]))):
                k = i + 1
                while k < n and toks[k] in _DIGIT_WORDS:
                    k += 1
                frac = S._digit_string(toks[i + 1:k], chunked=True)
                if frac:
                    out.append((f"0.{frac}", tuple(range(i, k))))
                    i = k
                    continue
            out.append((t, (i,)))
            i += 1
            continue
        run, j, groups = _run(toks, mark, i, False)
        if groups >= 4:                  # a digit string: "eight hundred five five five"
            run, j, groups = _run(toks, mark, i, True)
        if j == i:                       # a lone "hundred" / "million"
            out.append((t, (i,)))
            i += 1
            continue
        out.extend(run)
        # "nine nine nine point nine" -> 999.9
        if (j + 1 < n and toks[j] in ("point", "dot") and toks[j + 1] in _DIGIT_WORDS
                and out and _is_int(out[-1][0])):
            k = j + 1
            while k < n and toks[k] in _DIGIT_WORDS:
                k += 1
            frac = S._digit_string(toks[j + 1:k], chunked=True)
            if frac:
                whole, src = [], ()
                while out and _is_int(out[-1][0]) and (not src or out[-1][1][-1] + 1 == src[0]):
                    tok, s = out.pop()
                    whole.insert(0, tok)
                    src = s + src
                out.append((f"{''.join(whole)}.{frac}", src + tuple(range(j, k))))
                j = k
        i = j
    return out


# ---------------------------------------------------------------------------
# stage 3: structure passes over (token, sources)
# ---------------------------------------------------------------------------
def _cat(pairs):
    return tuple(s for _, src in pairs for s in src)


def _scale_merge(pairs):
    """Digits with scale words -> one integer: '460' 'billion' -> '460000000000',
    '1.5' 'million' -> '1500000', and a chain sums while each part is smaller than
    the scale before it: '123' 'million' '123000' -> '123123000', '124'
    'quintillion' '444' 'quadrillion' ... '553' -> one number (the ASR writes
    long cardinals like that)."""
    n = len(pairs)

    def scaled(k):
        if (k + 1 < n and _PLAIN_NUM_RE.fullmatch(pairs[k][0])
                and pairs[k + 1][0] in _BIGX):
            scale = _BIGX[pairs[k + 1][0]]
            v = Decimal(pairs[k][0]) * scale
            if v == v.to_integral_value():
                return v, scale
        return None

    out, i = [], 0
    while i < n:
        first = scaled(i)
        if first is None:
            out.append(pairs[i])
            i += 1
            continue
        total, last = first
        j = i + 2
        while True:
            k = j + 1 if j < n and pairs[j][0] == "and" else j
            nxt = scaled(k)
            if nxt and nxt[1] < last and nxt[0] < last:
                total, last, j = total + nxt[0], nxt[1], k + 2
                continue
            if k < n and _is_int(pairs[k][0]) and int(pairs[k][0]) < last:
                total, j = total + int(pairs[k][0]), k + 1
            break
        out.append((str(int(total)), _cat(pairs[i:j])))
        i = j
    return out


def _fraction_pass(pairs):
    """'three quarters' / 'a half' / 'one seventh' -> '3/4' '1/2' '1/7'; the
    'and' of a mixed number ('nineteen and a half') is dropped."""
    out, i, n = [], 0, len(pairs)
    while i < n:
        tok, src = pairs[i]
        if i + 1 < n and (_is_int(tok) or tok in ("a", "an")):
            num = "1" if tok in ("a", "an") else tok
            nxt = pairs[i + 1][0]
            den = _FRACTION_DENOM.get(nxt)
            m = re.fullmatch(r"(\d+)(?:st|nd|rd|th)s?", nxt)
            if den is None and m and int(m.group(1)) >= 3 and (
                    nxt.endswith("s") or num == "1"):
                den = int(m.group(1))
            if den is not None and not (tok in ("a", "an") and nxt not in _FRACTION_DENOM
                                        and not nxt.endswith("s")
                                        and not re.fullmatch(r"\d+(?:st|nd|rd|th)", nxt)):
                frac = (f"{num}/{den}", src + pairs[i + 1][1])
                if (len(out) >= 2 and out[-1][0] == "and" and _is_int(out[-2][0])):
                    out.pop()
                out.append(frac)
                i += 2
                continue
        out.append((tok, src))
        i += 1
    # written mixed numbers keep their "and" out too: "19 and 1/2" == "19 1/2"
    res = []
    for k, (tok, src) in enumerate(out):
        if (tok == "and" and 0 < k < len(out) - 1 and _is_int(out[k - 1][0])
                and "/" in out[k + 1][0]):
            continue
        res.append((tok, src))
    return res


def _dec(tok):
    try:
        return Decimal(tok)
    except InvalidOperation:
        return None


def _qualifier_len(pairs, k):
    """Length of a currency qualifier ("us", "united states") at `pairs[k]`."""
    for q in _CURRENCY_QUALIFIER:
        if tuple(p[0] for p in pairs[k:k + len(q)]) == q:
            return len(q)
    return 0


def _money_pass(pairs):
    """`$4.50`, `4 dollars 50 cents`, `fifty cents`, `1000 USD` -> `usd4.50`."""
    out, i, n = [], 0, len(pairs)
    while i < n:
        tok, _ = pairs[i]
        code = whole = cents = None
        j = i
        if tok in _CURRENCY_SYM and i + 1 < n and _PLAIN_NUM_RE.fullmatch(pairs[i + 1][0]):
            code, whole = _CURRENCY_SYM[tok], _dec(pairs[i + 1][0])
            j = i + 2
            q = _qualifier_len(pairs, j)
            if j + q < n and pairs[j + q][0] in _CURRENCY_WORD:     # "$5 dollars"
                j += q + 1
        elif _PLAIN_NUM_RE.fullmatch(tok) and i + 1 < n:
            q = _qualifier_len(pairs, i + 1)
            if i + 1 + q < n and pairs[i + 1 + q][0] in _CURRENCY_WORD:
                code, whole = _CURRENCY_WORD[pairs[i + 1 + q][0]], _dec(tok)
                j = i + 2 + q
                k = j + 1 if j < n and pairs[j][0] == "and" else j
                if (k + 1 < n and _PLAIN_NUM_RE.fullmatch(pairs[k][0])
                        and pairs[k + 1][0] in _SUBUNIT):
                    cents = _dec(pairs[k][0])
                    j = k + 2
                elif (k < n and re.fullmatch(r"\d{1,2}", pairs[k][0])
                      and not (k + 1 < n and _PLAIN_NUM_RE.fullmatch(pairs[k + 1][0]))):
                    cents = _dec(pairs[k][0])                 # "one pound twenty"
                    j = k + 1
            elif pairs[i + 1][0] in _SUBUNIT:
                code, whole, cents = _SUBUNIT[pairs[i + 1][0]], Decimal(0), _dec(tok)
                j = i + 2
        if code is not None and whole is not None:
            amount = whole + (cents / 100 if cents is not None else 0)
            out.append((f"{code}{amount:.2f}", _cat(pairs[i:j])))
            i = j
            continue
        out.append(pairs[i])
        i += 1
    return out


def _is_day(t):
    m = re.fullmatch(r"(\d+)(?:st|nd|rd|th|d)", t)
    return bool(m) and 1 <= int(m.group(1)) <= 31


def _date_pass(pairs):
    """Dates in one shape: the day after the month ('the 19th of june', '19th june'
    -> 'june 19th'), and a *spoken cardinal* day ('may eighteen, two thousand
    seven', 'fifteen may') as `18d`: the same value as `18th` but not the same
    form, so it grades as wording, and it can no longer merge into the year.
    (A written day next to its month became an ordinal in `_rewrite`.)"""
    pairs = list(pairs)
    n = len(pairs)

    def bare_day(k):
        return 0 <= k < n and re.fullmatch(r"\d{1,2}", pairs[k][0]) \
            and 1 <= int(pairs[k][0]) <= 31

    for i, (t, _) in enumerate(pairs):
        if t not in _MONTHS:
            continue
        # after the month only when no more digits follow ("july fifteen oh six"
        # is the year 1506), unless the speaker's comma closed the day
        if bare_day(i + 1) and (i + 2 >= n or not _is_int(pairs[i + 2][0])
                                or pairs[i + 2][0] == DAY_SEP):
            pairs[i + 1] = (pairs[i + 1][0] + "d", pairs[i + 1][1])
        elif bare_day(i - 1) and not (i >= 2 and _is_int(pairs[i - 2][0])):
            pairs[i - 1] = (pairs[i - 1][0] + "d", pairs[i - 1][1])
    pairs = [p for p in pairs if p[0] != DAY_SEP]
    n = len(pairs)
    out, i = [], 0
    while i < n:
        t = pairs[i][0]
        if t == "the" and i + 3 < n and _is_day(pairs[i + 1][0]) \
                and pairs[i + 2][0] == "of" and pairs[i + 3][0] in _MONTHS:
            out.append((pairs[i + 3][0], pairs[i + 3][1] + pairs[i][1] + pairs[i + 2][1]))
            out.append(pairs[i + 1])
            i += 4
            continue
        if _is_day(t) and i + 2 < n and pairs[i + 1][0] == "of" and pairs[i + 2][0] in _MONTHS:
            out.append((pairs[i + 2][0], pairs[i + 2][1] + pairs[i + 1][1]))
            out.append(pairs[i])
            i += 3
            continue
        if _is_day(t) and i + 1 < n and pairs[i + 1][0] in _MONTHS:
            out.append(pairs[i + 1])
            out.append(pairs[i])
            i += 2
            continue
        out.append(pairs[i])
        i += 1
    return out


def _range_pass(pairs):
    """'to' / 'through' between two numbers is one "to"; 'dash' / 'hyphen' there
    and 'o'clock' after a number are dropped: the written form has punctuation
    (or nothing) there."""
    out = []
    for k, (tok, src) in enumerate(pairs):
        between = (0 < k < len(pairs) - 1 and pairs[k - 1][0][:1].isdigit()
                   and pairs[k + 1][0][:1].isdigit())
        if between and tok in _RANGE_WORDS:
            out.append(("to", src))
            continue
        if between and tok in _DASH_WORDS or tok == "oclock":
            continue
        out.append((tok, src))
    return out


def _sign_pass(pairs):
    """'negative' before a number is 'minus': the written '-' reads either."""
    return [("minus", src) if tok == "negative" and k + 1 < len(pairs)
            and pairs[k + 1][0][:1].isdigit() else (tok, src)
            for k, (tok, src) in enumerate(pairs)]


_DOTTED_NUM_RE = re.compile(r"\d+(?:\.\d+)*")


def _dotted_pass(pairs, pre):
    """Dotted numbers (versions, IP addresses) read part by part: 'one point two
    point three' and 'one dot two dot three' are the written '1.2.3'."""
    out, i, n = [], 0, len(pairs)
    while i < n:
        tok, src = pairs[i]
        if out and _DOTTED_NUM_RE.fullmatch(out[-1][0]):
            prev, psrc = out[-1]
            if ("." in prev and re.fullmatch(r"0\.\d+", tok)
                    and src and pre[src[0]] == "point"):
                out[-1] = (prev + tok[1:], psrc + src)
                i += 1
                continue
            if (tok == "dot" and i + 1 < n
                    and _DOTTED_NUM_RE.fullmatch(pairs[i + 1][0])):   # "zero dot one" is 0.1
                out[-1] = (f"{prev}.{pairs[i + 1][0]}", psrc + src + pairs[i + 1][1])
                i += 2
                continue
        out.append((tok, src))
        i += 1
    return out


def _int_merge(pairs):
    """Adjacent integers are one number, however they were grouped."""
    out = []
    for tok, src in pairs:
        if out and _is_int(tok) and _is_int(out[-1][0]):
            prev, psrc = out.pop()
            out.append((prev + tok, psrc + src))
        else:
            out.append((tok, src))
    return out


def _letter_merge(pairs):
    """Runs of single letters are one spelled token: 'd r i' -> 'dri', 'a m' -> 'am'."""
    out, i = [], 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and len(pairs[j][0]) == 1 and pairs[j][0].isalpha():
            j += 1
        if j - i >= 2:
            out.append(("".join(p[0] for p in pairs[i:j]), _cat(pairs[i:j])))
            i = j
        else:
            out.append(pairs[i])
            i += 1
    return out


def canon_pairs(pre):
    """Canonical `(token, source_indexes)` pairs of a pretoken list."""
    pairs = _dotted_pass(_number_pass(pre), pre)
    for f in (_sign_pass, _scale_merge, _fraction_pass, _money_pass, _date_pass,
              _range_pass, _int_merge, _letter_merge):
        pairs = f(pairs)
    return pairs


def canon_full(text):
    """`(pairs, pre_tokens, written_flags)`; pairs are `(token, source_indexes)`."""
    pre, flags = pretokens(text)
    return canon_pairs(pre), pre, flags


def canon(text):
    """The canonical token list of a written or spoken text (identical both sides)."""
    return [t for t, _ in canon_full(text)[0]]


# ---------------------------------------------------------------------------
# token equality: abbreviation and roman-numeral tolerance
# ---------------------------------------------------------------------------
#: ASR leaves these abbreviated; each may stand for any of its expansions, so a
#: hypothesis abbreviation equals a reference expansion (and vice versa).
ABBREV = {
    "dr": {"doctor", "drive"}, "st": {"street", "saint"}, "mr": {"mister"},
    "mrs": {"missus", "misses"}, "jr": {"junior"}, "sr": {"senior"},
    "prof": {"professor"}, "rev": {"reverend"}, "gen": {"general"},
    "maj": {"major"}, "sgt": {"sergeant"}, "capt": {"captain"}, "col": {"colonel"},
    "lt": {"lieutenant"}, "gov": {"governor"}, "sen": {"senator"},
    "ave": {"avenue"}, "blvd": {"boulevard"}, "rd": {"road"}, "ln": {"lane"},
    "ct": {"court"}, "pl": {"place"}, "hwy": {"highway"}, "pkwy": {"parkway"},
    "expy": {"expressway"}, "expwy": {"expressway"}, "mt": {"mount", "mountain"},
    "ft": {"feet", "foot", "fort"},
    "vs": {"versus"}, "lb": {"pound", "pounds"}, "lbs": {"pounds"},
    "oz": {"ounce", "ounces"}, "kg": {"kilogram", "kilograms"},
    "km": {"kilometer", "kilometers", "kilometre", "kilometres"},
    "cm": {"centimeter", "centimeters"}, "mm": {"millimeter", "millimeters"},
    "m": {"meter", "meters", "metre", "metres"}, "g": {"gram", "grams"},
    "mi": {"mile", "miles"}, "ml": {"milliliter", "milliliters"},
    "min": {"minute", "minutes"}, "mins": {"minutes"}, "hr": {"hour", "hours"},
    "hrs": {"hours"}, "sec": {"second", "seconds"}, "secs": {"seconds"},
    "ca": {"california"}, "tx": {"texas"}, "fl": {"florida"},
    "n": {"north"}, "s": {"south"}, "e": {"east"}, "w": {"west"},
    "c": {"celsius"}, "f": {"fahrenheit"},
    "ne": {"northeast"}, "nw": {"northwest"}, "se": {"southeast"}, "sw": {"southwest"},
    "approx": {"approximately"}, "dept": {"department"}, "inc": {"incorporated"},
    "ltd": {"limited"}, "corp": {"corporation"}, "nr": {"number", "no"},
    "vol": {"volume"}, "etc": {"etcetera"},
}
_ROM_TOK_RE = re.compile(r"rom(\d+)")


def _roman_lower(v):
    out = []
    for val, sym in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"),
                     (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"),
                     (4, "iv"), (1, "i")):
        while v >= val:
            out.append(sym)
            v -= val
    return "".join(out)


def _roman_equal(rom, other):
    v = int(_ROM_TOK_RE.fullmatch(rom).group(1))
    return other in (str(v), _ord_tok(v), _roman_lower(v))


def tokens_equal(h, r):
    if h == r or r in ABBREV.get(h, ()) or h in ABBREV.get(r, ()):
        return True
    if _ROM_TOK_RE.fullmatch(h):
        return _roman_equal(h, r)
    if _ROM_TOK_RE.fullmatch(r):
        return _roman_equal(r, h)
    return False


_SEG_FILLER = {"the", "and"}


def segments_equal(h, r):
    """Region equality: token-wise `tokens_equal`, ignoring "the"/"and", which carry
    no value in a reading ("Henry the third" / "Henry third"); or the same
    characters split differently ("enterpriseservices" / "enterprise services")."""
    h = [t for t in h if t not in _SEG_FILLER]
    r = [t for t in r if t not in _SEG_FILLER]
    if len(h) == len(r) and all(tokens_equal(a, b) for a, b in zip(h, r)):
        return True
    return bool(h) and "".join(h) == "".join(r)


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------
def align(hyp, ref):
    """Levenshtein alignment under `tokens_equal`.

    -> `(edits, ops)`; ops are `("=", hi, ri)`, `("S", hi, ri)`, `("D", None, ri)`,
    `("I", hi, ri)` where an insertion's `ri` is the ref index it precedes.
    """
    n, m = len(hyp), len(ref)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = 0 if tokens_equal(hyp[i - 1], ref[j - 1]) else 1
            d[i][j] = min(d[i - 1][j - 1] + c, d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            eq = tokens_equal(hyp[i - 1], ref[j - 1])
            if d[i][j] == d[i - 1][j - 1] + (0 if eq else 1):
                ops.append(("=" if eq else "S", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if j > 0 and d[i][j] == d[i][j - 1] + 1:
            ops.append(("D", None, j - 1))
            j -= 1
        else:
            ops.append(("I", i - 1, j))
            i -= 1
    ops.reverse()
    return d[n][m], ops


# ---------------------------------------------------------------------------
# span classes (for `norm`, whose items carry no class per span)
# ---------------------------------------------------------------------------
CLASSES = ("money", "date", "time", "cardinal", "ordinal", "decimal", "fraction",
           "measure", "range", "telephone", "address", "electronic", "roman",
           "serial", "abbreviation", "symbol", "other")
_UNIT_RE = re.compile(
    r"^\d[\d,.]*\s?(?:kg|km|cm|mm|oz|lbs?|ft|in|mi|mph|ml|l|g|mg|gb|mb|kb|hz|khz|"
    r"mhz|ghz|kw|w|v|a|\u00b0\s?[cf]|%|hours?|hrs?|minutes?|mins?|seconds?|secs?|"
    r"miles?|grams?|ounces?|inches|feet|degrees?|kilometres?|\")$", re.I)
_SPOKEN_UNIT = {"percent", "degrees", "degree", "kilograms", "kilometers", "miles",
                "grams", "ounces", "ounce", "inches", "feet", "pounds", "hours",
                "minutes", "seconds", "meters", "liters", "gallons", "volts", "watts",
                "kilometres", "celsius"}
_FRACTION_WORD = {"half", "halves", "third", "thirds", "quarter", "quarters",
                  "fourth", "fourths", "seventh", "sevenths"}


def _classify_token(w, words):
    wl = w.lower()
    if re.search(r"[$\u00a3\u20ac\u00a5\u20a9]", w) or (
            re.search(r"\d", w) and words & {"dollars", "dollar", "pounds", "euros",
                                             "yen", "won", "cents", "cent"}):
        return "money"
    if _PHONE_RE.search(w):
        return "telephone"
    if re.search(r"@|https?://|www\.|\.(?:com|org|net|edu|gov|io)\b", wl):
        return "electronic"
    if re.search(r"\d\s?[ap]\.?\s?m\.?$", wl) or re.fullmatch(r"[+-]?\d{1,2}[:.]\d{2}", w) \
            or "oclock" in words:
        return "time"
    if re.search(r"\d", w) and words & set(_MONTHS):
        return "date"
    if re.fullmatch(r"\d{1,2}/\d{1,2}(?:/\d{2,4})?", w) and not words & _FRACTION_WORD:
        return "date"
    if re.fullmatch(r"\d+\s?/\s?\d+(?:st|nd|rd|th)?", wl) or (
            re.search(r"\d", w) and words & _FRACTION_WORD):
        return "fraction"
    if re.fullmatch(r"\d+\s?[-\u2013]\s?\d+", w) or (
            re.fullmatch(r"\d+", w) is None and re.search(r"\d\s*[-\u2013]\s*\d", w)
            and "to" in words):
        return "range"
    if _UNIT_RE.match(w) or (re.search(r"\d", w) and words & _SPOKEN_UNIT):
        return "measure"
    if re.fullmatch(r"(?:1[0-9]|20)\d\d'?s?|'\d\d", w):
        return "date"
    if re.fullmatch(r"\d+(?:st|nd|rd|th)", wl):
        return "ordinal"
    if re.fullmatch(r"\d+\.\d+", w):
        return "decimal"
    if re.fullmatch(r"(?:no|nr|num)?\.?#?\s?\d[\d,]*", wl):
        return "cardinal"
    if re.fullmatch(r"[MDCLXVI]+\.?", w) and re.fullmatch(
            r"m*(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})", wl.rstrip(".")):
        return "roman"
    if re.search(r"\d", w) and re.search(r"[A-Za-z]", w):
        return "serial"
    if re.fullmatch(r"[a-z.]{1,6}", wl) and wl.replace(".", "") not in words:
        return "abbreviation"
    if not re.search(r"[A-Za-z0-9]", w):
        return "symbol"
    return "other"


_CLASS_PRIORITY = ("money", "telephone", "electronic", "time", "date", "fraction",
                   "range", "measure", "decimal", "ordinal", "cardinal", "serial",
                   "roman", "abbreviation", "symbol", "other")


def classify_span(written, readings):
    """Class of one region from its written form and its accepted readings. NeMo's
    classes are defined by the spoken result, so the readings decide where the
    written form is ambiguous (`1/4` is a date or a fraction). A multi-token
    region takes the highest-priority class of its tokens."""
    words = {_APOS_RE.sub("", x) for r in readings for x in re.split(r"[\s-]+", r.lower())}
    whole = _classify_token(written.strip(), words)
    if whole in ("money", "telephone", "electronic", "time", "date", "fraction", "range"):
        return whole
    got = {_classify_token(t, words) for t in (written.split() or [written])}
    for c in _CLASS_PRIORITY:
        if c in got:
            return c
    return "other"


# ---------------------------------------------------------------------------
# item spec: regions, readings, canonical reference variants
# ---------------------------------------------------------------------------
_EDGE = S._EDGE_PUNCT + "<>"


def _words(text):
    """`[(display, normalized)]` for whitespace words that survive normalization."""
    out = []
    for w in str(text).split():
        norm = _APOS_RE.sub("", w).strip(_EDGE).lower()
        if norm:
            out.append((w.strip(_EDGE) or w, norm))
    return out


def _opcodes(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()


def _edge_maps(opcodes):
    """`(start, end)`: for a first-sequence index, the second-sequence index a
    segment *starting* / *ending* there maps to. Inside an equal block both are the
    shifted index; at a changed block's edges they are the block's own edges."""
    start, end = {}, {}
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for k in range(i2 - i1 + 1):
                start.setdefault(i1 + k, j1 + k)
                end[i1 + k] = j1 + k
        else:
            start.setdefault(i1, j1)
            end[i2] = j2
            if tag == "replace" and i2 - i1 == j2 - j1:
                # word for word ("Dr. St." -> "Drive Saint"): inner edges map too
                for k in range(1, i2 - i1):
                    start.setdefault(i1 + k, j1 + k)
                    end[i1 + k] = j1 + k
    return start, end


def derive_regions(raw_norm, gold, others):
    """Non-standard-word regions of a written sentence.

    The atomic regions are where `gold` (the first accepted reading) differs from
    the written text. Every other reading that differs from `gold` outside those
    regions -- "the 19th of june" against "june 19th" reorders words around the
    month -- widens the region that touches the difference, so coupled
    alternatives stay in one region. Returns `(regions, g_start, g_end)`: raw word
    intervals, and the maps from a raw edge to a gold edge.
    """
    g1 = [x[1] for x in gold]
    ops = _opcodes(raw_norm, g1)
    g_raw = [None] * len(g1)
    ivs = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for t in range(j2 - j1):
                g_raw[j1 + t] = (i1 + t, i1 + t + 1)
        else:
            # a pure insertion ("1000 USD" -> "... dollars") belongs to the word before
            ivs.append([i1, i2] if i2 > i1 else [max(i1 - 1, 0), max(i1, 1)])
            for j in range(j1, j2):
                g_raw[j] = (i1, i2) if i2 > i1 else (max(i1 - 1, 0), max(i1, 1))
    for other in others:
        on = [x[1] for x in other]
        for tag, j1, j2, _, _ in _opcodes(g1, on):
            if tag == "equal":
                continue
            lo_j, hi_j = (j1, j2) if j1 != j2 else (max(j1 - 1, 0), min(j1 + 1, len(g1)))
            if hi_j > lo_j:
                ivs.append([min(g_raw[j][0] for j in range(lo_j, hi_j)),
                            max(g_raw[j][1] for j in range(lo_j, hi_j))])
    ivs.sort()
    merged = []
    for a, b in ivs:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    g_start, g_end = _edge_maps(ops)
    return [tuple(m) for m in merged], g_start, g_end


def _normspace(s):
    return " ".join(str(s).split())


def _find_words(raw_norm, text):
    """Raw word interval `(a, b)` where `text`'s words occur, or None."""
    words = [x[1] for x in _words(text)]
    for a in range(len(raw_norm) - len(words) + 1):
        if words and raw_norm[a:a + len(words)] == words:
            return (a, a + len(words))
    return None


def _surface_words(words):
    """Spoken surface of a word list: `and` between number words dropped."""
    words = [w for w in words if w != DAY_SEP]
    out = []
    for i, t in enumerate(words):
        if (t == "and" and 0 < i < len(words) - 1
                and words[i - 1] in _CORE and words[i + 1] in _CORE):
            continue
        out.append(t)
    return tuple(out)


def _surface(text):
    return _surface_words(pretokens(text)[0])


def _cut(a, b, cuts, g_start, g_end):
    """Region `[a, b)` cut at the inner `cuts` that map to the gold reading."""
    pts = sorted(c for c in cuts if a < c < b and c in g_start and c in g_end)
    edges = [a] + pts + [b]
    return list(zip(edges[:-1], edges[1:]))


class ItemSpec:
    """The reference side of one item, precomputed once and reused per system.

    `refs`      accepted reading k: `{"tokens": canonical, "spans": [(a, b) per region],
                "surface": [surface words per region], "text": [segment per region]}`
    `rejected`  the same for `~~0` readings
    `regions`   `{"written", "class", "accepted", "rejected", "surface"}` per region;
                accepted/rejected are sets of canonical token tuples
    """

    def __init__(self, item):
        self.uttid = item.get("uttid")
        self.text = item["text"]
        acc = item.get("accepted_spoken") or [item["gold_spoken"]]
        rej = item.get("rejected_spoken") or []
        raw = _words(self.text)
        raw_norm = [x[1] for x in raw]
        acc_w = [_words(a) for a in acc]
        rej_w = [_words(r) for r in rej]
        regions, g_start, g_end = derive_regions(raw_norm, acc_w[0], acc_w[1:] + rej_w)
        # An annotated token (`normx`'s `nsw`) can hold several regions -- `1428 Elm
        # St.` differs from its reading at `1428` and at `St.`; the street name is
        # carrier. Regions are matched and judged one by one; `group` ties them to
        # their token, which is what is counted (`summarize`) and classed.
        nsw = [(s, _find_words(raw_norm, s.get("written", ""))) for s in item.get("nsw") or []]
        # Two annotated tokens side by side ("Oak Dr. St. Paul") read as one changed
        # block; it is cut between them when the block maps word for word.
        cuts = {iv[1] for _, iv in nsw if iv} & {iv[0] for _, iv in nsw if iv}
        regions = [piece for a, b in regions for piece in _cut(a, b, cuts, g_start, g_end)]
        g1n = [x[1] for x in acc_w[0]]
        edges = [(g_start[a], g_end[b]) for a, b in regions]
        self.refs = [self._variant(g1n, w, edges) for w in acc_w]
        self.rejected = [self._variant(g1n, w, edges) for w in rej_w]
        self.regions = []
        for ri, (a, b) in enumerate(regions):
            written = " ".join(w for w, _ in raw[a:b])
            readings = [v["text"][ri] for v in self.refs]
            acc_set = {v["segments"][ri] for v in self.refs}
            surf = {v["surface"][ri] for v in self.refs}
            group = next((gi for gi, (_, iv) in enumerate(nsw)
                          if iv and iv[0] < b and a < iv[1]), None)
            cls = nsw[group][0].get("class") if group is not None else None
            self.regions.append({
                "written": written, "group": group,
                "class": cls or classify_span(written, readings),
                "accepted": acc_set,
                "rejected": {v["segments"][ri] for v in self.rejected} - acc_set,
                "surface": surf,
                "rejected_surface": {v["surface"][ri] for v in self.rejected} - surf})

    @staticmethod
    def _variant(g1n, gold, edges):
        """Canonicalize one whole reading and find each region in it.

        The reading is canonicalized once, so passes that cross a region edge
        (a day reordered around its month, "$2.5" + "million", a year after a
        day) see the whole sentence. A canonical token belongs to the region its
        source words came from; region edges are given in first-reading words.
        """
        start, end = _edge_maps(_opcodes(g1n, [x[1] for x in gold]))
        word_region = {}
        bounds = []
        for ri, (ja, jb) in enumerate(edges):
            ka, kb = start[ja], end[jb]
            bounds.append((ka, kb))
            for w in range(ka, kb):
                word_region[w] = ri
        pre, wid = [], []
        for wi, (disp, _) in enumerate(gold):
            p, _ = pretokens(disp)
            pre += p
            wid += [wi] * len(p)
        pairs = canon_pairs(pre)
        tokens = [t for t, _ in pairs]
        owner = [min((word_region[wid[s]] for s in src if wid[s] in word_region),
                     default=None) for _, src in pairs]
        spans, prev_end = [], 0
        for ri, (ka, kb) in enumerate(bounds):
            idx = [k for k, o in enumerate(owner) if o == ri]
            if idx:
                a, b = max(min(idx), prev_end), max(idx) + 1
            else:                        # a reading that says nothing there ("/")
                a = next((k for k, (_, src) in enumerate(pairs)
                          if min(wid[s] for s in src) >= ka), len(pairs))
                a = b = max(a, prev_end)
            spans.append((a, b))
            prev_end = b
        return {"tokens": tokens, "spans": spans,
                "segments": [tuple(tokens[a:b]) for a, b in spans],
                "text": [" ".join(w for w, _ in gold[ka:kb]) for ka, kb in bounds],
                "surface": [_surface_words([pre[s] for s in range(len(pre))
                                            if ka <= wid[s] < kb]) for ka, kb in bounds]}


# ---------------------------------------------------------------------------
# adjudication store
# ---------------------------------------------------------------------------
#: Labels a judge gives a (item, region, hypothesis span) the grader did not
#: accept. `acceptable` counts as correct; `format` / `value` pin the error type
#: (Zhang et al. 2023's "format" = infelicitous but value-preserving); a span the
#: judge thinks the ASR garbled (`asr_artifact`) leaves the span-accuracy
#: denominator and is reported; `unclear` keeps the automatic verdict.
LABELS = ("acceptable", "format", "value", "asr_artifact", "unclear")
_LABEL_VERDICT = {"acceptable": "correct", "format": "wording", "value": "value",
                  "asr_artifact": "asr_artifact"}


def adj_key(uttid, region, hyp_span):
    return f"{uttid}\t{region}\t{' '.join(hyp_span)}"


def load_adjudications(path):
    """`{key: label}` from a JSONL of `{uttid, region, hyp_span, label, ...}`.
    Later rows win, so a re-judged span is relabelled by appending."""
    out = {}
    if not path or not Path(path).is_file():
        return out
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row["label"] not in LABELS:
                raise ValueError(f"{path}:{ln}: unknown label {row['label']!r}")
            out[adj_key(row["uttid"], row["region"], row["hyp_span"].split())] = row["label"]
    return out


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
UNSCOREABLE_TAG = "<UNSCOREABLE"


def _value_sig(tokens):
    """The numbers a region says, independent of form: currency, ordinal and
    decade suffixes stripped, decimals normalized, adjacent groups joined."""
    out = []
    for t in tokens:
        m = re.fullmatch(r"(?:usd|gbp|eur|jpy|krw)?(\d+(?:\.\d+)?)(?:st|nd|rd|th|d)?s?", t)
        if m:
            v = Decimal(m.group(1))
            out.append(format(v.normalize(), "f") if v == v.to_integral_value()
                       else str(v))
        elif re.fullmatch(r"\d+(?:\.\d+){2,}", t):           # 1.2.3
            out.append(t)
        elif "/" in t and re.fullmatch(r"\d+/\d+", t):
            out.append(t)
        elif _ROM_TOK_RE.fullmatch(t):
            out.append(_ROM_TOK_RE.fullmatch(t).group(1))
    return "|".join(out)


def _verdict(hseg, reg):
    if any(segments_equal(hseg, a) for a in reg["accepted"]):
        return "correct"
    if not hseg:
        return "missing"
    hs = _value_sig(hseg)
    if any(hs == _value_sig(a) for a in reg["accepted"]):
        return "wording"
    return "value"


def score_item(spec, hyp, adjudications=None):
    """Grade one transcript against an `ItemSpec`.

    -> dict with `wer` (best accepted reading), `edits`, `ref_len`, `exact`,
    `carrier_edits` / `carrier_len`, `spans` (one per region), `known_wrong`.
    """
    adj = adjudications or {}
    if hyp is None or str(hyp).startswith(UNSCOREABLE_TAG) or not canon(hyp):
        best = max(spec.refs, key=lambda v: len(v["tokens"]))
        n = max(len(best["tokens"]), 1)
        car = n - sum(b - a for a, b in best["spans"])
        spans_out = [{"region": ri, "group": reg["group"], "written": reg["written"],
                      "class": reg["class"],
                      "verdict": "missing", "auto": "missing", "adjudicated": None,
                      "hyp_span": "", "hyp_text": "", "strict": None, "known_wrong": False}
                     for ri, reg in enumerate(spec.regions)]
        return {"uttid": spec.uttid, "hyp": hyp, "wer": 1.0, "edits": n, "ref_len": n,
                "exact": False, "carrier_edits": car, "carrier_len": car,
                "spans": spans_out, "known_wrong": False, "hyp_tokens": [],
                "ref_index": None, "unscoreable": True}
    pairs, pre, flags = canon_full(hyp)
    htoks = [t for t, _ in pairs]
    best = None
    for k, v in enumerate(spec.refs):
        edits, ops = align(htoks, v["tokens"])
        wer = edits / max(len(v["tokens"]), 1)
        if best is None or wer < best[0]:
            best = (wer, edits, ops, k)
    wer, edits, ops, k = best
    ref = spec.refs[k]
    inside = {}
    for ri, (a, b) in enumerate(ref["spans"]):
        for p in range(a, b):
            inside[p] = ri
    seg = defaultdict(list)                      # region -> hyp token indexes
    carrier_edits = 0
    for tag, hi, rj in ops:
        if tag in ("=", "S"):
            if rj in inside:
                seg[inside[rj]].append(hi)
            elif tag == "S":
                carrier_edits += 1
        elif tag == "D":
            if rj not in inside:
                carrier_edits += 1
        elif rj in inside and (rj - 1) in inside and inside[rj] == inside[rj - 1]:
            seg[inside[rj]].append(hi)           # insertion inside a region
        else:
            carrier_edits += 1
    carrier_len = len(ref["tokens"]) - sum(b - a for a, b in ref["spans"])
    spans_out = []
    for ri, reg in enumerate(spec.regions):
        idx = sorted(seg.get(ri, []))
        hseg = tuple(htoks[i] for i in idx)
        src = sorted({s for i in idx for s in pairs[i][1]})
        surface = None if any(flags[s] for s in src) else _surface_words([pre[s] for s in src])
        auto = _verdict(hseg, reg)
        known_wrong = (any(segments_equal(hseg, r) for r in reg["rejected"]) and auto != "correct"
                       or surface is not None and surface in reg["rejected_surface"])
        if known_wrong and auto == "correct":
            auto = "wording"             # e.g. "two five kilograms": right value, listed wrong
        label = adj.get(adj_key(spec.uttid, ri, hseg))
        verdict, adjudicated = auto, None
        if auto != "correct" and not known_wrong and label in _LABEL_VERDICT:
            adjudicated = label
            verdict = _LABEL_VERDICT[label]
        strict = (surface in reg["surface"]) if auto == "correct" and surface is not None else None
        spans_out.append({"region": ri, "group": reg["group"], "written": reg["written"],
                          "class": reg["class"],
                          "verdict": verdict, "auto": auto, "adjudicated": adjudicated,
                          "hyp_span": " ".join(hseg),
                          "hyp_text": " ".join(w for w in (pre[s] for s in src) if w != DAY_SEP),
                          "strict": strict, "known_wrong": known_wrong})
    sent_known_wrong = any(len(htoks) == len(v["tokens"]) and
                           all(tokens_equal(a, b) for a, b in zip(htoks, v["tokens"]))
                           for v in spec.rejected)
    return {"uttid": spec.uttid, "hyp": hyp, "wer": wer, "edits": edits,
            "ref_len": max(len(ref["tokens"]), 1), "exact": edits == 0,
            "carrier_edits": carrier_edits, "carrier_len": carrier_len,
            "spans": spans_out, "ref_index": k, "hyp_tokens": htoks,
            "known_wrong": sent_known_wrong or any(s["known_wrong"] for s in spans_out),
            "unscoreable": False}


def queue_rows(spec, result):
    """Regions a judge should look at: not accepted, not a known-wrong reading,
    not yet adjudicated. `hyp_span` (canonical) is the label key; the judge sees
    `hyp_text` (the transcript's own words for the span) and the `transcript`."""
    if result["unscoreable"]:
        return []
    rows = []
    for s in result["spans"]:
        if s["auto"] == "correct" or s["known_wrong"] or s["adjudicated"] is not None:
            continue
        reg = spec.regions[s["region"]]
        rows.append({"uttid": spec.uttid, "region": s["region"],
                     "written": s["written"], "class": s["class"],
                     "sentence": spec.text, "hyp_span": s["hyp_span"],
                     "hyp_text": s["hyp_text"], "transcript": result["hyp"],
                     "auto": s["auto"],
                     "readings": sorted({ref["text"][s["region"]] for ref in spec.refs}),
                     # a listed-wrong sentence can read this region correctly
                     "rejected_readings": sorted({ref["text"][s["region"]]
                                                  for ref in spec.rejected}
                                                 - {ref["text"][s["region"]]
                                                    for ref in spec.refs})})
    return rows


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """95% Wilson interval of a proportion, in percent."""
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * max(0.0, centre - half), 2), round(100 * min(1.0, centre + half), 2)]


#: A class measured on fewer regions than this is reported as indicative only.
MIN_CLASS_N = 20


def _block(c):
    denom = c["n"] - c["asr_artifact"]
    return {"n": c["n"], "n_scored": denom,
            "correct": c["correct"], "wording": c["wording"], "value": c["value"],
            "missing": c["missing"], "asr_artifact": c["asr_artifact"],
            "adjudicated": c["adjudicated"], "known_wrong": c["known_wrong"],
            "span_accuracy": round(100 * c["correct"] / denom, 2) if denom else None,
            "span_accuracy_ci95": wilson(c["correct"], denom),
            "unrecoverable_rate": (round(100 * (c["value"] + c["missing"]) / denom, 2)
                                   if denom else None),
            "strict_true": c["strict_true"], "strict_false": c["strict_false"],
            "strict_unverifiable": c["strict_unknown"],
            "indicative_only": denom < MIN_CLASS_N}


def _units(spans):
    """The graded units of one item: each region on its own, except that the
    regions of one annotated token (`group`) are one unit -- correct only when all
    of them are, otherwise its worst error; an `asr_artifact` region drops the
    unit only when nothing else in it is wrong."""
    groups, out = defaultdict(list), []
    for s in spans:
        if s.get("group") is None:
            out.append(s)
        else:
            groups[s["group"]].append(s)
    for g in groups.values():
        v = {s["verdict"] for s in g}
        if v == {"missing"}:
            verdict = "missing"
        elif v & {"missing", "value"}:
            verdict = "value"
        elif "wording" in v:
            verdict = "wording"
        elif "asr_artifact" in v:
            verdict = "asr_artifact"
        else:
            verdict = "correct"
        stricts = [s["strict"] for s in g]
        out.append({"class": g[0]["class"], "verdict": verdict,
                    "auto": "correct" if all(s["auto"] == "correct" for s in g) else "error",
                    "adjudicated": next((s["adjudicated"] for s in g if s["adjudicated"]), None),
                    "known_wrong": any(s["known_wrong"] for s in g),
                    "strict": (False if False in stricts else
                               True if all(x is True for x in stricts) else None)})
    return out


def verified_units(written_items, spoken_items):
    """Pair the graded units (`_units`) of the two transcript channels, unit by unit.

    `written_items` / `spoken_items` are `{uttid: item}` from `norm_eval.json` /
    `norm_eval.spoken.json`; an uttid absent from either channel is skipped. One
    record per unit: `{uttid, k, cls, written_ok, spoken_ok, verified_ok, hidden,
    artifact}`. A unit is *hidden* when the written channel got it right but wrote it
    as digits or an abbreviation (`strict is None`): its reading is unknown there, so
    it is *verified* only if the spoken channel also got it right. `electronic` is
    verified on the written channel alone: Parakeet drops "dot". `artifact` marks a
    unit either channel's judge called an ASR artifact; callers leave those out.
    """
    out = []
    for uttid, it in written_items.items():
        sp = spoken_items.get(uttid)
        if sp is None:
            continue
        for k, (uq, up) in enumerate(zip(_units(it["spans"]), _units(sp["spans"]))):
            q_ok, p_ok = uq["verdict"] == "correct", up["verdict"] == "correct"
            hidden = q_ok and uq["strict"] is None
            verified = q_ok if uq["class"] == "electronic" else q_ok and (not hidden or p_ok)
            out.append({"uttid": uttid, "k": k, "cls": uq["class"], "written_ok": q_ok,
                        "spoken_ok": p_ok, "verified_ok": verified, "hidden": hidden,
                        "artifact": "asr_artifact" in (uq["verdict"], up["verdict"])})
    return out


def summarize(results):
    """Aggregate per-item results (from `score_item`) into the leaf summary. The
    unit counted is the annotated token where an item has them (`_units`), else
    the region."""
    n = len(results)
    clip = [min(r["wer"], 1.0) for r in results]
    tot_edits = sum(r["edits"] for r in results)
    tot_ref = sum(r["ref_len"] for r in results)
    car_e = sum(r["carrier_edits"] for r in results)
    car_n = sum(r["carrier_len"] for r in results)
    by_class = defaultdict(Counter)
    overall = Counter()
    for r in results:
        for s in _units(r["spans"]):
            for c in (by_class[s["class"]], overall):
                c["n"] += 1
                c[s["verdict"]] += 1
                c["adjudicated"] += s["adjudicated"] is not None
                c["known_wrong"] += bool(s["known_wrong"])
                if s["verdict"] == "correct" and s["auto"] == "correct":
                    c["strict_true"] += s["strict"] is True
                    c["strict_false"] += s["strict"] is False
                    c["strict_unknown"] += s["strict"] is None
    with_spans = [r for r in results if r["spans"]]
    unrec = sum(any(s["verdict"] in ("value", "missing") for s in r["spans"])
                for r in with_spans)
    pending = sum(s["auto"] != "correct" and not s["known_wrong"]
                  and s["adjudicated"] is None and not r["unscoreable"]
                  for r in results for s in r["spans"])
    return {
        "n_items": n,
        "wer_gold_clip": round(100 * sum(clip) / n, 3) if n else None,
        "wer_gold_micro": round(100 * tot_edits / tot_ref, 3) if tot_ref else None,
        "sentence_exact": round(100 * sum(r["exact"] for r in results) / n, 2) if n else None,
        "carrier_wer": round(100 * car_e / car_n, 3) if car_n else None,
        "n_items_with_spans": len(with_spans),
        "unrecoverable_item_rate": (round(100 * unrec / len(with_spans), 2)
                                    if with_spans else None),
        "known_wrong_items": sum(r["known_wrong"] for r in results),
        "n_unscoreable": sum(r["unscoreable"] for r in results),
        "n_review_pending": pending,
        "spans": _block(overall),
        "by_class": {c: _block(by_class[c]) for c in sorted(by_class)},
    }


def source_digest():
    """Hash of the code that defines the metric, so a result names its scorer."""
    h = hashlib.sha256()
    for p in (Path(__file__), Path(S.__file__)):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]
