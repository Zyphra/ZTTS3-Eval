"""Value grader of the `nsw` family for en de es fr it ja ko ru zh.

`grade(lang, cls, value, hyp) -> (ok, reason)`, reason one of `ok value missing`:
did the transcript `hyp` say the item's value? English has two graders: `grade("en",
...)` reads the spoken-form ASR channel (lowercase words, no ITN; see "English"
below), and `grade_en(item, hyp, units=None)` the written channel (ITN applied) by
`utils.nsw_items.EN_GRADER` (`utils/norm_eval`, `utils.entity_match`, or norm_eval
plus the unit mention `unit_mentioned`, which accepts abbreviations).

The whole transcript is searched: a carrier holds no digit, number word or class
word (`utils/nsw_carriers.py` refuses one that does), so anything number-like in
the transcript came from the entity. From the NFKC / casefolded (Latin: accent
folded; ru: ё -> е) transcript the grader reads

* digit runs, with the language's group and decimal separators (de es it
  `1.234,5`; fr ru `1 234,5`; ja ko zh `1,234.5`);
* number-word phrases: per-language morphemes composed into cardinals, glued
  compounds split (de `zweihundertvierunddreißig`, it `duecentotrentaquattro`),
  fr hyphenated forms, ordinals (de `-te/-ste`, es `vigésimo primero`, fr
  `-ième`, it `-esimo`, ru adjective endings incl. the genitive of dates);
  article homographs of 'one' (fr un, es un/una, de ein/eine, it un/una, ru
  одна) count only next to another number or a class word;
* CJK numeral runs (positional or digit by digit) and sino-Korean / native
  Korean numerals (attributive 한 두 세 네 스무 only before a counter, `N 번째`);
* decimal separator words (Komma, coma, virgule, virgola, запятая, целых ...
  сотых, 点, 점), percent, currency, unit, month and hour words.

Class rules (`value` as drawn by `utils.nsw_items.draw_value`):

* digits / telephone: the digits of one run of adjacent numbers equal the gold
  digits (ru: the leading 7 is optional);
* characters: consecutive letters / digits / digit words spell the gold code;
* cardinal / ordinal: the gold integer is among the numbers;
* decimal: a number equals the gold decimal;
* percent / measure: the number equals the gold and a percent / the gold
  unit's mention is present;
* money: the amount equals the gold (one decimal number, or an integer and the
  cents number after it) and a currency mention is present;
* date: day, month (name; numeric only before 月 / 월) and year all present;
* time: an (h, m) pair in order with h = gold h (mod 12) and m = gold m
  (minute 0: the hour, not followed by another minute);
* address: the house number is present and the street name (accent-folded)
  occurs.

English (`grade("en", ...)`, `EN_RULES`): number words compose only under the
English grammar (`_can_continue_en`): 1-999 groups ('[u] hundred [and] [tens] [unit]',
'fifteen hundred' / 'ninety-nine hundred' before any scale) times strictly
decreasing scales, so 'nine thousand seven hundred ninety-nine thousand six hundred
eighty-three' is two numbers, never 9,799,683; a scale word left over next to a number
('four million million', 'thirty million thousand') makes it no whole reading.
Accepted variants: hyphens, 'and', 'a hundred' / 'a thousand' / 'a dollar' / 'a
kilogram', 'oh'/'o' and 'zero'/'nought' for 0 next to a number, 'double'/'triple'
digits, 'point' + digits (also a leading 'point five'; 'one point five million' is
1,500,000), ordinals (first .. twelfth, -th, -ieth, hundredth, thousandth,
millionth), 'percent'/'per cent', month names, a.m./p.m., o'clock. The spoken ASR's
homophone 'for' is 4 between two number words ('to'/'too' 2 in digit runs).
Per class:

* cardinal / ordinal / decimal / percent / measure: one number that is a whole run
  of number words (no number word touching it) equals the gold, ordinals only for
  `ordinal`; decimal also '<whole> point <digits>' with the whole part in digit
  groups ('six thirty-one point three three'); percent followed by 'percent';
  measure followed by the unit's spoken name (`EN_SPOKEN_UNITS`: words, not letters),
  a negative value with 'minus' / 'negative' right before it;
* digits / telephone: a run of number words splits into well-formed numbers whose
  digits spell the gold ('two oh three', 'twenty-five ninety-nine', 'eight hundred');
  a split inside a number that would compose ('seventy | seven' for 707) only at a
  hundred / scale, before a hundreds group, or (telephone) at the written layout's
  group boundary;
* money: '<amount> dollar(s) [and] [<cents> [cent(s)]]' or '<cents> cent(s)'; a dict
  value `{"amount", "currency"[, "per"]}` names its currency (`EN_CURRENCIES`: euros,
  pounds, yen, rupees ..., an adjective like 'us' / 'british' allowed before the
  word) and, with `per`, the unit after 'per' / 'a' / 'an' ('per pound');
* time: 'H M' ('nine forty-seven', 'nine oh five'), 'H o'clock', 'H', 'half /
  quarter / M past|to H', noon, midnight; an a.m./p.m. said must agree;
* date: '<month> [the] <day> <year>' or '<day> of <month> <year>', the year as one
  number or in pairs ('nineteen eighty-four', 'twenty oh six');
* address: the house number right before the street name, as a cardinal or in
  digit groups ('nine forty-seven');
* characters: the shared rule.
"""
import functools
import re
import unicodedata
from decimal import Decimal

from utils import nsw_items as I

LANGS = ("en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru")
LATIN = ("de", "es", "fr", "it")
UNSCOREABLE_TAG = "<UNSCOREABLE"


def fold(lang, s):
    """NFKC + casefold; Latin languages accent-folded, ru ё -> е."""
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    if lang in LATIN or lang == "en":
        s = unicodedata.normalize("NFC", "".join(
            c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)))
    elif lang == "ru":
        s = s.replace("ё", "е")
    return s


# --- lexicons (folded) ---------------------------------------------------------------
# kind: u unit 0-9, t complete 10-29 (teens; es veinti*), d tens, H hundreds word
# (cien, двести), h hundred multiplier (hundert, cent, cento), s scale (1000, 10^6),
# X an ordinal >= 1000 that stands alone (двухтысячный), c connector.
def _lex(pairs):
    return {w: v for ws, v in pairs for w in ws.split()}


_DE = _lex([
    ("null", (0, "u")), ("eins", (1, "u")), ("zwei zwo", (2, "u")), ("drei", (3, "u")),
    ("vier", (4, "u")), ("funf", (5, "u")), ("sechs", (6, "u")), ("sieben", (7, "u")),
    ("acht", (8, "u")), ("neun", (9, "u")),
    ("zehn", (10, "t")), ("elf", (11, "t")), ("zwolf", (12, "t")), ("dreizehn", (13, "t")),
    ("vierzehn", (14, "t")), ("funfzehn", (15, "t")), ("sechzehn", (16, "t")),
    ("siebzehn", (17, "t")), ("achtzehn", (18, "t")), ("neunzehn", (19, "t")),
    ("zwanzig", (20, "d")), ("dreissig", (30, "d")), ("vierzig", (40, "d")),
    ("funfzig", (50, "d")), ("sechzig", (60, "d")), ("siebzig", (70, "d")),
    ("achtzig", (80, "d")), ("neunzig", (90, "d")),
    ("hundert", (100, "h")), ("tausend", (1000, "s")), ("million millionen", (10 ** 6, "s")),
    ("und", (None, "c"))])

_ES = _lex([
    ("cero", (0, "u")), ("uno", (1, "u")), ("dos", (2, "u")), ("tres", (3, "u")),
    ("cuatro", (4, "u")), ("cinco", (5, "u")), ("seis", (6, "u")), ("siete", (7, "u")),
    ("ocho", (8, "u")), ("nueve", (9, "u")),
    ("diez", (10, "t")), ("once", (11, "t")), ("doce", (12, "t")), ("trece", (13, "t")),
    ("catorce", (14, "t")), ("quince", (15, "t")), ("dieciseis", (16, "t")),
    ("diecisiete", (17, "t")), ("dieciocho", (18, "t")), ("diecinueve", (19, "t")),
    ("veintiuno veintiun veintiuna", (21, "t")), ("veintidos", (22, "t")),
    ("veintitres", (23, "t")), ("veinticuatro", (24, "t")), ("veinticinco", (25, "t")),
    ("veintiseis", (26, "t")), ("veintisiete", (27, "t")), ("veintiocho", (28, "t")),
    ("veintinueve", (29, "t")),
    ("veinte", (20, "d")), ("treinta", (30, "d")), ("cuarenta", (40, "d")),
    ("cincuenta", (50, "d")), ("sesenta", (60, "d")), ("setenta", (70, "d")),
    ("ochenta", (80, "d")), ("noventa", (90, "d")),
    ("cien ciento", (100, "H")), ("doscientos doscientas", (200, "H")),
    ("trescientos trescientas", (300, "H")), ("cuatrocientos cuatrocientas", (400, "H")),
    ("quinientos quinientas", (500, "H")), ("seiscientos seiscientas", (600, "H")),
    ("setecientos setecientas", (700, "H")), ("ochocientos ochocientas", (800, "H")),
    ("novecientos novecientas", (900, "H")),
    ("mil", (1000, "s")), ("millon millones", (10 ** 6, "s")), ("y", (None, "c"))])
_ES_ORD = {"primer": 1, "primero": 1, "primeros": 1, "tercer": 3}
for _stem, _v in (("segund", 2), ("tercer", 3), ("cuart", 4), ("quint", 5), ("sext", 6),
                  ("septim", 7), ("setim", 7), ("octav", 8), ("noven", 9), ("decim", 10),
                  ("undecim", 11), ("duodecim", 12), ("vigesim", 20), ("trigesim", 30),
                  ("cuadragesim", 40), ("quadragesim", 40), ("quincuagesim", 50), ("sexagesim", 60),
                  ("septuagesim", 70), ("octogesim", 80), ("nonagesim", 90),
                  ("centesim", 100)):
    for _e in ("o", "a", "os", "as"):
        _ES_ORD[_stem + _e] = _v

_FR = _lex([
    ("zero", (0, "u")), ("deux", (2, "u")), ("trois", (3, "u")), ("quatre", (4, "u")),
    ("cinq", (5, "u")), ("six", (6, "u")), ("sept", (7, "u")), ("huit", (8, "u")),
    ("neuf", (9, "u")),
    ("dix", (10, "t")), ("onze", (11, "t")), ("douze", (12, "t")), ("treize", (13, "t")),
    ("quatorze", (14, "t")), ("quinze", (15, "t")), ("seize", (16, "t")),
    ("dixsept", (17, "t")), ("dixhuit", (18, "t")), ("dixneuf", (19, "t")),
    ("vingt vingts", (20, "d")), ("trente", (30, "d")), ("quarante", (40, "d")),
    ("cinquante", (50, "d")), ("soixante", (60, "d")), ("septante", (70, "d")),
    ("quatrevingt quatrevingts huitante octante", (80, "d")), ("nonante", (90, "d")),
    ("cent cents", (100, "h")), ("mille mil", (1000, "s")),
    ("million millions", (10 ** 6, "s")), ("et", (None, "c"))])

_IT = _lex([
    ("zero", (0, "u")), ("uno", (1, "u")), ("due", (2, "u")), ("tre", (3, "u")),
    ("quattro", (4, "u")), ("cinque", (5, "u")), ("sei", (6, "u")), ("sette", (7, "u")),
    ("otto", (8, "u")), ("nove", (9, "u")),
    ("dieci", (10, "t")), ("undici", (11, "t")), ("dodici", (12, "t")), ("tredici", (13, "t")),
    ("quattordici", (14, "t")), ("quindici", (15, "t")), ("sedici", (16, "t")),
    ("diciassette", (17, "t")), ("diciotto dicotto", (18, "t")), ("diciannove", (19, "t")),
    ("venti vent", (20, "d")), ("trenta trent", (30, "d")), ("quaranta quarant", (40, "d")),
    ("cinquanta cinquant", (50, "d")), ("sessanta sessant", (60, "d")),
    ("settanta settant", (70, "d")), ("ottanta ottant", (80, "d")),
    ("novanta novant", (90, "d")),
    ("cento cent", (100, "h")), ("mille mila", (1000, "s")),
    ("milione milioni", (10 ** 6, "s")), ("e", (None, "c"))])
_IT_STEMS = _lex([("undic", (11, "t")), ("dodic", (12, "t")), ("tredic", (13, "t")),
                  ("quattordic", (14, "t")), ("quindic", (15, "t")), ("sedic", (16, "t")),
                  ("diciassett", (17, "t")), ("diciott", (18, "t")), ("diciannov", (19, "t")),
                  ("quattr", (4, "u")), ("cinqu", (5, "u")), ("sett", (7, "u")),
                  ("ott", (8, "u")), ("nov", (9, "u")), ("un", (1, "u")), ("du", (2, "u")),
                  ("dicott", (18, "t")),
                  ("mill", (1000, "s")), ("milion", (10 ** 6, "s"))])
_IT_ORD = {}
for _stem, _v in (("prim", 1), ("second", 2), ("terz", 3), ("quart", 4), ("quint", 5),
                  ("sest", 6), ("settim", 7), ("ottav", 8), ("non", 9), ("decim", 10)):
    for _e in ("o", "a", "i", "e"):
        _IT_ORD[_stem + _e] = _v
for _w in ("prima", "prime"):          # "prima" is 'before'; only masculine 'primo' is 1st
    del _IT_ORD[_w]

_RU = _lex([
    ("ноль нуль", (0, "u")), ("один одного", (1, "u")), ("два две двух", (2, "u")),
    ("три трех", (3, "u")), ("четыре четырех", (4, "u")), ("пять пяти", (5, "u")),
    ("шесть шести", (6, "u")), ("семь семи", (7, "u")), ("восемь восьми", (8, "u")),
    ("девять девяти", (9, "u")),
    ("десять десяти", (10, "t")), ("одиннадцать", (11, "t")), ("двенадцать", (12, "t")),
    ("тринадцать", (13, "t")), ("четырнадцать", (14, "t")), ("пятнадцать", (15, "t")),
    ("шестнадцать", (16, "t")), ("семнадцать", (17, "t")), ("восемнадцать", (18, "t")),
    ("девятнадцать", (19, "t")),
    ("двадцать двадцати", (20, "d")), ("тридцать тридцати", (30, "d")),
    ("сорок сорока", (40, "d")), ("пятьдесят пятидесяти", (50, "d")),
    ("шестьдесят шестидесяти", (60, "d")), ("семьдесят семидесяти", (70, "d")),
    ("восемьдесят восьмидесяти", (80, "d")), ("девяносто девяноста", (90, "d")),
    ("сто", (100, "H")), ("двести", (200, "H")), ("триста", (300, "H")),
    ("четыреста", (400, "H")), ("пятьсот", (500, "H")), ("шестьсот", (600, "H")),
    ("семьсот", (700, "H")), ("восемьсот", (800, "H")), ("девятьсот", (900, "H")),
    ("тысяча тысячи тысяч тысячу", (1000, "s")),
    ("миллион миллиона миллионов", (10 ** 6, "s"))])
_RU_ORD_STEMS = {
    "перв": 1, "втор": 2, "трет": 3, "четверт": 4, "пят": 5, "шест": 6, "седьм": 7,
    "восьм": 8, "девят": 9, "десят": 10, "одиннадцат": 11, "двенадцат": 12,
    "тринадцат": 13, "четырнадцат": 14, "пятнадцат": 15, "шестнадцат": 16,
    "семнадцат": 17, "восемнадцат": 18, "девятнадцат": 19, "двадцат": 20, "тридцат": 30,
    "сороков": 40, "пятидесят": 50, "шестидесят": 60, "семидесят": 70, "восьмидесят": 80,
    "девяност": 90, "сот": 100, "двухсот": 200, "трехсот": 300, "четырехсот": 400,
    "пятисот": 500, "шестисот": 600, "семисот": 700, "восьмисот": 800, "девятисот": 900,
    "тысячн": 1000, "двухтысячн": 2000, "трехтысячн": 3000}
_RU_ORD_ENDINGS = sorted(
    ["ый", "ой", "ий", "ого", "его", "ому", "ему", "ым", "им", "ом", "ем", "ая", "яя", "ую",
     "юю", "ое", "ее", "ые", "ие", "ых", "их", "ыми", "ими", "ьего", "ьему", "ьим", "ьем",
     "ья", "ью", "ье", "ьи", "ьих", "ьими"], key=len, reverse=True)

#: English (the spoken ASR channel: lowercase words, no digits). Ordinals are built
#: from these by `_en_word_atoms` (-th, -ieth and the irregular `_EN_ORD`).
_EN = _lex([
    ("zero nought naught", (0, "u")), ("one", (1, "u")), ("two", (2, "u")), ("three", (3, "u")),
    ("four", (4, "u")), ("five", (5, "u")), ("six", (6, "u")), ("seven", (7, "u")),
    ("eight", (8, "u")), ("nine", (9, "u")),
    ("ten", (10, "t")), ("eleven", (11, "t")), ("twelve", (12, "t")), ("thirteen", (13, "t")),
    ("fourteen", (14, "t")), ("fifteen", (15, "t")), ("sixteen", (16, "t")),
    ("seventeen", (17, "t")), ("eighteen", (18, "t")), ("nineteen", (19, "t")),
    ("twenty", (20, "d")), ("thirty", (30, "d")), ("forty fourty", (40, "d")), ("fifty", (50, "d")),
    ("sixty", (60, "d")), ("seventy", (70, "d")), ("eighty", (80, "d")), ("ninety", (90, "d")),
    ("hundred", (100, "h")), ("thousand", (1000, "s")), ("million", (10 ** 6, "s")),
    ("billion", (10 ** 9, "s")), ("trillion", (10 ** 12, "s")), ("and", (None, "c"))])
_EN_ORD = {"first": 1, "second": 2, "third": 3, "fifth": 5, "eighth": 8, "ninth": 9,
           "twelfth": 12, "nineth": 9, "twelveth": 12}       # the last two: ASR spellings
#: Stems whose regular '-th' form is not an English ordinal (oneth, fiveth ...).
_EN_NO_TH = {"zero", "nought", "naught", "one", "two", "three", "five", "eight", "nine",
             "twelve", "and"}

LEXICON = {"de": _DE, "es": _ES, "fr": _FR, "it": _IT, "ru": _RU, "en": _EN}
#: Article homographs of 'one' (`utils.nsw_items.ARTICLE_ONE`), folded.
WEAK = {lang: {fold(lang, w) for w in ws} for lang, ws in I.ARTICLE_ONE.items()}
#: Languages whose number words glue into one word (segmented by `_segment`).
GLUED = ("de", "it", "es")
DECIMAL_WORDS = {"de": {"komma"}, "es": {"coma", "punto"}, "fr": {"virgule"},
                 "it": {"virgola"}, "ru": {"запятая", "целых", "целая", "целой", "целое"},
                 "ko": {"점"}, "zh": {"点", "點"}, "ja": {"点"}, "en": {"point"}}
_RU_DENOM = {"десят": 1, "сот": 2, "тысячн": 3}


def _kind_of(v):
    if v < 10:
        return "u"
    if v < 20:
        return "t"
    if v < 100:
        return "d" if v % 10 == 0 else "t"
    if v < 1000:
        return "H"
    return "X"


class Atom:
    __slots__ = ("value", "kind", "ordinal", "weak", "terminal")

    def __init__(self, value, kind, ordinal=False, weak=False, terminal=None):
        self.value, self.kind, self.ordinal, self.weak = value, kind, ordinal, weak
        self.terminal = ordinal if terminal is None else terminal


def _segment(lang, word, lex):
    """Split a glued word into morphemes of `lex` (fewest parts) or None."""
    n = len(word)
    best = [None] * (n + 1)
    best[0] = []
    for i in range(n):
        if best[i] is None:
            continue
        for j in range(i + 1, n + 1):
            piece = word[i:j]
            if piece in lex and (best[j] is None or len(best[j]) > len(best[i]) + 1):
                best[j] = best[i] + [piece]
    return best[n]


def _atoms_from(lang, pieces, lex):
    out = []
    for p in pieces:
        v, k = lex[p]
        out.append(Atom(v, k))
    if out and (out[0].kind == "c" or out[-1].kind == "c"):
        return None
    return out


def _de_ordinal(w):
    for end in ("en", "er", "es", "em", "e", ""):
        if end and not w.endswith(end):
            continue
        stem = w[:-len(end)] if end else w
        irregular = {"erst": 1, "dritt": 3, "siebt": 7, "acht": 8}
        if stem in irregular:
            return [Atom(irregular[stem], _kind_of(irregular[stem]), True)]
        for suf in ("st", "t"):
            if stem.endswith(suf) and len(stem) > len(suf):
                base = stem[:-len(suf)]
                seg_lex = {**_DE, "ein": (1, "u")}
                pieces = _segment("de", base, seg_lex)
                if pieces and end:
                    atoms = _atoms_from("de", pieces, seg_lex)
                    if atoms:
                        atoms[-1].ordinal = atoms[-1].terminal = True
                        return atoms
    return None


def _fr_ordinal(w):
    if w in ("premier", "premiers"):
        return [Atom(1, "u", True)]
    if w in ("second", "seconde", "seconds", "secondes"):
        return [Atom(2, "u", True)]
    m = re.fullmatch(r"(.+)iemes?", w)
    if not m:
        return None
    stem = re.sub(r"cinqu$", "cinq", re.sub(r"neuv$", "neuf", m.group(1)))
    if stem == "un":
        return [Atom(1, "u", True)]
    for cand in (stem, stem + "e", stem + "s"):
        if cand in _FR and _FR[cand][1] != "c":
            v, k = _FR[cand]
            return [Atom(v, k, True)]
    return None


def _it_ordinal(w):
    if w in _IT_ORD:
        return [Atom(_IT_ORD[w], _kind_of(_IT_ORD[w]), True)]
    m = re.fullmatch(r"(.+)esim[oaie]", w)
    if not m:
        return None
    lex = {**_IT, **_IT_STEMS}
    pieces = _segment("it", m.group(1), lex)
    if not pieces:
        return None
    atoms = _atoms_from("it", pieces, lex)
    if atoms:
        atoms[-1].ordinal = atoms[-1].terminal = True
    return atoms


def _ru_ordinal(w):
    for end in _RU_ORD_ENDINGS:
        if w.endswith(end) and len(w) > len(end):
            stem = w[:-len(end)]
            if stem in _RU_ORD_STEMS and (end == "ий" or end.startswith("ь") if stem == "трет"
                                          else not end.startswith("ь")):
                v = _RU_ORD_STEMS[stem]
                return [Atom(v, _kind_of(v), True)]
    return None


def _es_ordinal(w):
    if w in _ES_ORD:
        v = _ES_ORD[w]
        k = "d" if v == 10 else _kind_of(v)
        return [Atom(v, k, True, terminal=k in ("u", "t"))]
    return None


def _en_word_atoms(w):
    if w in _EN:
        v, k = _EN[w]
        return [Atom(None, "c")] if k == "c" else [Atom(v, k)]
    if w in _EN_ORD:
        return [Atom(_EN_ORD[w], _kind_of(_EN_ORD[w]), True)]
    stem = w[:-4] + "y" if w.endswith("ieth") else w[:-2] if w.endswith("th") else None
    if stem in _EN and stem not in _EN_NO_TH:
        v, k = _EN[stem]
        return [Atom(v, k, True)]
    return None


def word_atoms(lang, w):
    """The number atoms of one folded word, or None when it is not a number word."""
    if lang == "en":
        return _en_word_atoms(w)
    if lang == "es" and w in _ES_ORD:
        return _es_ordinal(w)
    if lang == "it" and w in _IT_ORD:
        return _it_ordinal(w)
    lex = LEXICON[lang]
    if w in WEAK[lang]:
        return [Atom(1, "u", weak=True)]
    if w in lex and lex[w][1] == "c":
        return [Atom(None, "c")]
    parts = w.split("-") if lang == "fr" else [w]
    out = []
    for i, p in enumerate(parts):
        if not p:
            return None
        if p in lex:
            v, k = lex[p]
            if k == "c" and i in (0, len(parts) - 1):
                return None
            out.append(Atom(v, k))
            continue
        if lang == "fr" and p in WEAK["fr"] and i:
            out.append(Atom(1, "u"))
            continue
        atoms = None
        if lang in GLUED:
            seg_lex = {x: y for x, y in lex.items() if y[1] != "c" or lang == "de"}
            if lang == "de":
                seg_lex.update({x: (1, "u") for x in ("ein", "eine")})
            if lang == "es":
                seg_lex.update({x: (v, "d" if v == 10 else _kind_of(v)) for x, v in _ES_ORD.items()})
            pieces = _segment(lang, p, seg_lex)
            if pieces and len(pieces) > 1:
                atoms = _atoms_from(lang, pieces, seg_lex)
                if atoms and lang == "es":
                    for a, piece in zip(atoms, pieces):
                        if piece in _ES_ORD:
                            a.ordinal = True
                            a.terminal = a.kind in ("u", "t")
        if atoms is None:
            atoms = {"de": _de_ordinal, "fr": _fr_ordinal, "it": _it_ordinal,
                     "ru": _ru_ordinal, "es": _es_ordinal}[lang](p)
        if not atoms:
            return None
        out.extend(atoms)
    return out or None


# --- class words -------------------------------------------------------------------------
def _alt(*ws):
    return "|".join(ws)


_MONTHS_FOLDED = {lang: [fold(lang, m) for m in I.MONTHS[lang]] for lang in LATIN + ("ru", "en")}
_MONTHS_FOLDED["es"][8] = "septiembre|setiembre"
_MONTH_FORMS = {lang: [set(m.split("|")) for m in ms] for lang, ms in _MONTHS_FOLDED.items()}
for _i, _g in enumerate(I.MONTHS_GEN_RU):
    _MONTH_FORMS["ru"][_i].add(_g)

#: Folded regexes per class (whole words for space languages, substrings for CJK).
#: The written channel's unit mentions (`unit_mentioned`): lenient, ITN output may
#: write the abbreviation. 'in' only right after a number (else it is the preposition).
UNIT_PATTERNS = {
    "en": {"kg": _alt("kg", "kilos?", "kilograms?", "kilogrammes?"), "g": _alt("g", "grams?", "grammes?"),
           "km": _alt("km", "kilometers?", "kilometres?"), "m": _alt("m", "meters?", "metres?"),
           "cm": _alt("cm", "centimeters?", "centimetres?"), "l": _alt("l", "liters?", "litres?"),
           "ml": _alt("ml", "milliliters?", "millilitres?"),
           "°C": _alt("°c?", "degrees?", "celsius", "centigrade"),
           "mg": _alt("mg", "milligrams?", "milligrammes?"),
           "mm": _alt("mm", "millimeters?", "millimetres?"),
           "oz": _alt("oz", "ounces?"), "lb": _alt("lbs?", "pounds?"),
           "ft": _alt("ft", "feet", "foot"),
           "in": _alt(r"(?<=\d)in", r"(?<=\d\s)in", "inch", "inches", "″"),
           "mi": _alt("mi", "miles?"),
           "°F": _alt("°f?", "℉", "degrees?", "fahrenheit"),
           "km/h": _alt("km/h", "kmh", "kph", "km per hour",
                        "(?:kilometers?|kilometres?) (?:per|an|a) hour"),
           "mph": _alt("mph", "miles? (?:per|an|a) hour"),
           # the ladder units (scripts/prep/families/nsw_ladders.py)
           "yd": _alt("yds?", "yards?"), "gal": _alt("gal", "gallons?"),
           "m²": _alt("m2", "sq m", "square (?:meters?|metres?)", "(?:meters?|metres?) squared"),
           "km²": _alt("km2", "sq km", "square (?:kilometers?|kilometres?)",
                       "(?:kilometers?|kilometres?) squared"),
           "sq ft": _alt("sq ft", "ft2", "square (?:feet|foot)"),
           "kWh": _alt("kwh", "kilowatt[ -]hours?"), "kW": _alt("kw", "kilowatts?"),
           "kcal": _alt("kcal", "kilocalories?", "calories?"),
           "GB": _alt("gb", "gigabytes?"), "MB": _alt("mb", "megabytes?"),
           "TB": _alt("tb", "terabytes?"),
           "Hz": _alt("hz", "hertz"), "kHz": _alt("khz", "kilohertz"),
           "GHz": _alt("ghz", "gigahertz"),
           "m/s": _alt("m/s", "(?:meters?|metres?) (?:per|a) second"),
           "mg/dL": _alt("mg/dl", "milligrams? per (?:deciliters?|decilitres?)"),
           "mmol/L": _alt("mmol/l", "millimoles? per (?:liters?|litres?)"),
           "mg/L": _alt("mg/l", "milligrams? per (?:liters?|litres?)")},
    "de": {"kg": _alt("kg", "kilo", "kilogramms?"), "g": _alt("g", "gramms?"),
           "km": _alt("km", "kilometer[ns]?"), "m": _alt("m", "meter[ns]?"),
           "cm": _alt("cm", "zentimeter[n]?", "centimeter[n]?"), "l": _alt("l", "liter[ns]?"),
           "ml": _alt("ml", "milliliter[n]?"), "°C": _alt("°c?", "grad", "celsius")},
    "es": {"kg": _alt("kg", "kilos?", "kilogramos?"), "g": _alt("g", "gramos?"),
           "km": _alt("km", "kilometros?"), "m": _alt("m", "metros?"),
           "cm": _alt("cm", "centimetros?"), "l": _alt("l", "litros?"),
           "ml": _alt("ml", "mililitros?"), "°C": _alt("°c?", "grados?", "celsius")},
    "fr": {"kg": _alt("kg", "kilos?", "kilogrammes?"), "g": _alt("g", "grammes?"),
           "km": _alt("km", "kilometres?"), "m": _alt("m", "metres?"),
           "cm": _alt("cm", "centimetres?"), "l": _alt("l", "litres?"),
           "ml": _alt("ml", "millilitres?"), "°C": _alt("°c?", "degres?", "celsius")},
    "it": {"kg": _alt("kg", "chil[oi]", "chilogramm[oi]"), "g": _alt("g", "gramm[oi]"),
           "km": _alt("km", "chilometr[oi]"), "m": _alt("m", "metr[oi]"),
           "cm": _alt("cm", "centimetr[oi]"), "l": _alt("l", "litr[oi]"),
           "ml": _alt("ml", "millilitr[oi]"), "°C": _alt("°c?", "grad[oi]", "celsius")},
    "ru": {"kg": _alt("kg", "кг", "килограмм(?:а|ов|ах|ами)?"),
           "g": _alt("g", "г", "грамм(?:а|ов|ах|ами)?"),
           "km": _alt("km", "км", "километр(?:а|ов|ах|ами|у|е)?"),
           "m": _alt("m", "м", "метр(?:а|ов|ах|ами|у|е)?"),
           "cm": _alt("cm", "см", "сантиметр(?:а|ов|ах|ами|у|е)?"),
           "l": _alt("l", "л", "литр(?:а|ов|ах|ами|у|е)?"),
           "ml": _alt("ml", "мл", "миллилитр(?:а|ов|ах|ами|у|е)?"),
           "°C": _alt("°c?", "градус(?:а|ов)?", "цельсия")},
    "ja": {"kg": _alt("kg", "キログラム", "キロ(?!メートル|グラム)"),
           "g": _alt("(?<![a-z])g(?![a-z])", "(?<!キロ)(?<!ミリ)グラム"),
           "km": _alt("km", "キロメートル"), "m": _alt("(?<![a-z])m(?![a-z])",
                                                   "(?<!キロ)(?<!センチ)(?<!ミリ)メートル"),
           "cm": _alt("cm", "センチ"), "l": _alt("(?<![a-z])l(?![a-z])", "(?<!ミリ)リットル"),
           "ml": _alt("ml", "ミリリットル"), "°C": _alt("°c?", "度")},
    "zh": {"kg": _alt("kg", "公斤", "千克"), "g": _alt("(?<![a-z])g(?![a-z])", "(?<!千)(?<!毫)克"),
           "km": _alt("km", "公里", "千米"),
           "m": _alt("(?<![a-z])m(?![a-z])", "(?<!千)(?<!厘)(?<!毫)米"),
           "cm": _alt("cm", "厘米"), "l": _alt("(?<![a-z])l(?![a-z])", "(?<!毫)升"),
           "ml": _alt("ml", "毫升"), "°C": _alt("°c?", "度")},
    "ko": {"kg": _alt("kg", "킬로그램", "킬로(?!미터|그램)"),
           "g": _alt("(?<![a-z])g(?![a-z])", "(?<!킬로)(?<!밀리)그램"),
           "km": _alt("km", "킬로미터"),
           "m": _alt("(?<![a-z])m(?![a-z])", "(?<!킬로)(?<!센티)(?<!밀리)미터"),
           "cm": _alt("cm", "센티"), "l": _alt("(?<![a-z])l(?![a-z])", "(?<!밀리)리터"),
           "ml": _alt("ml", "밀리리터"),
           "°C": _alt("°c?", "(?:[\\d영공일이삼사오육륙칠팔구십백천만억]\\s?)도(?![가-힣])")},
}
CLASS_PATTERNS = {
    "de": {"money": _alt("euros?", "cents?", "€"), "time": _alt("uhr", "stunden?", "minuten?"),
           "percent": _alt("prozent", "%")},
    "es": {"money": _alt("euros?", "centimos?", "centavos?", "€"),
           "time": _alt("horas?", "minutos?"), "percent": _alt("por ciento", "porciento", "%")},
    "fr": {"money": _alt("euros?", "centimes?", "€"), "time": _alt("heures?", "h", "minutes?"),
           "percent": _alt("pour cent", "pourcent", "%")},
    "it": {"money": _alt("euro", "centesim[oi]", "€"), "time": _alt("ora", "ore", "minut[oi]"),
           "percent": _alt("per cento", "percento", "%")},
    "ru": {"money": _alt("рубл(?:ь|я|ей|ю|ями|ях|е)", "руб", "₽", "копе(?:йка|йки|ек|йку|йкой)",
                         "коп"),
           "time": _alt("час", "часа", "часов", "часу", "минута", "минуты", "минут", "минуту"),
           "percent": _alt("процент(?:а|ов|у|ом|ах|ами)?", "%")},
    "ja": {"money": _alt("円", "えん"), "date": _alt("年", "月", "日"),
           "time": _alt("時", "分"), "percent": _alt("パーセント", "%")},
    "zh": {"money": _alt("元", "块", "圆", "人民币", "角", "毛"),
           "date": _alt("年", "月", "日", "号"), "time": _alt("点", "时", "分", "點"),
           "percent": _alt("百分之", "百分比", "%")},
    "ko": {"money": _alt("원", "달러", "유로"), "date": _alt("년", "월", "일"),
           "time": _alt("시", "분", "시간"), "percent": _alt("퍼센트", "프로", "%")},
    "en": {"money": _alt("dollars?", "cents?"),
           "time": _alt("oclock", "am", "pm", "noon", "midnight"), "percent": "%"},
}
for _lang in LATIN + ("ru", "en"):
    CLASS_PATTERNS[_lang]["date"] = _alt(*sorted({f for fs in _MONTH_FORMS[_lang] for f in fs}))
for _lang in LANGS:
    CLASS_PATTERNS[_lang]["measure"] = _alt(*UNIT_PATTERNS[_lang].values())
for _lang in LANGS:
    CLASS_PATTERNS[_lang]["address"] = _alt(
        *[re.escape(fold(_lang, t)) for t in I.STREET_TYPES[_lang]],
        *[re.escape(fold(_lang, s)) for s in I.STREETS[_lang]])

#: The spoken channel's English unit names (`grade("en", "measure", ...)`): a unit
#: counts only when its name is said. Full words (singular/plural, US/UK), 'kilo(s)',
#: and letters only where speakers say them (kph, mph). A bare letter reading of a
#: unit people say as a word (g, kg, ml, oz ...) is not a reading of it; 'mil(s)' is
#: refused too (both millilitres and millimetres); a temperature names its scale.
#: Spelling variants of the spoken ASR count (millileters, celius, celsias).
EN_SPOKEN_UNITS = {
    "kg": ("kilograms?", "kilogrammes?", "kilos?"),
    "g": ("grams?", "grammes?"),
    "mg": ("milligrams?", "milligrammes?"),
    "km": ("kilometers?(?! (?:per|an|a) hour)", "kilometres?(?! (?:per|an|a) hour)"),
    "m": ("meters?", "metres?"),
    "cm": ("centimeters?", "centimetres?"),
    "mm": ("millimeters?", "millimetres?"),
    "l": ("liters?", "litres?"),
    "ml": ("mill?il[ei]t(?:er|re)s?",),
    "oz": ("ounces?",),
    "lb": ("pounds?",),
    "ft": ("foot", "feet"),
    "in": ("inch", "inches"),
    "mi": ("miles?(?! (?:per|an|a) hour)",),
    "°C": ("degrees? (?:cel[cs]?i[aou]{1,2}s|centigrade|c)", "cel[cs]?i[aou]{1,2}s", "centigrade"),
    "°F": ("degrees? (?:fahrenheit|f)", "fahrenheit"),
    "km/h": ("(?:kilometers?|kilometres?) (?:per|an|a) hour", "kph", "k p h"),
    "mph": ("miles? (?:per|an|a) hour", "mph", "m p h"),
    # the ladder units (scripts/prep/families/nsw_ladders.py): names, never letters
    # ('g b', 'k w h'); 'calories' for kcal and 'gigs' / 'megs' as people say them
    "yd": ("yards?",),
    "gal": ("gallons?",),
    "m²": ("square (?:meters?|metres?)", "(?:meters?|metres?) squared"),
    "km²": ("square (?:kilometers?|kilometres?)", "(?:kilometers?|kilometres?) squared"),
    "sq ft": ("square (?:feet|foot)",),
    "kWh": ("kilowatt hours?",),
    "kW": ("kilowatts?(?! hours?)",),
    "kcal": ("kilo ?calories?", "calories?"),
    "GB": ("gigabytes?", "gigs?"),
    "MB": ("megabytes?", "megs?"),
    "TB": ("terabytes?",),
    "Hz": ("hertz",),
    "kHz": ("kilohertz",),
    "GHz": ("gigahertz",),
    "m/s": ("(?:meters?|metres?) (?:per|a) second",),
    "mg/dL": ("(?:milligrams?|milligrammes?) per (?:deciliters?|decilitres?)",),
    "mmol/L": ("millimoles? per (?:liters?|litres?)",),
    "mg/L": ("(?:milligrams?|milligrammes?) per (?:liters?|litres?)",),
}
CLASS_PATTERNS["en"]["measure"] = _alt(*(p for ps in EN_SPOKEN_UNITS.values() for p in ps))
#: Unit names 'a' reads as 'one' before ("a kilogram").
_EN_A_UNITS = {"kilogram", "kilogramme", "kilo", "gram", "gramme", "milligram", "milligramme",
               "kilometer", "kilometre", "meter", "metre", "centimeter", "centimetre",
               "millimeter", "millimetre", "liter", "litre", "milliliter", "millilitre", "ounce",
               "pound", "foot", "inch", "mile", "degree"}

_SPACE_BOUND = r"(?<![^\W\d_])(?:{})(?![^\W\d_]|['’])"


def class_regex(lang, cls):
    """Compiled regex of `cls`'s words in `lang` (on folded text)."""
    pat = CLASS_PATTERNS[lang].get(cls)
    if pat is None:
        return None
    if lang in ("en", "de", "es", "fr", "it", "ru"):
        return re.compile(_SPACE_BOUND.format(pat))
    return re.compile(pat)


_CLASS_RE = {lang: {cls: class_regex(lang, cls) for cls in CLASS_PATTERNS[lang]} for lang in LANGS}
_UNIT_RE = {lang: {u: re.compile(_SPACE_BOUND.format(p) if lang in ("en", "de", "es", "fr", "it", "ru")
                                 else p) for u, p in pats.items()} for lang, pats in UNIT_PATTERNS.items()}
_ANCHOR_RE = {lang: re.compile("(?:" + "|".join(CLASS_PATTERNS[lang].values()) + ")")
              for lang in LANGS}
#: `EN_SPOKEN_UNITS` as regexes matched where the number's next token starts.
_EN_UNIT_RE = {u: re.compile(r"(?:{})(?![^\W\d_]|['’])".format(_alt(*ps)))
               for u, ps in EN_SPOKEN_UNITS.items()}


# --- tokens ------------------------------------------------------------------------------
_CJK_NUM = "〇○零一二三四五六七八九十百千万萬亿億两兩幺"
_SINO = "영공일이삼사오육륙칠팔구십백천만억"
_TOKEN_SPACE = re.compile(
    r"(?P<num>\d+(?:[.,]\d+)*)|(?P<word>[^\W\d_]+(?:['’\-][^\W\d_]+)*)|(?P<sym>[%€$₽¥₩°+])"
    r"|(?P<hard>[.!?;…])|(?P<soft>[,:\-‐‑–—()/·\"«»“”'’])")
_TOKEN_CJK = re.compile(
    r"(?P<num>\d+(?:[.,]\d+)*)|(?P<cjk>[" + _CJK_NUM + r"]+)"
    r"|(?P<char>[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々])"
    r"|(?P<word>[a-z\u00c0-\u024f\u0400-\u04ff]+)|(?P<sym>[%€$₽¥₩°+])"
    r"|(?P<hard>[.!?;。！？；…])|(?P<soft>[,，、:：\-–—()（）/·\"「」『』“”'’])")
_GROUP = {"de": ".", "es": ".", "it": ".", "fr": " ", "ru": " ", "zh": ",", "ja": ",", "ko": ",",
          "en": ","}
_DEC = {"de": ",", "es": ",", "it": ",", "fr": ",", "ru": ",", "zh": ".", "ja": ".", "ko": ".",
        "en": "."}


class Tok:
    __slots__ = ("kind", "text", "start", "end")

    def __init__(self, kind, text, start, end):
        self.kind, self.text, self.start, self.end = kind, text, start, end

    def __repr__(self):
        return f"{self.kind}:{self.text}"


class Num:
    """One number read from a transcript: `value` (Decimal), `digits` (the digits as
    said or written, leading zeros kept), token span `[i0, i1)`."""
    __slots__ = ("value", "digits", "i0", "i1", "ordinal", "counter")

    def __init__(self, value, digits, i0, i1, ordinal=False, counter=""):
        self.value, self.digits, self.i0, self.i1 = value, digits, i0, i1
        self.ordinal, self.counter = ordinal, counter

    def __repr__(self):
        return f"Num({self.value}{'o' if self.ordinal else ''}@{self.i0}:{self.i1})"

    @property
    def integral(self):
        return self.value is not None and self.value == self.value.to_integral_value()


def _prep(lang, text):
    s = fold(lang, text)
    if lang == "de":
        s = re.sub(r"prozent", " % ", s)
    elif lang == "es":
        s = re.sub(r"\bpor\s*ciento\b", " % ", s)
    elif lang == "fr":
        s = re.sub(r"\bpour\s*cent\b", " % ", s)
        s = re.sub(r"\bquatre[- ]vingt", "quatrevingt", s)
        s = re.sub(r"\bdix[- ](sept|huit|neuf|neuv)(?=\b|iemes?\b)", r"dix\1", s)
    elif lang == "it":
        s = re.sub(r"\bper\s*cento\b", " % ", s)
    elif lang == "ru":
        s = re.sub(r"\bпроцент(?:а|ов|у|ом|ах|ами)?\b", " % ", s)
    elif lang == "ja":
        s = s.replace("パーセント", "%")
    elif lang == "zh":
        s = s.replace("百分之", "%")
    elif lang == "ko":
        s = s.replace("퍼센트", "%")
        s = re.sub(r"(?<=[\d" + _SINO + r"])\s*프로", "%", s)
    elif lang == "en":
        s = re.sub(r"(?<=[a-z])[-‐‑](?=[a-z])", " ", s)
        s = re.sub(r"(?<!\d),|,(?!\d)", " ", s)      # 'two thousand, two hundred'
        s = re.sub(r"\bper\s*cent\b", " % ", s)
        s = re.sub(r"\bo['’]?\s?clock\b", "oclock", s)
        s = re.sub(r"\b([ap])\.?\s?m\b\.?", r"\1m", s)
    if lang in ("de", "es", "fr", "it", "ru"):
        s = re.sub(r"(?<![\d.,])(\d{1,3})((?:[ \u00a0\u202f]\d{3})+)(?!\d)",
                   lambda m: m.group(1) + re.sub(r"\s", "", m.group(2)), s)
    return s


def _tokens(lang, s):
    rx = _TOKEN_CJK if lang in ("zh", "ja") else _TOKEN_SPACE
    return [Tok(m.lastgroup, m.group(), m.start(), m.end()) for m in rx.finditer(s)]


def _digit_value(lang, s):
    g, d = _GROUP[lang], _DEC[lang]
    digits = re.sub(r"\D", "", s)
    if g != " " and re.fullmatch(rf"\d{{1,3}}(?:{re.escape(g)}\d{{3}})+(?:{re.escape(d)}\d+)?", s):
        return Decimal(s.replace(g, "").replace(d, ".")), digits
    if re.fullmatch(rf"\d+(?:{re.escape(d)}\d+)?", s):
        return Decimal(s.replace(d, ".")), digits
    if re.fullmatch(r"\d+[.,]\d+", s):
        return Decimal(s.replace(",", ".")), digits
    return None, digits


# --- number extraction -------------------------------------------------------------------
_INF = 10 ** 15


class _State:
    __slots__ = ("total", "hund", "tens", "unit", "last_scale", "prev", "done", "zero", "i0",
                 "i1", "ordinal")

    def __init__(self, i0):
        self.total = self.hund = self.tens = self.unit = 0
        self.last_scale, self.prev, self.done, self.zero = _INF, None, False, False
        self.i0 = self.i1 = i0
        self.ordinal = False

    def value(self):
        return self.total + self.hund + self.tens + self.unit


def _can_continue_en(st, a, conn):
    """English cardinal grammar: [[u|t|d u|t] hundred] [and] [d] [u|t], scales strictly
    decreasing, each scale multiplying a 1-999 group; 'and' only after hundred or a
    scale; 'fifteen hundred' / 'ninety-nine hundred' only before any scale."""
    k, p = a.kind, st.prev.kind
    hund, tens, unit = st.hund, st.tens, st.unit
    if k == "u" and a.value == 0:
        return False
    if conn is not None:
        return k in ("u", "t", "d") and tens == unit == 0 and p in ("h", "s")
    if k == "u":
        return unit == 0 and (tens > 0 or hund > 0 or p == "s")
    if k in ("t", "d"):
        return tens == unit == 0 and (hund > 0 or p == "s")
    if k == "h":
        return hund == 0 and 0 < tens + unit and (tens + unit < 10 or st.last_scale == _INF)
    if k == "s":
        return a.value < st.last_scale and hund + tens + unit > 0
    return False


def _can_continue(lang, st, a, conn, same):
    if st.done or st.zero or st.prev is None:
        return False
    if lang == "en":
        return _can_continue_en(st, a, conn)
    k, p = a.kind, st.prev.kind
    hund, tens, unit = st.hund, st.tens, st.unit
    if a.value == 0 and k == "u":
        return False
    if a.ordinal and not same and lang in ("de", "it"):
        return False                    # de/it ordinals are one word
    if conn is not None:
        if lang == "de":
            return (k == "d" and p == "u" and tens == 0 and 0 < unit < 10) or \
                (p == "h" and k in ("u", "t") and tens == unit == 0)
        if lang == "es":
            return k == "u" and p == "d" and unit == 0
        if lang == "fr":
            return p == "d" and unit == 0 and tens <= 60 and (
                (k == "u" and a.value == 1) or (k == "t" and a.value == 11))
        if lang == "it":
            return p == "s" and (k != "s" or a.value < st.last_scale)
        return False
    if k == "u":
        return unit == 0 and (tens > 0 or hund > 0 or p == "s")
    if k == "t":
        if unit == 0 and tens == 0:
            return hund > 0 or p == "s"
        return lang == "fr" and same and tens in (60, 80) and unit == 0 and p == "d"
    if k == "d":
        return tens == 0 and unit == 0 and (hund > 0 or p == "s")
    if k == "H":
        return hund == tens == unit == 0 and p == "s"
    if k == "h":
        return hund == 0 and tens == 0 and (unit > 0 and p in ("u", "t") or p == "s")
    if k == "s":
        return a.value < st.last_scale and (hund + tens + unit > 0 or p == "s")
    return False


def _apply(st, a, ti):
    k = a.kind
    if k == "u":
        if a.value == 0 and st.prev is None:
            st.zero = True
        st.unit = a.value
    elif k == "t":
        st.unit = a.value
    elif k == "d":
        st.tens = a.value
    elif k == "H":
        st.hund = a.value
    elif k == "h":
        st.hund, st.tens, st.unit = (st.tens + st.unit or 1) * 100, 0, 0
    elif k == "s":
        st.total += (st.hund + st.tens + st.unit or 1) * a.value
        st.hund = st.tens = st.unit = 0
        st.last_scale = a.value
    elif k == "X":
        st.total = a.value
        st.done = True
    if a.ordinal:
        st.ordinal = True
        if a.terminal:
            st.done = True
    st.prev = a
    st.i1 = ti + 1


def _compose(lang, seq):
    """`seq`: [(token_index, Atom, same_token)] of adjacent number words -> [Num]."""
    out, st, conn = [], None, None

    def flush():
        if st is not None and st.prev is not None:
            v = st.value()
            out.append(Num(Decimal(v), str(v), st.i0, st.i1, st.ordinal))

    for ti, a, same in seq:
        if a.kind == "c":
            conn = a if st is not None else None
            continue
        if st is not None and _can_continue(lang, st, a, conn, same):
            _apply(st, a, ti)
        else:
            flush()
            st = None
            if a.kind == "s" and a.value >= 10 ** 6 or a.kind == "c":
                conn = None
                continue
            st = _State(ti)
            _apply(st, a, ti)
        conn = None
    flush()
    return out


def _space_numbers(lang, toks, weak_all=False):
    """Numbers of a space-delimited transcript (de es fr it ru). `weak_all`: read
    article homographs of 'one' as numbers everywhere (codes and digit strings)."""
    atoms = [None] * len(toks)
    for i, t in enumerate(toks):
        if t.kind == "word":
            atoms[i] = word_atoms(lang, t.text)

    def strong(i):
        return 0 <= i < len(toks) and (toks[i].kind == "num" or (
            atoms[i] is not None and not (len(atoms[i]) == 1 and atoms[i][0].weak)
            and atoms[i][0].kind != "c"))

    def anchor(i):
        if not 0 <= i < len(toks):
            return False
        t = toks[i]
        if t.kind == "sym":
            return True
        return t.kind == "word" and (bool(_ANCHOR_RE[lang].fullmatch(t.text))
                                     or t.text in DECIMAL_WORDS.get(lang, ())
                                     or atoms[i] is not None and atoms[i][0].kind == "s")

    def is_conn(i):
        return 0 <= i < len(toks) and atoms[i] is not None and atoms[i][0].kind == "c"

    def weak(i):
        return 0 <= i < len(toks) and atoms[i] is not None and atoms[i][0].weak

    use = [False] * len(toks)
    for i, t in enumerate(toks):
        a = atoms[i]
        if a is None:
            continue
        if a[0].kind == "c" and len(a) == 1:
            continue
        if len(a) == 1 and a[0].weak:
            use[i] = (weak_all or strong(i - 1) or strong(i + 1) or anchor(i - 1)
                      or anchor(i + 1) or weak(i - 1) or weak(i + 1)
                      or is_conn(i - 1) and strong(i - 2))
            if use[i]:
                atoms[i] = [Atom(1, "u")]
        else:
            use[i] = True
    for i, t in enumerate(toks):
        if is_conn(i) and len(atoms[i]) == 1:
            use[i] = 0 < i < len(toks) - 1 and use[i - 1] and use[i + 1] and toks[i - 1].kind == "word"
    nums, seq = [], []
    for i, t in enumerate(toks):
        if t.kind == "num":
            if seq:
                nums += _compose(lang, seq)
                seq = []
            v, digits = _digit_value(lang, t.text)
            nums.append(Num(v, digits, i, i + 1))
        elif t.kind == "word" and use[i]:
            if seq and seq[-1][0] != i - 1:
                nums += _compose(lang, seq)
                seq = []
            for j, a in enumerate(atoms[i]):
                seq.append((i, a, j > 0))
        elif seq:
            nums += _compose(lang, seq)
            seq = []
    if seq:
        nums += _compose(lang, seq)
    return nums


_EN_ZERO = {"oh", "o"}
_EN_REPEAT = {"double": 2, "triple": 3}
_EN_A_NEXT = {"hundred", "thousand", "million", "billion", "trillion", "dollar",
              "cent"} | _EN_A_UNITS


def _en_atoms(toks, weak_all=False):
    """`(atoms, doubles)` of an English transcript: per token its number atoms or None,
    with the weak words resolved -- 'oh'/'o' are 0 next to a number (or next to more of
    them; anywhere under `weak_all`), 'a' is 1 before hundred/thousand/million/billion/trillion,
    dollar, cent or a unit name, 'for' is 4 between two number words (the spoken ASR's
    homophone of 'four'; under `weak_all` 'to'/'too' between two are 2), 'and' is kept
    only between number words -- and `doubles`
    {i: digits} of 'double'/'triple' + a digit word at tokens i, i+1."""
    n = len(toks)
    atoms = [_en_word_atoms(t.text) if t.kind == "word" else None for t in toks]

    def word(i):
        return toks[i].text if 0 <= i < n and toks[i].kind == "word" else ""

    def strong(i):
        return 0 <= i < n and (toks[i].kind == "num" or atoms[i] is not None
                               and atoms[i][0].kind != "c")

    def zero_ok(i):
        if weak_all:
            return True
        for step in (-1, 1):
            j = i + step
            while word(j) in _EN_ZERO or word(j) in _EN_REPEAT:
                j += step
            if strong(j):
                return True
        return False

    zeros = [i for i in range(n) if atoms[i] is None and word(i) in _EN_ZERO and zero_ok(i)]
    for i in zeros:
        atoms[i] = [Atom(0, "u")]
    for i in range(n):
        if atoms[i] is None and word(i) == "a" and word(i + 1) in _EN_A_NEXT:
            atoms[i] = [Atom(1, "u")]
    homophones = {"for": 4, **({"to": 2, "too": 2} if weak_all else {})}
    for i in range(n):
        if atoms[i] is None and word(i) in homophones and strong(i - 1) and strong(i + 1):
            atoms[i] = [Atom(homophones[word(i)], "u")]
    doubles = {}
    for i in range(n - 1):
        if word(i) in _EN_REPEAT and atoms[i + 1] is not None and len(atoms[i + 1]) == 1:
            a = atoms[i + 1][0]
            if a.kind == "u" and not a.ordinal:
                doubles[i] = str(a.value) * _EN_REPEAT[word(i)]
    for i in range(n):
        if atoms[i] is not None and atoms[i][0].kind == "c" and not (
                strong(i - 1) and strong(i + 1) and toks[i - 1].kind == "word"):
            atoms[i] = None
    return atoms, doubles


def _en_numbers(toks, atoms, doubles):
    """Numbers of an English transcript (`_en_atoms`), composed by `_can_continue_en`;
    a 'double'/'triple' group is a number of its own (digits only, no value)."""
    nums, seq = [], []
    i = 0
    while i < len(toks):
        if (i in doubles or toks[i].kind == "num" or atoms[i] is None
                or seq and seq[-1][0] != i - 1) and seq:
            nums += _compose("en", seq)
            seq = []
        if i in doubles:
            nums.append(Num(None, doubles[i], i, i + 2))
            i += 2
            continue
        if toks[i].kind == "num":
            v, digits = _digit_value("en", toks[i].text)
            nums.append(Num(v, digits, i, i + 1))
        elif atoms[i] is not None:
            seq.extend((i, a, j > 0) for j, a in enumerate(atoms[i]))
        i += 1
    if seq:
        nums += _compose("en", seq)
    return nums


def _cjk_tok_numbers(lang, toks):
    nums = []
    for i, t in enumerate(toks):
        if t.kind == "num":
            v, digits = _digit_value(lang, t.text)
            nums.append(Num(v, digits, i, i + 1))
        elif t.kind == "cjk":
            for v, digits in I.cjk_numbers(t.text):
                nums.append(Num(Decimal(v), digits, i, i + 1))
    return nums


_KO_COUNTERS = sorted(["번째", "번지", "%", "킬로그램", "킬로미터", "센티미터", "밀리리터", "그램",
                       "미터", "리터", "킬로", "센티", "시간", "년", "월", "일", "시", "분", "초",
                       "원", "번", "째", "층", "호", "개", "명", "살", "도", "달러", "유로", "위", "등",
                       "회", "차", "동", "주"], key=len, reverse=True)
_KO_PARTICLES = sorted(["이", "가", "은", "는", "을", "를", "에", "의", "와", "과", "로", "으로", "도",
                        "까지", "부터", "에서", "입니다", "이에요", "예요", "이며", "이고", "만",
                        "쯤", "정도", "이나", "나", "이다", "에게", "께"], key=len, reverse=True)
_KO_C = "|".join(map(re.escape, _KO_COUNTERS))
_KO_P = "|".join(map(re.escape, _KO_PARTICLES))
_KO_SINO_RE = re.compile(rf"^(제)?([{_SINO}]+)(?:점([{_SINO}]+))?({_KO_C})?({_KO_P})?$")
_KO_NATIVE_RE = re.compile(
    rf"^({'|'.join(I.KO_NATIVE_TENS)})?({'|'.join(sorted(I.KO_NATIVE_UNITS, key=len, reverse=True))})?"
    rf"({_KO_C})?({_KO_P})?$")
_KO_FIRST_RE = re.compile(rf"^첫(번째|째)?({_KO_P})?$")
_KO_COUNTER_START = re.compile(rf"^(?:{_KO_C})")
#: Words that look like a sino numeral and a counter but are not numbers:
#: 이번 'this time'.
_KO_NOT_NUMBER = re.compile(rf"^이번(?:{_KO_P})?$")


def _ko_numbers(lang, toks):
    nums = []
    for i, t in enumerate(toks):
        if t.kind == "num":
            v, digits = _digit_value(lang, t.text)
            counter = toks[i + 1].text if i + 1 < len(toks) and toks[i + 1].start == t.end \
                and toks[i + 1].kind in ("word", "sym") else ""
            nums.append(Num(v, digits, i, i + 1, counter=counter))
            continue
        if t.kind != "word":
            continue
        w = t.text
        nxt = toks[i + 1].text if i + 1 < len(toks) and toks[i + 1].kind in ("word", "sym") \
            and not _KO_SINO_RE.match(toks[i + 1].text) else ""
        m = None if _KO_NOT_NUMBER.match(w) else _KO_SINO_RE.match(w)
        if m:
            vals = I.cjk_numbers(I.ko_to_cjk(m.group(2)))
            counter = m.group(4) or ""
            if m.group(3):
                frac = "".join(str(I.CJK_DIGIT_VALUE[c]) for c in I.ko_to_cjk(m.group(3))
                               if c in I.CJK_DIGIT_VALUE) or "0"
                whole = vals[-1][0]
                vals = vals[:-1]
                for v, d in vals:
                    nums.append(Num(Decimal(v), d, i, i + 1))
                nums.append(Num(Decimal(f"{whole}.{frac}"), f"{whole}{frac}", i, i + 1,
                                counter=counter))
                continue
            prev = nums[-1] if nums else None
            for k, (v, d) in enumerate(vals):
                last = k == len(vals) - 1
                n = Num(Decimal(v), d, i, i + 1, ordinal=bool(m.group(1)) or counter == "번째",
                        counter=counter if last else "")
                if (k == 0 and prev is not None and prev.i1 == i and not prev.counter
                        and toks[i - 1].text[-1:] in ("만", "억") and prev.value > 0
                        and v < 10 ** 4 and not m.group(1)):
                    prev.value += v
                    prev.digits = str(int(prev.value))
                    prev.i1, prev.counter = i + 1, n.counter
                    continue
                nums.append(n)
            if not counter and nxt and _KO_COUNTER_START.match(nxt):
                nums[-1].counter = nxt
                nums[-1].ordinal = nums[-1].ordinal or nxt.startswith("번째")
            continue
        m = _KO_FIRST_RE.match(w)
        if m and (m.group(1) or nxt.startswith(("번째", "째"))):
            nums.append(Num(Decimal(1), "1", i, i + 1, ordinal=True, counter=m.group(1) or nxt))
            continue
        m = _KO_NATIVE_RE.match(w)
        if m and (m.group(1) or m.group(2)):
            tens, units, counter = m.group(1), m.group(2), m.group(3) or ""
            attributive = (units in I.KO_ATTRIBUTIVE) or (tens == "스무" and not units)
            if attributive and not counter:
                if not (nxt and _KO_COUNTER_START.match(nxt)):
                    continue
                counter = nxt
            elif not counter and not attributive and nxt and _KO_COUNTER_START.match(nxt):
                counter = nxt
            v = I.KO_NATIVE_TENS.get(tens, 0) + I.KO_NATIVE_UNITS.get(units, 0)
            nums.append(Num(Decimal(v), str(v), i, i + 1, ordinal=counter.startswith("번째"),
                            counter=counter))
    return nums


#: English scale words a decimal can take ('one point five million').
_EN_SCALE_EXP = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}


def _en_scaled(toks, parts, whole):
    """English: `parts` (the fraction numbers of `<whole> point <parts>`) end in a scale
    word that scales the whole decimal ('one point five million' = 1,500,000, the
    fraction 'five million' read as 5) -> `(value, digits)`, else None."""
    last = parts[-1]
    e = _EN_SCALE_EXP.get(toks[last.i1 - 1].text)
    if e is None or last.value is None:
        return None
    g = last.value / 10 ** e
    if g != int(g) or not 0 < g < 1000:
        return None
    frac = "".join(p.digits for p in parts[:-1]) + str(int(g))
    v = Decimal(f"{whole}.{frac}") * 10 ** e
    return v, format(v.normalize(), "f")


def _decimal_pass(lang, toks, nums):
    """Integer, separator word, fractional numbers -> one decimal number (en: also a
    leading 'point five' = 0.5, 'double'/'triple' digits in the fraction, and a scale
    word ending the fraction scales the decimal, `_en_scaled`)."""
    seps = DECIMAL_WORDS.get(lang, set())

    def frac_ok(n):
        return (n.integral or lang == "en" and n.value is None) and not n.ordinal

    out, k = [], 0
    while k < len(nums):
        a = nums[k]
        j = a.i1
        if (lang == "en" and frac_ok(a) and a.i0 > 0 and toks[a.i0 - 1].text in seps
                and not (k and nums[k - 1].i1 == a.i0 - 1)):
            frac, m = "", k
            while m < len(nums) and frac_ok(nums[m]) and (m == k or nums[m].i0 == nums[m - 1].i1):
                frac += nums[m].digits
                m += 1
            v, digits = _en_scaled(toks, nums[k:m], 0) or (Decimal(f"0.{frac}"), frac)
            out.append(Num(v, digits, a.i0 - 1, nums[m - 1].i1))
            k = m
            continue
        if (a.integral and not a.ordinal and j < len(toks) and toks[j].text in seps
                and k + 1 < len(nums) and nums[k + 1].i0 == j + 1 and frac_ok(nums[k + 1])):
            if lang == "ru" and toks[j].text.startswith("цел"):
                b = nums[k + 1]
                d = toks[b.i1].text if b.i1 < len(toks) else ""
                places = next((p for stem, p in _RU_DENOM.items() if d.startswith(stem)), None)
                if places and len(b.digits) <= places:
                    frac = str(int(b.value)).zfill(places)
                    out.append(Num(Decimal(f"{int(a.value)}.{frac}"), a.digits + frac, a.i0,
                                   b.i1 + 1, counter=b.counter))
                    k += 2
                    if k < len(nums) and nums[k].i0 == b.i1:      # the denominator word
                        k += 1
                    continue
            else:
                frac, m = "", k + 1
                while m < len(nums) and frac_ok(nums[m]) and (
                        nums[m].i0 == (nums[m - 1].i1 if m > k + 1 else j + 1)
                        or nums[m].i0 == nums[m - 1].i0):
                    frac += nums[m].digits
                    m += 1
                v, digits = (lang == "en" and _en_scaled(toks, nums[k + 1:m], int(a.value))
                             or (Decimal(f"{int(a.value)}.{frac}"), a.digits + frac))
                out.append(Num(v, digits, a.i0, nums[m - 1].i1, counter=nums[m - 1].counter))
                k = m
                continue
        out.append(a)
        k += 1
    return out


class Analysis:
    """A transcript read for numbers: `text` (folded), `tokens`, `nums`."""

    def __init__(self, lang, hyp, decimals=True, weak_all=False):
        self.lang = lang
        self.text = _prep(lang, hyp)
        self.tokens = _tokens(lang, self.text)
        if lang in ("zh", "ja"):
            nums = _cjk_tok_numbers(lang, self.tokens)
        elif lang == "ko":
            nums = _ko_numbers(lang, self.tokens)
        elif lang == "en":
            self.atoms, self.doubles = _en_atoms(self.tokens, weak_all)
            nums = _en_numbers(self.tokens, self.atoms, self.doubles)
        else:
            nums = _space_numbers(lang, self.tokens, weak_all)
        self.nums = _decimal_pass(lang, self.tokens, nums) if decimals else nums

    def runs(self):
        """Maximal runs of numbers separated only by soft punctuation or '+'."""
        runs, cur = [], []
        for n in self.nums:
            if cur and (n.i0 == cur[-1].i1 or n.i0 == cur[-1].i0 or all(
                    self.tokens[x].kind == "soft" or self.tokens[x].text == "+"
                    for x in range(cur[-1].i1, n.i0))) and not cur[-1].counter:
                cur.append(n)
            else:
                if cur:
                    runs.append(cur)
                cur = [n]
        if cur:
            runs.append(cur)
        return runs

    def has(self, cls):
        rx = _CLASS_RE[self.lang].get(cls)
        return bool(rx and rx.search(self.text))


def numbers(lang, text, decimals=True, weak_all=False):
    """The numbers the grader reads in `text` (Decimal values, in order)."""
    return [n.value for n in Analysis(lang, text, decimals, weak_all).nums]


# --- class rules -------------------------------------------------------------------------
def _ints(a):
    return [int(n.value) for n in a.nums if n.integral]


def _r_digits(lang, value, a):
    gold = re.sub(r"\D", "", str(value))
    for run in a.runs():
        d = "".join(n.digits for n in run)
        if d == gold or lang == "ru" and gold.startswith("7") and d == gold[1:]:
            return True
    return False


def _code_items(a):
    """[(token_start, token_end, string)] of code-like pieces, in order."""
    items, in_num = [], set()
    for n in a.nums:
        items.append((n.i0, n.i1, n.digits))
        in_num.update(range(n.i0, n.i1))
    for i, t in enumerate(a.tokens):
        if i in in_num:
            continue
        if t.kind == "word" and re.fullmatch(r"[a-z]+", t.text):
            items.append((i, i + 1, t.text))
    return sorted(items)


def _r_characters(lang, value, a):
    gold = str(value).casefold()
    items = _code_items(a)
    for s in range(len(items)):
        acc = ""
        for e in range(s, len(items)):
            if e > s and not all(a.tokens[x].kind == "soft" for x in range(items[e - 1][1], items[e][0])):
                break
            acc += items[e][2]
            if acc == gold:
                before = items[s - 1] if s else None
                after = items[e + 1] if e + 1 < len(items) else None
                touch_b = before and before[1] == items[s][0] and before[2][-1:].isdigit()
                touch_a = after and after[0] == items[e][1] and after[2][:1].isdigit()
                if not (gold[0].isdigit() and touch_b or gold[-1].isdigit() and touch_a):
                    return True
            if len(acc) >= len(gold):
                break
    return False


def _r_integer(lang, value, a):
    return int(value) in _ints(a)


def _r_decimal(lang, value, a):
    gold = Decimal(str(value))
    return any(n.value == gold for n in a.nums if n.value is not None)


def _r_percent(lang, value, a):
    return _r_decimal(lang, value, a) and "%" in a.text


def _r_measure(lang, value, a):
    rx = _UNIT_RE[lang][value["unit"]]
    return _r_decimal(lang, value["value"], a) and bool(rx.search(a.text))


_CONNECT = {"und", "y", "con", "et", "e", "и"}

_ZH_NUM = r"\d+(?:[.,]\d+)*|[" + _CJK_NUM + r"点點]+"
_ZH_MONEY_RE = re.compile(rf"({_ZH_NUM})\s*(?:元|块|圆)(?:\s*零?\s*([{_CJK_NUM}\d]+)\s*(?:角|毛))?"
                          rf"(?:\s*零?\s*([{_CJK_NUM}\d]+)\s*分)?")


def _cjk_value(lang, s):
    s = s.strip()
    if re.fullmatch(r"[\d.,]+", s):
        return _digit_value(lang, s)[0]
    if "点" in s or "點" in s:
        whole, frac = re.split("[点點]", s, maxsplit=1)
        w = I.cjk_numbers(whole) if whole else [(0, "0")]
        f = "".join(str(I.CJK_DIGIT_VALUE[c]) for c in frac if c in I.CJK_DIGIT_VALUE)
        if len(w) != 1 or not f:
            return None
        return Decimal(f"{w[0][0]}.{f}")
    nums = I.cjk_numbers(s)
    return Decimal(nums[0][0]) if len(nums) == 1 else None


def _r_money(lang, value, a):
    gold = Decimal(str(value))
    if not a.has("money"):
        return False
    if lang == "zh":
        amounts = []
        for m in _ZH_MONEY_RE.finditer(a.text):
            x = _cjk_value(lang, m.group(1))
            if x is None:
                continue
            for g, scale in ((m.group(2), Decimal("0.1")), (m.group(3), Decimal("0.01"))):
                if g:
                    y = _cjk_value(lang, g)
                    x = x + (y if y is not None else 0) * scale
            amounts.append(x)
        if amounts:                      # 元 [角] [分] said: that is the amount
            return gold in amounts
    money_re = _CLASS_RE[lang]["money"]
    for k, n in enumerate(a.nums):
        if n.value is None or n.ordinal:
            continue
        amount = n.value
        if k + 1 < len(a.nums) and n.integral and lang in ("de", "es", "fr", "it", "ru"):
            m = a.nums[k + 1]
            between = a.tokens[n.i1:m.i0]
            if m.integral and 0 <= m.value < 100 and between and all(
                    t.kind == "soft" or t.kind == "sym" or t.text in _CONNECT
                    or money_re.fullmatch(t.text) for t in between) and any(
                    t.kind == "sym" or money_re.fullmatch(t.text) for t in between):
                amount = n.value + m.value / 100
        if amount == gold:
            return True
    return False


_KO_NUM = rf"\d+|[{_SINO}]+"
_CJ_NUM = rf"\d+|[{_CJK_NUM}]+"


def _num_of(lang, s):
    if s.isdigit():
        return int(s)
    try:
        return I.cjk_to_int(I.ko_to_cjk(s) if lang == "ko" else s)
    except (ValueError, KeyError):
        return None


def _r_date(lang, value, a):
    y, m, d = (int(x) for x in value)
    if lang in ("zh", "ja", "ko"):
        if lang == "ko":
            years = re.findall(rf"(?<![\d{_SINO}])({_KO_NUM})\s*년", a.text)
            months = re.findall(rf"(?<![\d{_SINO}])({_KO_NUM}|유|시)\s*월", a.text)
            days = re.findall(rf"(?<![\d{_SINO}])({_KO_NUM})\s*일(?!\s*[년월])", a.text)
            month_vals = {6 if x == "유" else 10 if x == "시" else _num_of(lang, x) for x in months}
        else:
            years = re.findall(rf"({_CJ_NUM})\s*年", a.text)
            months = re.findall(rf"({_CJ_NUM})\s*月", a.text)
            days = re.findall(rf"({_CJ_NUM})\s*(?:日|号|號)", a.text)
            month_vals = {_num_of(lang, x) for x in months}
        return (y in {_num_of(lang, x) for x in years} and m in month_vals
                and d in {_num_of(lang, x) for x in days})
    words = {t.text for t in a.tokens if t.kind == "word"}
    if not words & _MONTH_FORMS[lang][m - 1]:
        return False
    nums = [n for n in a.nums if n.integral]
    used = None
    for k, n in enumerate(nums):
        if int(n.value) == y:
            used = {k}
            break
        if k + 1 < len(nums) and 10 <= n.value <= 29 and 0 <= nums[k + 1].value <= 99 \
                and nums[k + 1].i0 == n.i1 and int(n.value) * 100 + int(nums[k + 1].value) == y:
            used = {k, k + 1}
            break
    if used is None:
        return False
    return any(int(n.value) == d for k, n in enumerate(nums) if k not in used)


_HALF = {"de": set(), "es": {"media"}, "fr": {"demie", "demi"}, "it": {"mezza", "mezzo"},
         "ru": set(), "zh": {"半"}, "ja": {"半"}, "ko": {"반"}}


def _r_time(lang, value, a):
    h, m = (int(x) for x in value)
    nums = [n for n in a.nums if n.integral]
    toks = a.tokens

    def hour_ok(v):
        return 0 <= v <= 24 and v % 12 == h % 12

    for k, n in enumerate(nums):
        v = int(n.value)
        if lang == "de" and n.i0 > 0 and toks[n.i0 - 1].text == "halb":
            if m == 30 and hour_ok(v - 1):
                return True
            continue
        if not hour_ok(v):
            continue
        if k and nums[k - 1].i1 >= n.i0 - 3 and 0 <= nums[k - 1].value <= 24:
            continue                    # the minute of an hour said just before
        nxt = nums[k + 1] if k + 1 < len(nums) else None
        half = any(toks[x].text in _HALF.get(lang, ()) for x in range(n.i1, min(n.i1 + 3, len(toks))))
        if half and (nxt is None or nxt.i0 > n.i1 + 3):
            if m == 30:
                return True
            continue
        if nxt is not None and int(nxt.value) == 0 and k + 2 < len(nums) \
                and nums[k + 2].i0 == nxt.i1 and 0 < nums[k + 2].value < 10:
            minute = int(nums[k + 2].value)               # "zero five" -> 05
        else:
            minute = int(nxt.value) if nxt is not None and 0 <= nxt.value < 60 else None
        if m == 0 and (minute is None or minute == 0):
            return True
        if m and minute == m:
            return True
    return False


def _compact(lang, s):
    return re.sub(r"[\W\d_]", "", fold(lang, s))


def _r_address(lang, value, a):
    return int(value["number"]) in _ints(a) and \
        _compact(lang, value["street"]) in _compact(lang, a.text)


RULES = {"digits": _r_digits, "telephone": _r_digits, "characters": _r_characters,
         "cardinal": _r_integer, "ordinal": _r_integer, "decimal": _r_decimal,
         "percent": _r_percent, "measure": _r_measure, "money": _r_money, "date": _r_date,
         "time": _r_time, "address": _r_address}


# --- English class rules (the spoken channel) ----------------------------------------------
def _en_word(a, i):
    t = a.tokens
    return t[i].text if 0 <= i < len(t) and t[i].kind == "word" else ""


def _alone(a, n):
    """No other number touches `n` (a reading is the whole run of number words), nor a
    left-over scale word (`_compose` drops a lone 'million': 'four million million')."""
    return not any(x is not n and (x.i1 == n.i0 or x.i0 == n.i1) for x in a.nums) and \
        not any(_stray_scale(a, i) for i in (n.i0 - 1, n.i1))


def _stray_scale(a, i):
    """Token `i` is a scale word no number of `a` holds."""
    return (0 <= i < len(a.tokens) and a.atoms[i] is not None and a.atoms[i][0].kind == "s"
            and not any(x.i0 <= i < x.i1 for x in a.nums))


def _en_runs(a):
    """Maximal runs of number tokens (soft punctuation between allowed), each a list of
    elements `(i0, i1, atom_or_None, num_or_None)`: a number word (its atom) or a digit
    token / 'double'/'triple' group (a fixed Num)."""
    toks, runs, cur, i = a.tokens, [], [], 0
    while i < len(toks):
        t = toks[i]
        if i in a.doubles:
            cur.append((i, i + 2, None, Num(None, a.doubles[i], i, i + 2)))
            i += 2
            continue
        if t.kind == "num":
            v, digits = _digit_value("en", t.text)
            cur.append((i, i + 1, None, Num(v, digits, i, i + 1)))
        elif a.atoms[i] is not None:
            cur.append((i, i + 1, a.atoms[i][0], None))
        elif t.kind != "soft" and cur:
            runs.append(cur)
            cur = []
        i += 1
    if cur:
        runs.append(cur)
    return runs


def _en_heads(run, s):
    """[(Num, next, big)]: the well-formed numbers `run[s:next]` can start with; `big`:
    the number has a hundred or a scale and does not start with one ('five hundred
    forty-two'), so it may follow a boundary that would otherwise compose."""
    if run[s][3] is not None:
        return [(run[s][3], s + 1, False)]
    out = []
    for t in range(s + 1, len(run) + 1):
        if run[t - 1][2] is None:
            break
        got = _compose("en", [(e[0], e[2], False) for e in run[s:t]])
        if len(got) == 1 and got[0].i0 == run[s][0] and got[0].i1 == run[t - 1][1]:
            big = run[s][2].kind not in ("h", "s") and any(e[2].kind in ("h", "s")
                                                         for e in run[s:t])
            out.append((got[0], t, big))
    return out


def _en_splits(run, s, need_big):
    """The heads at `s` allowed after the previous boundary, each with whether its own
    end is an ambiguous boundary: splitting a number that would compose further
    ('seventy | seven' for 707) is not a reading, unless the split number ends in
    hundred / a scale ('eight hundred | five five five') or the next number is a whole
    hundreds group ('three hundred seventy | five hundred forty-two')."""
    heads = _en_heads(run, s)
    last = max(t for _, t, _ in heads) if heads else s
    out = []
    for h, t, big in heads:
        if need_big and not big:
            continue
        ends_round = run[t - 1][2] is not None and run[t - 1][2].kind in ("h", "s")
        out.append((h, t, t < last and not ends_round))
    return out


def _en_segs(run, s=0, need_big=False):
    """Every split of `run[s:]` into well-formed numbers (lists of Num)."""
    if s == len(run):
        yield []
        return
    for head, t, amb in _en_splits(run, s, need_big):
        for rest in _en_segs(run, t, amb):
            yield [head] + rest


def _en_spells(run, gold, breaks=frozenset()):
    """Can `run` be split into well-formed cardinals whose digits, in order, are `gold`?
    `breaks`: digit offsets of the written groups, where a split that would otherwise
    compose is allowed ('eight thirty | five seven one' for 830-571)."""
    memo = {}

    def go(s, off, need_big):
        if s == len(run):
            return off == len(gold)
        key = (s, off, need_big)
        if key not in memo:
            memo[key] = any(not h.ordinal and gold.startswith(h.digits, off)
                            and go(t, off + len(h.digits),
                                   amb and off + len(h.digits) not in breaks)
                            for h, t, amb in _en_splits(run, s, need_big))
        return memo[key]
    return go(0, 0, False)


def _en_groups(seg, digits):
    """`seg` reads the integer `digits`: one cardinal, or groups of at most two digits
    ('nine forty-seven', 'nine four seven', 'three oh four')."""
    if any(p.ordinal for p in seg):
        return False
    if len(seg) == 1:
        p = seg[0]
        return p.value == int(digits) if p.value is not None else p.digits == digits
    return all(len(p.digits) <= 2 for p in seg) and "".join(p.digits for p in seg) == digits


def _en_run_at(runs, i):
    return next((r for r in runs if r[0][0] == i), None)


def _en_run_before(runs, i):
    return next((r for r in runs if r[-1][1] == i), None)


def _r_digits_en(lang, value, a):
    gold = re.sub(r"\D", "", str(value))
    return any(_en_spells(run, gold) for run in _en_runs(a))


def _group_breaks(fmt):
    """Digit offsets where a `#` layout (`utils.nsw_items.PHONE_FORMAT`) starts a group."""
    out, k = set(), 0
    for i, c in enumerate(fmt):
        if c == "#":
            k += 1
        elif i and fmt[i - 1] == "#":
            out.add(k)
    return frozenset(out)


_EN_PHONE_BREAKS = _group_breaks(I.PHONE_FORMAT["en"])


def _r_telephone_en(lang, value, a):
    gold = re.sub(r"\D", "", str(value))
    return any(_en_spells(run, gold, _EN_PHONE_BREAKS) for run in _en_runs(a))


def _en_said(a, gold, ordinal=False):
    """The numbers equal to `gold` that are a whole reading (`_alone`)."""
    return [n for n in a.nums if n.value is not None and n.value == gold
            and n.ordinal == ordinal and _alone(a, n)]


def _r_cardinal_en(lang, value, a):
    return bool(_en_said(a, int(value)))


def _r_ordinal_en(lang, value, a):
    gold = int(value)
    if _en_said(a, gold, ordinal=True):
        return True
    # Paired-hundreds spoken ordinals: "eighteen twenty fifth" (1825th), "nineteen eighty third" (1983rd),
    # "twenty four ninety fourth" (2494th): two adjacent whole numbers [11..99] + ordinal [1..99] with no
    # other number word touching the pair.
    for i in range(len(a.nums) - 1):
        n1, n2 = a.nums[i], a.nums[i + 1]
        if (n1.i1 == n2.i0 and not n1.ordinal and n2.ordinal
                and n1.integral and n2.integral
                and 11 <= n1.value <= 99 and 1 <= n2.value <= 99
                and int(n1.value) * 100 + int(n2.value) == gold):
            prev_n = a.nums[i - 1] if i > 0 else None
            next_n = a.nums[i + 2] if i + 2 < len(a.nums) else None
            if (prev_n is None or prev_n.i1 < n1.i0) and (next_n is None or next_n.i0 > n2.i1):
                return True
    return False


def _r_decimal_en(lang, value, a):
    """One number, or '<whole> point <fraction digits>' with the whole part read in
    digit groups ('six thirty-one point three three', 'three oh four point three')."""
    gold = Decimal(str(value))
    if _en_said(a, gold):
        return True
    whole, _, frac = str(value).partition(".")
    runs = _en_runs(a)
    for p, t in enumerate(a.tokens):
        if t.text != "point" or not frac:
            continue
        wr, fr = _en_run_before(runs, p), _en_run_at(runs, p + 1)
        if fr is None or not _en_spells(fr, frac):
            continue
        if wr is None and int(whole) == 0 or wr is not None and any(
                _en_groups(seg, whole) for seg in _en_segs(wr)):
            return True
    return False


def _r_percent_en(lang, value, a):
    return any(n.i1 < len(a.tokens) and a.tokens[n.i1].text == "%"
               for n in _en_said(a, Decimal(str(value))))


_EN_MINUS = {"minus", "negative"}


def _r_measure_en(lang, value, a):
    rx = _EN_UNIT_RE[value["unit"]]
    gold = Decimal(str(value["value"]))
    return any(n.i1 < len(a.tokens) and rx.match(a.text, a.tokens[n.i1].start)
               and (gold >= 0 or _en_word(a, n.i0 - 1) in _EN_MINUS)
               for n in _en_said(a, abs(gold)))


_EN_DOLLAR = {"dollar", "dollars"}
_EN_CENT = {"cent", "cents"}
#: Currencies of a dict money value (`{"amount", "currency"}`; a str value is dollars):
#: code -> (unit words, hundredth words, word sequences allowed between the amount and
#: the unit word, words allowed right after the unit word).
EN_CURRENCIES = {
    "USD": (_EN_DOLLAR, _EN_CENT, (("us",), ("u", "s"), ("american",)), ()),
    "EUR": ({"euro", "euros"}, _EN_CENT, (), ()),
    "GBP": ({"pound", "pounds"}, {"penny", "pence", "p"}, (("british",),), ("sterling",)),
    "JPY": ({"yen"}, set(), (("japanese",),), ()),
    "INR": ({"rupee", "rupees"}, {"paisa", "paise"}, (("indian",),), ()),
}
_EN_PER = {"per", "a", "an"}


def _skip_words(a, j, seqs):
    """`j` moved past the first of the word sequences `seqs` that starts there."""
    for seq in seqs:
        if all(_en_word(a, j + k) == w for k, w in enumerate(seq)):
            return j + len(seq)
    return j


def _r_money_en(lang, value, a):
    """'<amount> [adjective] <unit> [and] [<hundredths> [<hundredth word>]]', or
    '<hundredths> <hundredth word>' alone; a str value is dollars, a dict `{"amount",
    "currency"[, "per"]}` is read in `EN_CURRENCIES[currency]` and, with `per` (a unit
    of `EN_SPOKEN_UNITS`), followed by 'per' / 'a' / 'an' and that unit."""
    if isinstance(value, dict):
        gold, per = Decimal(str(value["amount"])), value.get("per")
        units, subs, adjs, after = EN_CURRENCIES[value["currency"]]
    else:
        gold, per = Decimal(str(value)), None
        units, subs, adjs, after = EN_CURRENCIES["USD"]
    nums = [n for n in a.nums if n.value is not None and not n.ordinal]
    at = {n.i0: n for n in nums}
    nums = [n for n in nums if _alone(a, n)]
    for n in nums:
        j = _skip_words(a, n.i1, adjs)
        if _en_word(a, j) in units:
            amount, j = n.value, _skip_words(a, j + 1, (after,))
            end = j
            if _en_word(a, j) == "and":
                j += 1
            c = at.get(j)
            if c is not None and c.digits == "0" and at.get(c.i1) is not None:
                c = at[c.i1]                          # 'oh four cents'
                if c.value > 9:
                    continue
            if c is not None:
                if not (n.integral and c.integral and c.value < 100) or c.i1 in at:
                    continue
                amount += c.value / 100
                end = c.i1 + (_en_word(a, c.i1) in subs)
        elif _en_word(a, n.i1) in subs and n.integral and n.value < 100 and not (
                _en_word(a, n.i0 - 1) in units or _en_word(a, n.i0 - 1) == "and"
                and _en_word(a, n.i0 - 2) in units):
            amount, end = n.value / 100, n.i1 + 1
        else:
            continue
        if amount == gold and (per is None or _en_word(a, end) in _EN_PER and end + 1 < len(
                a.tokens) and _EN_UNIT_RE[per].match(a.text, a.tokens[end + 1].start)):
            return True
    return False


_EN_PAST = {"past", "after"}
_EN_TO = {"to", "till", "til", "before", "of"}


def _r_time_en(lang, value, a):
    """'H M' ('nine forty-seven', 'nine oh five'), 'H o'clock', 'H' alone, 'half /
    quarter / M [minutes] past|to H', noon, midnight; H in 12 h (or the 24 h hour);
    an a.m./p.m. said after the time must agree."""
    h, m = (int(x) for x in value)
    nums = [n for n in a.nums if n.integral and not n.ordinal]
    at = {n.i0: n for n in nums}
    w = functools.partial(_en_word, a)

    def hour_ok(v, hh):
        return v == hh or 1 <= v <= 12 and v % 12 == hh % 12

    def meridiem_ok(j):
        return not (w(j) == "am" and h >= 12 or w(j) == "pm" and h < 12)

    words = {t.text for t in a.tokens if t.kind == "word"}
    if (h, m) == (12, 0) and "noon" in words or (h, m) == (0, 0) and "midnight" in words:
        return True
    for n in nums:
        v = int(n.value)
        rel = w(n.i0 - 1)
        if rel in _EN_PAST or rel in _EN_TO:
            q, j = w(n.i0 - 2), n.i0 - 2
            off = {"half": 30, "quarter": 15}.get(q)
            if off is None:
                j -= q in ("minute", "minutes")
                mm = next((x for x in nums if x.i1 == j + 1), None)
                off = int(mm.value) if mm is not None and 1 <= mm.value <= 30 else None
            if off is not None and not (rel in _EN_TO and off == 30):
                end = n.i1 + (w(n.i1) == "oclock")
                if rel in _EN_PAST:
                    ok = hour_ok(v, h) and off == m
                else:
                    ok = hour_ok(v, (h + 1) % 24) and 60 - off == m
                if ok and meridiem_ok(end):
                    return True
                continue
        if any(x.i1 == n.i0 for x in nums) or not hour_ok(v, h):
            continue
        j = n.i1
        nxt = at.get(j)
        if w(j) == "oclock":
            minute, end = 0, j + 1
        elif nxt is None:
            minute, end = 0, j
        elif nxt.value == 0 and nxt.digits == "0":
            n2 = at.get(nxt.i1)
            if n2 is None or not 1 <= n2.value <= 9:
                continue
            minute, end = int(n2.value), n2.i1
        elif 10 <= nxt.value <= 59:
            minute, end = int(nxt.value), nxt.i1
        else:
            continue
        if end in at:
            continue
        if minute == m and meridiem_ok(end):
            return True
    return False


def _en_year_ok(pieces, y):
    if any(p.ordinal or p.value is None for p in pieces):
        return False
    v = [int(p.value) for p in pieces]
    if len(v) == 1:                                   # two thousand and six
        return v[0] == y
    if len(v) == 2:                                   # nineteen eighty-four, twenty ten
        return 10 <= v[0] <= 99 and 10 <= v[1] <= 99 and v[0] * 100 + v[1] == y
    if len(v) == 3:                                   # twenty oh six
        return (10 <= v[0] <= 99 and pieces[1].digits == "0" and 1 <= v[2] <= 9
                and v[0] * 100 + v[2] == y)
    return False


def _r_date_en(lang, value, a):
    """'<month> [the] <day> <year>' or '[the] <day> of <month> <year>'; day ordinal or
    cardinal, year as one number or in pairs ('nineteen ninety', 'twenty oh six')."""
    y, mo, d = (int(x) for x in value)
    forms = _MONTH_FORMS["en"][mo - 1]
    runs = _en_runs(a)
    for mi, t in enumerate(a.tokens):
        if t.kind != "word" or t.text not in forms:
            continue
        j = mi + 1 + (_en_word(a, mi + 1) == "the")
        run = _en_run_at(runs, j)
        for seg in _en_segs(run) if run else ():
            if seg[0].value != d:
                continue
            if len(seg) >= 2 and _en_year_ok(seg[1:], y):
                return True
            after = run[-1][1]                        # 'July second of nineteen ninety-nine'
            year = _en_run_at(runs, after + 1) if len(seg) == 1 and _en_word(a, after) == "of" \
                else None
            if year and any(_en_year_ok(s, y) for s in _en_segs(year)):
                return True
        if _en_word(a, mi - 1) == "of":
            day, year = _en_run_before(runs, mi - 1), _en_run_at(runs, mi + 1)
            if day and year and any(len(s) == 1 and s[0].value == d for s in _en_segs(day)) \
                    and any(_en_year_ok(s, y) for s in _en_segs(year)):
                return True
    return False


def _r_address_en(lang, value, a):
    """The house number right before the street name (`_en_groups`: one cardinal or
    digit groups, 'nine forty-seven', 'nine four seven', 'nine oh five'). The street's
    last word may carry a plural -s (the spoken ASR's 'willow lanes should')."""
    gold = str(int(value["number"]))
    street = fold("en", value["street"]).split()
    toks, runs = a.tokens, _en_runs(a)
    for s in range(len(toks) - len(street) + 1):
        said = [t.text for t in toks[s:s + len(street)]]
        if said[:-1] != street[:-1] or said[-1] not in (street[-1], street[-1] + "s"):
            continue
        run = _en_run_before(runs, s)
        if run and any(_en_groups(seg, gold) for seg in _en_segs(run)):
            return True
    return False


#: English rules where they differ from `RULES` (characters: the shared rule).
EN_RULES = {"digits": _r_digits_en, "telephone": _r_telephone_en, "cardinal": _r_cardinal_en,
            "ordinal": _r_ordinal_en, "decimal": _r_decimal_en, "percent": _r_percent_en,
            "measure": _r_measure_en, "money": _r_money_en, "date": _r_date_en,
            "time": _r_time_en, "address": _r_address_en}


def unit_mentioned(lang, unit, text):
    """Does `text` name `unit` (a key of `UNIT_PATTERNS[lang]`: `utils.nsw_items.UNITS`,
    the hard tier's and, en, the ladder units) in `lang`?"""
    return bool(_UNIT_RE[lang][unit].search(fold(lang, text)))


def grade_en(item, hyp, units=None):
    """`(ok, reason)` of an English `nsw` item, by `utils.nsw_items.EN_GRADER[class]`.

    `item` carries `class`, `value` and `carrier` (and, when built, the norm_eval
    fields of `utils.nsw_items.en_norm_fields`). `units`: the item's graded
    norm_eval units (`utils.norm_eval._units` of the `norm_eval.json` spans, with
    adjudications applied) when already scored; otherwise norm_eval is run here.
    Value right = every unit `correct` or `wording`."""
    cls, value = item["class"], item["value"]
    method = I.EN_GRADER[cls]
    if hyp is None or not str(hyp).strip() or str(hyp).startswith(UNSCOREABLE_TAG):
        return False, "missing"
    if method == "entity_match":
        from utils.entity_match import matches
        return (True, "ok") if matches(I.entity_form(cls, value), hyp, cls) else (False, "value")
    if units is None:
        from utils import norm_eval as N
        spec_item = item if "accepted_spoken" in item else \
            {**item, **I.en_norm_fields(item["carrier"], cls, value)}
        units = N._units(N.score_item(N.ItemSpec(spec_item), hyp)["spans"])
    verdicts = {u["verdict"] for u in units}
    if verdicts == {"missing"}:
        return False, "missing"
    if not verdicts <= {"correct", "wording"}:
        return False, "value"
    if method == "norm_eval+unit" and not unit_mentioned("en", value["unit"], hyp):
        return False, "value"
    return True, "ok"


def grade(lang, cls, value, hyp):
    """`(ok, reason)`: did transcript `hyp` say `value` (class `cls`, language `lang`)?
    reason: `ok`, `value` (something else was said) or `missing` (no transcript, or
    nothing number-like in it)."""
    if lang not in LANGS:
        raise ValueError(f"nsw_value grades {', '.join(LANGS)}, not {lang!r}")
    if cls not in RULES:
        raise ValueError(f"unknown nsw class {cls!r}")
    if hyp is None or not str(hyp).strip() or str(hyp).startswith(UNSCOREABLE_TAG):
        return False, "missing"
    a = Analysis(lang, hyp, decimals=cls != "time",
                 weak_all=cls in ("digits", "telephone", "characters"))
    if not a.nums and not (cls == "characters" and _code_items(a)) and not (
            lang == "en" and cls == "time" and re.search(r"\b(?:noon|midnight)\b", a.text)):
        return False, "missing"
    rule = EN_RULES.get(cls, RULES[cls]) if lang == "en" else RULES[cls]
    if rule(lang, value, a):
        return True, "ok"
    return False, "value"
