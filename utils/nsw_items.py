"""Values, written forms and spoken readings of the `nsw` family (numbers and
written forms in nine languages).

An `nsw` item is a carrier sentence with one `{}` slot (authored, frozen in
`assets/nsw/carriers_<lang>.jsonl`, validated by `utils/nsw_carriers.py`) and a
value drawn here, seeded and uniform. The value is graded, not the string:
`utils/nsw_value.grade` reads the value back out of a transcript -- for English the
spoken-form (no ITN) transcript, under a strict number grammar; English `characters`,
and items without a spoken transcript, go through `utils/norm_eval` (`EN_GRADER`) on
the written-form one (`scripts/score/score_nsw.py`). The English `hard` tier
(`HARD_PER_CLASS`, set `nsw_hard`) draws larger and rarer values for the same carriers.

Twelve classes, in item order (any prefix of the twelve is balanced):

    digits characters telephone money date address cardinal ordinal decimal
    percent time measure

Value ranges: cardinal 1-9,999,999; ordinal 1-100; decimal 0.1-999.999 with 1-3
decimals (the last one non-zero, so the written form is the value); percent
1-100, one decimal 30% of the time; money 1.00-9,999.99 (ja integer
100-999,999, ko integer 1,000-9,999,999); date 1990-2030, a valid day; time any
hh:mm; measure an integer 1-999 or one decimal, units kg g km m cm l ml °C;
address a house number 1-999 on one of `STREETS[lang]`. digits and characters
follow `utils.entity_carriers.draw_entity` in every language.

Values are JSON-serializable: digits/characters/telephone `str` (telephone: the
digits only), money/decimal/percent `str` decimals ("1234.56"), cardinal/ordinal
`int`, date `[y, m, d]`, time `[h, m]` (24 h), address `{"number", "street"}`,
measure `{"value": str, "unit"}`.

`spoken(lang, cls, value)` is one canonical reading: num2words for de es fr it
ru en (ordinal / year modes where the class needs them); templates where
num2words has no fitting mode (see `NUM2WORDS_GAPS`); `int_to_cjk` for zh/ja and
`int_to_sino_ko` for ko.
"""
import calendar
import functools
import string
from decimal import Decimal

from num2words import num2words

CLASSES = ("digits", "characters", "telephone", "money", "date", "address",
           "cardinal", "ordinal", "decimal", "percent", "time", "measure")
LANGS = ("en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru")
#: Languages whose readings come from num2words; zh/ja/ko use the CJK / sino-Korean
#: writers below.
N2W_LANGS = ("en", "de", "es", "fr", "it", "ru")
CJK_LANGS = ("zh", "ja")
SPACE_LANGS = ("en", "de", "es", "fr", "it", "ru", "ko")

#: Readings num2words cannot produce in the form a listener hears, written by a
#: template here instead.
NUM2WORDS_GAPS = {
    "currency": "num2words' currency mode reads euro/dollar amounts with 'euro'/'cents' "
                "wording for every language and writes 'zero cents'; money is a "
                "per-language template (amount + currency word [+ subunit]) over "
                "num2words cardinals (ru uses num2words' RUB mode, zero kopecks dropped)",
    "es_apocope": "num2words writes 'uno'/'veintiuno' before a noun; money, measure and "
                  "minutes use the apocope 'un'/'veintiún'",
    "de_date_day": "German day ordinals in a date are the strong form ('dritter')",
    "ru_genitive": "num2words has no case: ru date day and year ordinals are put in the "
                   "genitive ('третьего', 'двадцать четвёртого года'), units and "
                   "hours/minutes agree in number (рубль/рубля/рублей, час/часа/часов)",
    "decimal": "fractional digits: de/en digit by digit; es/fr/it as a number after the "
               "separator word (leading zeros read as zero); ru 'целых ... сотых' from "
               "num2words",
    "time": "time is a template per language (num2words has no time mode)",
    "telephone": "telephone numbers are read digit by digit (fr: pairs, ru: groups)",
}

YEARS = (1990, 2030)
UNITS = ("kg", "g", "km", "m", "cm", "l", "ml", "°C")
#: The `hard` tier (English only; set `nsw_hard`, `scripts/prep/build_eval_sets.py`
#: `texts_nsw_hard`): items per class. On nsw_clean (2026-12-07) every system read date,
#: ordinal, percent and time at 96-100%, so those classes are left out or kept small; the
#: rest move to magnitudes past a million, rarer units, longer codes and digit runs.
HARD_PER_CLASS = {"cardinal": 100, "money": 100, "measure": 100, "characters": 60,
                  "telephone": 60, "digits": 60, "decimal": 60, "ordinal": 20, "percent": 20,
                  "address": 20}
#: `measure` units of the hard tier: the base units plus imperial, speed and small ones.
HARD_UNITS = UNITS + ("mg", "mm", "oz", "lb", "ft", "in", "mi", "°F", "km/h", "mph")
#: US toll-free area codes: "eight hundred" and "eight oh oh" both read them.
TOLL_FREE = ("800", "888", "877", "866", "855")

MONTHS = {
    "en": tuple(calendar.month_name[1:]),
    "de": ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
           "September", "Oktober", "November", "Dezember"),
    "es": ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
           "septiembre", "octubre", "noviembre", "diciembre"),
    "fr": ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
           "septembre", "octobre", "novembre", "décembre"),
    "it": ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio",
           "agosto", "settembre", "ottobre", "novembre", "dicembre"),
    "ru": ("январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
           "сентябрь", "октябрь", "ноябрь", "декабрь"),
}
#: Russian dates put the month in the genitive ("3 марта").
MONTHS_GEN_RU = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля",
                 "августа", "сентября", "октября", "ноября", "декабря")

#: Twenty street names per language, written as they appear in an address. None
#: contains a numeral, and none is contained in another (asserted below).
STREETS = {
    "en": ("Maple Street", "Oak Avenue", "Cedar Lane", "Pine Road", "Elm Street",
           "Washington Avenue", "Lake Road", "Hill Street", "Park Avenue", "Church Street",
           "Walnut Lane", "Spring Street", "Highland Avenue", "Sunset Road", "Ridge Road",
           "River Road", "Lincoln Avenue", "Jackson Street", "Franklin Street", "Willow Lane"),
    "de": ("Lindenstraße", "Hauptstraße", "Bahnhofstraße", "Schillerstraße", "Goethestraße",
           "Gartenstraße", "Bergstraße", "Kirchstraße", "Waldstraße", "Schulstraße",
           "Rosenweg", "Birkenweg", "Ahornweg", "Marktplatz", "Parkallee", "Mozartstraße",
           "Feldstraße", "Wiesenweg", "Sonnenallee", "Blumenstraße"),
    "es": ("Calle Mayor", "Calle Real", "Calle del Sol", "Calle Alcalá", "Avenida de la Paz",
           "Gran Vía", "Calle Serrano", "Paseo del Prado", "Calle Toledo", "Calle Princesa",
           "Avenida de América", "Calle Goya", "Calle Velázquez", "Calle Atocha",
           "Calle Arenal", "Calle Fuencarral", "Calle Preciados", "Avenida del Mar",
           "Calle San Bernardo", "Calle Colón"),
    "fr": ("rue Victor Hugo", "rue de la Paix", "avenue Foch", "rue Lafayette",
           "boulevard Voltaire", "rue Pasteur", "rue Molière", "avenue Jean Jaurès",
           "rue de Rivoli", "rue Gambetta", "rue du Commerce", "place de la République",
           "rue Nationale", "boulevard Saint-Michel", "rue des Lilas", "rue de la Gare",
           "avenue de la Liberté", "rue Jules Ferry", "rue Émile Zola", "rue Pierre Curie"),
    "it": ("Via Roma", "Via Garibaldi", "Via Mazzini", "Corso Italia", "Via Dante",
           "Via Verdi", "Via Cavour", "Via Manzoni", "Viale Europa", "Via Marconi",
           "Corso Vittorio Emanuele", "Via Nazionale", "Via Leopardi", "Via Petrarca",
           "Via Colombo", "Via San Marco", "Via Matteotti", "Via Gramsci", "Piazza Duomo",
           "Piazza Navona"),
    "ru": ("улица Ленина", "улица Пушкина", "улица Гагарина", "улица Мира", "Невский проспект",
           "улица Чехова", "улица Толстого", "улица Горького", "Садовая улица", "Лесная улица",
           "улица Победы", "Советская улица", "улица Кирова", "Набережная улица",
           "улица Гоголя", "улица Лермонтова", "Молодёжная улица", "Центральная улица",
           "Школьная улица", "улица Строителей"),
    "ja": ("桜町", "本町", "栄町", "若葉町", "緑町", "旭町", "港町", "宮前町", "東町", "西町",
           "南町", "青葉町", "松原町", "梅田町", "中央町", "春日町", "日吉町", "錦町", "大手町",
           "曙町"),
    "ko": ("세종대로", "을지로", "테헤란로", "강남대로", "올림픽로", "퇴계로", "남대문로", "대학로",
           "율곡로", "동호로", "서소문로", "무교로", "새문안로", "소공로", "창경궁로", "마포대로",
           "반포대로", "도산대로", "압구정로", "언주로"),
    "zh": ("长安路", "人民路", "解放路", "中山路", "建设路", "和平路", "胜利路", "光明路", "文化路",
           "新华路", "青年路", "朝阳路", "东风路", "黄河路", "长江路", "南京路", "北京路", "学府路",
           "花园路", "迎宾路"),
}
#: Generic street-type words: an address carrier may not use them (the grader
#: looks for the street name).
STREET_TYPES = {
    "en": ("street", "avenue", "road", "lane", "way", "place", "boulevard", "drive", "court"),
    "de": ("straße", "strasse", "weg", "platz", "allee", "gasse", "ring", "damm"),
    "es": ("calle", "avenida", "paseo", "plaza", "vía", "camino", "ronda"),
    "fr": ("rue", "avenue", "boulevard", "place", "allée", "chemin", "impasse", "quai"),
    "it": ("via", "viale", "piazza", "corso", "vicolo", "largo"),
    "ru": ("улица", "проспект", "переулок", "площадь", "шоссе", "бульвар", "набережная"),
    "ja": ("町", "番地", "丁目", "通り"),
    "ko": ("로", "대로", "길"),
    "zh": ("路", "街", "号", "道"),
}

# --- CJK and Korean numerals ---------------------------------------------------------
_CJK_DIGITS = "〇一二三四五六七八九"
_ZH_DIGITS = "零一二三四五六七八九"
_KO_DIGITS = ("영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
_KO_DIGITS_PHONE = ("공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구")
CJK_DIGIT_VALUE = {c: i for i, c in enumerate(_CJK_DIGITS)}
CJK_DIGIT_VALUE.update({"零": 0, "○": 0, "两": 2, "兩": 2, "幺": 1})
CJK_MUL = {"十": 10, "百": 100, "千": 1000}
CJK_BIG = {"万": 10 ** 4, "萬": 10 ** 4, "亿": 10 ** 8, "億": 10 ** 8}
CJK_NUMERALS = "".join(CJK_DIGIT_VALUE) + "".join(CJK_MUL) + "".join(CJK_BIG)
#: sino-Korean syllable -> the CJK numeral it is read as.
KO_SINO = {"영": "〇", "공": "〇", "일": "一", "이": "二", "삼": "三", "사": "四", "오": "五",
           "육": "六", "륙": "六", "칠": "七", "팔": "八", "구": "九", "십": "十", "백": "百",
           "천": "千", "만": "万", "억": "亿"}
KO_NATIVE_UNITS = {"하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "석": 3, "넷": 4,
                   "네": 4, "넉": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
KO_NATIVE_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50,
                  "예순": 60, "일흔": 70, "여든": 80, "아흔": 90}
#: Attributive forms: a number only before a counter ("세 번째", "두 시").
KO_ATTRIBUTIVE = {"한", "두", "세", "석", "네", "넉", "스무"}


def _cjk_group(n, lang):
    """0 < n < 10000 in CJK positional form (zh: 零 for gaps; ja: no 一 before 十百千)."""
    out, gap = [], False
    for mul, ch in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d = n // mul % 10
        if d == 0:
            gap = bool(out)
            continue
        if gap and lang == "zh":
            out.append("零")
        gap = False
        if mul == 1 or d != 1 or lang == "zh":
            out.append(_CJK_DIGITS[d])
        out.append(ch)
    return "".join(out)


def int_to_cjk(n, lang="zh"):
    """`n` (>= 0) in Chinese (`lang="zh"`: 一千零五, 二十, 亿) or Japanese (`"ja"`:
    千五, 億) numerals."""
    n = int(n)
    if n == 0:
        return "零" if lang == "zh" else "〇"
    big = "亿" if lang == "zh" else "億"
    parts = []
    for scale, ch in ((10 ** 8, big), (10 ** 4, "万"), (1, "")):
        g = n // scale % 10000 if scale < 10 ** 8 else n // scale
        if not g:
            if parts and lang == "zh" and n % scale and not parts[-1].endswith("零"):
                parts.append("零")
            continue
        s = _cjk_group(g, lang)
        if lang == "zh" and parts and g < 1000 and not parts[-1].endswith("零"):
            s = "零" + s
        parts.append(s + ch)
    s = "".join(parts).rstrip("零")
    if lang == "zh" and s.startswith("一十"):
        s = s[1:]
    return s


def cjk_numbers(s):
    """Every number in a run of CJK numerals -> `[(value, digit_string)]`.

    A run without 十百千万亿 is a digit string (二〇二四 -> 2024, 一三八 -> "138"); a
    positional run is read left to right and split where it stops being one
    number (一百二十三四百 -> 123, 400)."""
    if not any(c in CJK_MUL or c in CJK_BIG for c in s):
        digits = "".join(str(CJK_DIGIT_VALUE[c]) for c in s)
        return [(int(digits), digits)] if digits else []
    out, i, n = [], 0, len(s)
    while i < n:
        total, section, num, last_mul, last_big, j = 0, 0, None, 10 ** 5, 10 ** 13, i
        while j < n:
            c = s[j]
            if c in CJK_DIGIT_VALUE:
                d = CJK_DIGIT_VALUE[c]
                if num is not None:
                    break
                if d:
                    num = d
            elif c in CJK_MUL:
                m = CJK_MUL[c]
                if m >= last_mul:
                    break
                section += (num if num is not None else 1) * m
                last_mul, num = m, None
            else:
                b = CJK_BIG[c]
                if b >= last_big:
                    break
                total += ((section + (num or 0)) or 1) * b
                section, num, last_mul, last_big = 0, None, 10 ** 5, b
            j += 1
        v = total + section + (num or 0)
        out.append((v, str(v)))
        i = j
    return out


def cjk_to_int(s):
    """The one number a run of CJK numerals writes; ValueError otherwise."""
    nums = cjk_numbers(s)
    if len(nums) != 1 or any(c not in CJK_NUMERALS for c in s):
        raise ValueError(f"not one CJK number: {s!r}")
    return nums[0][0]


def int_to_sino_ko(n):
    """`n` (>= 0) in sino-Korean (일 omitted before 십 백 천 and a lone 만)."""
    n = int(n)
    if n == 0:
        return "영"
    out = []
    for scale, ch in ((10 ** 8, "억"), (10 ** 4, "만"), (1, "")):
        g = n // scale % 10000 if scale < 10 ** 8 else n // scale
        if not g:
            continue
        s = ""
        for mul, mc in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
            d = g // mul % 10
            if d:
                s += ("" if d == 1 and mul > 1 else _KO_DIGITS[d]) + mc
        if g == 1 and scale == 10 ** 4:
            s = ""
        out.append(s + ch)
    return "".join(out)


def ko_to_cjk(s):
    """A run of sino-Korean numeral syllables as CJK numerals (for `cjk_numbers`)."""
    return "".join(KO_SINO[c] for c in s)


# --- number words ----------------------------------------------------------------------
def _n2w(n, lang, **kw):
    s = num2words(n, lang=lang, **kw)
    if lang == "de":                       # num2words 0.5.14: "siebenhunderteinstausend"
        s = s.replace("einstausend", "eintausend")
    if lang == "it":                       # num2words 0.5.14: "centodicotto"
        s = s.replace("dicott", "diciott")
    return s


def cardinal_words(lang, n):
    """Cardinal `n` as words (zh/ja CJK numerals, ko sino-Korean)."""
    n = int(n)
    if lang in CJK_LANGS:
        return int_to_cjk(n, lang)
    if lang == "ko":
        return int_to_sino_ko(n)
    s = _n2w(n, lang)
    if lang == "en":
        s = s.replace(",", "").replace(" and ", " ")
    if lang == "es":
        s = s.replace("veintiuno mil", "veintiún mil").replace("uno mil", "un mil")
    return s


def _digit_words(lang, digits, phone=False):
    if lang in CJK_LANGS:
        table = _ZH_DIGITS if lang == "zh" else _CJK_DIGITS
        return "".join(table[int(d)] for d in digits)
    if lang == "ko":
        table = _KO_DIGITS_PHONE if phone else _KO_DIGITS
        return "".join(table[int(d)] for d in digits) if phone else \
            " ".join(table[int(d)] for d in digits)
    return " ".join(_n2w(int(d), lang) for d in digits)


def _es_apocope(s):
    """'veintiuno' / 'uno' before a noun -> 'veintiún' / 'un'."""
    if s.endswith("veintiuno"):
        return s[:-len("veintiuno")] + "veintiún"
    if s == "uno" or s.endswith(" uno"):
        return s[:-3] + "un"
    return s


def _ru_plural(n, one, few, many):
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _ru_feminine(s):
    """Last word of a Russian cardinal in the feminine (один -> одна, два -> две)."""
    words = s.split()
    words[-1] = {"один": "одна", "два": "две"}.get(words[-1], words[-1])
    return " ".join(words)


def _ru_genitive_ordinal(s):
    """A Russian ordinal (nominative masculine, last word inflected) in the genitive."""
    words = s.split()
    w = words[-1]
    if w.endswith("ий"):            # третий
        w = w[:-2] + "ьего"
    elif w.endswith(("ый", "ой")):
        w = w[:-2] + "ого"
    words[-1] = w
    return " ".join(words)


def _frac_words(lang, frac):
    """Fractional digits after the separator word (es/fr/it: a number, leading zeros
    read as zero; de/en: digit by digit)."""
    if lang in ("de", "en"):
        return _digit_words(lang, frac)
    lead = len(frac) - len(frac.lstrip("0"))
    rest = frac.lstrip("0")
    words = [_n2w(0, lang)] * lead + ([cardinal_words(lang, int(rest))] if rest else [])
    return " ".join(words)


DECIMAL_WORD = {"en": "point", "de": "Komma", "es": "coma", "fr": "virgule",
                "it": "virgola"}


def decimal_words(lang, value):
    """A decimal string ("3.14") as it is read."""
    value = str(value)
    if "." not in value:
        return cardinal_words(lang, int(value))
    whole, frac = value.split(".")
    if lang == "ru":
        return _n2w(Decimal(value), "ru")
    if lang in CJK_LANGS:
        return int_to_cjk(int(whole), lang) + "点" + _digit_words(lang, frac)
    if lang == "ko":
        return f"{int_to_sino_ko(int(whole))} 점 " + "".join(_KO_DIGITS[int(d)] for d in frac)
    return f"{cardinal_words(lang, int(whole))} {DECIMAL_WORD[lang]} {_frac_words(lang, frac)}"


# --- written forms -------------------------------------------------------------------
_GROUP_SEP = {"en": ",", "zh": ",", "ja": ",", "ko": ",", "de": ".", "es": ".", "it": ".",
              "fr": " ", "ru": " "}
_DECIMAL_SEP = {"en": ".", "zh": ".", "ja": ".", "ko": ".", "de": ",", "es": ",", "it": ",",
                "fr": ",", "ru": ","}
#: Telephone layouts: `#` is one digit of the value (which holds the digits only).
PHONE_FORMAT = {"en": "(###) ###-####", "de": "### #######", "es": "### ### ###",
                "fr": "## ## ## ## ##", "it": "### ### ####", "ru": "+# ### ###-##-##",
                "ja": "###-####-####", "ko": "###-####-####", "zh": "### #### ####"}
CURRENCY_SYMBOL = {"de": "€", "es": "€", "fr": "€", "it": "€", "ru": "₽"}
UNIT_WRITTEN = {"ru": {"kg": "кг", "g": "г", "km": "км", "m": "м", "cm": "см", "l": "л",
                       "ml": "мл", "°C": "°C"}}


def group(n, lang):
    """Integer `n` with the language's thousands separator."""
    s = f"{int(n):,}"
    return s.replace(",", _GROUP_SEP[lang])


def _decimal_written(value, lang):
    value = str(value)
    if "." not in value:
        return value
    whole, frac = value.split(".")
    return f"{whole}{_DECIMAL_SEP[lang]}{frac}"


def _money_written(lang, value):
    if lang == "ja":
        return f"{int(value):,}円"
    if lang == "ko":
        return f"{int(value):,}원"
    whole, cents = str(value).split(".")
    if lang == "en":
        return f"${int(whole):,}.{cents}"
    if lang == "zh":
        return f"{int(whole):,}.{cents}元"
    return f"{group(int(whole), lang)},{cents} {CURRENCY_SYMBOL[lang]}"


def _ordinal_written(lang, n):
    n = int(n)
    if lang == "en":
        suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suf}"
    return {"de": f"{n}.", "es": f"{n}.º", "fr": "1er" if n == 1 else f"{n}e", "it": f"{n}º",
            "ru": f"{n}-й", "ja": f"第{n}", "zh": f"第{n}", "ko": f"제{n}"}[lang]


def _date_written(lang, value):
    y, m, d = (int(x) for x in value)
    if lang == "en":
        return f"{MONTHS['en'][m - 1]} {d}, {y}"
    if lang == "de":
        return f"{d}. {MONTHS['de'][m - 1]} {y}"
    if lang == "es":
        return f"{d} de {MONTHS['es'][m - 1]} de {y}"
    if lang == "fr":
        return f"{'1er' if d == 1 else d} {MONTHS['fr'][m - 1]} {y}"
    if lang == "it":
        return f"{'1º' if d == 1 else d} {MONTHS['it'][m - 1]} {y}"
    if lang == "ru":
        return f"{d} {MONTHS_GEN_RU[m - 1]} {y}"
    if lang == "ko":
        return f"{y}년 {m}월 {d}일"
    return f"{y}年{m}月{d}日"


def _address_written(lang, value):
    n, street = int(value["number"]), value["street"]
    return {"en": f"{n} {street}", "fr": f"{n} {street}", "ru": f"{street}, {n}",
            "ja": f"{street}{n}番地", "zh": f"{street}{n}号"}.get(lang, f"{street} {n}")


def _time_written(lang, value):
    h, m = (int(x) for x in value)
    if lang == "en":
        return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"
    if lang == "de":
        return f"{h}:{m:02d} Uhr"
    if lang == "fr":
        return f"{h} h {m:02d}" if m else f"{h} h"
    if lang == "ja":
        return f"{h}時{m}分" if m else f"{h}時"
    if lang == "ko":
        return f"{h}시 {m}분" if m else f"{h}시"
    return f"{h}:{m:02d}"


def _measure_written(lang, value):
    num = _decimal_written(value["value"], lang)
    unit = UNIT_WRITTEN.get(lang, {}).get(value["unit"], value["unit"])
    if lang in ("ja", "ko", "zh"):
        return f"{num}{unit}"
    return f"{num} {unit}"


def written_form(lang, cls, value):
    """The written form of `value` in a carrier."""
    if cls == "digits":
        return " ".join(value)
    if cls == "characters":
        return value
    if cls == "telephone":
        digits, out = iter(value), []
        for c in PHONE_FORMAT[lang]:
            out.append(next(digits) if c == "#" else c)
        return "".join(out)
    if cls == "money":
        return _money_written(lang, value)
    if cls == "date":
        return _date_written(lang, value)
    if cls == "address":
        return _address_written(lang, value)
    if cls == "cardinal":
        return group(value, lang)
    if cls == "ordinal":
        return _ordinal_written(lang, value)
    if cls == "decimal":
        return _decimal_written(value, lang)
    if cls == "percent":
        num = _decimal_written(value, lang)
        return f"{num} %" if lang in ("de", "es", "fr", "ru") else f"{num}%"
    if cls == "time":
        return _time_written(lang, value)
    if cls == "measure":
        return _measure_written(lang, value)
    raise ValueError(f"unknown nsw class {cls!r}")


# --- values ----------------------------------------------------------------------------
def _digits(rng, n, first="0123456789"):
    return rng.choice(first) + "".join(rng.choice(string.digits) for _ in range(n - 1))


def _phone_value(rng, lang):
    if lang == "en":
        return f"{rng.randint(200, 989)}{rng.randint(200, 989)}{rng.randint(1000, 9999)}"
    return {"de": lambda: "0" + _digits(rng, 2, "23456789") + _digits(rng, 7, "123456789"),
            "es": lambda: _digits(rng, 9, "67"),
            "fr": lambda: "0" + _digits(rng, 9, "1234567"),
            "it": lambda: "3" + _digits(rng, 9),
            "ru": lambda: "79" + _digits(rng, 9),
            "ja": lambda: "0" + rng.choice("789") + "0" + _digits(rng, 8),
            "ko": lambda: "010" + _digits(rng, 8, "123456789"),
            "zh": lambda: "1" + rng.choice("3456789") + _digits(rng, 9)}[lang]()


def _decimal_value(rng, lo_whole=0, hi_whole=999):
    while True:
        k = rng.randint(1, 3)
        whole = rng.randint(lo_whole, hi_whole)
        frac = "".join(rng.choice(string.digits) for _ in range(k - 1)) + rng.choice("123456789")
        v = f"{whole}.{frac}"
        if Decimal(v) >= Decimal("0.1"):
            return v


def _frac(rng, k, lead_zeros=0):
    """`k` fractional digits, the first `lead_zeros` of them 0 and the last never 0."""
    mid = "".join(rng.choice(string.digits) for _ in range(k - lead_zeros - 1))
    return "0" * lead_zeros + mid + rng.choice("123456789")


def _hard_value(rng, cls):
    """A value of `cls` from the English hard tier (`HARD_PER_CLASS`)."""
    from utils.entity_items import CONFUSABLE
    if cls == "cardinal":
        if rng.random() < 0.6:          # 1,000,000 .. 99,999,999,999 on a log scale
            return int(10 ** rng.uniform(6, 11))
        k = rng.choice((2, 3))          # millions / billions with zero groups below
        return rng.randint(1, 99) * 1000 ** k + sum(
            (0 if rng.random() < 0.5 else rng.randint(1, 999)) * 1000 ** i for i in range(k))
    if cls == "money":
        if rng.random() < 0.7:          # $10,000 .. $99,999,999 with cents
            return f"{int(10 ** rng.uniform(4, 8))}.{rng.randint(1, 99):02d}"
        return f"{rng.randint(1, 99) * 1000}.{rng.randint(1, 9):02d}"   # $3,000.05
    if cls == "measure":
        unit = (rng.choice(HARD_UNITS[len(UNITS):]) if rng.random() < 2 / 3
                else rng.choice(UNITS))
        num = (str(rng.randint(2, 999)) if rng.random() < 0.5
               else f"{rng.randint(0, 99)}.{_frac(rng, rng.randint(1, 2))}")
        return {"value": num, "unit": unit}
    if cls == "characters":
        alnum = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
        return "".join(rng.choice(CONFUSABLE if rng.random() < 0.6 else alnum)
                       for _ in range(rng.choice((10, 12, 14))))
    if cls == "telephone":
        area = rng.choice(TOLL_FREE) if rng.random() < 0.5 else str(rng.randint(200, 989))
        d, e = rng.choice("123456789"), rng.choice("123456789")
        line = rng.choice((f"{d}000", f"{d}{d}00", f"0{d}0{e}", f"00{d}{e}",
                           str(rng.randint(1000, 9999))))
        return f"{area}{rng.randint(200, 989)}{line}"
    if cls == "digits":
        return "".join(rng.choice(string.digits) for _ in range(rng.randint(10, 14)))
    if cls == "decimal":
        k = rng.randint(3, 5)
        if rng.random() < 0.4:          # 0.0075
            return f"0.{_frac(rng, k, lead_zeros=rng.randint(1, 2))}"
        return f"{rng.randint(1, 9_999)}.{_frac(rng, k)}"   # written ungrouped: 4 whole digits
    if cls == "ordinal":
        return int(10 ** rng.uniform(2.005, 4))      # 101st .. 10,000th
    if cls == "percent":
        return rng.choice((f"{rng.randint(1, 99)}.{_frac(rng, 2)}", f"0.{_frac(rng, 2)}",
                           str(rng.randint(101, 999))))
    if cls == "address":
        return {"number": rng.randint(1000, 99_999), "street": rng.choice(STREETS["en"])}
    raise ValueError(f"nsw class {cls!r} has no hard tier")


def draw_value(rng, cls, lang, tier="base"):
    """`(value, written)`: a random value of `cls` and its written form in `lang`.
    `rng` is a `random.Random`; `tier="hard"` draws from `_hard_value` (English only)."""
    from utils.entity_carriers import draw_entity
    if tier == "hard":
        if lang != "en":
            raise ValueError(f"the nsw hard tier is English only, not {lang!r}")
        value = _hard_value(rng, cls)
        return value, written_form(lang, cls, value)
    if tier != "base":
        raise ValueError(f"unknown nsw tier {tier!r}")
    if cls in ("digits", "characters"):
        value, _ = draw_entity(rng, cls)
    elif cls == "telephone":
        value = _phone_value(rng, lang)
    elif cls == "money":
        if lang == "ja":
            value = str(rng.randint(100, 999_999))
        elif lang == "ko":
            value = str(rng.randint(1000, 9_999_999))
        else:
            c = rng.randint(100, 999_999)
            value = f"{c // 100}.{c % 100:02d}"
    elif cls == "date":
        y, m = rng.randint(*YEARS), rng.randint(1, 12)
        value = [y, m, rng.randint(1, calendar.monthrange(y, m)[1])]
    elif cls == "address":
        value = {"number": rng.randint(1, 999), "street": rng.choice(STREETS[lang])}
    elif cls == "cardinal":
        value = rng.randint(1, 9_999_999)
    elif cls == "ordinal":
        value = rng.randint(1, 100)
    elif cls == "decimal":
        value = _decimal_value(rng)
    elif cls == "percent":
        value = (f"{rng.randint(1, 99)}.{rng.randint(1, 9)}" if rng.random() < 0.3
                 else str(rng.randint(1, 100)))
    elif cls == "time":
        value = [rng.randint(0, 23), rng.randint(0, 59)]
    elif cls == "measure":
        num = (str(rng.randint(1, 999)) if rng.random() < 0.5
               else f"{rng.randint(0, 99)}.{rng.randint(1, 9)}")
        value = {"value": num, "unit": rng.choice(UNITS)}
    else:
        raise ValueError(f"unknown nsw class {cls!r}")
    return value, written_form(lang, cls, value)


def _swap_digit(s, rng, positions=None):
    idx = positions if positions is not None else [i for i, c in enumerate(s) if c.isdigit()]
    i = rng.choice(idx)
    return s[:i] + rng.choice([d for d in string.digits if d != s[i]]) + s[i + 1:]


def _canon(cls, value):
    """A comparable form of a value (decimal strings by value)."""
    if cls in ("money", "decimal", "percent"):
        return Decimal(str(value))
    if cls == "measure":
        return Decimal(str(value["value"])), value["unit"]
    if cls == "date" or cls == "time":
        return tuple(int(x) for x in value)
    if cls == "address":
        return int(value["number"]), value["street"]
    return value


def corrupt(lang, cls, value, rng):
    """`value` with one digit or one field changed; always a different value."""
    from utils.entity_carriers import corrupt as entity_corrupt
    for _ in range(100):
        out = _corrupt_once(lang, cls, value, rng, entity_corrupt)
        if _canon(cls, out) != _canon(cls, value):
            return out
    raise RuntimeError(f"could not corrupt {cls} {value!r}")


def _corrupt_once(lang, cls, value, rng, entity_corrupt):
    if cls in ("digits", "characters"):
        return entity_corrupt(value, cls, rng)
    if cls == "telephone":
        return _swap_digit(value, rng)
    if cls in ("money", "decimal", "percent"):
        out = _swap_digit(str(value), rng)
        whole = out.split(".")[0]
        out = (str(int(whole)) + out[len(whole):])
        if cls == "percent" and not Decimal(out) > 0:
            return value
        if cls == "money" and lang in ("ja", "ko") and int(out) == 0:
            return value
        return out
    if cls in ("cardinal", "ordinal"):
        out = int(_swap_digit(str(value), rng))
        return out if out >= 1 else value
    if cls == "date":
        y, m, d = (int(x) for x in value)
        which = rng.randrange(3)
        if which == 0:
            m = rng.choice([x for x in range(1, 13) if x != m])
            d = min(d, 28)
        elif which == 1:
            d = rng.choice([x for x in range(1, 29) if x != d])
        else:
            y = rng.choice([x for x in range(YEARS[0], YEARS[1] + 1) if x != y])
        return [y, m, d]
    if cls == "address":
        if rng.random() < 0.5:
            n = int(_swap_digit(str(value["number"]), rng))
            return {"number": n if n >= 1 else value["number"], "street": value["street"]}
        return {"number": value["number"],
                "street": rng.choice([s for s in STREETS[lang] if s != value["street"]])}
    if cls == "time":
        h, m = (int(x) for x in value)
        if rng.random() < 0.5:
            h = (h + rng.choice([k for k in range(1, 24) if k != 12])) % 24
        else:
            m = rng.choice([x for x in range(60) if x != m])
        return [h, m]
    if cls == "measure":
        if rng.random() < 0.5:
            num = _swap_digit(value["value"], rng)
            whole = num.split(".")[0]
            num = str(int(whole)) + num[len(whole):]
            if Decimal(num) == 0:
                return value
            return {"value": num, "unit": value["unit"]}
        return {"value": value["value"], "unit": rng.choice([u for u in UNITS if u != value["unit"]])}
    raise ValueError(f"unknown nsw class {cls!r}")


# --- spoken readings -------------------------------------------------------------------
CURRENCY_WORDS = {"de": ("Euro", "Cent"), "fr": ("euro", "centime"), "it": ("euro", "centesimo"),
                  "es": ("euro", "céntimo")}
PERCENT_WORD = {"en": "percent", "de": "Prozent", "es": "por ciento", "fr": "pour cent",
                "it": "per cento", "ja": "パーセント", "ko": "퍼센트"}
#: unit -> (singular, plural) per language; ru: (one, few, many); CJK: one form.
UNIT_WORDS = {
    "en": {"kg": ("kilogram", "kilograms"), "g": ("gram", "grams"),
           "km": ("kilometer", "kilometers"), "m": ("meter", "meters"),
           "cm": ("centimeter", "centimeters"), "l": ("liter", "liters"),
           "ml": ("milliliter", "milliliters"), "°C": ("degree Celsius", "degrees Celsius"),
           # the hard tier's units (HARD_UNITS)
           "mg": ("milligram", "milligrams"), "mm": ("millimeter", "millimeters"),
           "oz": ("ounce", "ounces"), "lb": ("pound", "pounds"), "ft": ("foot", "feet"),
           "in": ("inch", "inches"), "mi": ("mile", "miles"),
           "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
           "km/h": ("kilometer per hour", "kilometers per hour"),
           "mph": ("mile per hour", "miles per hour")},
    "de": {"kg": ("Kilogramm",) * 2, "g": ("Gramm",) * 2, "km": ("Kilometer",) * 2,
           "m": ("Meter",) * 2, "cm": ("Zentimeter",) * 2, "l": ("Liter",) * 2,
           "ml": ("Milliliter",) * 2, "°C": ("Grad Celsius",) * 2},
    "es": {"kg": ("kilogramo", "kilogramos"), "g": ("gramo", "gramos"),
           "km": ("kilómetro", "kilómetros"), "m": ("metro", "metros"),
           "cm": ("centímetro", "centímetros"), "l": ("litro", "litros"),
           "ml": ("mililitro", "mililitros"), "°C": ("grado Celsius", "grados Celsius")},
    "fr": {"kg": ("kilogramme", "kilogrammes"), "g": ("gramme", "grammes"),
           "km": ("kilomètre", "kilomètres"), "m": ("mètre", "mètres"),
           "cm": ("centimètre", "centimètres"), "l": ("litre", "litres"),
           "ml": ("millilitre", "millilitres"), "°C": ("degré Celsius", "degrés Celsius")},
    "it": {"kg": ("chilogrammo", "chilogrammi"), "g": ("grammo", "grammi"),
           "km": ("chilometro", "chilometri"), "m": ("metro", "metri"),
           "cm": ("centimetro", "centimetri"), "l": ("litro", "litri"),
           "ml": ("millilitro", "millilitri"), "°C": ("grado Celsius", "gradi Celsius")},
    "ru": {"kg": ("килограмм", "килограмма", "килограммов"), "g": ("грамм", "грамма", "граммов"),
           "km": ("километр", "километра", "километров"), "m": ("метр", "метра", "метров"),
           "cm": ("сантиметр", "сантиметра", "сантиметров"), "l": ("литр", "литра", "литров"),
           "ml": ("миллилитр", "миллилитра", "миллилитров"),
           "°C": ("градус Цельсия", "градуса Цельсия", "градусов Цельсия")},
    "ja": {"kg": "キログラム", "g": "グラム", "km": "キロメートル", "m": "メートル",
           "cm": "センチメートル", "l": "リットル", "ml": "ミリリットル", "°C": "度"},
    "zh": {"kg": "公斤", "g": "克", "km": "公里", "m": "米", "cm": "厘米", "l": "升",
           "ml": "毫升", "°C": "摄氏度"},
    "ko": {"kg": "킬로그램", "g": "그램", "km": "킬로미터", "m": "미터", "cm": "센티미터",
           "l": "리터", "ml": "밀리리터", "°C": "도"},
}
_LETTERS = set(string.ascii_letters)


def _num_reading(lang, value):
    """A decimal-or-integer string as read."""
    return decimal_words(lang, value) if "." in str(value) else cardinal_words(lang, int(value))


def _spoken_phone(lang, value):
    groups, digits, cur = [], iter(value), ""
    for c in PHONE_FORMAT[lang]:
        if c == "#":
            cur += next(digits)
        elif cur:
            groups.append(cur)
            cur = ""
    groups.append(cur)
    if lang == "fr":
        return ", ".join(f"{_n2w(0, 'fr')} {_n2w(int(g[1]), 'fr')}" if g[0] == "0"
                         else _n2w(int(g), "fr") for g in groups)
    if lang == "ru":
        out = ["плюс " + _n2w(int(groups[0]), "ru")]
        for g in groups[1:]:
            lead = len(g) - len(g.lstrip("0"))
            words = ["ноль"] * lead + ([_n2w(int(g), "ru")] if g.lstrip("0") else [])
            out.append(" ".join(words))
        return ", ".join(out)
    if lang in CJK_LANGS:
        return " ".join(_digit_words(lang, g) for g in groups)
    if lang == "ko":
        return " ".join(_digit_words(lang, g, phone=True) for g in groups)
    return ", ".join(_digit_words(lang, g) for g in groups)


def _spoken_money(lang, value):
    if lang == "ja":
        return int_to_cjk(int(value), "ja") + "円"
    if lang == "ko":
        return int_to_sino_ko(int(value)) + " 원"
    whole, cents = (int(x) for x in str(value).split("."))
    if lang == "en":
        out = f"{cardinal_words('en', whole)} dollar{'s' if whole != 1 else ''}"
        return out + (f" and {cardinal_words('en', cents)} cent{'s' if cents != 1 else ''}"
                      if cents else "")
    if lang == "zh":
        out = int_to_cjk(whole, "zh") + "元"
        jiao, fen = divmod(cents, 10)
        if jiao:
            out += _ZH_DIGITS[jiao] + "角"
        if fen:
            out += ("零" if not jiao else "") + _ZH_DIGITS[fen] + "分"
        return out
    if lang == "ru":
        s = _n2w(Decimal(str(value)), "ru", to="currency", currency="RUB")
        s = s.replace(",", "")
        if not cents:
            s = s.rsplit(" ноль ", 1)[0]
        return s
    unit, sub = CURRENCY_WORDS[lang]
    w = cardinal_words(lang, whole)
    if lang == "de":
        w = "ein" if whole == 1 else w
        out = f"{w} {unit}"
        return out + (f" und {'ein' if cents == 1 else cardinal_words('de', cents)} {sub}"
                      if cents else "")
    plural = {"es": ("euros", "céntimos"), "fr": ("euros", "centimes"),
              "it": ("euro", "centesimi")}[lang]
    if lang in ("es", "it"):
        w = _es_apocope(w) if lang == "es" else ("un" if whole == 1 else w)
    out = f"{w} {unit if whole == 1 else plural[0]}"
    if cents:
        cw = cardinal_words(lang, cents)
        cw = _es_apocope(cw) if lang == "es" else ("un" if cents == 1 and lang == "it" else cw)
        conj = {"es": "con", "fr": "et", "it": "e"}[lang]
        out += f" {conj} {cw} {sub if cents == 1 else plural[1]}"
    return out


def _spoken_date(lang, value):
    y, m, d = (int(x) for x in value)
    if lang == "en":
        year = _n2w(y, "en", to="year").replace(" and ", " ")
        return f"{MONTHS['en'][m - 1]} {_n2w(d, 'en', to='ordinal')}, {year}"
    if lang == "de":
        return f"{_n2w(d, 'de', to='ordinal')}r {MONTHS['de'][m - 1]} {_n2w(y, 'de', to='year')}"
    if lang == "es":
        return f"{_n2w(d, 'es')} de {MONTHS['es'][m - 1]} de {_n2w(y, 'es')}"
    if lang == "fr":
        return f"{'premier' if d == 1 else _n2w(d, 'fr')} {MONTHS['fr'][m - 1]} {_n2w(y, 'fr')}"
    if lang == "it":
        return f"{'primo' if d == 1 else _n2w(d, 'it')} {MONTHS['it'][m - 1]} {_n2w(y, 'it')}"
    if lang == "ru":
        day = _ru_genitive_ordinal(_n2w(d, "ru", to="ordinal"))
        year = _ru_genitive_ordinal(_n2w(y, "ru", to="ordinal"))
        return f"{day} {MONTHS_GEN_RU[m - 1]} {year} года"
    if lang == "ko":
        month = {6: "유월", 10: "시월"}.get(m, int_to_sino_ko(m) + "월")
        return f"{int_to_sino_ko(y)}년 {month} {int_to_sino_ko(d)}일"
    if lang == "zh":
        return f"{_digit_words('zh', str(y)).replace('零', '〇')}年{int_to_cjk(m)}月{int_to_cjk(d)}日"
    return f"{int_to_cjk(y, 'ja')}年{int_to_cjk(m, 'ja')}月{int_to_cjk(d, 'ja')}日"


def _spoken_address(lang, value):
    n, street = int(value["number"]), value["street"]
    w = cardinal_words(lang, n)
    if lang == "ja":
        return f"{street}{w}番地"
    if lang == "zh":
        return f"{street}{w}号"
    if lang in ("en", "fr"):
        return f"{w} {street}"
    if lang == "ru":
        return f"{street}, {w}"
    return f"{street} {w}"


def _spoken_ordinal(lang, n):
    n = int(n)
    if lang in CJK_LANGS:
        return "第" + int_to_cjk(n, lang)
    if lang == "ko":
        return "제" + int_to_sino_ko(n)
    return _n2w(n, lang, to="ordinal")


def _spoken_percent(lang, value):
    num = _num_reading(lang, value)
    if lang == "zh":
        return "百分之" + num
    if lang == "ru":
        word = "процента" if "." in str(value) else _ru_plural(int(value), "процент",
                                                               "процента", "процентов")
        return f"{num} {word}"
    if lang == "ko":
        return f"{num} {PERCENT_WORD[lang]}"
    if lang == "ja":
        return num + PERCENT_WORD[lang]
    return f"{num} {PERCENT_WORD[lang]}"


def _spoken_time(lang, value):
    h, m = (int(x) for x in value)
    if lang == "en":
        h12 = h % 12 or 12
        mins = "" if m == 0 else (" oh " + _n2w(m, "en") if m < 10 else " " + _n2w(m, "en"))
        return f"{_n2w(h12, 'en')}{mins} {'AM' if h < 12 else 'PM'}"
    if lang == "de":
        return f"{'ein' if h == 1 else _n2w(h, 'de')} Uhr" + (f" {_n2w(m, 'de')}" if m else "")
    if lang == "es":
        out = f"{_n2w(h, 'es')} horas"
        if m:
            out += f" y {_es_apocope(_n2w(m, 'es'))} minuto{'s' if m != 1 else ''}"
        return out
    if lang == "fr":
        out = f"{_n2w(h, 'fr')} heure{'s' if h > 1 else ''}"
        return out + (f" {_n2w(m, 'fr')}" if m else "")
    if lang == "it":
        return _n2w(h, "it") + (f" e {_n2w(m, 'it')}" if m else "")
    if lang == "ru":
        out = f"{_n2w(h, 'ru')} {_ru_plural(h, 'час', 'часа', 'часов')}"
        if m:
            out += f" {_ru_feminine(_n2w(m, 'ru'))} {_ru_plural(m, 'минута', 'минуты', 'минут')}"
        return out
    if lang == "ko":
        return f"{int_to_sino_ko(h)} 시" + (f" {int_to_sino_ko(m)} 분" if m else "")
    if lang == "ja":
        return f"{int_to_cjk(h, 'ja')}時" + (f"{int_to_cjk(m, 'ja')}分" if m else "")
    return f"{int_to_cjk(h)}点" + (f"{int_to_cjk(m) if m >= 10 else '零' + int_to_cjk(m)}分"
                                   if m else "")


def _spoken_measure(lang, value):
    num, unit = str(value["value"]), value["unit"]
    words = UNIT_WORDS[lang][unit]
    reading = _num_reading(lang, num)
    if lang in ("ja", "zh"):
        return reading + words
    if lang == "ko":
        return f"{reading} {words}"
    if lang == "ru":
        form = words[1] if "." in num else _ru_plural(int(num), *words)
        return f"{reading} {form}"
    one = Decimal(num) == 1 if lang != "fr" else Decimal(num) < 2
    if lang == "es" and "." not in num:
        reading = _es_apocope(reading)
    if lang == "it" and num == "1":
        reading = "un"
    return f"{reading} {words[0] if one else words[1]}"


def spoken(lang, cls, value):
    """One canonical spoken reading of `value` (what a correct reading says)."""
    if cls == "digits":
        return _digit_words(lang, value)
    if cls == "characters":
        parts = []
        for c in value:
            if c in _LETTERS:
                parts.append(c.upper())
            elif lang in CJK_LANGS:
                parts.append(_digit_words(lang, c))
            elif lang == "ko":
                parts.append(_KO_DIGITS[int(c)])
            else:
                parts.append(_n2w(int(c), lang))
        return " ".join(parts)
    if cls == "telephone":
        return _spoken_phone(lang, value)
    if cls == "money":
        return _spoken_money(lang, value)
    if cls == "date":
        return _spoken_date(lang, value)
    if cls == "address":
        return _spoken_address(lang, value)
    if cls == "cardinal":
        return cardinal_words(lang, value)
    if cls == "ordinal":
        return _spoken_ordinal(lang, value)
    if cls == "decimal":
        return decimal_words(lang, value)
    if cls == "percent":
        return _spoken_percent(lang, value)
    if cls == "time":
        return _spoken_time(lang, value)
    if cls == "measure":
        return _spoken_measure(lang, value)
    raise ValueError(f"unknown nsw class {cls!r}")


# --- English grading -------------------------------------------------------------------
#: How an English item is graded on the written-form transcript (`characters`, and the
#: fallback for an item without a spoken-form transcript), per class. `norm_eval`:
#: `utils/norm_eval` on the item's norm fields (`en_norm_fields`), value right = every unit `correct` or
#: `wording`. `entity_match`: `utils.entity_match.matches(entity_form(cls, value),
#: hyp, cls)` -- norm_eval cannot grade these: the month of a date, the street of an
#: address and the letters of a code read the same written and spoken, so norm_eval
#: puts them in the carrier and a wrong one passed for 33-90% of 200 corrupted values.
#: `norm_eval+unit`: norm_eval for the number and the gold unit's mention
#: (`utils.nsw_value.unit_mentioned`) -- norm_eval grades a changed unit as
#: `wording` and reads "8.4 l" as `wording` of "liters"; entity_match cannot read a
#: spoken unit word. `utils.nsw_value.grade_en` applies this table.
EN_GRADER = {"digits": "norm_eval", "characters": "entity_match", "telephone": "norm_eval",
             "money": "norm_eval", "date": "entity_match", "address": "entity_match",
             "cardinal": "norm_eval", "ordinal": "norm_eval", "decimal": "norm_eval",
             "percent": "norm_eval", "time": "norm_eval", "measure": "norm_eval+unit"}


def entity_form(cls, value):
    """The entity string `utils.entity_match` grades an English value against."""
    return value if cls == "digits" else written_form("en", cls, value)


def en_norm_fields(carrier, cls, value, written=None, said=None):
    """The `utils/norm_eval` fields of an English item: `text` (carrier with the
    written value), `nsw`, `accepted_spoken`, `rejected_spoken`, `gold_spoken`.
    `written` / `said` replace `written_form` / `spoken` for a written form of its own
    (the ladder families, `scripts/prep/families/nsw_ladders.py`)."""
    written = written_form("en", cls, value) if written is None else written
    said = spoken("en", cls, value) if said is None else said
    gold = carrier.replace("{}", said)
    return {"text": carrier.replace("{}", written),
            "nsw": [{"written": written, "class": cls, "accepted": [said]}],
            "accepted_spoken": [gold], "rejected_spoken": [], "gold_spoken": gold}


# --- vocabulary a carrier may not use ---------------------------------------------------
_GENDER_VARIANTS = {"es": (("o", "a"), ("o", "os"), ("o", "as")),
                    "it": (("o", "a"), ("o", "i"), ("o", "e")),
                    "fr": (("ier", "ière"), ("ième", "ièmes"), ("ier", "iers"))}
#: Words that are 'one' and also an article or pronoun: the grader reads them as a
#: number only next to another number or a class word.
ARTICLE_ONE = {"fr": {"un", "une"}, "es": {"un", "una"}, "it": {"un", "una"},
               "de": {"ein", "eine", "einen", "einem", "einer", "eines"},
               "ru": {"одна", "одно", "одну", "одной"}}


@functools.lru_cache(maxsize=None)
def number_words(lang):
    """Words that read as a number in `lang` (casefolded): for space-delimited
    languages each word of the num2words cardinals 0-100, 1,000 and 10^6 and
    ordinals 1-31 (with the ordinals' gender/number variants and, ru, their
    genitive), kept where the grader (`utils.nsw_value.word_atoms`) reads it as a
    number -- so connectors (y, et, und) and article homographs of 'one'
    (`ARTICLE_ONE`) are not in it; the CJK numeral characters for zh/ja; sino and
    native Korean numerals for ko."""
    if lang in CJK_LANGS:
        return frozenset(CJK_NUMERALS)
    if lang == "ko":
        return frozenset(set(KO_SINO) | set(KO_NATIVE_UNITS) | set(KO_NATIVE_TENS) | {"첫", "첫째"})
    words = set()
    for i in list(range(101)) + [1000, 10 ** 6]:
        words.update(_n2w(i, lang).replace("-", " ").replace(",", " ").casefold().split())
    for i in range(1, 32):
        reading = _n2w(i, lang, to="ordinal")
        for w in reading.replace("-", " ").casefold().split():
            words.add(w)
            for a, b in _GENDER_VARIANTS.get(lang, ()):
                if w.endswith(a):
                    words.add(w[:-len(a)] + b)
        if lang == "ru":
            words.add(_ru_genitive_ordinal(reading).split()[-1].casefold())
    if lang == "en":
        return frozenset(words | {"zero", "oh", "hundred", "thousand", "million", "billion",
                                  "dozen", "double", "triple", "first", "second", "third"})
    from utils.nsw_value import fold, word_atoms
    out = set()
    for w in words:
        atoms = word_atoms(lang, fold(lang, w))
        if atoms and not (len(atoms) == 1 and (atoms[0].weak or atoms[0].kind == "c")):
            out.add(w)
    return frozenset(out)


assert all(len(v) == 20 and len(set(v)) == 20 for v in STREETS.values())
assert all(not any(a != b and a.casefold() in b.casefold() for b in v) for v in STREETS.values()
           for a in v)
