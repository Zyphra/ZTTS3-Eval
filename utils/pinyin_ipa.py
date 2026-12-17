"""Mandarin pinyin syllable (tone number) -> segmental IPA plus tone, for locating a syllable in speech.

Standard initial/final table (Duanmu 2007 style, broad): the IPA carries no tone, because the phone recognizer
(PhoneticXeus) has no tone symbols; the tone is returned separately. Accepts CPP / CC-CEDICT spellings (`lu:4`,
`nv3`, `lü4`) and tone 5 (neutral).

    >>> pinyin_to_ipa("zhang3")
    ('ʈʂaŋ', 3)
    >>> pinyin_to_ipa("lu:4")
    ('ly', 4)
"""
import re

INITIALS = {"zh": "ʈʂ", "ch": "ʈʂʰ", "sh": "ʂ", "b": "p", "p": "pʰ", "m": "m", "f": "f", "d": "t", "t": "tʰ",
            "n": "n", "l": "l", "g": "k", "k": "kʰ", "h": "x", "j": "tɕ", "q": "tɕʰ", "x": "ɕ", "r": "ʐ",
            "z": "ts", "c": "tsʰ", "s": "s"}
FINALS = {"a": "a", "o": "o", "e": "ɤ", "ê": "ɛ", "ai": "ai", "ei": "ei", "ao": "au", "ou": "ou", "an": "an",
          "en": "ən", "ang": "aŋ", "eng": "əŋ", "ong": "ʊŋ", "er": "aɚ", "i": "i", "ia": "ja", "ie": "je",
          "iao": "jau", "iu": "jou", "iou": "jou", "ian": "jɛn", "in": "in", "iang": "jaŋ", "ing": "iŋ",
          "iong": "jʊŋ", "u": "u", "ua": "wa", "uo": "wo", "uai": "wai", "ui": "wei", "uei": "wei", "uan": "wan",
          "un": "wən", "uen": "wən", "uang": "waŋ", "ueng": "wəŋ", "ü": "y", "üe": "ɥe", "üan": "ɥɛn", "ün": "yn"}
# y- / w- spellings of zero-initial syllables
ZERO = {"yi": "i", "ya": "ja", "ye": "je", "yao": "jau", "you": "jou", "yan": "jɛn", "yin": "in", "yang": "jaŋ",
        "ying": "iŋ", "yong": "jʊŋ", "yu": "y", "yue": "ɥe", "yuan": "ɥɛn", "yun": "yn", "wu": "u", "wa": "wa",
        "wo": "wo", "wai": "wai", "wei": "wei", "wan": "wan", "wen": "wən", "wang": "waŋ", "weng": "wəŋ", "yo": "jo"}


def pinyin_to_ipa(syl: str) -> tuple[str, int]:
    """One pinyin syllable with a tone number -> (IPA without tone, tone 1-5)."""
    m = re.fullmatch(r"([a-zü:v]+?)([1-5])?", syl.strip().lower())
    if not m:
        raise ValueError(f"not a pinyin syllable: {syl!r}")
    s, tone = m.group(1).replace("u:", "ü").replace("v", "ü"), int(m.group(2) or 5)
    if s in ZERO:
        return ZERO[s], tone
    if s in ("m", "n", "ng", "hm", "hng"):                       # syllabic nasals (嗯, 呣)
        return {"m": "m̩", "n": "n̩", "ng": "ŋ̍", "hm": "hm̩", "hng": "hŋ̍"}[s], tone
    for k in sorted(INITIALS, key=len, reverse=True):
        if s.startswith(k):
            ini, fin = k, s[len(k):]
            break
    else:
        ini, fin = "", s
    if ini in ("j", "q", "x") and fin.startswith("u"):             # ju = jü
        fin = "ü" + fin[1:]
    if fin == "i" and ini in ("z", "c", "s"):
        return INITIALS[ini] + "ɹ̩", tone
    if fin == "i" and ini in ("zh", "ch", "sh", "r"):
        return INITIALS[ini] + "ɻ̩", tone
    if fin not in FINALS:
        raise ValueError(f"unknown final {fin!r} in {syl!r}")
    return INITIALS.get(ini, "") + FINALS[fin], tone
