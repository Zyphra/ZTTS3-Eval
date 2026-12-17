#!/usr/bin/env python3
"""Mine the `pronunciation` quanta asset `assets/quanta/pron_en.jsonl` (read by `scripts/prep/quanta/pronunciation.py`).

`mine` and `supplement` are deterministic; the screen is an LLM pass whose inputs (`screen_prompt`,
`SCREEN_SYSTEM`) are defined here and whose verdicts are kept in every asset row (`screen`); `assemble` merges:

  mine        candidates per quantum -> JSONL. Orthographic quanta: misaki `us_gold` words (then `us_silver` words
              gold lacks; one spelling per lowercase form) whose spelling matches the rule and whose reading has the
              rule's phone at the aligned position (`rule_hits`); the foil substitutes the rule-violating phone(s)
              there. Readings: misaki -> bank IPA (`phones_of`: flap -> t/d by spelling, ᵊ -> ə, ᵻ -> ɪ, əɹ -> ə˞,
              ɜɹ -> ɜ˞), the stress nucleus from misaki's primary stress (0 for unstressed one-syllable entries).
              Band from the corpus_10pct `count_sub10` (common >= 1000, mid 50-999, rare 2-49; the count itself, a
              training-data statistic, stays out of the asset); per band one word per
              inflection family, at most `SITE_CAP` words per rule-site spelling, a seeded order (round-robin over
              the rule's sub-rules) and the first `SCREEN_PER_BAND` go to the screen. Excluded: `IRREGULAR_BANK`,
              `IRREGULAR_VARIANTS`, `assets/irregular/hard_bank_en.jsonl`, 'cello' and their inflections.
              `pron.derivational_stress`: misaki pairs base -> derived (-ity, -ic, -ical, -ian, -ial, -ious,
              -graphy / -cracy style -y) whose primary stress moves; the foil is the derived word with the base's
              reading and stress (base phones up to its last consonant + the derived word's phones from the aligned
              consonant on). Its readings carry their own primary stress mark (`stress_nucleus` None), since the two
              readings stress different vowels.
  supplement  loanword / name quanta whose rule the lexicons barely cover also took LLM-proposed words
              (`SUPPLEMENT_REQUESTS` via `SUPPLEMENT_PROMPT`; `--raw` = the replies, quantum -> [{word, ipa,
              stress}]): words the lexicons lack whose proposed reading matches the same `rule_hits`, `source: llm`.
  screen      (LLM, outside this script) every mined and supplemented candidate in batches of `SCREEN_BATCH`; the
              reply is a JSON array of verdicts (`established`, `origin`, `correct_ok`, `foil_natural`,
              `foil_accepted`, `variants`, `note`), one JSON line per candidate with `quantum`, `word`, `model`.
  assemble    candidates + verdicts -> the asset: one row per screened candidate with `screen`, its accepted
              `variants` (normalized to the bank inventory, others dropped) and `status` (`kept`, or why not: the
              screen, the origin `ORIGINS` requires, a variant equal to or not audibly apart from the foil, the word
              already kept by an earlier quantum of `QUANTA_ORDER`), plus the WHD rows of the two homograph quanta:
              items of `data/homograph_clean/en/provenance.json` (not excluded, not pair-dissolved, the homograph
              once in the sentence, readings audibly apart; WHD IPA with its stress marks, length marks dropped):
              `pron.pos_stress` = noun/adjective vs verb pairs whose primary stress moves,
              `pron.semantic_homograph` = the meaning-based pairs in `SEMANTIC_HOMOGRAPHS`.

    .venv/bin/python scripts/prep/mine_quanta_pron.py mine --out /tmp/pron_cand.jsonl
    .venv/bin/python scripts/prep/mine_quanta_pron.py supplement --raw /tmp/pron_supp_raw.json \\
        --out /tmp/pron_extra.jsonl
    .venv/bin/python scripts/prep/mine_quanta_pron.py assemble --cand /tmp/pron_cand.jsonl \\
        --extra /tmp/pron_extra.jsonl --verdicts /tmp/pron_verdicts.jsonl
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.prep.suite_family_items import IRREGULAR_BANK, IRREGULAR_VARIANTS, irregular_hard_bank  # noqa: E402
from utils.kokoro_pairs import stressed_nucleus  # noqa: E402
from utils.pron import IpaTokenizer, load_vocab, normalize_ipa  # noqa: E402

MISAKI_DATA = Path(os.environ.get("MISAKI_DATA", ""))
COUNTS_TSV = Path(os.environ.get("ZTTS3_EN_COUNTS_TSV", ""))
WHD_PROVENANCE = REPO / "data" / "homograph_clean" / "en" / "provenance.json"
ASSET = REPO / "assets" / "quanta" / "pron_en.jsonl"
SEED = 20261211
SCREEN_PER_BAND = 48
SCREEN_BATCH = 60
SITE_CAP = 2

RULE_QUANTA = ("pron.greek_ch", "pron.silent_onset", "pron.french_final", "pron.italian", "pron.spanish",
               "pron.pinyin", "pron.german", "pron.ough", "pron.derivational_stress")
WHD_QUANTA = ("pron.pos_stress", "pron.semantic_homograph")
#: a word screened into several quanta is kept in the first one here (most specific rule first)
QUANTA_ORDER = ("pron.pos_stress", "pron.semantic_homograph", "pron.pinyin", "pron.silent_onset", "pron.ough",
                "pron.italian", "pron.spanish", "pron.german", "pron.french_final", "pron.greek_ch",
                "pron.derivational_stress")
#: screen `origin` values a quantum accepts (None: any)
ORIGINS: dict[str, set[str] | None] = {
    "pron.greek_ch": {"greek", "latin", "hebrew"}, "pron.silent_onset": None, "pron.french_final": {"french"},
    "pron.italian": {"italian"}, "pron.spanish": {"spanish"}, "pron.pinyin": {"chinese"},
    "pron.german": {"german", "yiddish"}, "pron.ough": None, "pron.derivational_stress": None,
}
RULE_TEXT = {
    "pron.greek_ch": "Greek-derived 'ch' is read /k/ (chorus, chimera); the foil reads it /t͡ʃ/ as in 'church'.",
    "pron.silent_onset": "the first letter of initial kn/gn/pn/ps/pt is silent (knight, gnome, psalm); the foil "
                         "pronounces it.",
    "pron.french_final": "French loanwords/names keep French readings: silent final consonants and French endings "
                         "(-et /eɪ/, -ot /oʊ/, -ois /wɑ/, -ier /jeɪ/, -eaux /oʊ/); the foil gives the English "
                         "reading that pronounces the final consonant.",
    "pron.italian": "Italian spelling: c before e/i = /t͡ʃ/, cc before e/i = /t͡ʃ/, gn = /nj/, gli = /lj/, z/zz = "
                    "/ts/ or /dz/, sc before e/i = /ʃ/; the foil reads the letters the English way.",
    "pron.spanish": "Spanish spelling: j (and x in some names) = /h/, ll = /j/, initial h silent, qu = /k/; the "
                    "foil reads the letters the English way.",
    "pron.pinyin": "Hanyu pinyin: q = /t͡ʃ/, x = /ʃ/, zh = /d͡ʒ/, c = /ts/; the foil reads the letter the English "
                   "way (q -> /k/, x -> /z/, zh -> /z/, c -> /k/ or /s/).",
    "pron.german": "German spelling: w = /v/, z = /ts/, sch = /ʃ/, ei = /aɪ/, v = /f/, j = /j/, initial h "
                   "pronounced; the foil reads the letters the English way.",
    "pron.ough": "-ough has several readings (though /oʊ/, through /u/, bough /aʊ/, cough /ɔf/, rough /ʌf/, "
                 "thought /ɔ/, thorough /oʊ/); the foil reads it with another -ough value.",
    "pron.derivational_stress": "a derived word moves the base word's stress (photograph -> photography, "
                                "democrat -> democracy); the foil reads the derived word with the base word's "
                                "stress and vowels.",
}

TOK = IpaTokenizer(load_vocab())


def ipa_phones(ipa: str) -> list[str]:
    """The scorer's phones of `ipa`; ValueError when the tokenizer would skip a character."""
    out = [TOK.inv[i] for i in TOK(ipa)]
    if "".join(out) != normalize_ipa(ipa):
        raise ValueError(f"/{ipa}/ has characters outside the recognizer vocabulary")
    return out


INVENTORY = {p for _w, c, f, _ in IRREGULAR_BANK for s in (c, f) for p in ipa_phones(s)} | {"ð"}
VOWELS = {"eɪ", "aɪ", "oʊ", "aʊ", "ɔɪ", "a", "e", "i", "o", "u", "æ", "ɑ", "ɔ", "ə", "ə˞", "ɛ", "ɜ˞", "ɪ", "ʊ", "ʌ"}
REDUCED = {"ə", "ɪ"}
_MISAKI = {"A": "eɪ", "I": "aɪ", "O": "oʊ", "W": "aʊ", "Y": "ɔɪ", "ʤ": "d͡ʒ", "ʧ": "t͡ʃ", "ᵊ": "ə", "ᵻ": "ɪ"}
_IPA_FIX = (("ː", ""), ("ʤ", "d͡ʒ"), ("ʧ", "t͡ʃ"), ("dʒ", "d͡ʒ"), ("tʃ", "t͡ʃ"), ("d͡d͡ʒ", "d͡ʒ"), ("t͡t͡ʃ", "t͡ʃ"),
            ("ɚ", "ə˞"), ("ɝ", "ɜ˞"), ("ɜɹ", "ɜ˞"), ("əɹ", "ə˞"), ("ɾ", "t"), ("g", "ɡ"), ("r", "ɹ"), ("ɫ", "l"),
            ("ɐ", "ə"), ("ᵊ", "ə"), ("ɨ", "ɪ"), ("ᵻ", "ɪ"), ("ɒ", "ɑ"), ("'", "ˈ"))


def in_inventory(ipa: str) -> bool:
    try:
        return set(ipa_phones(ipa)) <= INVENTORY
    except ValueError:
        return False


def clean_ipa(ipa: str, keep_stress: bool = False) -> str | None:
    """Free IPA (LLM variants, WHD) -> the bank inventory, or None when it does not fit."""
    s = ipa.strip().strip("/[]")
    for a, b in _IPA_FIX:
        s = s.replace(a, b)
    s = s.replace("ə˞˞", "ə˞").replace(".", "").replace(" ", "")
    if not keep_stress:
        s = s.replace("ˈ", "").replace("ˌ", "")
    return s if s and in_inventory(s) else None


def phones_of(ps: str, word: str) -> list[str] | None:
    """misaki phonemes -> bank phone list (diphthongs / affricates / r-coloured vowels as one unit); a flap becomes
    t or d by the spelling (None when the word has both); None outside the inventory."""
    out: list[str] = []
    lw = word.lower()
    for ch in ps:
        if ch in "ˈˌ":
            continue
        if ch == "ɾ":
            if ("t" in lw) == ("d" in lw):
                return None
            out.append("t" if "t" in lw else "d")
            continue
        p = _MISAKI.get(ch, ch)
        if p == "ɹ" and out and out[-1] in ("ə", "ɜ"):
            out[-1] += "˞"
            continue
        out.append(p)
    return out if out and in_inventory("".join(out)) else None


def stressed(phones: list[str], nucleus: int) -> str:
    """IPA string with a primary stress mark before vowel `nucleus`."""
    out, n = [], 0
    for p in phones:
        if p in VOWELS:
            if n == nucleus:
                out.append("ˈ")
            n += 1
        out.append(p)
    return "".join(out)


_UNITS = sorted(VOWELS | INVENTORY | {"ˈ"}, key=len, reverse=True)


def split_units(ipa: str) -> list[str] | None:
    """Bank IPA -> phone units (diphthongs, affricates, r-coloured vowels and ˈ as one unit); None if unparsable."""
    out, i = [], 0
    while i < len(ipa):
        u = next((u for u in _UNITS if ipa.startswith(u, i)), None)
        if u is None:
            return None
        out.append(u)
        i += len(u)
    return out


def audible(a: list[str], b: list[str]) -> bool:
    """Phone lists differ somewhere in a consonant or a full (non-reduced) vowel, not only ə/ɪ."""
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return any(op != "equal" and any(x not in REDUCED for x in a[i1:i2] + b[j1:j2])
               for op, i1, i2, j1, j2 in sm.get_opcodes())


def band_of(count: int) -> str | None:
    return "common" if count >= 1000 else "mid" if count >= 50 else "rare" if count >= 2 else None


# ----------------------------------------------------------------------------- lexicon
def excluded_words() -> set[str]:
    return ({w.lower() for w, *_ in IRREGULAR_BANK} | {w.lower() for w in IRREGULAR_VARIANTS}
            | {r["word"].lower() for r in irregular_hard_bank()} | {"cello"})


def load_lexicon() -> dict[str, tuple[str, str]]:
    """word -> (misaki phonemes, source), one spelling per lowercase form: a us_gold entry over a us_silver one,
    then the lowercase spelling over a capitalized one (DEFAULT reading of POS dicts)."""
    best: dict[str, tuple[str, str, str]] = {}
    for name in ("us_gold", "us_silver"):
        src = f"misaki_{name[3:]}"
        for w, v in json.loads((MISAKI_DATA / f"{name}.json").read_text(encoding="utf-8")).items():
            ps = (v.get("DEFAULT") or next(iter(v.values()))) if isinstance(v, dict) else v
            cur = best.get(w.lower())
            if ps and (cur is None or (cur[2] == src and w == w.lower() != cur[0])):
                best[w.lower()] = (w, ps, src)
    return {w: (ps, src) for w, ps, src in best.values()}


def load_counts(words) -> dict[str, int]:
    want = {w.lower() for w in words}
    out = {}
    with open(COUNTS_TSV, encoding="utf-8") as fh:
        for ln in fh:
            tok, c, _ = ln.rstrip("\n").split("\t")
            if tok in want:
                out[tok] = int(c)
    return out


# ----------------------------------------------------------------------------- orthographic rules
VOWEL_LETTERS = set("aeiouy")
ONSET = {"kn": ("n", "k"), "gn": ("n", "ɡ"), "pn": ("n", "p"), "ps": ("s", "p"), "pt": ("t", "p")}
FINAL_CONS = {"t": ["t"], "s": ["s"], "x": ["k", "s"], "z": ["z"], "d": ["d"], "p": ["p"]}
OUGH_FOIL = {("oʊ",): ["u"], ("u",): ["oʊ"], ("ɔ",): ["aʊ"], ("ʌ", "f"): ["aʊ"], ("ɔ", "f"): ["ʌ", "f"],
             ("ʌ", "p"): ["ʌ", "f"], ("ə",): ["u"], ("ɑ", "f"): ["ʌ", "f"]}


def _once(p: list[str], pat: list[str], rep: list[str]) -> list[str] | None:
    hits = [i for i in range(len(p) - len(pat) + 1) if p[i:i + len(pat)] == pat]
    if len(hits) != 1:
        return None
    i = hits[0]
    return p[:i] + rep + p[i + len(pat):]


def _k_sources(s: str) -> int:
    """/k/ phones the letters of `s` (no 'ch') predict."""
    n, i = 0, 0
    while i < len(s):
        c, nx = s[i], s[i + 1:i + 2]
        if c == "c":
            if nx in ("k", "c"):
                n, i = n + 1, i + 2
                continue
            n += nx not in ("e", "i", "y")
        elif c == "q" or (c == "k" and not (i == 0 and nx == "n")) or (c == "x" and i > 0):
            n += 1
        i += 1
    return n


def rule_hits(w: str, p: list[str], lower_lex: dict[str, list[str]]):
    """(quantum, sub-rule, foil phones, rule-site key) for every rule `w` (reading `p`) matches."""
    lw = w.lower()
    out = []

    def hit(q, rule, foil, site):
        if foil and foil != p:
            out.append((q, rule, foil, site))

    # greek ch = k: one 'ch' before a vowel (not tch / sch), /k/ count matches the spelling, the ch's /k/ -> t͡ʃ
    if lw.count("ch") == 1 and "tch" not in lw and "t͡ʃ" not in p and "ʃ" not in p:
        i = lw.index("ch")
        if lw[i + 2:i + 3] in VOWEL_LETTERS and lw[i - 1:i] != "s":
            pre = _k_sources(lw[:i].removesuffix("c"))     # cch (Pinocchio) is one /k/
            ks = [j for j, x in enumerate(p) if x == "k"]
            if len(ks) == pre + 1 + _k_sources(lw[i + 2:]):
                j = ks[pre]
                hit("pron.greek_ch", "ch", p[:j] + ["t͡ʃ"] + p[j + 1:], lw[i:i + 5])
                if lw[i + 2] in "ei" and lw[-1] in "aeio":                       # zucchini, Chianti
                    hit("pron.italian", "ch", p[:j] + ["t͡ʃ"] + p[j + 1:], lw[i:i + 5])
    # silent onset: word-initial, or after a prefix when the rest is itself such a word
    o = lw[:2]
    if o in ONSET and p[0] == ONSET[o][0]:
        hit("pron.silent_onset", o, [ONSET[o][1]] + p, lw[:6])
    for o, (keep, silent) in ONSET.items():
        i = lw.find(o, 1)
        tail = lower_lex.get(lw[i:]) if i > 0 else None
        if tail and lw[i:] != lw and tail[0] == keep and p[-len(tail):] == tail:
            k = len(p) - len(tail)
            if p[k - 1:k] != [silent]:
                hit("pron.silent_onset", o, p[:k] + [silent] + p[k:], lw[i:i + 6])
    # french final: silent final consonant / French ending
    if lw.endswith("ier") and p[-2:] in (["j", "eɪ"], ["i", "eɪ"]):
        hit("pron.french_final", "ier", p[:-2] + ["i", "ə˞"], lw[-6:])
    elif lw.endswith("er") and p[-1] == "eɪ":
        hit("pron.french_final", "er", p[:-1] + ["ə˞"], lw[-6:])
    elif lw[-1] in FINAL_CONS and p[-1] in VOWELS and p[-1] != "ə":
        if lw.endswith("et") and p[-1] == "eɪ":
            hit("pron.french_final", "et", p[:-1] + ["ɪ", "t"], lw[-6:])
        elif lw.endswith("ot") and p[-1] == "oʊ":
            hit("pron.french_final", "ot", p[:-1] + ["ɑ", "t"], lw[-6:])
        elif lw.endswith("ois") and p[-2:] == ["w", "ɑ"]:
            hit("pron.french_final", "ois", p[:-2] + ["ɔɪ", "z"], lw[-6:])
        elif lw.endswith("ez") and p[-1] == "eɪ":
            hit("pron.french_final", "ez", p[:-1] + ["ɛ", "z"], lw[-6:])
        elif lw.endswith("is") and p[-1] == "i":
            hit("pron.french_final", "is", p[:-1] + ["ɪ", "s"], lw[-6:])
        elif lw.endswith("ps"):
            hit("pron.french_final", "ps", p + ["p", "s"], lw[-6:])
        else:
            hit("pron.french_final", lw[-1], p + FINAL_CONS[lw[-1]], lw[-6:])
    # italian
    if "ch" not in lw and "tu" not in lw and "cz" not in lw and p.count("t͡ʃ") == 1:
        m = re.findall(r"(?<![sc])c[ei]|cc[ei]", lw)
        if len(m) == 1 and len(re.findall(r"c[eiy]", lw)) == 1:
            hit("pron.italian", "c_ei", _once(p, ["t͡ʃ"], ["k", "s"] if m[0].startswith("cc") else ["s"]),
                lw[lw.index(m[0]):][:5])
    if "gn" in lw and not lw.startswith("gn") and lw.count("g") == 1:
        hit("pron.italian", "gn", _once(p, ["n", "j"], ["ɡ", "n"]), lw[lw.index("gn"):][:5])
    if "gli" in lw and lw.count("g") == 1:
        hit("pron.italian", "gli", _once(p, ["l", "j"], ["ɡ", "l"]), lw[lw.index("gli"):][:5])
    if len(re.findall(r"z+", lw)) == 1 and not re.search(r"[td]z|ts|ds|x", lw) and "z" not in p:
        f = _once(p, ["t", "s"], ["z"]) or _once(p, ["d", "z"], ["z"])
        site = lw[max(0, lw.index("z") - 2):][:5]
        hit("pron.italian", "z", f, site)
        hit("pron.german", "z", f, site)
    if re.search(r"sc[ei]", lw) and not re.search(r"sh|ti|ci|ss|ch|si|su", lw) and p.count("ʃ") == 1:
        hit("pron.italian", "sc_ei", _once(p, ["ʃ"], ["s"]), lw[lw.index("sc"):][:5])
    # spanish
    if lw.count("j") == 1 and "h" not in lw and p.count("h") == 1 and "d͡ʒ" not in p:
        hit("pron.spanish", "j", _once(p, ["h"], ["d͡ʒ"]), lw[lw.index("j"):][:5])
    if lw.count("x") == 1 and "h" not in lw and "j" not in lw and p.count("h") == 1:
        hit("pron.spanish", "x", _once(p, ["h"], ["k", "s"]), lw[lw.index("x"):][:5])
    if lw.count("ll") == 1 and lw.count("l") == 2 and "l" not in p and p.count("j") == 1 and "y" not in lw:
        hit("pron.spanish", "ll", _once(p, ["j"], ["l"]), lw[lw.index("ll"):][:5])
    if lw.startswith("h") and p[0] in VOWELS:
        hit("pron.spanish", "h", ["h"] + p, lw[:5])
    if re.search(r"qu[ei]", lw) and lw.count("q") == 1 and p.count("k") == 1 and "w" not in p:
        i = p.index("k")
        hit("pron.spanish", "qu", p[:i + 1] + ["w"] + p[i + 1:], lw[lw.index("qu"):][:5])
    if lw.startswith("j") and p[0] == "j":
        hit("pron.german", "j", ["d͡ʒ"] + p[1:], lw[:5])
    # german
    if lw.count("w") == 1 and "v" not in lw and p.count("v") == 1 and "w" not in p:
        hit("pron.german", "w", _once(p, ["v"], ["w"]), lw[lw.index("w"):][:5])
    if (lw.count("sch") == 1 and not re.search(r"sh|ti|ci|ss|si|su|ch", lw.replace("sch", "", 1))
            and p.count("ʃ") == 1 and lw[lw.index("sch") + 3:][:1] in tuple("aeiouywr")):   # not schm-/schn-/-sch
        hit("pron.german", "sch", _once(p, ["ʃ"], ["s", "k"]), lw[lw.index("sch"):][:6])
    n_ei = lw.count("ei")
    if n_ei and lw.count("i") == n_ei and "y" not in lw and p.count("aɪ") == n_ei:      # Einstein: every ei
        hit("pron.german", "ei", ["i" if x == "aɪ" else x for x in p], lw[max(0, lw.index("ei") - 1):][:5])
    if lw.count("v") == 1 and not re.search(r"f|ph|gh", lw) and p.count("f") == 1 and "v" not in p:
        hit("pron.german", "v", _once(p, ["f"], ["v"]), lw[lw.index("v"):][:5])
    # pinyin initials
    if lw.startswith("q") and p[0] == "t͡ʃ":
        hit("pron.pinyin", "q", ["k"] + p[1:], lw[:4])
    if lw.startswith("x") and p[0] == "ʃ":
        hit("pron.pinyin", "x", ["z"] + p[1:], lw[:4])
    if lw.startswith("zh") and p[0] in ("d͡ʒ", "ʒ"):
        hit("pron.pinyin", "zh", ["z"] + p[1:], lw[:4])
    if lw.startswith("c") and p[:2] == ["t", "s"]:
        hit("pron.pinyin", "c", (["s"] if lw[1:2] in ("e", "i") else ["k"]) + p[2:], lw[:4])
    # ough: the vowel counted from both ends must agree
    if lw.count("ough") == 1:
        i = lw.index("ough")
        vi = [j for j, x in enumerate(p) if x in VOWELS]
        front = len(re.findall(r"[aeiouy]+", lw[:i]))
        back = len(re.findall(r"[aeiouy]+", lw[i + 4:]))
        if front < len(vi) and back < len(vi) and vi[front] == vi[-1 - back]:
            j = vi[front]
            nxt = p[j + 1] if j + 1 < len(p) else None
            val = [p[j]] + ([nxt] if nxt in ("f", "p") and lw[i + 4:i + 5] not in ("f", "p") else [])
            fo = (["ɔ"] if nxt == "t" else ["ʌ", "f"]) if val == ["aʊ"] else OUGH_FOIL.get(tuple(val))
            if fo:
                hit("pron.ough", "+".join(val), p[:j] + fo + p[j + len(val):], lw[:i + 6])
    return out


INFL = ("s", "es", "ed", "d", "ing", "er", "ers", "est", "ly", "ness")


def inflection_base(lw: str, pool: set[str]) -> str | None:
    """The word of `pool` that `lw` inflects (knives <- knife is not caught; s/ed/ing/er/ly/ness are)."""
    for suf in INFL:
        if lw.endswith(suf) and len(lw) - len(suf) >= 3:
            b = lw[:-len(suf)]
            for c in (b, b + "e", b[:-1] if len(b) > 3 and b[-1] == b[-2] else None,
                      b[:-1] + "y" if b.endswith("i") else None):
                if c and c != lw and c in pool:
                    return c
    return None


def usable(w: str, excluded: set[str]) -> bool:
    """Plain alphabetic word, not an acronym, not excluded."""
    return 3 <= len(w) and w.isalpha() and w.isascii() and not w.isupper() and w.lower() not in excluded


def mine_orthographic(lex, counts, excluded) -> list[dict]:
    """Rule candidates of the eight orthographic quanta, deduplicated and ordered for the screen."""
    phon = {}
    for w, (ps, src) in lex.items():
        if usable(w, excluded):
            p = phones_of(ps, w)
            if p:
                phon[w] = (ps, p, src)
    lower_lex = {w: v[1] for w, v in phon.items() if w == w.lower()}
    raw = defaultdict(list)
    for w in sorted(phon):
        ps, p, src = phon[w]
        seen = set()
        for q, rule, foil, site in rule_hits(w, p, lower_lex):
            c = counts.get(w.lower(), 0)
            b = band_of(c)
            if b and q not in seen:                  # one sub-rule per word and quantum (its first)
                seen.add(q)
                raw[q].append({"quantum": q, "word": w, "rule": rule, "phones": p, "foil": foil, "ps": ps,
                               "count_sub10": c, "band": b, "source": src, "site": site})
    out = []
    for q in RULE_QUANTA[:-1]:
        for b in ("common", "mid", "rare"):
            rows = [r for r in raw[q] if r["band"] == b]
            pool = {r["word"].lower() for r in rows} | excluded
            per_site, kept = Counter(), []
            for r in sorted(rows, key=lambda r: (-r["count_sub10"], r["word"])):
                lw = r["word"].lower()
                if inflection_base(lw, pool) or per_site[r["site"]] >= SITE_CAP:
                    continue
                per_site[r["site"]] += 1
                kept.append(r)
            out += _screen_order(kept, f"{SEED}:{q}:{b}")
    return out


def _screen_order(rows: list[dict], seed: str) -> list[dict]:
    """Seeded shuffle, round-robin over sub-rules, the first `SCREEN_PER_BAND`."""
    by_rule = defaultdict(list)
    for r in rows:
        by_rule[r["rule"]].append(r)
    rng = random.Random(seed)
    for rule in sorted(by_rule):
        rng.shuffle(by_rule[rule])
    order, i = [], 0
    while len(order) < len(rows):
        for rule in sorted(by_rule):
            if i < len(by_rule[rule]):
                order.append(by_rule[rule][i])
        i += 1
    return order[:SCREEN_PER_BAND]


DERIV_SUFFIXES = ("ity", "ical", "ic", "ian", "ial", "ious", "y")
_DERIV_Y = re.compile(r"(graph|crac|nom|log|scop|path|phon|gam|mach|lith|metr)y$")
SOFTENING = {("t", "s"), ("t", "ʃ"), ("k", "s"), ("d", "ʒ"), ("d", "d͡ʒ"), ("ɡ", "d͡ʒ"), ("t", "t͡ʃ"), ("s", "ʃ"),
             ("z", "ʒ"), ("k", "ʃ")}


def mine_derivational(lex, counts, excluded) -> list[dict]:
    """Base -> derived pairs whose primary stress moves; foil = base reading up to its last consonant + derived tail."""
    words = {}
    for w, (ps, src) in lex.items():
        if w == w.lower() and usable(w, excluded):
            p = phones_of(ps, w)
            if p:
                words[w] = (ps, p, src)
    rows = []
    for d in sorted(words):
        suf = next((s for s in DERIV_SUFFIXES if d.endswith(s)), None)
        if len(d) < 6 or not suf or (suf == "y" and not _DERIV_Y.search(d)):
            continue
        psd, pd, src = words[d]
        stem = d[:-len(suf)]
        bases = [stem, stem + "e", stem + "y", stem + "t", stem + "te"]
        if stem.endswith("c"):
            bases.append(stem[:-1] + "t")           # democracy <- democrat
        if stem.endswith("il"):
            bases.append(stem[:-2] + "le")          # possibility <- possible
        for base in bases:
            if base == d or base not in words or counts.get(base, 0) < 50:
                continue
            psb, pb, _ = words[base]
            sb, sd = stressed_nucleus(psb), stressed_nucleus(psd)
            if pb[-1] in VOWELS or sb is None or sd is None or sb == sd:
                continue
            cb = [x for x in pb if x not in VOWELS]
            cdi = [j for j, x in enumerate(pd) if x not in VOWELS]
            if len(cdi) < len(cb):
                continue
            cd = [pd[j] for j in cdi[:len(cb)]]
            if cd[:-1] != cb[:-1] or not (cd[-1] == cb[-1] or (cb[-1], cd[-1]) in SOFTENING):
                continue
            foil = pb[:-1] + pd[cdi[len(cb) - 1]:]
            c = counts.get(d, 0)
            if foil == pd or not audible(pd, foil) or not band_of(c):
                continue
            rows.append({"quantum": "pron.derivational_stress", "word": d, "rule": suf, "base": base,
                         "phones": pd, "foil": foil, "ps": psd, "base_nucleus": sb, "count_sub10": c,
                         "band": band_of(c), "source": src, "site": base})
            break
    out = []
    for b in ("common", "mid", "rare"):
        out += _screen_order([r for r in rows if r["band"] == b], f"{SEED}:pron.derivational_stress:{b}")
    return out


def candidate_row(r: dict) -> dict:
    """The asset fields of a mined candidate (before the screen)."""
    nuc = stressed_nucleus(r["ps"])
    row = {"quantum": r["quantum"], "word": r["word"], "rule": r["rule"], "band": r["band"],
           "count_sub10": r["count_sub10"], "source": r["source"], "misaki": r["ps"]}
    if r["quantum"] == "pron.derivational_stress":
        row.update(base=r["base"], correct_ipa=stressed(r["phones"], nuc),
                   foil_ipa=stressed(r["foil"], r["base_nucleus"]), stress_nucleus=None)
    else:
        row.update(correct_ipa="".join(r["phones"]), foil_ipa="".join(r["foil"]),
                   stress_nucleus=0 if nuc is None else nuc)     # unstressed one-syllable entries (through)
    return row


# ----------------------------------------------------------------------------- WHD homographs
#: WHD homographs whose readings belong to different meanings (lexemes), not a part-of-speech conversion
SEMANTIC_HOMOGRAPHS = ("aged", "august", "bass", "bow", "celtic", "dove", "invalid", "jesus", "lead", "mate",
                       "minute", "mobile", "nestle", "pasty", "polish", "ravel", "reading", "rodeo", "sake", "sow",
                       "tear", "wind", "winds", "wound")
#: WHD homographs left out: one reading is a slur
WHD_SKIP = ("retard",)


def whd_ipa(ipa: str) -> str:
    out = clean_ipa(ipa, keep_stress=True)
    if out is None:
        raise ValueError(f"WHD reading /{ipa}/ outside the inventory")
    return out


def _primary(ipa: str) -> int | None:
    """Vowel index of the primary stress in stressed bank IPA."""
    n = 0
    for p in split_units(ipa.replace("ˌ", "")) or []:
        if p == "ˈ":
            return n
        n += p in VOWELS
    return None


def mine_whd() -> list[dict]:
    """WHD sentences of the stress-shift noun/verb pairs and of the meaning-based homographs."""
    items = json.loads(WHD_PROVENANCE.read_text(encoding="utf-8"))["items"]
    skip = excluded_words() | set(WHD_SKIP)
    readings = defaultdict(dict)
    for it in items:
        readings[it["homograph"]][it["wordid"]] = whd_ipa(it["pron_ipa"])
    rows = []
    for it in items:
        if it.get("excluded") or it.get("pair_dissolved"):
            continue
        w, wid = it["homograph"], it["wordid"]
        if len(readings[w]) != 2 or w in skip:
            continue
        other = next(k for k in readings[w] if k != wid)
        cor, foil = readings[w][wid], readings[w][other]
        a, b = it["span"]
        word = it["text"][a:b]
        if word.lower() != w or it["text"].lower().count(w) != 1:
            continue
        if not audible(ipa_phones(cor), ipa_phones(foil)):
            continue
        verbs = [k.endswith("_vrb") for k in (wid, other)]
        if w in SEMANTIC_HOMOGRAPHS:
            q = "pron.semantic_homograph"
        elif any(verbs) and not all(verbs) and _primary(cor) != _primary(foil):
            q = "pron.pos_stress"
        else:
            continue
        rows.append({"quantum": q, "word": word, "homograph": w, "uid": it["uttid"], "text": it["text"],
                     "span": [a, b], "wordid": wid, "foil_wordid": other, "correct_ipa": cor, "foil_ipa": foil,
                     "stress_nucleus": None, "homograph_type": it["homograph_type"], "source": "whd",
                     "status": "kept"})
    return rows


# ----------------------------------------------------------------------------- screen
SCREEN_SYSTEM = (
    "You are an expert in American English pronunciation, lexicography and loanword phonology. You judge "
    "candidate items for a pronunciation test. IPA uses only these symbols: a b d d͡ʒ e f h i j k l m n o p s t "
    "t͡ʃ u v w z æ ŋ ɑ ɔ ə ə˞ ɛ ɜ˞ ɡ ɪ ɹ ʃ ʊ ʌ ʒ θ ð, diphthongs eɪ aɪ oʊ aʊ ɔɪ, no stress or length marks "
    "(except in items that show stress). Reply with a JSON array only.")


def screen_prompt(quantum: str, rows: list[dict]) -> str:
    """The screen request for one batch of candidates of `quantum` (`rows`: asset candidate rows)."""
    lines = []
    for i, r in enumerate(rows):
        extra = f"  base word: {r['base']}" if r.get("base") else ""
        lines.append(f"{i}. {r['word']}  correct: /{r['correct_ipa']}/  foil: /{r['foil_ipa']}/{extra}")
    return (
        f"Rule tested: {RULE_TEXT[quantum]}\n\n"
        "Each line gives a word, its intended correct American reading and a foil (the specific misreading the "
        "test contrasts it with). For every line answer:\n"
        "- established: true if the word is a real English word, loanword or name (person, surname, place, "
        "brand, food, term) that English-language text uses, however rare; false for a nonce form, typo, garbled "
        "entry or a foreign word English text does not use, and false when the same spelling is also a more common "
        "English word or abbreviation read another way.\n"
        "- origin: the language its spelling (at the tested letters) comes from, one of greek, latin, hebrew, "
        "french, italian, spanish, german, yiddish, chinese, english, other.\n"
        "- correct_ok: true if the correct reading is a standard American pronunciation of the word (minor "
        "unstressed-vowel differences are fine).\n"
        "- foil_natural: true if the foil is a natural misreading a reader applying the wrong spelling rule would "
        "produce, and it differs audibly from the correct reading.\n"
        "- foil_accepted: true if the foil is itself an accepted (dictionary or common educated) pronunciation.\n"
        "- variants: other accepted American pronunciations, in the same IPA (empty list if none).\n"
        "- note: at most 12 words.\n"
        'Reply with a JSON array of objects {"i", "word", "established", "origin", "correct_ok", '
        '"foil_natural", "foil_accepted", "variants", "note"}, one per line, in order.\n\n' + "\n".join(lines))


SUPPLEMENT_PROMPT = (
    "List {n} distinct, well-known {what} an American reader could meet in English text (people, places, foods, "
    "terms), spread from very common to rare, whose spelling contains {letters}. For each give the standard "
    "American English pronunciation in IPA using only: a b d d͡ʒ e f h i j k l m n o p s t t͡ʃ u v w z æ ŋ ɑ ɔ ə "
    "ə˞ ɛ ɜ˞ ɡ ɪ ɹ ʃ ʊ ʌ ʒ θ ð (diphthongs eɪ aɪ oʊ aʊ ɔɪ), no stress marks, and the vowel index (0-based) of "
    "the primary stress. One word each (no spaces, no apostrophes, no diacritics). Reply with a JSON array of "
    '{{"word", "ipa", "stress"}}.')
_ITALIAN = ("c or cc before e/i (read /t͡ʃ/), gn (read /nj/), gli, z or zz (read /ts/ or /dz/), or sc before e/i "
            "(read /ʃ/)")
_PINYIN = "a pinyin syllable starting with q, x, zh or c (not ch) as the FIRST letters of the word"
_SPANISH = "j or x read /h/, ll read /j/, a silent initial h, or qu read /k/"
_GERMAN = "w read /v/, z read /ts/, sch read /ʃ/, ei read /aɪ/, v read /f/, or initial j read /j/"
_FRENCH = ("a silent final consonant (endings such as -et, -ot, -ois, -ier, -eaux, -aux, -ais, -ait, -is, -ez, -ps, "
           "-oux, -as, -ault, -aud")
_FREQ = "very frequently mentioned "
#: the `SUPPLEMENT_PROMPT` requests sent, in order: (quantum, what, letters, n); their replies, concatenated per
#: quantum, are the `--raw` input of `supplement`
SUPPLEMENT_REQUESTS = (
    ("pron.pinyin", "Chinese names, places and terms written in Hanyu pinyin", _PINYIN, 150),
    ("pron.french_final", "French loanwords and French names", _FRENCH + ", -ant)", 150),
    ("pron.italian", "Italian loanwords and Italian names", _ITALIAN, 150),
    ("pron.spanish", "Spanish loanwords and Spanish or Latin American names", _SPANISH, 150),
    ("pron.german", "German loanwords and German names", _GERMAN, 150),
    ("pron.pinyin", _FREQ + "Chinese surnames, given names, places and terms written in Hanyu pinyin", _PINYIN, 100),
    ("pron.french_final", _FREQ + "French loanwords and French names (famous people, brands, cities, foods, wines)",
     _FRENCH + ")", 120),
    ("pron.italian", _FREQ + "Italian loanwords and Italian names (famous people, brands, cities, foods)", _ITALIAN,
     120),
    ("pron.spanish", _FREQ + "Spanish loanwords and Spanish or Latin American names (famous people, cities, foods)",
     _SPANISH, 120),
    ("pron.german", _FREQ + "German loanwords and German names (famous people, brands, cities, foods)", _GERMAN, 120),
    ("pron.italian", "very famous Italian people, brands, places and foods (household names)",
     "ch read /k/, c or cc before e/i read /t͡ʃ/, z or zz read /ts/ or /dz/, gn read /nj/, or sc before e/i read /ʃ/",
     100),
    ("pron.french_final", "very famous French people, brands, places, foods and everyday French loanwords (household "
     "names)", "a final consonant letter that is silent in the standard American pronunciation", 100),
    ("pron.pinyin", "very famous Chinese people, places, companies and terms (household names) written in Hanyu "
     "pinyin", "a syllable spelled with q, x, zh or c (not ch) at the start of the word", 80),
    ("pron.german", "very famous German people, brands, places, foods and everyday German loanwords (household names)",
     "sch read /ʃ/, ei read /aɪ/, z read /ts/, w read /v/, or initial j read /j/", 100),
)


def supplement_rows(raw: dict[str, list[dict]], lex, counts: dict[str, int], excluded: set[str]) -> list[dict]:
    """LLM-proposed words (`raw`: quantum -> [{word, ipa, stress}]) the lexicons lack, kept when their reading
    matches the quantum's rule (same `rule_hits`) and their count falls in a band."""
    lexl = {w.lower() for w in lex}
    out = []
    for q in sorted(raw):
        seen = set()
        for d in raw[q]:
            w = str(d.get("word", "")).strip()
            lw = w.lower()
            if not (w.isalpha() and w.isascii()) or lw in seen or lw in lexl or lw in excluded:
                continue
            seen.add(lw)
            ipa = clean_ipa(str(d.get("ipa", "")))
            p = split_units(ipa) if ipa else None
            hits = [h for h in rule_hits(w, p, {}) if h[0] == q] if p else []
            c = counts.get(lw, 0)
            if not hits or not band_of(c):
                continue
            nv = sum(x in VOWELS for x in p)
            st = d.get("stress")
            out.append({"quantum": q, "word": w, "rule": hits[0][1], "band": band_of(c), "count_sub10": c,
                        "source": "llm", "misaki": None, "correct_ipa": "".join(p), "foil_ipa": "".join(hits[0][2]),
                        "stress_nucleus": st if isinstance(st, int) and 0 <= st < nv else 0})
    return out


def screen_status(row: dict, verdict: dict) -> tuple[str, list[str]]:
    """`status` of a screened candidate and its accepted variants (bank IPA, none equal to the foil)."""
    variants, foil = [], ipa_phones(row["foil_ipa"])
    raw = [x for v in verdict.get("variants") or [] for x in (v if isinstance(v, list) else [v])]
    for v in raw:
        c = clean_ipa(v) if isinstance(v, str) else None
        if c and ipa_phones(c) != ipa_phones(row["correct_ipa"]) and c not in variants:
            if ipa_phones(c) == foil:
                return "foil_is_variant", []
            variants.append(c)
    if not verdict.get("established"):
        return "not_established", variants
    if not verdict.get("correct_ok"):
        return "correct_not_standard", variants
    if not verdict.get("foil_natural"):
        return "foil_unnatural", variants
    if verdict.get("foil_accepted"):
        return "foil_accepted", variants
    allowed = ORIGINS[row["quantum"]]
    if allowed is not None and verdict.get("origin") not in allowed:
        return f"origin_{verdict.get('origin')}", variants
    if not all(audible(ipa_phones(row["foil_ipa"]), ipa_phones(a)) for a in [row["correct_ipa"], *variants]):
        return "foil_not_audible", variants
    return "kept", variants


# ----------------------------------------------------------------------------- commands
def cmd_mine(args) -> int:
    lex = load_lexicon()
    counts = load_counts(lex)
    excluded = excluded_words()
    rows = [candidate_row(r) for r in mine_orthographic(lex, counts, excluded) + mine_derivational(lex, counts,
                                                                                                   excluded)]
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[mine] {len(rows)} candidates -> {args.out}")
    for (q, b), n in sorted(Counter((r["quantum"], r["band"]) for r in rows).items()):
        print(f"  {q:<28} {b:<7} {n}")
    return 0


def cmd_supplement(args) -> int:
    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    lex = load_lexicon()
    words = {str(d.get("word", "")) for L in raw.values() for d in L}
    rows = supplement_rows(raw, lex, load_counts(words), excluded_words())
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[supplement] {len(rows)} rows -> {args.out}")
    for (q, b), n in sorted(Counter((r["quantum"], r["band"]) for r in rows).items()):
        print(f"  {q:<28} {b:<7} {n}")
    return 0


def _read_jsonl(path) -> list[dict]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def cmd_assemble(args) -> int:
    cands = _read_jsonl(args.cand) + (_read_jsonl(args.extra) if args.extra else [])
    verdicts = {(v["quantum"], v["word"]): v for v in _read_jsonl(args.verdicts)}
    rows = []
    for r in cands:
        v = verdicts.get((r["quantum"], r["word"]))
        if v is None:
            raise SystemExit(f"no screen verdict for {r['quantum']} {r['word']}")
        status, variants = screen_status(r, v)
        rows.append({**{k: x for k, x in r.items() if k != "count_sub10"}, "variants": variants,
                     "screen": {k: v.get(k) for k in (
                         "model", "established", "origin", "correct_ok", "foil_natural", "foil_accepted", "variants",
                         "note")},
                     "status": status})
    rows += mine_whd()
    used: dict[str, str] = {}
    rank = {q: i for i, q in enumerate(QUANTA_ORDER)}
    for r in sorted(rows, key=lambda r: rank[r["quantum"]]):
        if r["status"] != "kept":
            continue
        w = r["word"].lower()
        if used.setdefault(w, r["quantum"]) != r["quantum"]:
            r["status"] = f"used_by_{used[w]}"
    order = {q: i for i, q in enumerate(RULE_QUANTA + WHD_QUANTA)}
    rows.sort(key=lambda r: (order[r["quantum"]], ("common", "mid", "rare", None).index(r.get("band")),
                             r.get("uid", ""), r["word"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[assemble] {len(rows)} rows -> {args.out}")
    for (q, b), n in sorted(Counter((r["quantum"], r.get("band")) for r in rows if r["status"] == "kept").items(),
                            key=lambda x: (order[x[0][0]], str(x[0][1]))):
        print(f"  {q:<28} {str(b):<7} {n}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--out", required=True)
    s = sub.add_parser("supplement")
    s.add_argument("--raw", required=True, help="JSON: quantum -> LLM proposals [{word, ipa, stress}]")
    s.add_argument("--out", required=True)
    a = sub.add_parser("assemble")
    a.add_argument("--cand", required=True)
    a.add_argument("--verdicts", required=True)
    a.add_argument("--extra", default="")
    a.add_argument("--out", default=str(ASSET))
    args = ap.parse_args()
    return {"mine": cmd_mine, "supplement": cmd_supplement, "assemble": cmd_assemble}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
