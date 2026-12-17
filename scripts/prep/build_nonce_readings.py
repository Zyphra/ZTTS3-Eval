#!/usr/bin/env python3
"""Accepted readings of the invented words of `pseudoword` (assets/pseudoword/accepted_en.json).

An invented word has no dictionary reading. The generator (scripts/prep/suite_family_items.py)
assigns one: lax vowels throughout (`spokol` -> /spɑkɑl/). English spelling allows others
(`spoke-ol`), and a system that reads one of those has not misread the word. ACCEPTED_RULE, fixed
before any score was looked at (2026-12-12):

    accepted = the generator's reading, plus every reading given by at least two of
      (1) CharsiuG2P eng-us (the G2P the scorer already uses for the carrier words),
      (2) espeak-ng's letter-to-sound rules (through misaki's fallback, Kokoro venv),
      (3) the spelling-legal list: the first vowel tense when one consonant letter follows it
          (open syllable: a /eɪ/, e /i/, i /aɪ/, o /oʊ/, u /u/), the second vowel reduced (/ə/ or
          /ɪ/), in every combination with the generator's vowels,
    compared as broad phonemes (`utils.phone_fold.fold_phones`).

    ~/.venvs/kokoro/bin/python scripts/prep/build_nonce_readings.py espeak     # -> _cache json
    .venv/bin/python scripts/prep/build_nonce_readings.py build                 # CPU, about a minute

`build` reads the words from the built set (or `--words-json`: a list of {word, canonical_ipa}),
so it serves a staged rebuild too.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT = REPO / "assets" / "pseudoword" / "accepted_en.json"
CACHE = REPO / "results" / "_gop_bench" / "pronsets" / "nonce_readings"
VOWEL_LETTERS = "aeiou"
TENSE = {"a": "eɪ", "e": "i", "i": "aɪ", "o": "oʊ", "u": "u"}
#: G2P output symbols -> the bank's IPA inventory.
TO_BANK = (("ɫ", "l"), ("ɐ", "ə"), ("ɚ", "ə˞"), ("ɝ", "ɜ˞"), ("ᵻ", "ɪ"), ("ɾ", "t"), ("ᵊ", "ə"),
           ("g", "ɡ"), ("r", "ɹ"), ("ː", ""), ("ˈ", ""), ("ˌ", ""), ("ʤ", "d͡ʒ"), ("ʧ", "t͡ʃ"),
           ("dʒ", "d͡ʒ"), ("tʃ", "t͡ʃ"))


def bank_ipa(s: str) -> str:
    for a, b in TO_BANK:
        s = s.replace(a, b)
    return s


def words_of(args) -> list[dict]:
    if args.words_json:
        return json.loads(Path(args.words_json).read_text(encoding="utf-8"))
    prov = json.loads((REPO / "data" / "pseudoword_clean" / "en" / "provenance.json").read_text(encoding="utf-8"))
    return [{"word": it["word"], "canonical_ipa": it["canonical_ipa"]}
            for it in prov["items"] if it["arm"] == "pseudoword"]


def cmd_espeak(args):
    from misaki import espeak

    sys.path.insert(0, str(REPO))
    from utils.pron import misaki_to_ipa    # stdlib-only at import

    fb = espeak.EspeakFallback(british=False)

    class Tok:
        def __init__(self, text):
            self.text = text

    out = {w["word"]: bank_ipa(misaki_to_ipa(fb(Tok(w["word"]))[0] or "")) for w in words_of(args)}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "espeak.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"[espeak] {len(out)} words -> {CACHE / 'espeak.json'}")


def legal_readings(word: str, canonical_ipa: str) -> list[str]:
    """Source (3): the generator's reading with its first vowel also tense (when exactly one
    consonant letter separates the word's first two vowel letters) and each later vowel also
    reduced, in every combination. Empty when the reading's vowels do not line up with the
    spelling's vowel letters."""
    from scripts.analysis.bench_span_per import REDUCED, VOWELS, phones

    ph = phones(canonical_ipa)
    vpos = [i for i, p in enumerate(ph) if p in VOWELS]
    letters = [i for i, c in enumerate(word) if c in VOWEL_LETTERS]
    if len(vpos) != len(letters) or len(vpos) < 2:
        return []
    choices = []
    for k, i in enumerate(vpos):
        opts = [ph[i]]
        if k == 0 and letters[1] - letters[0] == 2:
            opts.append(TENSE[word[letters[0]]])
        if k > 0 and ph[i] not in REDUCED:
            opts += ["ə", "ɪ"]
        choices.append(list(dict.fromkeys(opts)))
    out = []
    for combo in itertools.product(*choices):
        new = list(ph)
        for i, p in zip(vpos, combo):
            new[i] = p
        out.append("".join(new))
    return out


def cmd_build(args):
    import datetime

    from utils.atomic import write_json_atomic
    from utils.phone_fold import fold_phones
    from utils.pron import CharsiuG2P

    words = words_of(args)
    esp = json.loads((CACHE / "espeak.json").read_text(encoding="utf-8"))
    g2p = CharsiuG2P(args.device)
    cha = dict(zip([w["word"] for w in words],
                   map(bank_ipa, g2p([w["word"] for w in words], "eng-us"))))
    fold = lambda s: tuple(fold_phones(s))
    table, n_multi = {}, 0
    for w in words:
        word, gold = w["word"], w["canonical_ipa"]
        legal = legal_readings(word, gold)
        src = {"charsiu": [cha[word]], "espeak": [esp[word]] if esp.get(word) else [], "legal": legal}
        votes = {}
        for name, readings in src.items():
            for f in {fold(r) for r in readings if r}:
                votes.setdefault(f, set()).add(name)
        accepted = [gold]
        for name in ("espeak", "charsiu", "legal"):          # the spelling of an accepted reading: the
            for r in src[name]:                              # first source that gives it, in this order
                f = fold(r)
                if r and len(votes[f]) >= 2 and f not in {fold(a) for a in accepted}:
                    accepted.append(r)
        n_multi += len(accepted) > 1
        table[word] = {"accepted": accepted, "charsiu": cha[word], "espeak": esp.get(word),
                       "n_legal": len(legal)}
    out = Path(args.out)
    write_json_atomic(str(out), {
        "rule": "the generator's reading, plus every reading given by at least two of CharsiuG2P eng-us, "
                "espeak-ng and the spelling-legal list (first vowel tense in an open syllable, later vowels "
                "reduced), compared as broad phonemes (utils.phone_fold)",
        "date": datetime.date.today().isoformat(), "builder": "scripts/prep/build_nonce_readings.py",
        "n_words": len(table), "n_with_alternates": n_multi, "words": table}, indent=1, ensure_ascii=False)
    print(f"[build] {len(table)} words, {n_multi} with more than one accepted reading -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("espeak", "build"))
    ap.add_argument("--words-json", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache", default=None, help="folder of espeak.json (default: the live set's cache)")
    args = ap.parse_args()
    if args.cache:
        global CACHE
        CACHE = Path(args.cache)
    (cmd_espeak if args.cmd == "espeak" else cmd_build)(args)


if __name__ == "__main__":
    main()
