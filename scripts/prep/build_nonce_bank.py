#!/usr/bin/env python3
"""Candidate invented words for the rebuilt `pseudoword` set, stratified by where systems go wrong.

The first set's 120 invented words are one shape (two syllables, a second syllable from a short list)
and many have more than one legal reading (`spokol`). The rebuilt bank (docs/pronunciation_gop.md
section 11) has five strata, each built so that English spelling leaves one reading:

  plain      two closed syllables, two consonants between the vowels      plimdop, trankel
  repeat     one closed syllable said twice                               zopzop, dimdim
  neighbour  a common regular word with its first consonant changed       gandom (random), pemon (lemon)
  nasal      a nasal plus stop, or ng, at the end                         flonk, drimp, bisdomp
  three      three closed syllables                                       bantilgom

A candidate is left out when it is a word (any count in the frequency table), splits into two common
words, starts with a number word, or holds a string from BLOCKED.

    .venv/bin/python scripts/prep/build_nonce_bank.py candidates
    W=results/_gop_bench/pronsets/nonce_v2
    ~/.venvs/kokoro/bin/python scripts/prep/build_nonce_readings.py espeak --words-json $W/candidates.json --cache $W
    .venv/bin/python scripts/prep/build_nonce_readings.py build --words-json $W/candidates.json --cache $W --out $W/readings.json
    .venv/bin/python scripts/prep/build_nonce_bank.py select
        -> results/_gop_bench/pronsets/stage/assets/nonce_bank_en.jsonl     (the pilot's five strata)

The bank that went live (three strata kept by the pilot, more words, per-word Kokoro check):

    .venv/bin/python scripts/prep/build_nonce_bank.py select-v2 && .venv/bin/python scripts/prep/build_nonce_bank.py check-set
    S=results/_gop_bench/pronsets/stage_nonce2      # then the bench on it: plan, render (Kokoro venv), score, neighbours
    .venv/bin/python scripts/prep/build_nonce_bank.py final
        -> assets/pseudoword/nonce_bank_v2_en.jsonl, assets/pseudoword/regular_sentences_en.jsonl

AGREE_RULE (fixed 2026-12-12, before any candidate was read by a letter-to-sound source): a candidate
is kept iff CharsiuG2P eng-us and espeak-ng give the same broad phonemes (utils.phone_fold) and that
reading differs from the template's at most by `near` changes of vowels (a full vowel against schwa
or /ɪ/ in a syllable other than the first, the cot/caught pair). Its gold reading is the one the two
sources agree on; the template's reading is accepted too.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

WORK = REPO / "results" / "_gop_bench" / "pronsets" / "nonce_v2"
OUT = REPO / "results" / "_gop_bench" / "pronsets" / "stage" / "assets" / "nonce_bank_en.jsonl"
SEED = "nonce-bank-v2"
PER_STRATUM = 120
CAND_PER_STRATUM = 1500
CONS = (("b", "b"), ("d", "d"), ("f", "f"), ("g", "ɡ"), ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"),
        ("p", "p"), ("r", "ɹ"), ("s", "s"), ("t", "t"), ("v", "v"), ("z", "z"))
ONSET2 = (("bl", "bl"), ("br", "bɹ"), ("dr", "dɹ"), ("fl", "fl"), ("fr", "fɹ"), ("gl", "ɡl"), ("gr", "ɡɹ"),
          ("pl", "pl"), ("pr", "pɹ"), ("sk", "sk"), ("sl", "sl"), ("sm", "sm"), ("sn", "sn"), ("sp", "sp"),
          ("st", "st"), ("tr", "tɹ"), ("tw", "tw"))
VOWELS = (("a", "æ"), ("e", "ɛ"), ("i", "ɪ"), ("o", "ɑ"), ("u", "ʌ"))
CODA = tuple(c for c in CONS if c[0] in "nmlsptkf")
NASAL_END = (("mp", "mp"), ("nt", "nt"), ("nd", "nd"), ("nk", "ŋk"), ("ng", "ŋ"))
NUMBER_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
#: Strings no test word should hold.
BLOCKED = ("fuk", "fuc", "kok", "cok", "dik", "dic", "cum", "kum", "tit", "nig", "fag", "sex", "ass", "pis",
           "sht", "slut", "twat", "kunt", "cunt", "rap", "nazi", "kil", "dam", "hel", "pus", "coc", "pen", "anal",
           "bum", "git", "sod", "tard", "spaz", "gimp", "poof", "wank", "tos")
COMMON_FREQ = 1e-6                    # both halves at or above it: the candidate reads as two words


def rng(*parts):
    return random.Random(int(hashlib.sha256(":".join((SEED, *map(str, parts))).encode()).hexdigest()[:16], 16))


def closed(onsets, r):
    """A closed syllable `(letters, ipa, coda letter)` drawn from `onsets`."""
    (o, oi), (v, vi), (c, ci) = r.choice(onsets), r.choice(VOWELS), r.choice(CODA)
    return o + v + c, oi + vi + ci, c


def stratum_candidates(name, n, regular):
    r, out = rng("candidates", name), {}
    tries = 0
    while len(out) < n and tries < 400 * n:
        tries += 1
        extra = {}
        if name == "plain":
            s1, i1, c1 = closed(CONS + ONSET2, r)
            s2, i2, _ = closed(tuple(c for c in CONS if c[0] != c1), r)
            w, ipa = s1 + s2, i1 + i2
        elif name == "repeat":
            s, i, c = closed(CONS, r)
            if s[0] == c:
                continue
            w, ipa = s + s, i + i
        elif name == "neighbour":
            word, wipa = r.choice(regular)
            if word[0] not in dict(CONS) or word[1] not in "aeiou" or not wipa.startswith(dict(CONS)[word[0]]):
                continue
            c, ci = r.choice(CONS)
            if c == word[0]:
                continue
            w, ipa = c + word[1:], ci + wipa[len(dict(CONS)[word[0]]):]
            extra = {"near_word": word, "near_ipa": wipa}
        elif name == "nasal":
            (o, oi), (v, vi), (e, ei) = r.choice(CONS + ONSET2), r.choice(VOWELS), r.choice(NASAL_END)
            if r.random() < 0.5:
                w, ipa = o + v + e, oi + vi + ei
            else:
                s1, i1, c1 = closed(CONS + ONSET2, r)
                (o, oi) = r.choice(tuple(c for c in CONS if c[0] != c1))
                w, ipa = s1 + o + v + e, i1 + oi + vi + ei
        elif name == "three":
            s1, i1, c1 = closed(CONS, r)
            s2, i2, c2 = closed(tuple(c for c in CONS if c[0] != c1), r)
            s3, i3, _ = closed(tuple(c for c in CONS if c[0] != c2), r)
            w, ipa = s1 + s2 + s3, i1 + i2 + i3
        else:
            raise SystemExit(name)
        if w not in out and 4 <= len(w) <= 10:
            out[w] = {"word": w, "canonical_ipa": ipa, "stratum": name, **extra}
    return list(out.values())


def cmd_candidates(_):
    from scripts.prep.build_eval_sets import FREQ_FULL
    from scripts.prep.suite_family_items import REGULAR_WORDS
    from utils.freq import load_freq_table

    en = load_freq_table(FREQ_FULL, langs=["en"]).by_lang["en"]
    common = {t for t, v in en.items() if v[0] >= COMMON_FREQ and len(t) >= 2 and t.isalpha()}
    rows, dropped = [], collections.Counter()
    for name in ("plain", "repeat", "neighbour", "nasal", "three"):
        for c in stratum_candidates(name, 4 * CAND_PER_STRATUM, list(REGULAR_WORDS)):
            w = c["word"]
            if w in en:
                dropped["a word"] += 1
            elif any(w[:i] in common and w[i:] in common for i in range(2, len(w) - 1)):
                dropped["two common words"] += 1
            elif w.startswith(NUMBER_WORDS):
                dropped["starts with a number word"] += 1
            elif any(b in w for b in BLOCKED):
                dropped["blocked string"] += 1
            else:
                rows.append(c)
    by = collections.defaultdict(list)
    for c in rows:
        by[c["stratum"]].append(c)
    rows = [c for name in by for c in by[name][:CAND_PER_STRATUM]]
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"[candidates] {len(rows)} -> {WORK / 'candidates.json'}: "
          + ", ".join(f"{k} {min(len(v), CAND_PER_STRATUM)}" for k, v in by.items()) + f"; dropped {dict(dropped)}")


def agreed_reading(cand, charsiu, espeak):
    """The reading AGREE_RULE keeps for a candidate, or None."""
    from scripts.analysis.bench_span_per import VOWELS as V, phones
    from utils.phone_fold import fold_phones

    if not charsiu or not espeak or fold_phones(charsiu) != fold_phones(espeak):
        return None
    a, b = phones(charsiu), phones(cand["canonical_ipa"])
    if len(a) != len(b):
        return None
    n_vowel = 0
    for p, q in zip(a, b):
        if q in V:
            n_vowel += 1
        if p == q:
            continue
        reduced = p in ("ə", "ɪ") and q in V and n_vowel > 1
        if not (reduced or {p, q} == {"ɑ", "ɔ"}):
            return None
    return charsiu


def cmd_select(_):
    cands = json.loads((WORK / "candidates.json").read_text(encoding="utf-8"))
    table = json.loads((WORK / "readings.json").read_text(encoding="utf-8"))["words"]
    kept, seen = collections.defaultdict(list), collections.Counter()
    for c in cands:
        seen[c["stratum"]] += 1
        t = table.get(c["word"])
        gold = agreed_reading(c, t and t.get("charsiu"), t and t.get("espeak"))
        if gold is not None:
            kept[c["stratum"]].append({**c, "canonical_ipa": gold,
                                       "accepted_ipa": list(dict.fromkeys([gold, c["canonical_ipa"]]))})
    rows = []
    for name in ("plain", "repeat", "neighbour", "nasal", "three"):
        pool = kept[name]
        rng("select", name).shuffle(pool)
        picked, starts = [], collections.Counter()
        for c in pool:                                   # spread over word beginnings
            if starts[c["word"][:2]] < 6 and len(picked) < PER_STRATUM:
                starts[c["word"][:2]] += 1
                picked.append(c)
        rows += picked
        print(f"[select] {name}: {seen[name]} candidates, {len(pool)} agreed "
              f"({len(pool) / max(1, seen[name]):.0%}), {len(picked)} taken")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[select] {len(rows)} invented words -> {OUT}")


# ----------------------------------------------------------------------------- the bank that went live
#: The pilot (docs/pronunciation_gop.md section 11.12) kept three of the five strata; the live bank takes every
#: agreed candidate of those, at most V2_PER_START per two-letter beginning and V2_PER_STRATUM per stratum, in
#: the pilot's shuffle order, and then only the words whose correct Kokoro rendering the grader passes.
V2_PER_STRATUM, V2_PER_START = 300, 10
V2_CANDIDATES = WORK / "bank_v2_candidates.jsonl"
V2_CHECK = REPO / "results" / "_gop_bench" / "pronsets" / "stage_nonce2"
V2_REGULAR_SRC = REPO / "results" / "_gop_bench" / "pronsets" / "sentences" / "out" / "regular_00.jsonl"
CHECK_VOICES = ("af_heart", "am_michael")


def cmd_select_v2(_):
    from scripts.prep.suite_family_items import NONCE_STRATA

    cands = json.loads((WORK / "candidates.json").read_text(encoding="utf-8"))
    table = json.loads((WORK / "readings.json").read_text(encoding="utf-8"))["words"]
    rows = []
    for name in NONCE_STRATA:
        pool = []
        for c in cands:
            if c["stratum"] != name:
                continue
            t = table.get(c["word"])
            gold = agreed_reading(c, t and t.get("charsiu"), t and t.get("espeak"))
            if gold is not None:
                pool.append({"word": c["word"], "canonical_ipa": gold, "stratum": name,
                             "accepted_ipa": list(dict.fromkeys([gold, c["canonical_ipa"]]))})
        rng("select", name).shuffle(pool)
        picked, starts = [], collections.Counter()
        for c in pool:
            if starts[c["word"][:2]] < V2_PER_START and len(picked) < V2_PER_STRATUM:
                starts[c["word"][:2]] += 1
                picked.append(c)
        rows += picked
        print(f"[select-v2] {name}: {len(pool)} agreed, {len(picked)} taken")
    V2_CANDIDATES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[select-v2] {len(rows)} candidates -> {V2_CANDIDATES}")


def cmd_check_set(_):
    """The candidates and the regular control sentences as a set the known-answer bench can read
    (scripts/analysis/bench_span_per.py --data-root <V2_CHECK>/data --sets pseudoword)."""
    from scripts.prep.suite_family_items import REGULAR_WORDS, make_nonce_v2_items, read_jsonl

    by = {r["word"]: r for r in read_jsonl(V2_REGULAR_SRC)}
    regular = [{"word": w, "text": by[w]["text"]} for w, _ in REGULAR_WORDS if w in by]
    items = make_nonce_v2_items(read_jsonl(V2_CANDIDATES), regular)
    out = V2_CHECK / "data" / "pseudoword_clean" / "en"
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(json.dumps({"family": "pseudoword_v2_check", "lang": "en",
                                                     "n_items": len(items), "items": items}, ensure_ascii=False),
                                         encoding="utf-8")
    c = collections.Counter(it.get("stratum") or it["arm"] for it in items)
    n_acc = collections.Counter(len(it["accepted_ipa"]) for it in items if it["arm"] == "pseudoword")
    print(f"[check-set] {len(items)} items {dict(c)} -> {out}; accepted readings per invented word: "
          f"median {sorted(n_acc.elements())[sum(n_acc.values()) // 2]}, max {max(n_acc)}")


def check_verdicts(fmin):
    """word (as written in the check set) -> {voice: passes the live rule} from the bench leaves of V2_CHECK."""
    from utils.pron_span import span_passes

    out = collections.defaultdict(dict)
    for voice in CHECK_VOICES:
        leaf = V2_CHECK / "kbench" / "pseudoword" / f"right.{voice}"
        ev = {}
        for ln in (leaf / "pseudoword.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                e = json.loads(ln)
                ev[e["uttid"]] = e
        for ln in (leaf / "neighbours.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                e = json.loads(ln)
                if e["uttid"] in ev:
                    ev[e["uttid"]]["far_margin"] = e["far_margin"]
        for e in ev.values():
            out[e["uttid"]][voice] = span_passes(e, 0.25, fmin)
    return out


def cmd_final(_):
    """The live assets: every checked candidate with its verdict; the set takes those with `check` true."""
    from scripts.prep.suite_family_items import NONCE_BANK_V2_PATH, REGULAR_SENTENCES_PATH, read_jsonl
    from utils.pron_span import far_min

    fmin = far_min()
    items = json.loads((V2_CHECK / "data" / "pseudoword_clean" / "en" / "provenance.json").read_text("utf-8"))["items"]
    verdict = check_verdicts(fmin)
    ok = {it["uttid"]: (len(verdict.get(it["uttid"], {})) == len(CHECK_VOICES)
                        and all(verdict[it["uttid"]].values())) for it in items}
    reg = [{"word": it["word"].lower(), "text": it["text"], "check": bool(ok[it["uttid"]])}
           for it in items if it["arm"] == "regular"]
    cand = {r["word"]: r for r in read_jsonl(V2_CANDIDATES)}
    bank = [{**cand[it["word"].lower()], "check": bool(ok[it["uttid"]])} for it in items if it["arm"] == "pseudoword"]
    NONCE_BANK_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    NONCE_BANK_V2_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bank), encoding="utf-8")
    REGULAR_SENTENCES_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reg), encoding="utf-8")
    (V2_CHECK / "kept_uttids.json").write_text(json.dumps(sorted(u for u, v in ok.items() if v)), encoding="utf-8")
    by = collections.Counter((r["stratum"], r["check"]) for r in bank)
    print(f"[final] rule: correct rendering passes in both voices (PER <= 0.25, no flag"
          + (f", far margin > {fmin:g})" if fmin is not None else ")"))
    for st in sorted({k[0] for k in by}):
        print(f"[final] {st}: {by[(st, True)]} of {by[(st, True)] + by[(st, False)]} pass")
    print(f"[final] regular: {sum(r['check'] for r in reg)} of {len(reg)} pass")
    print(f"[final] -> {NONCE_BANK_V2_PATH}, {REGULAR_SENTENCES_PATH}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cmds = {"candidates": cmd_candidates, "select": cmd_select, "select-v2": cmd_select_v2,
            "check-set": cmd_check_set, "final": cmd_final}
    ap.add_argument("cmd", choices=tuple(cmds))
    args = ap.parse_args()
    cmds[args.cmd](args)


if __name__ == "__main__":
    main()
