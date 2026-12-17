#!/usr/bin/env python3
"""Word bank of the rebuilt `phoneseq` set: words with word-initial or word-final consonant clusters,
tiered by how often the cluster occurs in the training text (assets/phoneseq/bank_en.jsonl).

The first set (2026-12-04) held 180 hand-picked words, 60 per tier: every tier's interval was +-10
points and 59% of the words were passed by every system. This bank is mined:

  readings (Kokoro venv)  every English token of the corpus_10pct table that is 4-12 lower-case letters
                          and occurs >= MIN_COUNT times in the 10% sample, read by misaki (the gold
                          lexicon and its suffix rules; a word it can only guess is left out) and
                          by espeak-ng's letter-to-sound rules.
  select (.venv)          a word is eligible when both readings have the same consonants (no
                          disputed or simplifiable cluster: width, twelfth, clothes drop out), its
                          rarest edge cluster (the consonant run before its first vowel or after its
                          last) has at least 2 consonants, and it is in no other word bank. A
                          cluster's frequency is the summed corpus count of the words that carry it
                          at that edge, per million tokens. A name (in the lexicons only capitalised)
                          is left out. Tiers by that frequency (TIERS); per tier the clusters with >=
                          MIN_WORDS eligible words, up to the tier's words per cluster (the most frequent
                          words first: the test is the cluster, not knowing the word), clusters in seeded
                          order until the tier's quota.

    HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python scripts/prep/build_phoneseq_bank.py readings
    .venv/bin/python scripts/prep/build_phoneseq_bank.py select [--out assets/phoneseq/bank_en.jsonl]

The Kokoro known-answer gate (scripts/analysis/bench_span_per.py: the lexicon reading must pass, the
reading with one cluster consonant dropped must fail) runs on the staged set and removes words after
this selection; the quotas below leave room for that.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

FREQ_FULL = REPO / "scripts" / "results_doc" / "_cache" / "corpus_10pct_freq.tsv.gz"
WORK = REPO / "results" / "_gop_bench" / "pronsets" / "phoneseq"
OUT = REPO / "assets" / "phoneseq" / "bank_en.jsonl"
MIN_COUNT = 100
MIN_WORDS = 2
#: (tier, lowest cluster frequency per million tokens, words per cluster, quota of words before the Kokoro gate).
#: English has few rare edge clusters with two or more words above MIN_COUNT: these thresholds (set 2026-12-12 from
#: the cluster counts alone, before any system was scored on the words) give about 370 mid and 250 rare words.
TIERS = (("common", 200.0, 5, 80), ("mid", 15.0, 8, 400), ("rare", 0.0, 8, 400))
LEXICONS = [Path.home() / ".venvs/kokoro/lib/python3.11/site-packages/misaki/data" / f for f in
            ("us_gold.json", "us_silver.json")]
SEED = "phoneseq-bank-v2"
UNITS = ("t͡ʃ", "d͡ʒ", "eɪ", "aɪ", "aʊ", "ɔɪ", "oʊ", "ə˞", "ɜ˞")
VOWELS = set("iɪɛæɑɔʊuʌə") | {"eɪ", "aɪ", "aʊ", "ɔɪ", "oʊ", "ə˞", "ɜ˞"}
TO_BANK = (("ɜɹ", "ɜ˞"), ("əɹ", "ə˞"), ("ɾ", "t"), ("ɨ", "ɪ"), ("ᵻ", "ɪ"), ("ᵊ", "ə"), ("ʔ", "t"), ("ɐ", "ə"))


def cmd_readings(args):
    from misaki import en, espeak

    fb = espeak.EspeakFallback(british=False)
    g = en.G2P(trf=False, british=False, fallback=fb, unk="")

    class Tok:
        def __init__(self, text):
            self.text = text

    out, n = {}, 0
    with gzip.open(FREQ_FULL, "rt", encoding="utf-8") as fh:
        next(fh)
        for ln in fh:
            if not ln.startswith("en\t"):
                continue
            _, w, c, _rest = ln.split("\t", 3)
            if int(float(c)) < MIN_COUNT or not re.fullmatch(r"[a-z]{4,12}", w):
                continue
            n += 1
            _, toks = g(w)
            if len(toks) != 1 or not toks[0].phonemes or (getattr(toks[0], "rating", None) or 0) < 3:
                continue
            out[w] = [int(float(c)), toks[0].phonemes, getattr(toks[0], "rating", None), fb(Tok(w))[0] or ""]
            if n % 20000 == 0:
                print(f"[readings] {n} tokens, {len(out)} read", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "readings.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[readings] {len(out)} of {n} tokens have a lexicon or rule reading -> {WORK / 'readings.json'}")


def bank_ipa(ps: str) -> str:
    from utils.pron import misaki_to_ipa

    s = misaki_to_ipa(ps)
    for a, b in TO_BANK:
        s = s.replace(a, b)
    return s


def phones(ipa: str) -> list[str]:
    out, i = [], 0
    while i < len(ipa):
        for u in UNITS:
            if ipa.startswith(u, i):
                out.append(u)
                i += len(u)
                break
        else:
            out.append(ipa[i])
            i += 1
    return out


def edge_clusters(ph: list[str]) -> list[tuple[str, str]]:
    """[(position, cluster)]: the consonant run before the first vowel (`onset`) and after the last
    (`coda`), each only when it has at least two consonants."""
    v = [i for i, p in enumerate(ph) if p in VOWELS]
    if not v:
        return []
    out = []
    if v[0] >= 2:
        out.append(("onset", "".join(ph[:v[0]])))
    if len(ph) - 1 - v[-1] >= 2:
        out.append(("coda", "".join(ph[v[-1] + 1:])))
    return out


def cmd_select(args):
    from scripts.prep.suite_family_items import IRREGULAR_BANK, REGULAR_WORDS, irregular_hard_bank

    rd = json.loads((WORK / "readings.json").read_text(encoding="utf-8"))
    total = json.loads((FREQ_FULL.parent / "corpus_10pct_freq.meta.json").read_text())["langs"]["en"]["total_tokens_sub10"]
    other = ({w for w, *_ in IRREGULAR_BANK} | {r["word"].lower() for r in irregular_hard_bank()}
             | {w for w, _ in REGULAR_WORDS})
    lex = set()
    for p in LEXICONS:
        lex |= set(json.loads(p.read_text(encoding="utf-8")))
    proper = lambda w: w not in lex and w.capitalize() in lex      # noqa: E731  (a name: dwayne, minsk)
    words, freq, types = {}, collections.Counter(), collections.Counter()
    n_disputed = n_proper = 0
    for w, (c, ps, _rating, ps_e) in rd.items():
        ipa = bank_ipa(ps)
        ph = phones(ipa)
        if any(p not in VOWELS and not re.fullmatch(r"[bdfhjklmnpstvwzðŋɡɹʃʒθ]|t͡ʃ|d͡ʒ", p) for p in ph):
            continue
        cl = edge_clusters(ph)
        for key in cl:
            freq[key] += c
            types[key] += 1
        cons = lambda s: [p for p in phones(bank_ipa(s)) if p not in VOWELS]      # noqa: E731
        if not cl:
            continue
        if cons(ps) != cons(ps_e):
            n_disputed += 1
            continue
        if w in other:
            continue
        if proper(w):
            n_proper += 1
            continue
        words[w] = (c, ipa, cl)
    pm = {k: 1e6 * v / total for k, v in freq.items()}
    by_cluster = collections.defaultdict(list)
    for w, (c, ipa, cl) in words.items():
        key = min(cl, key=lambda k: pm[k])                 # the word's rarest edge cluster is its target
        by_cluster[key].append((c, w, ipa))
    tier_of = lambda f: next(t for t, lo, _, _ in TIERS if f >= lo)            # noqa: E731
    rows, summary = [], {}
    for tier, _lo, per_cluster, quota in TIERS:
        keys = sorted((k for k, v in by_cluster.items() if tier_of(pm[k]) == tier and len(v) >= MIN_WORDS),
                      key=lambda k: hashlib.sha256(f"{SEED}:{k}".encode()).hexdigest())
        n = 0
        for k in keys:
            if n >= quota:
                break
            for c, w, ipa in sorted(by_cluster[k], reverse=True)[:per_cluster]:
                rows.append({"word": w, "canonical_ipa": ipa, "cluster": k[1], "position": k[0], "tier": tier,
                             "cluster_per_million": round(pm[k], 3), "cluster_words": types[k], "count_sub10": c})
                n += 1
        summary[tier] = {"clusters_available": len(keys), "words": n,
                         "clusters_used": len({(r["position"], r["cluster"]) for r in rows if r["tier"] == tier})}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[select] {len(rd)} read words, {len(words)} eligible ({n_disputed} left out: the two readings' "
          f"consonants differ; {n_proper}: names); {len(rows)} words -> {out}")
    for t, d in summary.items():
        print(f"   {t:<7} {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("readings", "select"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    (cmd_readings if args.cmd == "readings" else cmd_select)(args)


if __name__ == "__main__":
    main()
