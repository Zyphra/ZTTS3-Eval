"""Item-bank family `lengthsweep_hard`: the single-request length sweep past where `lengthsweep_clean` saturated.

`lengthsweep_clean` (3-100 s windows of mixed prose; a clip fails only when empty, runaway, truncated at the cap or
above 50% WER) is passed at >= 95% by every system scored on it, every Zonos3 final-run checkpoint included. Its first
hard tier (50-300 s windows read as printed and without punctuation, graded intact) was passed at 99% by the 53.9k
checkpoint: 50-100 s windows and run-on text cost nothing, and the failures left were loops near the end of 300 s
windows. Here:

  * windows of 2 / 4 / 6 / 8 minutes (`BUCKETS_S`, sized at `LENGTHSWEEP_CHAR_RATE["en"]` alphanumerics per second,
    within `TOLERANCE`) of contiguous whole sentences of one public-domain speech, lecture or sermon (`DOCS`, 25
    documents), so a window reads as one text, not a splice of unrelated ones; 8 minutes with its refrains stays inside
    the Zonos3 context (16,384 rows for prompt, text and audio);
  * `PER_BUCKET` windows per bucket, each from a different document; no two windows of a document overlap;
  * every window twice, with one voice prompt: `written` (as printed) and `refrain`, the same sentences with the
    window's first sentence of `REFRAIN_WORDS` words repeated after every `REFRAIN_EVERY`th, the anaphora of a speech
    and the identical anchors a reader that keeps its place by content loses it at (it jumps back after a copy and
    rereads, or forward to a later copy and skips).

A sentence that would make the ASR, not the system, miss words keeps its window out: digits, symbols, dotted
acronyms, `RARE_RUN`+ consecutive words that are rare (seen fewer than `RARE_COUNT` times in the corpus_10pct English
table: Burke's Horace) or foreign (`FOREIGN_RATIO` times more frequent in one of `FOREIGN_LANGS` than in English:
Carlyle's "Se tu segui tua stella", Wilde's "C'est un grand avantage"), or a list of names: `NAME_RUN`+ consecutive
capitalized words past the first (Gladstone's "Macnamara, at Tralee; Mahony, Tralee; Molloy, Tralee; Brosman,
Killarney"). Kokoro reads both of the last two in full and the ASR still misses five and six words of them. The ASR
also drops whole phrases of complete audio now and then (one 10-word quoted sentence in Kokoro's 80 clips, which
Whisper hears), a false failure the grade does not correct. scripts/score/score_lengthsweep.py grades every item
`ok` = intact: not failed, and no run of `MAX_RUN` reference words missing or inserted.
"""
import json
import os
import random
import re

from scripts.prep.suite_family_items import LENGTHSWEEP_CHAR_RATE
from utils.freq import prepare_tokens_fast
from utils.longform_harness import split_sentences

BUCKETS_S = (120, 240, 360, 480)
PER_BUCKET = 10
FORMS = ("written", "refrain")
REFRAIN_EVERY = 3
REFRAIN_WORDS = (6, 20)
TOLERANCE = 0.08
RARE_COUNT = 20
RARE_RUN = 3
FOREIGN_LANGS = ("fr", "de", "it", "es")
FOREIGN_RATIO = 5
NAME_RUN = 4
DOCS = "vendor/long_texts/oration/en/docs.jsonl"
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

FAMILY_N = {"lengthsweep_hard": len(BUCKETS_S) * PER_BUCKET * len(FORMS)}

_UNSAFE = re.compile(r"[0-9\[\]*_|#@&/\\<>{}=+%$£€§]|\b(?:[A-Za-z]\.){2,}")
_TRIM = re.compile(r"^\W+|\W+$")


def text_units(s):
    return sum(c.isalnum() for c in s)


def sentence_ok(sentence, alien):
    """Whether `sentence` can enter a window: no digit, symbol or dotted acronym, fewer than `RARE_RUN` consecutive
    words for which `alien(token)` holds, and fewer than `NAME_RUN` consecutive capitalized words after the first."""
    if _UNSAFE.search(sentence):
        return False
    run = 0
    for tok in prepare_tokens_fast(sentence, "en"):
        run = run + 1 if alien(tok) else 0
        if run >= RARE_RUN:
            return False
    run = 0
    for word in filter(None, (_TRIM.sub("", w) for w in sentence.split()[1:])):
        run = run + 1 if word[0].isupper() and word != "I" else 0
        if run >= NAME_RUN:
            return False
    return True


def refrain_of(sents):
    """The first of `sents` with `REFRAIN_WORDS` words, or None."""
    return next((s for s in sents if REFRAIN_WORDS[0] <= len(s.split()) <= REFRAIN_WORDS[1]), None)


def with_refrain(sents, refrain):
    """`sents` joined, with `refrain` after every `REFRAIN_EVERY`th sentence but the last."""
    out = []
    for i, s in enumerate(sents, start=1):
        out.append(s)
        if i % REFRAIN_EVERY == 0 and i < len(sents):
            out.append(refrain)
    return " ".join(out)


def make_items(docs, alien, seed):
    """The items of `docs` (`{doc_id, title, author, paragraphs}`): `PER_BUCKET` windows per bucket, longest bucket
    first, each window the first in-tolerance run of eligible unused sentences with a refrain from a seeded start, then
    both forms."""
    rng = random.Random(seed)
    meta = {d["doc_id"]: d for d in docs}
    sents = {k: [s for p in d["paragraphs"] for s in split_sentences(" ".join(p.split()), "en")]
             for k, d in meta.items()}
    free = {k: [sentence_ok(s, alien) for s in v] for k, v in sents.items()}
    rate = LENGTHSWEEP_CHAR_RATE["en"]
    windows = {}
    for b in sorted(BUCKETS_S, reverse=True):
        lo, hi = b * rate * (1 - TOLERANCE), b * rate * (1 + TOLERANCE)
        order = sorted(sents)
        rng.shuffle(order)
        picked = []
        for doc_id in order:
            if len(picked) == PER_BUCKET:
                break
            starts = list(range(len(sents[doc_id])))
            rng.shuffle(starts)
            for st in starts:
                tot, j = 0, st
                while j < len(sents[doc_id]) and tot < lo and free[doc_id][j]:
                    tot += text_units(sents[doc_id][j])
                    j += 1
                if lo <= tot <= hi and refrain_of(sents[doc_id][st:j]):
                    free[doc_id][st:j] = [False] * (j - st)
                    picked.append((doc_id, st, j))
                    break
        if len(picked) < PER_BUCKET:
            raise ValueError(f"lengthsweep_hard: {len(picked)} windows of {b} s in {DOCS}, need {PER_BUCKET}")
        windows[b] = picked
    items = []
    for b in BUCKETS_S:
        for k, (doc_id, st, en) in enumerate(windows[b], start=1):
            window = sents[doc_id][st:en]
            refrain = refrain_of(window)
            for form in FORMS:
                text = " ".join(window) if form == "written" else with_refrain(window, refrain)
                units = text_units(text)
                items.append({"uttid": f"uttid_{len(items) + 1}", "text": text, "target_bucket_s": b,
                              "expected_s": round(units / rate, 2), "text_units": units, "form": form,
                              "window_id": f"b{b:03d}_w{k:02d}", "refrain": refrain if form == "refrain" else None,
                              "doc_id": doc_id, "author": meta[doc_id]["author"], "title": meta[doc_id]["title"],
                              "sentence_span": [st, en]})
    return items


def alien_words(freq_table):
    """`alien(token)`: the token is rare in English (sub10 count below `RARE_COUNT`) or foreign (its relative
    frequency in one of `FOREIGN_LANGS` above `FOREIGN_RATIO` times its English one) by `freq_table`."""
    def alien(tok):
        en = freq_table.lookup("en", tok)
        foreign = max(freq_table.lookup(lang, tok)[0] for lang in FOREIGN_LANGS)
        return en[2] < RARE_COUNT or foreign > FOREIGN_RATIO * en[0]
    return alien


def items_lengthsweep_hard(freq_table, seed):
    """The family's items from `DOCS`, alien words judged by `freq_table` (`alien_words`)."""
    with open(os.path.join(_REPO, DOCS), encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    return make_items(docs, alien_words(freq_table), seed)
