"""Item-bank family `stream`: streaming TTS, where the text arrives in chunks and each chunk is voiced and finished
before the next (the chat format's `_stream`, trained on half of the eligible single-speaker TTS draws).

`PASSAGES` passages of about `PASSAGE_S` seconds (`LENGTHSWEEP_CHAR_RATE["en"]` alphanumerics per second, within
`TOLERANCE`), each a run of contiguous whole sentences of one public-domain speech, lecture or sermon, every passage
from a different document of lengthsweep_hard's `DOCS` and drawn with its sentence rule (`sentence_ok`, `alien_words`:
no digit, symbol, acronym, foreign or rare-word run, name list). No passage overlaps a `lengthsweep_hard` window
(recomputed from its seed). Every passage is read in `FORMS`, with one voice prompt (shared by `passage_id`):

  * `whole`: one plain request, the reference read;
  * `word`: one word per chunk (the training's `word` mode);
  * `few`: 2-4 words per chunk, seeded per passage (`few`);
  * `sentence`: one sentence per chunk, a sentence past 25 words cut at its first clause mark from the sixth word on
    (`sentence`, chunk_words in gabriel's chat_format.py, whose rule `chunk_words` here reproduces; the training's
    short first chunk is not drawn).

A stream item carries `gen = {"mode": "stream", "chunks": [...]}`, its chunks joining back to `text` with single
spaces. Passages last >= 60 s so the voice drift of scripts/score/score_lengthsweep.py (first vs last 30 s) applies;
scripts/score/score_stream.py grades every item `ok` = intact and measures the silence at the chunk joins.
"""
import json
import os
import random
import re

from scripts.prep.families.lengthsweep_hard import DOCS, alien_words, make_items as hard_items, sentence_ok, text_units
from scripts.prep.suite_family_items import LENGTHSWEEP_CHAR_RATE
from utils.longform_harness import split_sentences

PASSAGES = 20
PASSAGE_S = 68
TOLERANCE = 0.04
FORMS = ("whole", "word", "few", "sentence")
FEW_WORDS = (2, 4)
#: chat_format.py `chunk_words` (`sentence` mode): a chunk past this many words is cut at a clause mark.
SENTENCE_MAX_WORDS = 25
SENTENCE_MIN_CUT = 5
CLAUSE = re.compile(r"[,;:—–、，；：]$")
SENTENCE = re.compile(r"[.!?。！？…]$|[.!?][\"'”»)]$")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

FAMILY_N = {"stream": PASSAGES * len(FORMS)}


def chunk_words(words, mode, rng=None):
    """`[(i, j)]` word spans of `words` in `mode` (`word`, `few`: `rng` draws 2-4, `sentence`), as chat_format.py's
    `chunk_words` cuts them for a spaced language without a short first chunk."""
    n, i, spans = len(words), 0, []
    while i < n:
        if mode == "word":
            j = i + 1
        elif mode == "few":
            j = i + rng.randint(*FEW_WORDS)
        elif mode == "sentence":
            k = i
            while k < n:
                done = bool(SENTENCE.search(words[k]))
                k += 1
                if k - i > SENTENCE_MAX_WORDS:
                    k = next((m + 1 for m in range(i + SENTENCE_MIN_CUT, k) if CLAUSE.search(words[m])), k)
                    break
                if done:
                    break
            j = k
        else:
            raise ValueError(f"stream: unknown chunk mode {mode!r}")
        j = max(i + 1, min(j, n))
        spans.append((i, j))
        i = j
    return spans


def chunks_of(text, mode, rng=None):
    """The chunk texts of `text` in `mode`; `" ".join` of them is `text`."""
    words = text.split()
    return [" ".join(words[i:j]) for i, j in chunk_words(words, mode, rng)]


def make_items(docs, alien, seed, taken=None):
    """The items of `docs` (`{doc_id, title, author, paragraphs}`): `PASSAGES` passages from distinct documents, each
    the first in-tolerance run of eligible sentences outside `taken` (`{doc_id: [(start, end)]}` sentence spans) from
    a seeded start, then its `FORMS`."""
    rng = random.Random(seed)
    meta = {d["doc_id"]: d for d in docs}
    sents = {k: [s for p in d["paragraphs"] for s in split_sentences(" ".join(p.split()), "en")]
             for k, d in meta.items()}
    free = {k: [sentence_ok(s, alien) for s in v] for k, v in sents.items()}
    for doc_id, spans in (taken or {}).items():
        for st, en in spans:
            free[doc_id][st:en] = [False] * (en - st)
    rate = LENGTHSWEEP_CHAR_RATE["en"]
    lo, hi = PASSAGE_S * rate * (1 - TOLERANCE), PASSAGE_S * rate * (1 + TOLERANCE)
    order = sorted(sents)
    rng.shuffle(order)
    picked = []
    for doc_id in order:
        if len(picked) == PASSAGES:
            break
        starts = list(range(len(sents[doc_id])))
        rng.shuffle(starts)
        for st in starts:
            tot, j = 0, st
            while j < len(sents[doc_id]) and tot < lo and free[doc_id][j]:
                tot += text_units(sents[doc_id][j])
                j += 1
            if lo <= tot <= hi:
                picked.append((doc_id, st, j))
                break
    if len(picked) < PASSAGES:
        raise ValueError(f"stream: {len(picked)} passages of {PASSAGE_S} s in {DOCS}, need {PASSAGES}")
    items = []
    for k, (doc_id, st, en) in enumerate(picked, start=1):
        passage_id = f"p{k:02d}"
        text = " ".join(sents[doc_id][st:en])
        units = text_units(text)
        for form in FORMS:
            item = {"uttid": f"uttid_{len(items) + 1}", "text": text, "form": form, "passage_id": passage_id,
                    "n_chunks": 1, "expected_s": round(units / rate, 2), "text_units": units, "doc_id": doc_id,
                    "author": meta[doc_id]["author"], "title": meta[doc_id]["title"], "sentence_span": [st, en]}
            if form != "whole":
                chunks = chunks_of(text, form, random.Random(f"{seed}:{passage_id}:{form}"))
                item["n_chunks"] = len(chunks)
                item["gen"] = {"mode": "stream", "chunks": chunks}
            items.append(item)
    return items


def items_stream(freq_table, seed, hard_seed):
    """The family's items from `DOCS`, alien words judged by `freq_table` (`alien_words`), clear of the
    `lengthsweep_hard` windows its build draws with `hard_seed` (its `seed + BANK_SEED["lengthsweep_hard"]`)."""
    with open(os.path.join(_REPO, DOCS), encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    cache = {}
    base = alien_words(freq_table)

    def alien(tok):
        if tok not in cache:
            cache[tok] = base(tok)
        return cache[tok]

    taken = {}
    for it in hard_items(docs, alien, hard_seed):
        taken.setdefault(it["doc_id"], set()).add(tuple(it["sentence_span"]))
    return make_items(docs, alien, seed, taken)
