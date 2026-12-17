"""Item-bank family `pauses`: explicit pause control ("[pause:<s>]" under the ⟨pauses⟩ control token).

Zonos3's chat format (gabriel's `chat_format.py`, 2026-12-03) marks pauses on 5% of TTS draws: the system turn carries
⟨pauses⟩ and the text carries a length-bucketed ⟨pause:k⟩ at EVERY word gap of at least 0.35 s (typed "[pause:<s>]",
glued to the word before it: "Well,[pause:0.5] I think"), so within such a draw an unmarked gap means a gap under
0.35 s. ⟨pause:k⟩ is a gap in [PAUSE_EDGES[k-1], PAUSE_EDGES[k]) (the last bucket uncapped); the surface of bucket k is
its lower edge. Here:

  * `N_SENTENCES` read sentences of `WORDS` words from the FLEURS-R English targets (`data/clean/en/text`; FLEURS is
    CC-BY-4.0): letters, spaces, commas and one final period only, no all-caps acronym, and not the transcript of any
    voice prompt of the pool (`data/clean/en/prompt_text`), so no item's prompt reads its own sentence;
  * every sentence twice, one voice prompt for both (`sentence_id`): `marked`, its text with one or two marks
    (`gen.text`), and `control`, the plain sentence; both with `gen.pauses`, so the control's trained meaning is "no gap
    of 0.35 s or more anywhere";
  * `MARKS_PER_BUCKET` marks in each of the eight buckets `BUCKETS` (0.5 - 3.7 s), half after a comma (`at: comma`,
    where a reader may pause anyway) and half mid-phrase (`at: phrase`, after a word with no punctuation, where nobody
    pauses unasked); a mark has two words on each side and two marks of an item are `MIN_MARK_SPACING`+ words apart.

scripts/score/score_pauses.py grades each item from the forced alignment of its plain text.
"""
import os
import random
import re

#: chat_format.PAUSE_EDGES (gabriel, 2026-12-03): ⟨pause:k⟩ = a gap in [PAUSE_EDGES[k-1], PAUSE_EDGES[k]).
PAUSE_EDGES = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)
#: The buckets marked: 2..9 (0.5 - 3.7 s). Bucket 1 (0.35-0.5 s) is ordinary phrasing and bucket 10 (5 s+) uncapped.
BUCKETS = tuple(range(2, 10))
MARKS_PER_BUCKET = 18
#: Sentences with one mark, then sentences with two (one at a comma, one mid-phrase).
N_SINGLE = 48
N_DOUBLE = 48
N_SENTENCES = N_SINGLE + N_DOUBLE
WORDS = (12, 30)
EDGE_WORDS = 2
MIN_MARK_SPACING = 3
SOURCE = "data/clean/en"
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

FAMILY_N = {"pauses": 2 * N_SENTENCES}

_ALLOWED = re.compile(r"[A-Za-z][A-Za-z'\-]*[A-Za-z],?|[A-Za-z],?")
_ACRONYM = re.compile(r"\b[A-Z]{2,}\b")

assert len(BUCKETS) * MARKS_PER_BUCKET == N_SINGLE + 2 * N_DOUBLE


def bucket_range(k):
    """`(lo, hi)` seconds of bucket k (hi None for the uncapped last bucket)."""
    return PAUSE_EDGES[k - 1], (PAUSE_EDGES[k] if k < len(PAUSE_EDGES) else None)


def pause_surface(k):
    """The typed form of ⟨pause:k⟩: its lower edge ("[pause:0.85]")."""
    return f"[pause:{PAUSE_EDGES[k - 1]:g}]"


def sentence_ok(text):
    """One sentence of `WORDS` words, each letters (inner ' or -) with at most a trailing comma, the last one ending in
    the only period; no all-caps acronym."""
    if not text.endswith(".") or _ACRONYM.search(text):
        return False
    words = text[:-1].split(" ")
    return WORDS[0] <= len(words) <= WORDS[1] and all(_ALLOWED.fullmatch(w) for w in words)


_NO_PAUSE_AFTER = frozenset({
    "a", "an", "the", "if", "that", "to", "of", "in", "on", "at", "by", "for", "with", "from", "as",
    "or", "and", "but", "not", "no", "my", "your", "his", "her", "its", "our", "their", "this",
    "these", "those", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
})


def mark_slots(text, at):
    """Word indices a mark may follow: two words on each side, after a comma (`at` = "comma") or after a content word
    without punctuation (`at` = "phrase", avoiding splitting determiners/prepositions/conjunctions from their phrase)."""
    words = text.split()
    idx = range(EDGE_WORDS - 1, len(words) - EDGE_WORDS - 1)
    if at == "comma":
        return [i for i in idx if words[i].endswith(",")]
    return [i for i in idx if not words[i].endswith(",") and words[i].lower() not in _NO_PAUSE_AFTER]


def marked_text(text, marks):
    """`text` with the surface of each mark glued to the word it follows (the training layout)."""
    words = text.split()
    for m in marks:
        words[m["after_word"]] += pause_surface(m["bucket"])
    return " ".join(words)


def make_items(sentences, seed):
    """The items of `sentences` (`[(source_uid, text)]`, eligible and in a fixed order): `N_SENTENCES` drawn with a
    seeded shuffle (the comma-needing slots first), seeded marks, each sentence's `marked` then `control` item."""
    rng = random.Random(seed)
    pool = list(sentences)
    rng.shuffle(pool)
    # slots: (n marks, positions); a double item carries one comma and one phrase mark; singles alternate
    shapes = [("comma",) if i % 2 == 0 else ("phrase",) for i in range(N_SINGLE)] + [("comma", "phrase")] * N_DOUBLE
    order = sorted(range(len(shapes)), key=lambda i: "comma" not in shapes[i])
    chosen = [None] * len(shapes)
    used = set()
    for i in order:
        need = shapes[i]
        for j, (uid, text) in enumerate(pool):
            if j in used or not all(mark_slots(text, at) for at in need):
                continue
            if len(need) == 2 and not any(abs(a - b) >= MIN_MARK_SPACING for a in mark_slots(text, "comma")
                                          for b in mark_slots(text, "phrase")):
                continue
            used.add(j)
            chosen[i] = (uid, text)
            break
        else:
            raise ValueError(f"pauses: no eligible sentence left for a {'+'.join(need)} item")
    buckets = [k for k in BUCKETS for _ in range(MARKS_PER_BUCKET)]
    rng.shuffle(buckets)
    items = []
    for s, ((uid, text), need) in enumerate(zip(chosen, shapes), start=1):
        words = text.split()
        while True:
            pos = [rng.choice(mark_slots(text, at)) for at in need]
            if len(pos) == 1 or abs(pos[0] - pos[1]) >= MIN_MARK_SPACING:
                break
        marks = []
        for at, i in sorted(zip(need, pos), key=lambda x: x[1]):
            k = buckets.pop()
            lo, hi = bucket_range(k)
            marks.append({"after_word": i, "word": words[i], "at": at, "bucket": k, "lo": lo, "hi": hi})
        sid = f"s{s:03d}"
        common = {"text": text, "sentence_id": sid, "n_words": len(words), "source_set": SOURCE,
                  "source_uid": uid}
        items.append({"uttid": f"uttid_{len(items) + 1}", **common, "form": "marked", "marks": marks,
                      "gen": {"pauses": True, "text": marked_text(text, marks)}})
        items.append({"uttid": f"uttid_{len(items) + 1}", **common, "form": "control", "marks": [],
                      "gen": {"pauses": True}})
    return items


def _read_text(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            uid, _, text = line.rstrip("\n").partition(" ")
            if uid:
                out[uid] = text.strip()
    return out


def items_pauses(seed):
    """The family's items from `SOURCE`'s targets, minus every prompt transcript of the pool."""
    texts = _read_text(os.path.join(_REPO, SOURCE, "text"))
    prompts = set(_read_text(os.path.join(_REPO, SOURCE, "prompt_text")).values())
    seen, sentences = set(), []
    for uid, t in texts.items():
        if t in seen or t in prompts or not sentence_ok(t):
            continue
        seen.add(t)
        sentences.append((uid, t))
    return make_items(sentences, seed)
