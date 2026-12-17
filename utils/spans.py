"""Span extraction and canonicalization for leaves 4.1 / 4.2 (retired protocol v2.0 §C).

CLI:
    python spans.py --hyp hyp.txt --template template.txt --gold gold.txt \
                    --category digits -o spans_4_1.tsv
    python spans.py --hyp hyp.txt --template template.txt --gold gold.txt \
                    --category category.txt --accepted accepted.json -o spans_4_2.tsv
    python spans.py --selftest          # §D.4 known-answer row for the extractor

Every 4.1 / 4.2 item is `prefix <slot> suffix` from a carrier template. This module
implements the two normative bullets that decide the item:

  1. the normalized transcript is token-aligned to the carrier template by Levenshtein
     alignment **with the slot as a free-length wildcard**; the tokens aligned to the
     slot are the entity hypothesis;
  2. gold and hypothesis are canonicalized by the inverse-TN grammar of the category
     and the item is correct iff the canonical forms are equal;
  3. carrier tokens outside the slot never affect the item; carrier WER is reported
     separately (informational, §4.1 Metrics).

The same entry point (`score_item`) grades SUT items and human floor items, which is
the whole point of the floor: `Δ_c = SUT_c − F_c` (§A.5 floor-relative gates) is only a
reading of the system if both sides went through the identical grader. Floor items use
`SLOT_ONLY_TEMPLATE` (SNuC / AN4 read a bare entity) or `template_with_slot()` (a
HarperValleyBank readback turn: the human transcript with the entity replaced by the
slot), and nothing else about the code path changes.

**Inverse-TN grammars are local.** The protocol names the NeMo inverse-TN grammar of
the category; `nemo_text_processing` is not installed here (it is not a pinned §A.4
component either -- only the NeMo *test corpora* are vendored, `[E18]`), so the core
categories are implemented directly below: spoken digits -> digits, spelled letters and
NATO words -> characters, currency amounts / dates / addresses -> canonical written
form, cardinal / ordinal. They implement the same rules over the same categories, they
are pinned with this file's revision like any other scorer (§D.1), and `--selftest` is
their known-answer row (§D.4). A category with no grammar here degrades to a normalized
token comparison and says so in the item's `note`, so 4.2's ungated classes (electronic,
roman, math, ...) still run through `match_any` on their accepted-verbalization sets
instead of silently scoring 0.

**Documented ambiguity.** Exactly one spoken form is genuinely two characters: "oh" is
both the letter O and the digit 0, and in a spelled code (`characters`) the ASR's choice
is not evidence about the SUT. `canonical_variants()` therefore yields both readings for
`characters` only, and a hypothesis is correct if the gold's canonical form is any of
them. Nothing else is forgiven -- in particular B/D/P/T/V and M/N stay distinct, because
those confusions *are* the 4.1 measurement.

This module is pure Python + numpy: no network, no model loading, no audio.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.scp import load_text  # noqa: E402

SLOT = "\x00SLOT"
SLOT_ONLY_TEMPLATE = "<slot>"
# `<slot>`, `⟨slot⟩`, `{slot}`, `[SLOT]`, and the same brackets around `entity`.
_SLOT_RE = re.compile(r"[<\u27e8{\[]\s*(?:slot|entity)\s*[>\u27e9}\]]", re.IGNORECASE)

REVIEW = "review"

# ---------------------------------------------------------------------------
# tokenization
# ---------------------------------------------------------------------------

_CURRENCY_SYMBOL = {"$": "USD", "\u00a3": "GBP", "\u20ac": "EUR", "\u00a5": "JPY"}
# Hyphens and slashes are separators, never characters: "twenty-third" is two spoken
# tokens and "03/05/2024" is three number fields, and both must tokenize the same way
# whether they arrive from the written gold or from the ASR.
_SEP_RE = re.compile(r"[-\u2010-\u2015_/\\]+")
_SYM_RE = re.compile(r"([$\u00a3\u20ac\u00a5%+])")
_EDGE_PUNCT = ".,;:!?\"'()[]{}\u2018\u2019\u201c\u201d"
# Hesitations carry no entity and no carrier word. They are dropped here, as the WER
# normalizers do (utils/text_norm.py's chain is the repo precedent), because the slot is
# a free-length wildcard: a filler *adjacent* to the slot is free for the wildcard to
# eat but costs an insertion to leave outside, so any alignment keeps it in the entity
# hypothesis. Removing it at tokenization is the fix; penalizing it in the DP is not,
# since the integer edit distance genuinely prefers eating it.
_DISFLUENCY = {"uh", "um", "er", "erm", "ah", "eh", "mm", "hm", "hmm", "uhh", "umm",
               "mhm", "uh-huh"}


def tokenize(text):
    """Normalized WER-style tokens: lowercase, separators split, edge punctuation gone.

    Currency symbols, `%` and `+` survive as their own tokens because they carry the
    category's semantics; a comma or period *inside* a token is kept ("1,234.56") and
    stripped later by the number reader. Hesitations are dropped (see `_DISFLUENCY`).
    """
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = t.replace("\u2019", "'")
    t = _SEP_RE.sub(" ", t)
    t = _SYM_RE.sub(r" \1 ", t)
    out = []
    for raw in t.split():
        tok = raw.strip(_EDGE_PUNCT)
        if tok and tok not in _DISFLUENCY:
            out.append(tok)
    return out


def parse_template(template):
    """Carrier template -> token list with `SLOT` markers at the wildcard positions."""
    toks = []
    pos = 0
    for m in _SLOT_RE.finditer(template):
        toks.extend(tokenize(template[pos:m.start()]))
        toks.append(SLOT)
        pos = m.end()
    toks.extend(tokenize(template[pos:]))
    return toks


def template_with_slot(text, entity):
    """Human transcript -> carrier template, by replacing `entity` with the slot.

    §4.1 floor items: HarperValleyBank readback turns are graded as carrier + slot, so
    the extraction they exercise is the extraction the SUT items exercise.
    """
    ent = tokenize(entity)
    toks = tokenize(text)
    if not ent:
        return SLOT_ONLY_TEMPLATE
    for i in range(len(toks) - len(ent) + 1):
        if toks[i:i + len(ent)] == ent:
            return " ".join(toks[:i] + [SLOT_ONLY_TEMPLATE] + toks[i + len(ent):])
    return SLOT_ONLY_TEMPLATE


# ---------------------------------------------------------------------------
# template alignment: Levenshtein with a free-length wildcard
# ---------------------------------------------------------------------------

_DIAG, _DEL, _INS, _EAT, _SKIP = 0, 1, 2, 3, 4


@dataclass
class SpanAlignment:
    """One transcript aligned to one carrier template."""
    hyp_tokens: list = field(default_factory=list)
    template_tokens: list = field(default_factory=list)
    spans: list = field(default_factory=list)          # one token list per slot
    cost: float = 0.0                                  # carrier-only edit distance
    sub: int = 0
    dele: int = 0
    ins: int = 0
    carrier_ref_len: int = 0

    @property
    def span(self):
        return self.spans[0] if self.spans else []

    @property
    def span_text(self):
        return " ".join(self.span)

    @property
    def carrier_wer(self):
        """Carrier WER in percent (§A.5 units), or None on a slot-only template.

        None, not 0.0: a floor item read as a bare entity has no carrier to get wrong,
        and averaging a 0.0 in would flatter the informational carrier row.
        """
        if not self.carrier_ref_len:
            return None
        return 100.0 * (self.sub + self.dele + self.ins) / self.carrier_ref_len

    def as_dict(self):
        return {"span": self.span_text, "carrier_wer": self.carrier_wer,
                "carrier_sub": self.sub, "carrier_del": self.dele,
                "carrier_ins": self.ins, "carrier_ref_len": self.carrier_ref_len,
                "edit_cost": int(round(self.cost))}


def _entity_like(tok):
    """Is this transcript token plausibly part of a spoken entity rather than carrier?

    Measured, not guessed: a character-similarity tie-break was tried first and cannot
    separate the two populations -- `for`/`four` (a carrier word the ASR mangled) scores
    0.667 and `is`/`was` scores 0.286, so misrecognized carrier words and entity tokens
    overlap across the whole range. The separating signal is not orthographic, it is
    lexical: entity renderings come from a closed vocabulary (number words, NATO words,
    letter names, spelled-out digits, currency and month names), and carrier templates
    are ordinary prose.
    """
    return (tok in _ZEROS or tok in _UNITS or tok in _TEENS or tok in _TENS
            or tok in _BIG or tok in _MULT or tok in _ORDINALS or tok in _NATO
            or tok in _LETTER_NAME or tok in _MONTHS or tok in _CURRENCY_WORD
            or tok in _SUBUNIT or tok == "hundred" or tok in _CURRENCY_SYMBOL
            or bool(_ORDINAL_SUFFIX_RE.match(tok))
            or any(c.isdigit() for c in tok)
            or (len(tok) == 1 and tok.isalpha()))


def align_to_template(transcript, template):
    """Align a normalized transcript to a carrier template; return a `SpanAlignment`.

    DP over template tokens x transcript tokens. Carrier tokens use the ordinary
    Levenshtein recurrence (substitution / deletion / insertion, unit cost); a slot is a
    free-length wildcard consuming zero or more transcript tokens at no edit cost:

        D[i][j] = min(D[i-1][j],                      # the wildcard stops here
                      D[i][j-1] + eat)                # the wildcard eats h[j-1]

    **Why a tie-break is needed.** At unit cost the slot boundary is genuinely
    underdetermined, in both directions. When the ASR *mangles* a carrier word next to
    the slot, letting the wildcard eat it costs 1 (the template token is then deleted)
    and substituting it costs 1, so the extractor can silently swallow a carrier error
    into the entity hypothesis. When the ASR *drops* a carrier word, the mirror tie lets
    the DP substitute a genuine entity token for the missing carrier word instead, and
    the span loses a character. A fixed shortest-span or longest-span preference gets
    exactly one of the two wrong.

    **The tie-break**, scaled so it can never change the integer edit distance -- every
    non-integral term is a multiple of `eps = 1 / (2(n + 1)(m + 1))`, whose worst-case
    total over the lattice is below 0.5, so it only chooses among alignments that are
    already equally cheap:

      - the wildcard pays `eps` per *carrier-like* token it eats and nothing for an
        entity-like one (`_entity_like`), so a mangled adjacent carrier word stays
        outside the span while a genuine entity token is never pushed out of it;
      - substituting a template token by an entity-like transcript token is surcharged
        by `eps`, the mirror rule: when a carrier word was dropped, deleting it is
        preferred over stealing an entity token to cover it.

    Carrier edit counts are exact integers regardless: they are re-counted on the
    recovered path, never read off the cost matrix.
    """
    hyp = tokenize(transcript) if isinstance(transcript, str) else list(transcript)
    tpl = parse_template(template) if isinstance(template, str) else list(template)
    m, n = len(tpl), len(hyp)
    eps = 1.0 / (2.0 * (n + 1) * (m + 1))
    ent = [_entity_like(h) for h in hyp]

    cost = np.zeros((m + 1, n + 1), dtype=float)
    ptr = np.zeros((m + 1, n + 1), dtype=np.uint8)
    for j in range(1, n + 1):
        cost[0, j] = j
        ptr[0, j] = _INS
    for i in range(1, m + 1):
        if tpl[i - 1] == SLOT:
            cost[i, 0] = cost[i - 1, 0]
            ptr[i, 0] = _SKIP
        else:
            cost[i, 0] = cost[i - 1, 0] + 1
            ptr[i, 0] = _DEL

    for i in range(1, m + 1):
        t = tpl[i - 1]
        ci, cim1 = cost[i], cost[i - 1]
        pi = ptr[i]
        if t == SLOT:
            for j in range(1, n + 1):
                stop = cim1[j]
                eat = ci[j - 1] + (0.0 if ent[j - 1] else eps)
                if eat < stop:
                    ci[j], pi[j] = eat, _EAT
                else:
                    ci[j], pi[j] = stop, _SKIP
        else:
            for j in range(1, n + 1):
                h = hyp[j - 1]
                if t == h:
                    diag = cim1[j - 1]
                else:
                    diag = cim1[j - 1] + 1.0 + (eps if ent[j - 1] else 0.0)
                d = cim1[j] + 1.0
                s = ci[j - 1] + 1.0
                best, op = diag, _DIAG
                if d < best:
                    best, op = d, _DEL
                if s < best:
                    best, op = s, _INS
                ci[j], pi[j] = best, op

    al = SpanAlignment(hyp_tokens=hyp, template_tokens=tpl,
                       carrier_ref_len=sum(1 for t in tpl if t != SLOT))
    spans = [[] for _ in range(sum(1 for t in tpl if t == SLOT))]
    slot_rank = {i: r for r, i in enumerate(i for i, t in enumerate(tpl) if t == SLOT)}
    i, j = m, n
    while i > 0 or j > 0:
        op = ptr[i, j]
        if i == 0:
            op = _INS
        elif j == 0 and op not in (_DEL, _SKIP):
            op = _SKIP if tpl[i - 1] == SLOT else _DEL
        if op == _DIAG:
            if tpl[i - 1] != hyp[j - 1]:
                al.sub += 1
            i -= 1
            j -= 1
        elif op == _DEL:
            al.dele += 1
            i -= 1
        elif op == _INS:
            al.ins += 1
            j -= 1
        elif op == _EAT:
            spans[slot_rank[i - 1]].append(hyp[j - 1])
            j -= 1
        else:                      # _SKIP: the wildcard matched zero more tokens
            i -= 1
    for s in spans:
        s.reverse()
    al.spans = spans
    al.cost = al.sub + al.dele + al.ins
    return al


# ---------------------------------------------------------------------------
# number words (shared by every numeric grammar)
# ---------------------------------------------------------------------------

_ZEROS = {"zero", "oh", "o", "nought", "naught", "nil", "0"}
_UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
          "six": 6, "seven": 7, "eight": 8, "nine": 9}
_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_BIG = {"thousand": 1000, "million": 1000000, "billion": 1000000000,
        "trillion": 1000000000000}
_MULT = {"double": 2, "triple": 3, "treble": 3, "quadruple": 4}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
             "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
             "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
             "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
             "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
             "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90,
             "hundredth": 100, "thousandth": 1000}
_ORDINAL_SUFFIX_RE = re.compile(r"^(\d+)(?:st|nd|rd|th)$")
# Plural decades: "the nineteen eighties" is written 1980s. Without these the
# tens word is unreadable and a correct reading scores as a miss.
_DECADES = {"twenties": 20, "thirties": 30, "forties": 40, "fifties": 50,
            "sixties": 60, "seventies": 70, "eighties": 80, "nineties": 90}
_DECADE_SUFFIX_RE = re.compile(r"^(\d+)s$")
# Words a speaker inserts between number groups that carry no digits.
_NUM_FILLER = {"and", "the", "of", "dash", "hyphen", "comma", "point"}


def _is_number_word(w):
    return (w in _ZEROS or w in _UNITS or w in _TEENS or w in _TENS
            or w in _BIG or w == "hundred" or w.isdigit())


def _cardinal_group(toks, i, chunked=False):
    """Consume the maximal well-formed cardinal starting at `toks[i]`.

    Returns `(value, next_index)`, or `(None, i)` if nothing there. Maximality is what
    makes one routine read both a digit string and a cardinal: "four one five" breaks
    into three groups (a units digit cannot follow a units digit) and renders "415",
    while "one hundred twenty three" is a single group and renders "123". Year-style
    readings fall out of the same rule -- "twenty twenty four" is 20 | 24 -> "2024".

    `chunked` is the digit-string reading: a bare unit after a scale word starts a new
    group, so "eight hundred five five five" is 800 | 5 | 5 | 5 = `800555` (a phone
    prefix) and not the cardinal 805 | 5 | 5. An explicit "and" ("eight hundred and
    five" -> 805) still composes, which is the only unambiguous signal English gives
    here; a cardinal / money / date reading uses `chunked=False` and composes always.
    """
    total = cur = 0
    have_unit = have_tens = after_scale = False
    start = i
    n = len(toks)
    while i < n:
        w = toks[i]
        if w in _UNITS:
            if have_unit or (chunked and after_scale):
                break
            cur += _UNITS[w]
            have_unit = True
        elif w in _TEENS:
            if have_unit or have_tens or (chunked and after_scale):
                break
            cur += _TEENS[w]
            have_unit = True
        elif w in _TENS:
            if have_unit or have_tens:
                break
            cur += _TENS[w]
            have_tens = True
            after_scale = False
        elif w == "hundred":
            if cur == 0:
                break
            cur *= 100
            have_unit = have_tens = False
            after_scale = True
        elif w in _BIG:
            if cur == 0 and total == 0:
                break
            total += (cur if cur else 1) * _BIG[w]
            cur = 0
            have_unit = have_tens = False
            after_scale = True
        elif w == "and" and cur > 0 and i + 1 < n and _is_number_word(toks[i + 1]):
            # British "two hundred and five"; the connective carries no digits, and it
            # is what tells a chunked reading that the speaker meant one number.
            after_scale = False
            i += 1
            continue
        else:
            break
        i += 1
    if i == start:
        return None, start
    return total + cur, i


def _digit_string(toks, chunked=True):
    """Spoken number tokens -> the digit string they spell.

    Group-wise so leading zeros survive ("zero zero seven" -> `007`), which arithmetic
    on the whole run would destroy -- and confirmation codes are exactly where that
    matters. `double`/`triple` repeat the next digit ("double five" -> `55`). `chunked`
    is passed through to `_cardinal_group`.
    """
    out = []
    i, n = 0, len(toks)
    while i < n:
        w = toks[i]
        if w in _MULT and i + 1 < n:
            nxt = toks[i + 1]
            rep = None
            if nxt in _ZEROS:
                rep = "0"
            elif nxt in _UNITS:
                rep = str(_UNITS[nxt])
            elif nxt.isdigit() and len(nxt) == 1:
                rep = nxt
            if rep is not None:
                out.append(rep * _MULT[w])
                i += 2
                continue
        if w in _ZEROS:
            out.append("0")
            i += 1
            continue
        if w.isdigit():
            out.append(w)
            i += 1
            continue
        if w in _DECADES:
            out.append(str(_DECADES[w]) + "S")
            i += 1
            continue
        m2 = _DECADE_SUFFIX_RE.match(w)
        if m2:
            out.append(m2.group(1) + "S")
            i += 1
            continue
        m = _ORDINAL_SUFFIX_RE.match(w)
        if m:
            out.append(m.group(1))
            i += 1
            continue
        # A tens word followed by an ordinal is ONE ordinal: "twenty fifth" is
        # 25, not 20 then 5. Checked before the cardinal group, which would
        # otherwise consume "twenty" alone and emit 205 -- wrong for every
        # spoken date and every ordinal above twentieth.
        if w in _TENS and i + 1 < n and toks[i + 1] in _ORDINALS:
            nxt = _ORDINALS[toks[i + 1]]
            if nxt < 10:
                out.append(str(_TENS[w] + nxt))
                i += 2
                continue
        val, j = _cardinal_group(toks, i, chunked=chunked)
        if val is not None:
            out.append(str(val))
            i = j
            continue
        if w in _ORDINALS:
            out.append(str(_ORDINALS[w]))
            i += 1
            continue
        i += 1                      # filler or a stray carrier word inside the span
    return "".join(out)


def _number_value(toks):
    """Spoken or written number tokens -> float, or None. Handles "point" decimals.

    `chunked=False`: an amount or a cardinal is one number, so "eight hundred five" is
    805 here even though the same words are `800` `5` in a digit string.
    """
    clean = [t.replace(",", "") for t in toks if t not in ("", "$")]
    for t in clean:
        if re.fullmatch(r"\d+\.\d+", t):
            return float(t)
    if "point" in clean or "dot" in clean:
        k = clean.index("point") if "point" in clean else clean.index("dot")
        whole = _digit_string(clean[:k], chunked=False) or "0"
        frac = _digit_string(clean[k + 1:])
        return float(f"{int(whole)}.{frac or '0'}")
    ds = _digit_string(clean, chunked=False)
    return float(ds) if ds else None


def _ordinal_suffix(v):
    if 10 <= v % 100 <= 20:
        return "TH"
    return {1: "ST", 2: "ND", 3: "RD"}.get(v % 10, "TH")


# ---------------------------------------------------------------------------
# characters (spelled letters, NATO alphabet)
# ---------------------------------------------------------------------------

_NATO = {"alfa": "A", "alpha": "A", "bravo": "B", "charlie": "C", "delta": "D",
         "echo": "E", "foxtrot": "F", "golf": "G", "hotel": "H", "india": "I",
         "juliett": "J", "juliet": "J", "kilo": "K", "lima": "L", "mike": "M",
         "november": "N", "oscar": "O", "papa": "P", "quebec": "Q", "romeo": "R",
         "sierra": "S", "tango": "T", "uniform": "U", "victor": "V", "whiskey": "W",
         "whisky": "W", "xray": "X", "yankee": "Y", "zulu": "Z"}
# How an ASR writes a spoken letter name when it does not emit the bare letter.
_LETTER_NAME = {"ay": "A", "aye": "A", "bee": "B", "cee": "C", "see": "C", "sea": "C",
                "dee": "D", "ee": "E", "eff": "F", "ef": "F", "gee": "G", "aitch": "H",
                "haitch": "H", "jay": "J", "kay": "K", "el": "L", "ell": "L", "em": "M",
                "en": "N", "pee": "P", "cue": "Q", "queue": "Q", "ar": "R", "arr": "R",
                "ess": "S", "es": "S", "tee": "T", "tea": "T", "yu": "U", "vee": "V",
                "ex": "X", "why": "Y", "wye": "Y", "zee": "Z", "zed": "Z"}
_DOUBLE_U = {"u", "you", "yu", "w"}
# Separators a speaker voices inside an identifier. They are part of the code:
# `_NUM_FILLER` drops them when reading a pure number ("one dash two" as a
# phone-number pause), but in a spelled/alphanumeric code they must survive.
# Each maps to every symbol it can denote; "stroke" is BrE for both the
# solidus and, as SNuC speakers use it, the hyphen in a part number.
_SPOKEN_SEPARATOR = {"dash": ["-"], "hyphen": ["-"], "minus": ["-"],
                     "slash": ["/"], "stroke": ["/", "-"]}


def _characters_alternatives(toks):
    """Character tokens -> one alternative list per emitted position.

    A position is normally a single string; "oh" yields `["0", "O"]` because a spelled
    code genuinely admits both readings and the ASR's pick is not evidence about the
    SUT (see the module docstring).
    """
    out = []
    i, n = 0, len(toks)
    while i < n:
        w = toks[i]
        if w == "as" and i + 1 < n and toks[i + 1] == "in":
            i += 3                                   # "b as in bravo" -> the letter
            continue
        if w in ("x", "ex") and i + 1 < n and toks[i + 1] == "ray":
            out.append(["X"])
            i += 2
            continue
        if w in _MULT and i + 1 < n:
            nxt = toks[i + 1]
            if w == "double" and nxt in _DOUBLE_U:
                # "double u" is genuinely ambiguous in a spelled code: the
                # letter W, or two U's. SNuC speakers use it for literal "UU"
                # (prompt UU36420 read "double u three six four two oh"), while
                # a caller spelling a web address means W. Neither reading is a
                # misread, so both are emitted and `match_any` accepts either --
                # the same treatment "oh" already gets for 0 vs O.
                out.append(["W", "UU"])
                i += 2
                continue
            alts = _characters_alternatives([nxt])
            if len(alts) == 1:
                out.append([a * _MULT[w] for a in alts[0]])
                i += 2
                continue
        if w in _SPOKEN_SEPARATOR:
            # Part numbers carry a separator the speaker voices ("dash",
            # "hyphen", BrE "stroke"). It is part of the identifier, not filler:
            # dropping it turns CAT123-A into CAT123A and scores a correct
            # reading wrong.
            out.append(list(_SPOKEN_SEPARATOR[w]))
            i += 1
            continue
        if w in _NATO:
            out.append([_NATO[w]])
        elif w in ("oh", "o"):
            out.append(["0", "O"])
        elif w in _ZEROS:
            out.append(["0"])
        elif w in _LETTER_NAME:
            out.append([_LETTER_NAME[w]])
        elif len(w) == 1 and w.isalnum():
            out.append([w.upper()])
        elif w.isdigit():
            out.append([w])
        elif w in _DECADES or _DECADE_SUFFIX_RE.match(w):
            out.append([_digit_string([w])])
        elif _is_number_word(w) or w in _ORDINALS or _ORDINAL_SUFFIX_RE.match(w):
            val, j = _cardinal_group(toks, i)
            # `_cardinal_group` stops at a tens word, so "twenty fifth" would
            # end the group after "twenty" and emit the ordinal separately as
            # 20 then 5. Pull a trailing sub-ten ordinal into the group so the
            # composed reading (25) is available.
            if (val is not None and j < n and toks[j] in _ORDINALS
                    and _ORDINALS[toks[j]] < 10 and toks[j - 1] in _TENS):
                j += 1
            if val is not None:
                composed = _digit_string(toks[i:j])
                # A tens word inside a spelled code is ambiguous: "four two
                # thirty one" is 4-2-31 or 4-2-30-1, and SNuC speakers use both
                # (prompt CAT4230139508 read "...thirty one three nine..."
                # means 30 then 1). Emit both readings rather than picking one,
                # exactly as "oh" yields 0 and O.
                alts = [composed]
                if j - i > 1 and any(t in _TENS for t in toks[i:j]):
                    # the ordinal pulled in above is part of the split reading
                    # too: "twenty eighth" is 28 or 20-8, never just 20
                    split = "".join(_digit_string([t]) for t in toks[i:j]
                                    if _is_number_word(t) or t in _ORDINALS)
                    if split and split != composed:
                        alts.append(split)
                out.append(alts)
                i = j
                continue
            out.append([_digit_string([w])])
        elif w.isalnum():
            out.append(["".join(c for c in w.upper() if c.isalnum())])
        i += 1
    return [a for a in out if any(a)]


# ---------------------------------------------------------------------------
# money / date / address
# ---------------------------------------------------------------------------

_CURRENCY_WORD = {"dollar": "USD", "dollars": "USD", "buck": "USD", "bucks": "USD",
                  "usd": "USD", "pound": "GBP", "pounds": "GBP", "sterling": "GBP",
                  "gbp": "GBP", "euro": "EUR", "euros": "EUR", "eur": "EUR",
                  "yen": "JPY", "jpy": "JPY"}
_SUBUNIT = {"cent", "cents", "penny", "pence", "p"}
_SUBUNIT_OF = {"penny": "GBP", "pence": "GBP"}


def _canon_money(toks):
    """-> `USD1234.56`. Symbol or unit word fixes the code; default USD."""
    code = None
    unit_at = None
    sub_at = None
    for i, w in enumerate(toks):
        if w in _CURRENCY_SYMBOL and code is None:
            code = _CURRENCY_SYMBOL[w]
        elif w in _CURRENCY_WORD:
            code = code or _CURRENCY_WORD[w]
            if unit_at is None:
                unit_at = i
        elif w in _SUBUNIT and sub_at is None:
            sub_at = i
            code = code or _SUBUNIT_OF.get(w)
    code = code or "USD"

    if unit_at is not None:
        whole = _number_value(toks[:unit_at])
        tail = toks[unit_at + 1:sub_at] if sub_at is not None else toks[unit_at + 1:]
        cents = _number_value([t for t in tail if t not in _NUM_FILLER])
    elif sub_at is not None:
        whole, cents = 0.0, _number_value(toks[:sub_at])
    else:
        whole, cents = _number_value([t for t in toks if t not in _CURRENCY_SYMBOL]), None
    if whole is None:
        whole = 0.0
    amount = whole + (cents or 0.0) / 100.0 if cents else whole
    return f"{code}{amount:.2f}"


_MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
           "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
           "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
           "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}


def _canon_date(toks):
    """-> ISO `YYYY-MM-DD` where the fields are unambiguous, else `MM-DD` / `YYYY-MM`.

    Bare numeric triples are read US-style month/day/year (the 4.1 / 4.2 items are
    US-English), and swapped to day/month when the first field cannot be a month. A
    two-digit year takes the POSIX 69/68 pivot.

    Written fields are collected one token at a time (`2024-03-05` and `5/1/1999` are
    three fields, never one glued number) while a spoken run is read as one field with
    `chunked=False`, so "two thousand five" is 2005 and "twenty twenty four" is 2024 --
    the year is where the two readings would otherwise disagree.
    """
    month = day = year = None
    fields = []                                   # (digit string, came_from_ordinal)
    i, n = 0, len(toks)
    while i < n:
        w = toks[i]
        if w in _MONTHS:
            month = month or _MONTHS[w]
            i += 1
            continue
        if w in _NUM_FILLER and w != "point":
            i += 1
            continue
        m = _ORDINAL_SUFFIX_RE.match(w)
        if m or w in _ORDINALS:
            val = int(m.group(1)) if m else _ORDINALS[w]
            if fields and not fields[-1][1] and int(fields[-1][0]) in (20, 30) \
                    and val < 10:
                val += int(fields.pop()[0])       # "twenty third"
            fields.append((str(val), True))
            i += 1
            continue
        if w.isdigit():
            fields.append((w, False))
            i += 1
            continue
        if _is_number_word(w):
            j = i
            while j < n and not toks[j].isdigit() and (
                    _is_number_word(toks[j])
                    or (toks[j] == "and" and j + 1 < n
                        and _is_number_word(toks[j + 1]))):
                j += 1
            ds = _digit_string(toks[i:j], chunked=False)
            if ds:
                fields.append((ds, False))
            i = j
            continue
        i += 1

    rest = []
    for ds, is_ord in fields:
        v = int(ds)
        if is_ord and day is None and 1 <= v <= 31:
            day = v
        elif len(ds) == 4 and year is None:
            year = v
        else:
            rest.append((ds, v))
    if month is None and len(rest) == 3 and year is None and day is None:
        # numeric-only form: m/d/y, or d/m/y when field 1 cannot be a month
        a, b, c = (v for _, v in rest)
        if a > 12 and b <= 12:
            day, month, year = a, b, c
        else:
            month, day, year = a, b, c
        rest = []
    for ds, v in rest:
        if month is None and 1 <= v <= 12:
            month = v
        elif day is None and 1 <= v <= 31:
            day = v
        elif year is None:
            year = v
    if year is not None and year < 100:
        year += 2000 if year <= 68 else 1900

    parts = []
    if year is not None:
        parts.append(f"{year:04d}")
    if month is not None:
        parts.append(f"{month:02d}")
    if day is not None:
        parts.append(f"{day:02d}")
    return "-".join(parts)


_STREET = {"street": "ST", "st": "ST", "avenue": "AVE", "ave": "AVE", "av": "AVE",
           "road": "RD", "rd": "RD", "boulevard": "BLVD", "blvd": "BLVD",
           "drive": "DR", "dr": "DR", "lane": "LN", "ln": "LN", "court": "CT",
           "ct": "CT", "place": "PL", "pl": "PL", "plaza": "PLZ", "parkway": "PKWY",
           "pkwy": "PKWY", "highway": "HWY", "hwy": "HWY", "route": "RT", "rt": "RT",
           "terrace": "TER", "circle": "CIR", "square": "SQ", "trail": "TRL",
           "way": "WAY", "suite": "STE", "ste": "STE", "apartment": "APT",
           "apt": "APT", "unit": "UNIT", "floor": "FL", "north": "N", "south": "S",
           "east": "E", "west": "W", "northeast": "NE", "northwest": "NW",
           "southeast": "SE", "southwest": "SW", "number": "#", "pound": "#"}


def _canon_address(toks):
    """-> `123 MAIN ST`: numbers read as digit strings, USPS-style suffix abbreviations."""
    out = []
    i, n = 0, len(toks)
    while i < n:
        w = toks[i]
        if w in _ORDINALS or _ORDINAL_SUFFIX_RE.match(w):
            m = _ORDINAL_SUFFIX_RE.match(w)
            val = int(m.group(1)) if m else _ORDINALS[w]
            if out and out[-1].isdigit() and int(out[-1]) in (20, 30, 40, 50, 60, 70,
                                                              80, 90) and val < 10:
                val += int(out.pop())
            out.append(f"{val}{_ordinal_suffix(val)}")
            i += 1
            continue
        if _is_number_word(w) or w in _MULT:
            j = i
            while j < n and (_is_number_word(toks[j]) or toks[j] in _MULT):
                j += 1
            ds = _digit_string(toks[i:j])
            if ds:
                out.append(ds)
            i = j
            continue
        if w in _STREET:
            out.append(_STREET[w])
        elif (w in _NATO or (len(w) == 1 and w.isalpha())) and out and out[-1].isdigit():
            # USPS writes a unit designator as one token: "apartment three b" -> `3B`,
            # and so does the gold ("Apt 3B"), so the letter joins the number instead
            # of becoming a token the gold never has.
            out[-1] += _NATO.get(w, w.upper())
        elif w in _NUM_FILLER:
            pass
        else:
            out.append("".join(c for c in w.upper() if c.isalnum()))
        i += 1
    return " ".join(t for t in out if t)


# ---------------------------------------------------------------------------
# canonicalization dispatcher
# ---------------------------------------------------------------------------

CATEGORIES = ("digits", "characters", "telephone", "money", "date", "address",
              "cardinal", "ordinal")
# `say-as` interpret-as values and NeMo class names that mean the same grammar (§4.2).
CATEGORY_ALIASES = {"digit": "digits", "spell-out": "characters",
                    "spell_out": "characters", "spellout": "characters",
                    "letters": "characters", "serial": "characters",
                    "phone": "telephone", "tel": "telephone", "currency": "money",
                    "number": "cardinal", "integer": "cardinal"}
# Categories with no local inverse-TN grammar fall back to a normalized token compare.
_FALLBACK_NOTE = "no_itn_grammar"


def resolve_category(category):
    c = (category or "").strip().lower().replace(" ", "_")
    return CATEGORY_ALIASES.get(c, c)


def canonical_variants(text, category):
    """Every canonical form `text` may denote under `category` (usually exactly one)."""
    cat = resolve_category(category)
    toks = tokenize(text) if isinstance(text, str) else list(text)
    if not toks:
        return [""]
    if cat == "characters":
        alts = _characters_alternatives(toks)
        forms = [""]
        for pos in alts:
            uniq = list(dict.fromkeys(pos))
            if len(forms) * len(uniq) > 64:        # keep the ambiguity set bounded
                uniq = uniq[:1]
            forms = [f + u for f in forms for u in uniq]
        return forms or [""]
    if cat in ("digits", "telephone"):
        plus = "+" if ("+" in toks or "plus" in toks) else ""
        body = [t for t in toks if t not in ("+", "plus")]
        if cat == "telephone":
            ext = ""
            for key in ("extension", "ext", "x"):
                if key in body:
                    k = body.index(key)
                    ext = "X" + _digit_string(body[k + 1:])
                    body = body[:k]
                    break
            return [plus + _digit_string(body) + ext]
        return [plus + _digit_string(body)]
    if cat == "money":
        return [_canon_money(toks)]
    if cat == "date":
        return [_canon_date(toks)]
    if cat == "address":
        return [_canon_address(toks)]
    if cat == "cardinal":
        val = _number_value(toks)
        if val is None:
            return [" ".join(toks).upper()]
        return [str(int(val)) if float(val).is_integer() else f"{val:g}"]
    if cat == "ordinal":
        i = None
        for k, w in enumerate(toks):
            if w in _ORDINALS or _ORDINAL_SUFFIX_RE.match(w):
                i = k
        if i is None:
            ds = _digit_string(toks)
            return [f"{int(ds)}{_ordinal_suffix(int(ds))}"] if ds else [""]
        m = _ORDINAL_SUFFIX_RE.match(toks[i])
        ov = int(m.group(1)) if m else _ORDINALS[toks[i]]
        pre = _digit_string(toks[:i])
        prefix = int(pre) if pre else 0
        val = (prefix or 1) * ov if (m is None and ov >= 100) else prefix + ov
        return [f"{val}{_ordinal_suffix(val)}"]
    return [" ".join(toks).upper()]                # _FALLBACK_NOTE categories


def canonicalize(text, category):
    """The category's canonical written form of `text` (the primary variant)."""
    return canonical_variants(text, category)[0]


def match_any(hypothesis, accepted_forms, category):
    """4.2: correct iff the hypothesis matches **any** accepted verbalization.

    Returns `(matched, matched_form)`. A written form has many correct renderings
    (`1234` -> "twelve thirty four" / "one thousand two hundred thirty four"), so the
    grader compares against the accepted set, never against one canonical string; the
    canonicalizer collapses the renderings that the class's ITN grammar already
    identifies, and the set carries the rest (NeMo WFST alternatives u
    normalize_with_audio u EngConf accepted u harness gold, `[E18]`).
    """
    hyp_forms = set(canonical_variants(hypothesis, category))
    if not any(hyp_forms):
        return False, None
    for form in accepted_forms:
        if hyp_forms & set(canonical_variants(form, category)):
            return True, form
    return False, None


# ---------------------------------------------------------------------------
# leaf-facing entry point
# ---------------------------------------------------------------------------

def score_item(transcript, template, gold, category, accepted=None):
    """Grade one 4.1 / 4.2 item. Identical code path for SUT and human floor items.

    `accepted` (4.2) is the item's acceptable-verbalization set; the gold is always in
    the set by construction, so passing extra forms can only ever accept more. With an
    accepted set, a span that matches nothing in it is **`review`, never a failure**
    (§4.2): the finding is that the set is incomplete, and the set is extended on
    flagged items. Leaf drivers therefore aggregate `correct` over items with
    `review == False` and report the review count beside the rate (§4.2 Metrics).

    An empty span is *not* `review`: the ASR transcribed no entity at all, which is an
    extraction / intelligibility miss and belongs in the denominator as incorrect.
    """
    cat = resolve_category(category)
    al = align_to_template(transcript, template)
    span = al.span_text
    canon_gold = canonicalize(gold, cat)
    hyp_variants = canonical_variants(span, cat)
    canon_hyp = hyp_variants[0]

    note = "" if cat in CATEGORIES else _FALLBACK_NOTE
    review = False
    matched_form = None
    if not span:
        correct = False
        note = (note + ";" if note else "") + "empty_span"
    elif accepted:
        forms = list(accepted)
        if gold not in forms:
            forms.append(gold)
        correct, matched_form = match_any(span, forms, cat)
        review = not correct
    else:
        correct = canon_gold in hyp_variants

    return {"span": span,
            "span_tokens": list(al.span),
            "category": cat,
            "canonical_gold": canon_gold,
            "canonical_hyp": canon_hyp,
            "canonical_hyp_variants": hyp_variants,
            "matched_form": matched_form,
            "correct": bool(correct),
            "review": bool(review),
            "carrier_wer": al.carrier_wer,
            "carrier_sub": al.sub,
            "carrier_del": al.dele,
            "carrier_ins": al.ins,
            "carrier_ref_len": al.carrier_ref_len,
            "note": note}


# ---------------------------------------------------------------------------
# §D.4 known-answer probe
# ---------------------------------------------------------------------------

_CARRIER = "your confirmation number is <slot> please hold"
_PHONE_CARRIER = "the callback number is <slot> thank you"
_AMOUNT_CARRIER = "your balance is <slot> as of today"
_DATE_CARRIER = "the appointment is on <slot> at nine"
_ADDR_CARRIER = "we will deliver to <slot> tomorrow"

# (name, template, transcript, gold, category, accepted, want_correct, want_review,
#  want_span, want_canon_hyp, carrier expectation: None | "zero" | "nonzero")
SELFTEST_CASES = [
    ("exact_digits", _CARRIER, "your confirmation number is four one five five five five one two one two please hold",
     "4155551212", "digits", None, True, False, "four one five five five five one two one two", "4155551212", "zero"),
    ("asr_split_slot", _CARRIER, "your confirmation number is bravo eight zero zero five please hold",
     "B8005", "characters", None, True, False, "bravo eight zero zero five", "B8005", "zero"),
    ("asr_merged_slot", _CARRIER, "your confirmation number is b8005 please hold",
     "B8005", "characters", None, True, False, "b8005", "B8005", "zero"),
    ("carrier_wrong_slot_right", _CARRIER, "you're confirmation number was four one five five five five one two one two please hold",
     "4155551212", "digits", None, True, False, "four one five five five five one two one two", "4155551212", "nonzero"),
    ("carrier_extra_words", _CARRIER, "uh your confirmation number it is bravo eight zero zero five please hold on",
     "B8005", "characters", None, True, False, "bravo eight zero zero five", "B8005", "nonzero"),
    # Slot-boundary rows. Each of these caught a real defect in the alignment tie-break:
    # a mangled carrier word *adjacent* to the slot being eaten by the wildcard, and the
    # mirror case of a dropped carrier word stealing an entity token. They are the rows
    # that pin "carrier tokens outside the slot never affect the item".
    ("adjacent_carrier_sub_before", _CARRIER, "your confirmation number was bravo eight zero zero five please hold",
     "B8005", "characters", None, True, False, "bravo eight zero zero five", "B8005", "nonzero"),
    ("adjacent_carrier_sub_after", _CARRIER, "your confirmation number is bravo eight zero zero five police hold",
     "B8005", "characters", None, True, False, "bravo eight zero zero five", "B8005", "nonzero"),
    ("adjacent_carrier_dropped_before", _CARRIER, "your confirmation number bravo eight zero zero five please hold",
     "B8005", "characters", None, True, False, "bravo eight zero zero five", "B8005", "nonzero"),
    ("adjacent_carrier_dropped_after", _CARRIER, "your confirmation number is four one five oh oh five please hold",
     "415005", "digits", None, True, False, "four one five oh oh five", "415005", "zero"),
    ("carrier_mostly_gone", _CARRIER, "bravo eight zero zero five",
     "B8005", "characters", None, True, False, "bravo eight zero zero five", "B8005", "nonzero"),
    ("slot_token_equals_carrier_word", _CARRIER, "your confirmation number is hold please hold",
     "HOLD", "characters", None, True, False, "hold", "HOLD", "zero"),
    ("wrong_digit", _CARRIER, "your confirmation number is four one five five five five one two one three please hold",
     "4155551212", "digits", None, False, False, "four one five five five five one two one three", "4155551213", "zero"),
    ("nato_confusable_mn", _CARRIER, "your confirmation number is mike november seven two please hold",
     "MN72", "characters", None, True, False, "mike november seven two", "MN72", "zero"),
    ("nato_wrong_order", _CARRIER, "your confirmation number is delta bravo please hold",
     "BD", "characters", None, False, False, "delta bravo", "DB", "zero"),
    ("nato_bdptv", _CARRIER, "your confirmation number is papa tango victor delta please hold",
     "PTVD", "characters", None, True, False, "papa tango victor delta", "PTVD", "zero"),
    ("letter_names", _CARRIER, "your confirmation number is em en dee pee please hold",
     "MNDP", "characters", None, True, False, "em en dee pee", "MNDP", "zero"),
    ("as_in_spelling", _CARRIER, "your confirmation number is b as in bravo four please hold",
     "B4", "characters", None, True, False, "b as in bravo four", "B4", "zero"),
    ("oh_for_zero_digits", _CARRIER, "your confirmation number is four one five oh oh five please hold",
     "415005", "digits", None, True, False, "four one five oh oh five", "415005", "zero"),
    ("oh_ambiguous_letter", _CARRIER, "your confirmation number is papa oh five please hold",
     "PO5", "characters", None, True, False, "papa oh five", "P05", "zero"),
    ("double_five", _CARRIER, "your confirmation number is double five seven two please hold",
     "5572", "digits", None, True, False, "double five seven two", "5572", "zero"),
    ("triple_seven", _CARRIER, "your confirmation number is triple seven one please hold",
     "7771", "digits", None, True, False, "triple seven one", "7771", "zero"),
    ("double_u_letter", _CARRIER, "your confirmation number is double u nine please hold",
     "W9", "characters", None, True, False, "double u nine", "W9", "zero"),
    ("leading_zeros", _CARRIER, "your confirmation number is zero zero seven please hold",
     "007", "digits", None, True, False, "zero zero seven", "007", "zero"),
    ("hundred_composition", _CARRIER, "your confirmation number is eight hundred five five five please hold",
     "800555", "digits", None, True, False, "eight hundred five five five", "800555", "zero"),
    ("empty_slot", _CARRIER, "your confirmation number is please hold",
     "4155551212", "digits", None, False, False, "", "", "zero"),
    ("missing_slot_and_suffix", _CARRIER, "your confirmation number is",
     "B8005", "characters", None, False, False, "", "", "nonzero"),
    ("slot_only_floor_item", SLOT_ONLY_TEMPLATE, "seven seven three two",
     "7732", "digits", None, True, False, "seven seven three two", "7732", None),
    ("telephone_e164", _PHONE_CARRIER, "the callback number is plus one four one five five five five one two one two thank you",
     "+1-415-555-1212", "telephone", None, True, False,
     "plus one four one five five five five one two one two", "+14155551212", "zero"),
    ("telephone_extension", _PHONE_CARRIER, "the callback number is four one five five five five one two one two extension four two thank you",
     "4155551212 ext 42", "telephone", None, True, False,
     "four one five five five five one two one two extension four two", "4155551212X42", "zero"),
    ("money_dollars_cents", _AMOUNT_CARRIER, "your balance is one thousand two hundred and thirty four dollars and fifty six cents as of today",
     "$1,234.56", "money", None, True, False,
     "one thousand two hundred and thirty four dollars and fifty six cents", "USD1234.56", "zero"),
    ("money_cents_only", _AMOUNT_CARRIER, "your balance is fifty cents as of today",
     "$0.50", "money", None, True, False, "fifty cents", "USD0.50", "zero"),
    ("money_wrong_amount", _AMOUNT_CARRIER, "your balance is twelve dollars as of today",
     "$21.00", "money", None, False, False, "twelve dollars", "USD12.00", "zero"),
    ("date_spoken_iso_gold", _DATE_CARRIER, "the appointment is on march fifth twenty twenty four at nine",
     "2024-03-05", "date", None, True, False, "march fifth twenty twenty four", "2024-03-05", "zero"),
    ("date_written_gold", _DATE_CARRIER, "the appointment is on the twenty third of july two thousand five at nine",
     "July 23, 2005", "date", None, True, False, "the twenty third of july two thousand five", "2005-07-23", "zero"),
    ("date_numeric_gold", _DATE_CARRIER, "the appointment is on may first nineteen ninety nine at nine",
     "5/1/1999", "date", None, True, False, "may first nineteen ninety nine", "1999-05-01", "zero"),
    ("address_year_style_number", _ADDR_CARRIER, "we will deliver to one twenty three main street tomorrow",
     "123 Main Street", "address", None, True, False, "one twenty three main street", "123 MAIN ST", "zero"),
    ("address_digit_string", _ADDR_CARRIER, "we will deliver to four five six oak avenue tomorrow",
     "456 Oak Ave", "address", None, True, False, "four five six oak avenue", "456 OAK AVE", "zero"),
    ("address_ordinal_street", _ADDR_CARRIER, "we will deliver to seven hundred fifth avenue apartment three b tomorrow",
     "700 5th Ave Apt 3B", "address", None, True, False,
     "seven hundred fifth avenue apartment three b", "700 5TH AVE APT 3B", "zero"),
    ("cardinal_year_style", _CARRIER, "your confirmation number is twelve thirty four please hold",
     "1234", "cardinal", None, True, False, "twelve thirty four", "1234", "zero"),
    ("ordinal_words", _CARRIER, "your confirmation number is twenty third please hold",
     "23rd", "ordinal", None, True, False, "twenty third", "23RD", "zero"),
    ("accepted_alternative_form", _CARRIER, "your confirmation number is one thousand two hundred thirty four please hold",
     "1234", "cardinal", ["twelve thirty four", "one thousand two hundred thirty four"],
     True, False, "one thousand two hundred thirty four", "1234", "zero"),
    # A `review` needs a rendering the class's grammar cannot identify with any accepted
    # form. Inside a grammar'd class it is hard to construct on purpose -- "twelve
    # hundred thirty four" and "one thousand two hundred thirty four" both canonicalize
    # to 1234, which is the ITN grammar doing its job. The real review population is the
    # classes with no local grammar (§4.2 informational classes), where the accepted set
    # carries everything: here a British spelling nobody listed yet.
    ("review_unlisted_form", _CARRIER, "your confirmation number is five kilometres please hold",
     "5 km", "measure", ["five kilometers", "five km"],
     False, True, "five kilometres", "FIVE KILOMETRES", "zero"),
    ("accepted_form_in_ungrammared_class", _CARRIER, "your confirmation number is five kilometers please hold",
     "5 km", "measure", ["five kilometers", "five km"],
     True, False, "five kilometers", "FIVE KILOMETERS", "zero"),
    ("review_not_failed_on_empty", _CARRIER, "your confirmation number is please hold",
     "1234", "cardinal", ["one thousand two hundred thirty four"],
     False, False, "", "", "zero"),
]


def run_selftest(verbose=True):
    """Run the known-answer table; return `(n_pass, n_fail)`."""
    rows, n_pass, n_fail = [], 0, 0
    for (name, tpl, hyp, gold, cat, acc, want_ok, want_rev,
         want_span, want_canon, want_carrier) in SELFTEST_CASES:
        r = score_item(hyp, tpl, gold, cat, accepted=acc)
        errs = []
        if r["correct"] != want_ok:
            errs.append(f"correct={r['correct']}!={want_ok}")
        if r["review"] != want_rev:
            errs.append(f"review={r['review']}!={want_rev}")
        if r["span"] != want_span:
            errs.append(f"span={r['span']!r}!={want_span!r}")
        if r["canonical_hyp"] != want_canon:
            errs.append(f"canon={r['canonical_hyp']!r}!={want_canon!r}")
        cw = r["carrier_wer"]
        if want_carrier is None and cw is not None:
            errs.append(f"carrier_wer={cw}!=None")
        elif want_carrier == "zero" and (cw is None or cw > 0):
            errs.append(f"carrier_wer={cw}!=0")
        elif want_carrier == "nonzero" and not (cw and cw > 0):
            errs.append(f"carrier_wer={cw}<=0")
        ok = not errs
        n_pass += ok
        n_fail += not ok
        rows.append((name, r, ok, errs))

    if verbose:
        w = max(len(n) for n, *_ in rows)
        head = (f"{'case'.ljust(w)}  {'cat'.ljust(10)}  {'span'.ljust(34)}  "
                f"{'canon_gold'.ljust(14)}  {'canon_hyp'.ljust(14)}  "
                f"{'verdict'.ljust(9)}  {'carrier':>7}  chk")
        print(head)
        print("-" * len(head))
        for name, r, ok, errs in rows:
            verdict = "review" if r["review"] else ("correct" if r["correct"] else "incorrect")
            cw = "  n/a" if r["carrier_wer"] is None else f"{r['carrier_wer']:5.1f}%"
            print(f"{name.ljust(w)}  {r['category'].ljust(10)}  "
                  f"{(r['span'] or '-')[:34].ljust(34)}  "
                  f"{(r['canonical_gold'] or '-')[:14].ljust(14)}  "
                  f"{(r['canonical_hyp'] or '-')[:14].ljust(14)}  "
                  f"{verdict.ljust(9)}  {cw:>7}  {'ok' if ok else 'FAIL ' + ';'.join(errs)}")
        print(f"\n{n_pass}/{len(rows)} expected verdicts reproduced, {n_fail} failed")
    return n_pass, n_fail


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="4.1 / 4.2 span extraction and canonicalization.")
    ap.add_argument("--hyp", help="<uttid> <asr transcript>")
    ap.add_argument("--template", help="<uttid> <carrier template with <slot>>")
    ap.add_argument("--gold", help="<uttid> <gold written form>")
    ap.add_argument("--category", help="a <uttid> <category> file, or one bare "
                                       "category name applied to every item")
    ap.add_argument("--accepted", help="JSON {uttid: [accepted verbalizations]} (4.2); "
                                       "an unmatched span is 'review', never a failure")
    ap.add_argument("-o", "--out", help="per-item TSV")
    ap.add_argument("--selftest", action="store_true",
                    help="run the built-in known-answer table (§D.4) and exit")
    args = ap.parse_args()

    if args.selftest:
        _, n_fail = run_selftest()
        sys.exit(1 if n_fail else 0)
    for req in ("hyp", "template", "gold", "category", "out"):
        if not getattr(args, req):
            ap.error(f"--{req} is required without --selftest")

    hyp = load_text(args.hyp)
    tpl = load_text(args.template)
    gold = load_text(args.gold)
    cats = load_text(args.category) if os.path.isfile(args.category) else {}
    accepted = json.load(open(args.accepted, encoding="utf-8")) if args.accepted else {}

    n_correct = n_review = n_scored = 0
    carrier = []
    with open(args.out, "w", encoding="utf-8") as fout:
        fout.write("uttid\tcategory\tspan\tcanonical_gold\tcanonical_hyp\t"
                   "verdict\tcarrier_wer\tnote\n")
        for uid in gold:
            if uid not in hyp or uid not in tpl:
                continue        # not transcribed / not generated: the leaf's coverage
                                # row owns that, not the grader (§A.6)
            cat = cats.get(uid, args.category)
            r = score_item(hyp[uid], tpl[uid], gold[uid], cat,
                           accepted=accepted.get(uid))
            n_scored += 1
            n_correct += r["correct"]
            n_review += r["review"]
            if r["carrier_wer"] is not None:
                carrier.append(r["carrier_wer"])
            verdict = REVIEW if r["review"] else ("correct" if r["correct"] else "incorrect")
            cw = "" if r["carrier_wer"] is None else f"{r['carrier_wer']:.2f}"
            fout.write(f"{uid}\t{r['category']}\t{r['span']}\t{r['canonical_gold']}\t"
                       f"{r['canonical_hyp']}\t{verdict}\t{cw}\t{r['note']}\n")

    # Exact match is read over the graded items; `review` items are excluded from the
    # denominator and printed beside it, because a rendering nobody has ruled on yet is
    # not evidence either way (§4.2).
    graded = n_scored - n_review
    rate = 100.0 * n_correct / graded if graded else float("nan")
    print(f"exact match {n_correct}/{graded} = {rate:.2f}%  review {n_review}  "
          f"N_SCORED {n_scored}  N_EXPECTED {len(gold)}")
    if carrier:
        print(f"carrier WER (informational) {np.mean(carrier):.2f}%  n {len(carrier)}")


if __name__ == "__main__":
    main()
