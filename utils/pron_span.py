"""PhoneticXeus CTC span-PER, `pn_maxlogit` and `logit_margin` on one target word's span.

Used by `scripts/score/score_pseudoword.py` and `scripts/score/score_phoneseq.py`
on top of `utils.pron.PronScorer` and `utils.ctc_gop.ctc_viterbi_spans` (zero
edits to any protocol-locked module).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from utils.ctc_gop import N_SPECIAL, ctc_viterbi_spans, frame_baselines
from utils.pron import EDGE_PAD_FRAMES

# Bumped when a field changes meaning; the scorers re-grade leaves written under an older version.
SPAN_METRICS_VERSION = 2


def edit_distance(a: list[int], b: list[int]) -> int:
    """Exact Levenshtein edit distance between two integer token sequences."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * n
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def ctc_greedy_decode(lp_window) -> list[int]:
    """Greedy CTC collapse over a `(T_w, K)` log-posterior window, dropping specials (0..3)."""
    if lp_window.shape[0] == 0:
        return []
    ids = lp_window.argmax(dim=-1).tolist()
    out: list[int] = []
    prev = -1
    for x in ids:
        if x != prev and x >= N_SPECIAL:
            out.append(int(x))
        prev = x
    return out


def span_ctc_metrics(z, lp, scorer, canon) -> dict:
    """Compute span-level CTC PER, `pn_maxlogit`, `logit_margin` and GOP-SF-PC stats on target `canon.span_idx`.

    - `pn_maxlogit`: prior-normalised MaxLogit (Yeo et al. 2023), mean over target phones of
      `max_t z[t, phone] - log prior(phone)` inside the phone's forced CTC Viterbi frame span.
      Same definition as `utils.ctc_gop.frame_baselines` (the benchmarked baseline); the prior
      is the scorer's native phone prior, floored at 1e-4. Higher is better.
    - `logit_margin`: mean over target phones of the peak of `z[t, phone] - max other non-special
      logit` inside the same span (no prior). Higher is better; > 0 means the phone won a frame.
    - `span_per`: Levenshtein PER between greedy CTC IPA decoding over the target word's
      forced frame window and the canonical target phone IDs (capped at 1.0).
    """
    if not canon.labels or not canon.span_idx:
        return {
            "span_per": 1.0,
            "pn_maxlogit": None,
            "logit_margin": None,
            "flagged": True,
            "n_phones": 0,
            "k_flagged": 0,
            "decoded_ipa": "",
            "target_ipa": "",
        }

    E = scorer.emissions(lp)
    spans = ctc_viterbi_spans(E, canon.labels, canon.wild)
    ps = scorer.phone_scores(lp, canon)
    k_flag, n_span, flagged = scorer.span_flag(ps, canon)

    s_idx = canon.span_idx
    target_ids = [canon.labels[i] for i in s_idx]
    target_ipa = "".join(scorer.tok.inv.get(i, "") for i in target_ids)

    T = lp.shape[0]
    a, b = s_idx[0], s_idx[-1]
    f0, f1 = spans[a][0], spans[b][1]
    if f0 < 0 or f1 < f0:
        return {
            "span_per": 1.0,
            "pn_maxlogit": None,
            "logit_margin": None,
            "flagged": True,
            "n_phones": len(target_ids),
            "k_flagged": int(k_flag),
            "decoded_ipa": "",
            "target_ipa": target_ipa,
        }

    # Expand window slightly to midpoints with neighboring words, or EDGE_PAD_FRAMES past the word at a clip edge
    # (same rule as word_span_seconds)
    left = (spans[a - 1][1] + 1 + f0) // 2 if (a > 0 and spans[a - 1][0] >= 0) else max(0, f0 - EDGE_PAD_FRAMES)
    right = ((f1 + 1 + spans[b + 1][0]) // 2 if (b + 1 < len(spans) and spans[b + 1][0] >= 0)
             else min(T, f1 + 1 + EDGE_PAD_FRAMES))
    left = max(0, min(left, T - 1))
    right = max(left + 1, min(right, T))

    decoded_ids = ctc_greedy_decode(lp[left:right])
    decoded_ipa = "".join(scorer.tok.inv.get(i, "") for i in decoded_ids)
    ed = edit_distance(target_ids, decoded_ids)
    span_per = min(1.0, float(ed) / max(len(target_ids), 1))

    # Prior-normalised MaxLogit, the benchmarked definition (utils.ctc_gop.frame_baselines)
    base = frame_baselines(lp, z, spans, canon.labels, scorer.prior_vec)
    pn_vals = [float(base["pn_maxlogit"][i]) for i in s_idx if spans[i][0] >= 0]
    pn_vals = [v for v in pn_vals if math.isfinite(v)]

    # Logit margin: peak of (target logit - best non-special other logit) inside the Viterbi span
    z_np = z.detach().cpu().numpy()
    margin_vals = []
    for idx_i in s_idx:
        pf0, pf1 = spans[idx_i]
        lbl = canon.labels[idx_i]
        if pf0 < 0 or pf1 < pf0:
            continue
        seg = z_np[pf0:pf1 + 1]
        targ_col = seg[:, lbl]
        # Mask out specials and target phone to find strongest competitor logit
        other = seg[:, N_SPECIAL:].copy()
        if lbl >= N_SPECIAL:
            other[:, lbl - N_SPECIAL] = -1e9
        comp_max = other.max(axis=1)
        margin_vals.append(float((targ_col - comp_max).max()))

    def _mean(vals):
        m = float(np.mean(vals)) if vals else float("nan")
        return round(m, 4) if math.isfinite(m) else None

    return {
        "span_per": round(span_per, 4),
        "pn_maxlogit": _mean(pn_vals),
        "logit_margin": _mean(margin_vals),
        "flagged": bool(flagged) if flagged is not None else False,
        "n_phones": int(n_span),
        "k_flagged": int(k_flag),
        "decoded_ipa": decoded_ipa,
        "target_ipa": target_ipa,
    }


# --------------------------------------------------------------------------- accepted readings
def accepted_readings(it: dict) -> list[str]:
    """The readings an item accepts, the gold one first (`accepted_ipa`, else `canonical_ipa` alone)."""
    return list(it.get("accepted_ipa") or [it["canonical_ipa"]])


def accepted_tag(items: list[dict]) -> str:
    """`accepted=<sha8>` naming the accepted readings of a set in which some item accepts more than
    one, else an empty string (a set with one reading per item keeps its #CONFIG line unchanged)."""
    import hashlib

    multi = [(it["uttid"], list(it["accepted_ipa"])) for it in items if len(it.get("accepted_ipa") or ()) > 1]
    if not multi:
        return ""
    return "accepted=" + hashlib.sha256(repr(sorted(multi)).encode("utf-8")).hexdigest()[:8]


def pick_reading(alts: list[dict], max_per: float) -> dict:
    """The metrics row (folded) of the accepted reading the audio is closest to: a passing one first
    (PER <= `max_per`, not flagged), then the lowest PER, then unflagged, then the earlier reading."""
    return min(alts, key=lambda m: (not (m["span_per"] <= max_per and not m["flagged"]),
                                    m["span_per"], bool(m["flagged"])))


#: An item that accepts more readings than this (the rebuilt invented words, whose vowels may each take a
#: foreign-style value) is graded in full against the gold reading and the readings its frames fit best
#: (utils.pron_neighbours.shortlist_readings); `#CONFIG` then carries `shortlist=<this>`.
MAX_FULL_READINGS = 4


def shortlist_tag(items: list[dict]) -> str:
    """`shortlist=<MAX_FULL_READINGS>` when some item of the set accepts more readings than that, else an
    empty string (a set with few readings per item keeps its #CONFIG line unchanged)."""
    if any(len(it.get("accepted_ipa") or ()) > MAX_FULL_READINGS for it in items):
        return f"shortlist={MAX_FULL_READINGS}"
    return ""


def span_metrics_accepted(z, lp, scorer, it: dict, max_per: float) -> dict:
    """`span_ctc_metrics` (folded) of an item against each of its accepted readings; returns the
    row of `pick_reading` with `reading` (its IPA) and, when the item accepts several, `alts` (every
    reading's row) so that a CPU `--refold` can choose again. With more than MAX_FULL_READINGS accepted
    readings, only the shortlisted ones are measured (`n_accepted` keeps how many the item accepts)."""
    from utils.phone_fold import apply_fold

    readings = accepted_readings(it)
    n_all = len(readings)
    if n_all > MAX_FULL_READINGS:
        from utils.pron_neighbours import shortlist_readings

        readings = shortlist_readings(scorer, lp, it["text"], it["span"], readings, MAX_FULL_READINGS)
    alts = []
    for ipa in readings:
        canon = scorer.canonical(it["text"], tuple(it["span"]), ipa)
        alts.append({**apply_fold(span_ctc_metrics(z, lp, scorer, canon)), "reading": ipa})
    best = dict(pick_reading(alts, max_per))
    if len(alts) > 1:
        best["alts"] = alts
    if n_all > MAX_FULL_READINGS:
        best["n_accepted"] = n_all
    return best


def refold_accepted(e: dict, max_per: float, fmin=None) -> dict:
    """A stored evidence row folded again (in place): each of its `alts`, then the pick; `ok` by
    `span_passes` (with the far-neighbour rule when `fmin` is given and the row holds its margin)."""
    from utils.phone_fold import apply_fold

    if e.get("alts"):
        alts = [apply_fold(a) for a in e["alts"]]
        e.update({k: v for k, v in pick_reading(alts, max_per).items()})
        e["alts"] = alts
    else:
        apply_fold(e)
    e["ok"] = span_passes(e, max_per, fmin)
    return e


# ----------------------------------------------------------------------------- the far-neighbour rule (a switch)
#: `{"far_margin_min": <nats> | null, ...}`. Null or no file: the rule is off and the span scorers grade as
#: before. A number: a word passes only if, besides the phone error rate and the flag, its best accepted reading
#: is more likely than every clearly different reading one phone away (utils.pron_neighbours, the `far` family)
#: by more than that margin on the word's frames. Measured in docs/pronunciation_gop.md section 11.
#: `ZTTS3_SPAN_RULE` names another rule file (a staged trial of the rule).
SPAN_RULE_PATH = os.environ.get("ZTTS3_SPAN_RULE") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "gop", "span_rule_en.json")


def far_min(path: str = SPAN_RULE_PATH):
    """The margin the far-neighbour rule asks for, or None when the rule is off."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        v = json.load(fh).get("far_margin_min")
    return None if v is None else float(v)


def far_tag(fmin) -> str:
    """The rule's `#CONFIG` tag: a leaf scored without it is stale once the rule is on, and the reverse."""
    return "" if fmin is None else f"far={fmin:g}"


def far_evidence(scorer, lp, it: dict) -> dict:
    """`{"far_margin", "far_nb"}` of an item: the margin over the far family and its best member (None when
    the word cannot be aligned)."""
    from utils.pron_neighbours import neighbour_margin

    _m, _nb, fm, fnb = neighbour_margin(scorer, lp, it["text"], it["span"], accepted_readings(it))
    return {"far_margin": fm, "far_nb": fnb}


def span_passes(m: dict, max_per: float, fmin=None) -> bool:
    """The span graders' pass rule on a metrics row: phone error rate, no flag and, when the far-neighbour
    rule is on, a measured margin above `fmin`."""
    ok = (m["span_per"] <= max_per) and (not m["flagged"])
    if fmin is not None:
        ok = ok and m.get("far_margin") is not None and m["far_margin"] > fmin
    return bool(ok)


# ----------------------------------------------------------------------------- context words from a dictionary
#: `{"entries": {word: ipa}, "weak_forms": {word: ipa}, "weak_forms_on": bool, ...}`. The span graders align the
#: whole sentence and cut the target word's window at the midpoints to its neighbours; the words around the target
#: are otherwise read by the letter-to-sound model (CharsiuG2P), which spells some short words out ("at" =
#: eɪ ti eɪt, "as" = eɪ ɛs pi), and those phantom phones took the first frames of the next word (docs/
#: pronunciation_gop.md section 11.12, 2026-12-14). With this file the context words it holds are read from it;
#: the target word keeps its own readings. No file: the model reads every word, as before.
#: `ZTTS3_CONTEXT_LEXICON` names another file (a staged trial); `none` turns the dictionary off.
CONTEXT_LEXICON_DEFAULT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "gop", "context_lexicon_en.json")


def context_lexicon_path() -> str | None:
    p = os.environ.get("ZTTS3_CONTEXT_LEXICON") or CONTEXT_LEXICON_DEFAULT
    return None if p == "none" or not os.path.isfile(p) else p


_CTX_CACHE: dict = {}


def context_lexicon(path: str | None = None) -> dict | None:
    """word -> IPA the span graders read context words with (the dictionary's weak forms over its entries when
    the file turns them on), or None when there is no dictionary."""
    path = path or context_lexicon_path()
    if path is None:
        return None
    if path not in _CTX_CACHE:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        lex = dict(d["entries"])
        if d.get("weak_forms_on"):
            lex.update(d.get("weak_forms") or {})
        _CTX_CACHE[path] = lex
    return _CTX_CACHE[path]


def context_tag(path: str | None = None) -> str:
    """`ctx=<sha8>` of the readings in force, for `#CONFIG` (a leaf graded without them is stale), or ''."""
    import hashlib

    lex = context_lexicon(path)
    if lex is None:
        return ""
    blob = json.dumps(sorted(lex.items()), ensure_ascii=False).encode("utf-8")
    return f"ctx={hashlib.sha256(blob).hexdigest()[:8]}"


def seed_context(scorer, lex: dict | None) -> None:
    """Make `scorer` read context words from `lex` (None: from its letter-to-sound model alone). Only the
    scorer's in-memory G2P cache changes."""
    scorer.g2p.cache.clear()
    for w, ipa in (lex or {}).items():
        scorer.g2p.cache[(scorer.code, w)] = ipa


def span_scorer(config_path: str, device: str = "cuda"):
    """The `PronScorer` the span graders use: context words from the dictionary in force."""
    from utils.pron import PronScorer

    scorer = PronScorer(config_path=config_path, device=device, lang="en")
    seed_context(scorer, context_lexicon())
    return scorer
