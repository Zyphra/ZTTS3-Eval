"""Readings one phone away from a word's reading, and how much better the audio fits the word's own reading.

Shared by the known-answer bench (scripts/analysis/bench_span_per.py), which measured the rule, and by the span
scorers (scripts/score/score_pseudoword.py, score_phoneseq.py), which can apply it (utils.pron_span.far_min).
The bank IPA inventory is the one of scripts/prep/suite_family_items.py.
"""
from __future__ import annotations

#: Multi-character phones of the bank IPA, longest first.
UNITS = ("t͡ʃ", "d͡ʒ", "eɪ", "aɪ", "aʊ", "ɔɪ", "oʊ", "ə˞", "ɜ˞")
VOWELS = {"i", "ɪ", "eɪ", "ɛ", "æ", "ɑ", "ɔ", "oʊ", "ʊ", "u", "ʌ", "ə", "ə˞", "ɜ˞", "aɪ", "aʊ", "ɔɪ",
          "e", "o", "a"}


def phones(ipa: str) -> list[str]:
    """Bank IPA -> phones (stress marks dropped)."""
    out, i = [], 0
    while i < len(ipa):
        if ipa[i] in "ˈˌ":
            i += 1
            continue
        for u in UNITS:
            if ipa.startswith(u, i):
                out.append(u)
                i += len(u)
                break
        else:
            out.append(ipa[i])
            i += 1
    return out


V_ALL = ("i", "ɪ", "eɪ", "ɛ", "æ", "ɑ", "ɔ", "oʊ", "ʊ", "u", "ʌ", "ə", "aɪ", "aʊ", "ɔɪ", "ə˞", "ɜ˞")
C_ALL = ("p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l", "ɹ",
         "w", "j", "t͡ʃ", "d͡ʒ")


#: One-phone changes a correct rendering shows by itself. On the known-right clips (2026-12-12) the best
#: neighbour of 68% (invented words) and 47% (clusters) beat the gold reading, and nine times in ten it was one
#: of these: a vowel heard as schwa or a schwa as a full vowel, the cot/caught pair, r-colouring, and a stop,
#: fricative or affricate heard with the other voicing. The `far` family leaves them out.
VOICING = (("p", "b"), ("t", "d"), ("k", "ɡ"), ("f", "v"), ("θ", "ð"), ("s", "z"), ("ʃ", "ʒ"), ("t͡ʃ", "d͡ʒ"))
NEAR = {frozenset(x) for x in VOICING} | {frozenset(("ɑ", "ɔ")), frozenset(("ə˞", "ɜ˞"))}


def near_change(p: str, q: str) -> bool:
    return "ə" in (p, q) or frozenset((p, q)) in NEAR


def one_edit_neighbours(ipa: str, far: bool = False) -> list[str]:
    """Every reading one phone away from `ipa`: a vowel replaced by another vowel, a consonant by another
    consonant, a phone dropped (words of three phones or more), a consonant or a schwa added anywhere.
    `far`: without the substitutions of `near_change`."""
    ph = phones(ipa)
    out = set()
    for i, p in enumerate(ph):
        for q in (V_ALL if p in VOWELS else C_ALL):
            if q != p and not (far and near_change(p, q)):
                out.add("".join(ph[:i] + [q] + ph[i + 1:]))
        if len(ph) >= 3:
            out.add("".join(ph[:i] + ph[i + 1:]))
    for i in range(len(ph) + 1):
        for q in C_ALL + ("ə",):
            out.add("".join(ph[:i] + [q] + ph[i:]))
    out.discard("".join(ph))
    return sorted(out)


def word_window(scorer, lp, text, span, gold_ipa: str):
    """The emissions of the word's frame window: the gold reading's Viterbi alignment, edges at the midpoints
    to the neighbouring words. `(window, None)`, or `(None, reason)` when the word cannot be aligned."""
    from scripts.score.score_irregular import recognizer_ipa
    from utils.ctc_gop import ctc_viterbi_spans
    from utils.pron import EDGE_PAD_FRAMES

    canon = scorer.canonical(text, tuple(span), recognizer_ipa(gold_ipa))
    if not canon.labels or not canon.span_idx:
        return None, "no_span"
    E = scorer.emissions(lp)
    spans = ctc_viterbi_spans(E, canon.labels, canon.wild)
    a, b = canon.span_idx[0], canon.span_idx[-1]
    f0, f1 = spans[a][0], spans[b][1]
    if f0 < 0 or f1 < f0:
        return None, "infeasible"
    T = lp.shape[0]
    left = (spans[a - 1][1] + 1 + f0) // 2 if (a > 0 and spans[a - 1][0] >= 0) else max(0, f0 - EDGE_PAD_FRAMES)
    right = ((f1 + 1 + spans[b + 1][0]) // 2 if (b + 1 < len(spans) and spans[b + 1][0] >= 0)
             else min(T, f1 + 1 + EDGE_PAD_FRAMES))
    return E[left:max(left + 1, right)].float(), None


def window_loglik(scorer, win, readings: list[str]) -> list:
    """CTC log-likelihood of each reading on a frame window (None for one longer than the window)."""
    import torch
    import torch.nn.functional as F

    from scripts.score.score_irregular import recognizer_ipa

    ids = [scorer.tok(recognizer_ipa(c)) for c in readings]
    keep = [i for i, x in enumerate(ids) if 0 < len(x) <= win.shape[0]]
    out = [None] * len(readings)
    if not keep:
        return out
    tl = torch.tensor([len(ids[i]) for i in keep], device=win.device)
    tg = torch.zeros((len(keep), int(tl.max())), dtype=torch.long, device=win.device)
    for r, i in enumerate(keep):
        tg[r, :len(ids[i])] = torch.tensor(ids[i], device=win.device)
    nll = F.ctc_loss(win[:, None, :].expand(-1, len(keep), -1), tg,
                     torch.full((len(keep),), win.shape[0], dtype=torch.long, device=win.device), tl,
                     blank=0, reduction="none", zero_infinity=False)
    for v, i in zip((-nll).tolist(), keep):
        out[i] = v
    return out


def shortlist_readings(scorer, lp, text, span, accepted: list[str], k: int) -> list[str]:
    """`accepted` cut to `k` readings: the gold one (the first), then those the word's frames fit best (CTC
    log-likelihood on the gold reading's window; ties and unalignable words keep the list order). An item
    that accepts many readings is then graded in full against these only."""
    if len(accepted) <= k:
        return list(accepted)
    win, _why = word_window(scorer, lp, text, span, accepted[0])
    if win is None:
        return list(accepted[:k])
    ll = window_loglik(scorer, win, accepted)
    order = sorted(range(1, len(accepted)), key=lambda i: (-(ll[i] if ll[i] is not None else float("-inf")), i))
    return [accepted[0]] + [accepted[i] for i in order[:k - 1]]


def neighbour_margin(scorer, lp, text, span, accepted: list[str]):
    """How much better the audio fits an accepted reading than any reading one phone away: the CTC
    log-likelihood of the best accepted reading minus that of the best one-edit neighbour of the gold
    reading (`accepted[0]`), both on the word's frame window (the gold reading's Viterbi alignment, edges at
    the midpoints to the neighbouring words). `(margin, best neighbour)`; `(None, reason)` when the word
    cannot be aligned. A wrong phone, a dropped phone or an added consonant is itself a neighbour, so a
    clear negative margin says the audio is one of them. Returns `(margin, best neighbour, far margin, best
    far neighbour)`: the last two over the `far` family only (`one_edit_neighbours(far=True)`)."""
    import torch
    import torch.nn.functional as F

    from scripts.score.score_irregular import recognizer_ipa
    from utils.phone_fold import fold_phones

    win, why = word_window(scorer, lp, text, span, accepted[0])
    if win is None:
        return None, why, None, None
    ok_fold = {tuple(fold_phones(x)) for x in accepted}
    nbs = [n for n in one_edit_neighbours(accepted[0]) if tuple(fold_phones(n)) not in ok_fold]
    cands = list(accepted) + nbs
    ids = [scorer.tok(recognizer_ipa(c)) for c in cands]
    keep = [i for i, x in enumerate(ids) if 0 < len(x) <= win.shape[0]]
    if not any(i < len(accepted) for i in keep) or not any(i >= len(accepted) for i in keep):
        return None, "window_short", None, None
    tl = torch.tensor([len(ids[i]) for i in keep], device=win.device)
    tg = torch.zeros((len(keep), int(tl.max())), dtype=torch.long, device=win.device)
    for r, i in enumerate(keep):
        tg[r, :len(ids[i])] = torch.tensor(ids[i], device=win.device)
    nll = F.ctc_loss(win[:, None, :].expand(-1, len(keep), -1), tg,
                     torch.full((len(keep),), win.shape[0], dtype=torch.long, device=win.device), tl,
                     blank=0, reduction="none", zero_infinity=False)
    ll = (-nll).tolist()
    acc = max(v for v, i in zip(ll, keep) if i < len(accepted))
    best, bi = max((v, i) for v, i in zip(ll, keep) if i >= len(accepted))
    far = set(one_edit_neighbours(accepted[0], far=True))
    fbest = max(((v, i) for v, i in zip(ll, keep) if i >= len(accepted) and cands[i] in far), default=None)
    return (round(float(acc - best), 4), cands[bi],
            None if fbest is None else round(float(acc - fbest[0]), 4), None if fbest is None else cands[fbest[1]])
