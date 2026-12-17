"""EXC: score a generated word against the robust centroid of in-the-wild human recordings.

The generation is aligned with the CTC instrument's own best reading (the sense
winner), the aligned word span is embedded as an AWE,
and typicality is read off the human leave-one-speaker-out distance table:

    typ = (#{human exemplars at least as far from the centroid as this one} + 1) / (n + 1)

so `typ < 0.05` means "less typical than 95% of the humans".

The sense decision is the reading with the higher typicality. With `gate=True` a word whose best
typicality is below `TYP_FLAG` is called `neither`; `assets/gop/instrument_<lang>.json` switches
that gate per language (`neither_gate`, default on). A word that cannot be located in the audio is
`neither` either way.

`decision="wccn"` (instrument switch `exc_decision`) decides instead by the whitened-centroid score
(`utils.awe.wccn_directions`): the reading whose class direction the word's embedding projects on most.
Typicality is still computed and kept as evidence; the `neither` gate is a typicality rule and is not
combined with it.
"""
from __future__ import annotations

import numpy as np

from utils.awe import AweEncoder, ExemplarBank, awe
from utils.pron import FRAME_S, PronScorer, word_span_seconds

TYP_FLAG = 0.05
MIN_SPAN_FRAMES = 3
MAX_SPAN_S = 2.5


def align_span(lp, canon, dur: float):
    """((t0, t1), None) or (None, reason) for the canonical's target span."""
    from utils.ctc_gop import ctc_viterbi_spans
    if not canon.span_idx:
        return None, "no_span"
    spans = ctc_viterbi_spans(lp, canon.labels, canon.wild)
    if spans[0][0] < 0:
        return None, "infeasible"
    ts = word_span_seconds(spans, canon, canon.span_idx, dur, lp.shape[0])
    if ts is None:
        return None, "infeasible"
    f0, f1 = spans[canon.span_idx[0]][0], spans[canon.span_idx[-1]][1]
    if f1 - f0 + 1 < MIN_SPAN_FRAMES:
        return None, "span_short"
    if (f1 - f0 + 1) * FRAME_S > MAX_SPAN_S:
        return None, "span_long"
    return ts, None


class ExcScorer:
    def __init__(self, pron: PronScorer, bank: ExemplarBank, encoder: str, layer: int,
                 device: str = "cuda"):
        self.pron, self.bank, self.layer = pron, bank, layer
        self.enc = AweEncoder(encoder, [layer], device)
        self.encoder = encoder

    def embed(self, wav, lp, canon):
        """(x, (t0, t1)) or (None, reason)."""
        dur = wav.shape[0] / 16000
        ts, why = align_span(lp, canon, dur)
        if why:
            return None, why
        frames, off = self.enc.frames(wav, (ts[0] + ts[1]) / 2)
        return awe(frames[self.layer], ts[0], ts[1], 4, off), ts

    def sense(self, wav, lp, text, span, cands, gate: bool = True, decision: str = "typicality") -> dict | None:
        """EXC reading of a heteronym; None unless every sense has a usable class.

        `gate=False` drops the typicality `neither` gate: the answer is the more typical reading.
        `decision="wccn"`: the answer is the reading with the higher whitened-centroid score (`w` in the result)."""
        classes = [f"hom:{c['wordid']}" for c in cands]
        if not all(self.bank.usable(c) for c in classes):
            return None
        d = self.pron.decide_sense(lp, text, span, cands, phone=False)  # only its winner and canonical are read
        x, ts = self.embed(wav, lp, d["canon"])
        if x is None:
            return {"pred": "neither", "typ": {}, "why": ts, "ctc_winner": d["winner"]}
        typ = {c["wordid"]: self.bank.typ(f"hom:{c['wordid']}", x) for c in cands}
        if decision == "wccn":
            w = {c["wordid"]: self.bank.wscore(f"hom:{c['wordid']}", x) for c in cands}
            return {"pred": decide_from_w(w), "typ": typ, "w": w, "ctc_winner": d["winner"]}
        return {"pred": decide_from_typ(typ, gate), "typ": typ, "ctc_winner": d["winner"]}


def decide_from_w(w: dict) -> str:
    """argmax whitened-centroid score; a 6-decimal tie -> 'tie'."""
    order = sorted(w, key=lambda k: -w[k])
    if len(order) > 1 and round(w[order[0]], 6) == round(w[order[1]], 6):
        return "tie"
    return order[0]


def decide_from_typ(typ: dict, gate: bool = True) -> str:
    """argmax typicality; a 6-decimal tie -> 'tie'; with `gate`, best typ below 5% -> 'neither'."""
    order = sorted(typ, key=lambda k: -typ[k])
    if len(order) > 1 and round(typ[order[0]], 6) == round(typ[order[1]], 6):
        return "tie"
    if gate and typ[order[0]] < TYP_FLAG:
        return "neither"
    return order[0]
