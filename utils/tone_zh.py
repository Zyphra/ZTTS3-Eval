"""Mandarin tone of one aligned syllable, from pitch alone (the tone instrument of `homograph` zh).

EXC answers a Chinese heteronym whose readings differ in tone only (中 zhong1 / zhong4) mostly from
the sentence: on the forced-reading control it catches 53% of wrong tones (docs/pronunciation_gop.md
section 10). This module reads the tone from the fundamental frequency of the CTC-aligned syllable
and its two neighbours, and from nothing else, so it cannot lean on the words.

    syllable_spans(spans, canon, T, dur)   (t0, t1) seconds of every word (Han character) of a
                                           sentence, from one Viterbi path
    features(track, sylls, i)              the fixed-size pitch window of syllable i, or (None, why)
    ToneModel(path)                        the classifier (assets/gop/tone_zh.npz); log-probabilities
                                           of the five tones (1-4, 5 = neutral)
    decide_from_tone(lp, surfaces)         the candidate reading whose admissible surface tones are
                                           the most probable

Built and validated by scripts/prep/build_tone_zh.py. numpy only at import; the model is a small
1-D CNN whose forward pass is written in numpy, so scoring needs no torch.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FRAME_S = 0.016            # SwiftF0's hop (utils/pitch_track.py)
P_TGT, P_NBR = 16, 8       # resampled points: target syllable, each neighbour
L = P_NBR + P_TGT + P_NBR
N_CH = 5                   # semitones, voiced, confidence, level, is-target
N_SCALAR = 9
TONES = (1, 2, 3, 4, 5)
MIN_SPAN_S, MAX_SPAN_S = 0.06, 0.60
MIN_VOICED_TARGET = 3      # voiced SwiftF0 frames inside the target syllable
MIN_VOICED_CLIP = 10
MAX_GAP_S = 0.15           # a neighbour further than this is not the next syllable of the same phrase
ST_CLIP = 14.0


def syllable_spans(spans, canon, T: int, dur: float) -> list[tuple[float, float] | None]:
    """Seconds (t0, t1) of every word of `canon` (zh: one Han character each) from the Viterbi
    label spans: its own label frames, each edge moved to the midpoint of the gap to the next word's
    label frames (`utils.pron.word_span_seconds`' rule, without the clip-edge pad). None for a word
    with no labels (a wildcard) or an infeasible path."""
    fp = dur / T
    own = []
    for a, b in canon.word_ranges:
        if b <= a or spans[a][0] < 0:
            own.append(None)
        else:
            own.append((spans[a][0], spans[b - 1][1]))
    out = []
    for i, o in enumerate(own):
        if o is None:
            out.append(None)
            continue
        f0, f1 = o
        prev = next((own[j] for j in range(i - 1, -1, -1) if own[j] is not None), None)
        nxt = next((own[j] for j in range(i + 1, len(own)) if own[j] is not None), None)
        left = (prev[1] + 1 + f0) / 2 if prev is not None else f0
        right = (f1 + 1 + nxt[0]) / 2 if nxt is not None else f1 + 1
        out.append((max(0.0, left * fp), min(dur, right * fp)))
    return out


def semitones(track) -> tuple[np.ndarray, float] | None:
    """(semitones re the clip's voiced median with NaN where unvoiced, the voiced spread in
    semitones) of a `utils.pitch_track.Track`, runs an octave off the voice removed
    (`utils.pitch_range.drop_outlier_runs`). None when fewer than MIN_VOICED_CLIP frames are voiced."""
    from utils.pitch_range import drop_outlier_runs

    f0 = drop_outlier_runs(np.asarray(track.f0, dtype=np.float64))
    v = np.isfinite(f0)
    if v.sum() < MIN_VOICED_CLIP:
        return None
    st = np.full(f0.shape, np.nan)
    st[v] = 12.0 * np.log2(f0[v] / np.median(f0[v]))
    st[np.abs(st) > ST_CLIP] = np.nan
    v = np.isfinite(st)
    if v.sum() < MIN_VOICED_CLIP:
        return None
    return st, float(np.std(st[v]))


def _segment(st, conf, db, t0, t1, n):
    """`n` points over [t0, t1]: (semitones or 0, voiced 0/1, confidence, level 0-1)."""
    idx = np.clip(np.rint(np.linspace(t0, t1, n) / FRAME_S).astype(int), 0, len(st) - 1)
    v = np.isfinite(st[idx])
    return (np.where(v, st[idx], 0.0), v.astype(np.float64), conf[idx],
            np.clip(db[idx] / 50.0 + 1.0, 0.0, 1.0))


def features(track, st_spread, sylls, i, shift=(0.0, 0.0)):
    """(x, s) of syllable `i` of `sylls` (the `syllable_spans` of the clip), or (None, reason).

    `track` = (st, conf, db): per-frame semitones (`semitones`), SwiftF0 confidence and level.
    x: (N_CH, L) float32, the previous syllable resampled to P_NBR points, the target to P_TGT, the
    next to P_NBR; a neighbour that is missing, a wildcard, or more than MAX_GAP_S away is zeros.
    s: N_SCALAR floats (durations, gaps, the clip's pitch spread, neighbour presence, voiced share).
    `shift` moves the target's edges by seconds (training augmentation: the span is CTC-derived
    and tone-blind, so its edges are uncertain by a few tens of milliseconds)."""
    st, conf, db = track
    if sylls[i] is None:
        return None, "no_span"
    t0, t1 = sylls[i][0] + shift[0], sylls[i][1] + shift[1]
    if not MIN_SPAN_S <= t1 - t0 <= MAX_SPAN_S:
        return None, "span_short" if t1 - t0 < MIN_SPAN_S else "span_long"
    a, b = int(np.ceil(t0 / FRAME_S)), int(np.floor(t1 / FRAME_S))
    n_voiced = int(np.isfinite(st[max(a, 0):b + 1]).sum())
    if n_voiced < MIN_VOICED_TARGET:
        return None, "unvoiced"
    x = np.zeros((N_CH, L), dtype=np.float32)
    seg = _segment(st, conf, db, t0, t1, P_TGT)
    for c in range(4):
        x[c, P_NBR:P_NBR + P_TGT] = seg[c]
    x[4, P_NBR:P_NBR + P_TGT] = 1.0
    durs = [e[1] - e[0] for e in sylls if e is not None]
    med = float(np.median(durs)) if durs else t1 - t0
    s = np.zeros(N_SCALAR, dtype=np.float32)
    s[0] = np.log((t1 - t0) / med)
    s[1] = st_spread / 4.0
    s[2] = n_voiced / max(1, b - a + 1)
    for k, (j, lo) in enumerate(((i - 1, 0), (i + 1, P_NBR + P_TGT))):
        nb = sylls[j] if 0 <= j < len(sylls) else None
        if nb is None:
            continue
        gap = (t0 - nb[1]) if k == 0 else (nb[0] - t1)
        if gap > MAX_GAP_S or not MIN_SPAN_S <= nb[1] - nb[0] <= MAX_SPAN_S:
            continue
        seg = _segment(st, conf, db, nb[0], nb[1], P_NBR)
        for c in range(4):
            x[c, lo:lo + P_NBR] = seg[c]
        s[3 + 3 * k] = 1.0
        s[4 + 3 * k] = np.log((nb[1] - nb[0]) / med)
        s[5 + 3 * k] = max(gap, 0.0) / MAX_GAP_S
    return x, s


# ----------------------------------------------------------------------------- model
def _conv1d(x, w, b):
    """x (N, C, L), w (O, C, K) with K odd, 'same' padding -> (N, O, L)."""
    k = w.shape[2]
    xp = np.pad(x, ((0, 0), (0, 0), (k // 2, k // 2)))
    win = np.lib.stride_tricks.sliding_window_view(xp, k, axis=2)      # (N, C, L, K)
    return np.einsum("nclk,ock->nol", win, w, optimize=True) + b[None, :, None]


class ToneModel:
    """The tone classifier: conv(5) -> ReLU -> conv(5) -> ReLU -> [mean, max over time] + scalars
    -> linear -> ReLU -> linear -> log-softmax over TONES. Weights in an .npz (`sha256` names it)."""

    def __init__(self, path):
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        z = np.load(path)
        self.w = {k: z[k].astype(np.float64) for k in z.files if k != "meta"}
        self.meta = json.loads(str(z["meta"])) if "meta" in z.files else {}

    def log_probs(self, x, s) -> np.ndarray:
        """(N, 5) log-probabilities of TONES for windows x (N, N_CH, L) and scalars s (N, N_SCALAR)."""
        w = self.w
        x = np.asarray(x, dtype=np.float64)
        x = x * w["x_scale"][None, :, None]
        h = np.maximum(_conv1d(x, w["c1w"], w["c1b"]), 0.0)
        h = np.maximum(_conv1d(h, w["c2w"], w["c2b"]), 0.0)
        feat = np.concatenate([h.mean(axis=2), h.max(axis=2), np.asarray(s, dtype=np.float64)], axis=1)
        h = np.maximum(feat @ w["f1w"].T + w["f1b"], 0.0)
        z = h @ w["f2w"].T + w["f2b"]
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def reading_score(lp, tones) -> float:
    """log P(the syllable's surface tone is one of `tones`) from one row of `ToneModel.log_probs`."""
    v = np.array([lp[TONES.index(t)] for t in tones], dtype=np.float64)
    return float(v.max() + np.log(np.exp(v - v.max()).sum()))


def decide_from_tone(lp, surfaces: dict):
    """(pred, scores): the wordid whose admissible surface tones (`surfaces[wordid]`, e.g. [3] or
    [2, 3] for a third tone before a third tone) are the most probable; `tie` on equal scores."""
    scores = {w: reading_score(lp, t) for w, t in surfaces.items()}
    best = sorted(scores.items(), key=lambda kv: -kv[1])
    if len(best) > 1 and round(best[0][1], 6) == round(best[1][1], 6):
        return "tie", scores
    return best[0][0], scores


def decidable(surfaces: dict) -> bool:
    """Whether the candidates can be told apart by tone: no two share an admissible surface tone."""
    seen = set()
    for t in surfaces.values():
        if seen & set(t):
            return False
        seen |= set(t)
    return len(surfaces) > 1


def tone_evidence(wav, sylls, i, model: ToneModel) -> dict:
    """What the instrument measured on syllable `i` of a 16 kHz clip: `{"lp": [five log-probabilities],
    "t0", "t1", "voiced"}`, or `{"why": reason}` when no pitch window can be cut (`no_pitch`: too few
    voiced frames in the clip; `no_span`, `span_short`, `span_long`, `unvoiced`: the syllable)."""
    from utils.pitch_track import track

    tr = track(np.asarray(wav, dtype=np.float32), trim=False)
    sm = semitones(tr) if tr is not None else None
    if sm is None:
        return {"why": "no_pitch"}
    x, s = features((sm[0], np.asarray(tr.conf, dtype=np.float64), np.asarray(tr.db, dtype=np.float64)),
                    sm[1], sylls, i)
    if x is None:
        return {"why": s}
    lp = model.log_probs(x[None], s[None])[0]
    return {"lp": [round(float(v), 4) for v in lp], "t0": round(sylls[i][0], 3), "t1": round(sylls[i][1], 3),
            "voiced": round(float(s[2]), 3)}
