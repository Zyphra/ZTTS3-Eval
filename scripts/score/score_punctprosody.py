#!/usr/bin/env python3
"""Paired within-item prosody scorer for `punctprosody_clean`.

Grades minimal punctuation pairs differing ONLY in punctuation (same speaker prompt):
  - `question_vs_decl` (`.` vs `?`): compares terminal F0 slope (semitones/s over the final
    350 ms of voiced speech on the SwiftF0 track of `utils/pitch_track.py`) — pass when
    `slope(b) > slope(a) + min_st_s`.
  - `comma_boundary` & `dash_ellipsis` (no pause vs `,` / `—` / `…`): compares internal
    boundary pause duration (ms) via MMS-1B-all forced alignment (when `--align` is enabled,
    explicitly gated by `utils.alignment.gate_readable("median", 43.4, "read")`) or the
    longest low-energy gap of the RMS envelope as fallback (`pause(b) - pause(a) >= 45 ms`).
  - `exclaim_vs_decl` (`.` vs `!`): compares utterance pitch range (p90 - p10 in semitones)
    and peak-to-median RMS emphasis (`range(b) > range(a)` or `+1.5 dB` peak boost).

    .venv/bin/python scripts/score/score_punctprosody.py \\
        --data data/punctprosody_clean/en --decode results/<sys>/punctprosody_clean/en \\
        [--align] [--overwrite]

Writes, next to the wavs:

  punctprosody.txt    <pair_id> <ok> <contrast> <metric>=<delta>   per scored pair
                      avg <pair accuracy>, #N_SCORED, #N_EXPECTED (pairs), #METRIC,
                      #PAUSE_GATE, #CONTRAST: <contrast> acc= median_delta= n=
  punctprosody.jsonl  per-pair evidence (features of both arms)

A leaf whose punctprosody.txt is newer than its wavs is skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.alignment import gate_readable  # noqa: E402
from utils.atomic import write_text_atomic  # noqa: E402
from utils.pitch_track import FRAME_S, tracks  # noqa: E402

OUT_NAME = "punctprosody.txt"
JSONL_NAME = "punctprosody.jsonl"
SR = 16000
# Minimum readable median pause contrast (2 * 21.7 ms TIMIT median aligner error = 43.4 ms)
PAUSE_GATE_MS = 45.0
QUESTION_SLOPE_MIN_ST_S = 1.0
#: Pitch-track worker processes.
WORKERS = min(32, os.cpu_count() or 1)


def _load_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = np.ascontiguousarray(data.mean(axis=1))
    if sr != SR:
        g = math.gcd(SR, sr)
        w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    return w


def _pause_and_peak(w: np.ndarray) -> tuple[float, float]:
    """Longest internal low-energy gap (ms) inside active speech, and peak-to-median RMS (dB)."""
    # Internal pause duration (ms): longest low-energy gap inside active speech (excluding edges)
    hop = int(0.01 * SR)
    n_fr = len(w) // hop
    frames = w[:n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms / max(float(rms.max()), 1e-12))
    speech = rms_db > -30.0
    active_idx = np.flatnonzero(speech)
    max_pause_ms = 0.0
    if active_idx.size >= 10:
        s0, s1 = int(active_idx[0]), int(active_idx[-1])
        interior = ~speech[s0:s1 + 1]
        if interior.any():
            padded = np.concatenate(([False], interior, [False]))
            edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
            runs = edges[1::2] - edges[::2]
            if runs.size > 0:
                max_pause_ms = float(runs.max() * 10.0)

    rms_med = float(np.median(rms[speech])) if speech.any() else float(np.median(rms))
    peak_boost_db = 20.0 * math.log10(max(float(rms.max()), 1e-12) / max(rms_med, 1e-12))
    return max_pause_ms, peak_boost_db


def extract_prosody_features_batch(wav_paths: list[Path]) -> list[dict | None]:
    """F0 terminal slope (st/s), F0 range (st), max internal pause (ms), peak dB per wav.

    In input order; None for a missing wav, one with less than 0.5 s of speech after the VAD
    edge trim, or fewer than 8 voiced frames. F0 comes from the SwiftF0 tracks of
    `utils.pitch_track.tracks`.
    """
    present = [p for p in wav_paths if p.is_file()]
    by_path = dict(zip(present, tracks([str(p) for p in present], WORKERS)))
    out: list[dict | None] = []
    for wav_path in wav_paths:
        trk = by_path.get(wav_path)
        voiced_mask = None if trk is None else np.isfinite(trk.f0)
        if voiced_mask is None or voiced_mask.sum() < 8:
            out.append(None)
            continue
        w = _load_16k(wav_path)
        max_pause_ms, peak_boost_db = _pause_and_peak(w)

        v_f0 = trk.f0[voiced_mask].astype(np.float64)
        v_ts = np.flatnonzero(voiced_mask) * FRAME_S
        med = float(np.median(v_f0))
        st = 12.0 * np.log2(v_f0 / med)
        f0_range_st = float(np.percentile(st, 90) - np.percentile(st, 10))

        # Terminal F0 slope over final 350 ms of voiced speech (robust linear fit in semitones / s)
        t_end = float(v_ts[-1])
        tail_mask = v_ts >= (t_end - 0.35)
        if tail_mask.sum() < 5:
            tail_mask = np.zeros_like(v_ts, dtype=bool)
            tail_mask[-min(10, v_ts.size):] = True
        tx = v_ts[tail_mask] - float(v_ts[tail_mask][0])
        ty = st[tail_mask]
        denom = float(np.sum((tx - tx.mean()) ** 2))
        term_slope = float(np.sum((tx - tx.mean()) * (ty - ty.mean())) / denom) if denom > 1e-9 else 0.0

        out.append({
            "term_slope_st_s": round(term_slope, 3),
            "f0_range_st": round(f0_range_st, 3),
            "max_pause_ms": round(max_pause_ms, 1),
            "peak_boost_db": round(peak_boost_db, 2),
            "dur_s": round(len(w) / float(SR), 3),
        })
    return out


def _aligned_boundary_pause_ms(wav_path: Path, text: str, boundary_word: str) -> float | None:
    """Gap (ms) immediately following `boundary_word` via MMS-1B-all forced alignment."""
    if not boundary_word:
        return None
    try:
        from utils.alignment import align, words as align_words
        al = align(wav_path, text)
        ws = align_words(al)
    except Exception:
        return None
    bw = boundary_word.lower().strip(".,!?—…")
    for i, w in enumerate(ws[:-1]):
        tok = w.text.lower().strip(".,!?—…")
        if tok == bw:
            return round(max(0.0, (ws[i + 1].start - w.end) * 1000.0), 1)
    return None


def grade_pair(fa: dict, fb: dict, contrast: str,
               pause_a_ms: float | None = None, pause_b_ms: float | None = None) -> tuple[bool, float, str]:
    """Return `(passed, delta, metric_name)` for one minimal pair `(a=neutral, b=marked)`."""
    if contrast == "question_vs_decl":
        delta = fb["term_slope_st_s"] - fa["term_slope_st_s"]
        return (delta >= QUESTION_SLOPE_MIN_ST_S), round(delta, 3), "delta_f0_slope_st_s"
    if contrast in ("comma_boundary", "dash_ellipsis"):
        pa = pause_a_ms if pause_a_ms is not None else fa["max_pause_ms"]
        pb = pause_b_ms if pause_b_ms is not None else fb["max_pause_ms"]
        delta = pb - pa
        return (delta >= PAUSE_GATE_MS), round(delta, 1), "delta_pause_ms"
    # exclaim_vs_decl
    delta_r = fb["f0_range_st"] - fa["f0_range_st"]
    delta_db = fb["peak_boost_db"] - fa["peak_boost_db"]
    ok = (delta_r >= 0.8) or (delta_db >= 1.5)
    return ok, round(delta_r, 3), "delta_f0_range_st"


def render_punctprosody(rows: list[dict], n_expected_pairs: int, gate_info: dict) -> str:
    lines = [
        f"{r['pair_id']} {int(r['ok'])} {r['contrast']} {r['metric']}={r['delta']}"
        for r in rows
    ]
    n = len(rows)
    acc = sum(1 for r in rows if r["ok"]) / n if n else 0.0
    lines += [
        f"avg {acc:.4f}",
        f"#N_SCORED: {n}",
        f"#N_EXPECTED: {n_expected_pairs}",
        "#METRIC: punctprosody_pair_acc",
        f"#PAUSE_GATE: {PAUSE_GATE_MS}ms readable={gate_info['readable']} ({gate_info['reason']})",
    ]
    by_c = collections.defaultdict(list)
    for r in rows:
        by_c[r["contrast"]].append(r)
    for c in ("question_vs_decl", "comma_boundary", "exclaim_vs_decl", "dash_ellipsis"):
        cr = by_c.get(c, [])
        if cr:
            c_acc = sum(1 for r in cr if r["ok"]) / len(cr)
            med_d = float(np.median([r["delta"] for r in cr]))
            lines.append(f"#CONTRAST: {c} acc={c_acc:.4f} median_delta={med_d:.3f} n={len(cr)}")
    return "\n".join(lines) + "\n"


def score_leaf(data_dir: Path, decode_dir: Path, *, use_align: bool = False) -> tuple[list[dict], list[dict], int, dict]:
    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items = prov["items"]
    wav_dir = decode_dir / "wavs"
    readability = gate_readable("median", PAUSE_GATE_MS, "read").as_dict()

    pairs: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for it in items:
        pairs[it["pair_id"]][it["arm"]] = it

    complete = [(pid, pairs[pid]["a"], pairs[pid]["b"]) for pid in sorted(pairs)
                if "a" in pairs[pid] and "b" in pairs[pid]]
    feats = extract_prosody_features_batch(
        [wav_dir / f"{it['uttid']}.wav" for _, ia, ib in complete for it in (ia, ib)])
    rows, evid = [], []
    for i, (pid, ia, ib) in enumerate(complete):
        wa, wb = wav_dir / f"{ia['uttid']}.wav", wav_dir / f"{ib['uttid']}.wav"
        fa, fb = feats[2 * i], feats[2 * i + 1]
        if fa is None or fb is None:
            continue
        pa_ms = pb_ms = None
        if use_align and readability["readable"] and ia["contrast"] in ("comma_boundary", "dash_ellipsis"):
            bw = ia.get("boundary_word") or ib.get("boundary_word") or ""
            pa_ms = _aligned_boundary_pause_ms(wa, ia["text"], bw)
            pb_ms = _aligned_boundary_pause_ms(wb, ib["text"], bw)
        ok, delta, mname = grade_pair(fa, fb, ia["contrast"], pa_ms, pb_ms)
        rec = {
            "pair_id": pid,
            "uttid_a": ia["uttid"],
            "uttid_b": ib["uttid"],
            "contrast": ia["contrast"],
            "ok": ok,
            "metric": mname,
            "delta": delta,
        }
        rows.append(rec)
        evid.append({**rec, "feat_a": fa, "feat_b": fb, "pause_a_ms": pa_ms, "pause_b_ms": pb_ms})
    return rows, evid, len(pairs), readability


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/punctprosody_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/punctprosody_clean/en")
    ap.add_argument("--align", action="store_true", help="use MMS-1B-all forced aligner for comma pauses")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    args = ap.parse_args()

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    txt = decode_dir / OUT_NAME
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= (decode_dir / "wavs").stat().st_mtime):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0
    rows, evid, n_exp, gate = score_leaf(data_dir, decode_dir, use_align=args.align)
    write_text_atomic(str(decode_dir / JSONL_NAME),
                      "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
    write_text_atomic(str(txt), render_punctprosody(rows, n_exp, gate))
    acc = sum(1 for r in rows if r["ok"]) / len(rows) if rows else 0.0
    print(f"[score_punctprosody] {decode_dir}: pair_acc={acc * 100:.2f}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
