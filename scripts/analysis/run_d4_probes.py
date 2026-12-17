"""Known-answer validation for the core scorers (protocol §D.4 probe table).

Constructed-ground-truth design, generalised from scripts/analysis/validate_rhythm_metric.py
(one metric) to every core scorer this repo can run. The reference set is split
in half:

    A -> anchor: reference distributions, the split-half ceiling, the S3
         reference mean and its `dmean_band`
    B -> probes: perturbed copies (utils/perturb.py), scored against A

The null probe (B untouched, through the identical I/O path) IS the empirical
null: every other row is read as a multiple of it, so nothing here depends on
an absolute distance scale. The null row itself is read against the reference's
own split-half ceiling at matched geometry `[E20]` -- |A| = |B|, so A-vs-B is
exactly the geometry `ceiling()` measures.

Expected responses are DATA (`PROBES` below), transcribed from the §D.4 table,
not prose in a docstring. Each dim of each probe carries a role, and the table's
"Fails if" column -- not a uniform house rule -- decides which:

    gate_move     >= MOVE_X (3x) null. Only the two rows whose Fails-if says so
                  in those words: tempo ("non-monotone or < 3x null") and
                  pauses ("< 3x null"). Tempo additionally gates the SIGN.
    gate_moves    the interval clears 1.0x null -- the bare "fails if any fails
                  to move" of the pitch row. The table sets no multiple there,
                  and borrowing 3x from the tempo row would be inventing a
                  threshold the protocol declined to state (§A.5 threshold
                  discipline: no default thresholds exist).
    gate_at_null  <= NULL_X (1.5x) null ("anything moves" / "> 1.5x null").
    gate_any_move at least one dim of a named group moves (reversal: "fails if
                  none moves").
    reported      published, cannot fail the row (noise x token-domain [E13]).
    witness       published, cannot fail the row, and is expected to MOVE --
                  the positive control that the perturbation was applied.

Four readings need their reasoning stated, because each looks like a loophole:

1. `lufs` is `witness`, never `gate_at_null`, on the level rows (gain, peak
   normalize). An integrated-loudness dim that did not move under a -6 dB gain
   would mean the gain never happened. This is the same exclusion the table
   already makes for MCD's c0 -- "c0 is log-energy; with it MCD is a level
   meter and fails the gain row" `[E22]`. Everything else on those rows,
   including S3 on its normalized input path, is gated at null.
2. `s3_dmean_raw` (SOTA-MOS on un-normalized audio) is `witness` on every row.
   Raw MOS is level-sensitive (measured on the previous predictor) and is *expected* to fail the gain row
   `[E9]`; that failure is the finding the row publishes, and the gate is read
   on `s3_dmean`, the normalized path the protocol actually scores (§A.8).
3. The noise row's token-domain dims are `reported`. mHuBERT-147 k-means tokens
   are not noise-invariant, and a 1.5x bar would retire the rhythm dims for a
   property clean 24 kHz SUT output never exercises `[E13]`; a token dim above
   MOVE_X on that row is labelled *clean-path only* instead.
4. The pitch row gates `f0_mean` and NOT `f0_range_st`. The range statistic is
   12*log2(p90/p10) of the utterance's own voiced F0: a uniform shift scales
   every F0 by the same k, both percentiles scale by k, and the ratio is
   algebraically unchanged (measured: 7.952538 st -> 7.952538 st at k = 2^(2/12)).
   §S7's own table calls contour the companion that "separates flat delivery
   from register mismatch" -- register is what a transposition moves, and
   `f0_mean` carries it. Gating an exactly-invariant statistic on "must move"
   would be a guaranteed failure of the probe, not of the metric.

Loudness normalization. S3 scores -23 LUFS input (BS.1770-4, §A.8 `[E9]`) and
pyloudnorm is not installed here, so `utils.perturb.integrated_lufs` implements
the measurement directly on scipy: the K-weighting is two biquads whose 48 kHz
coefficients reproduce the spec tables to 9e-16, plus the 400 ms / 75%-overlap
gated mean square. It is therefore IMPLEMENTED, not skipped, and the S3 rows run.

A scorer whose model is absent records its rows `not_run` with the reason. A
probe that did not run must never read as a pass, so `not_run` rows carry no
verdict and roll up to `not_gating`, never to `pass`.

Usage
-----
    python scripts/analysis/run_d4_probes.py                      # clean / en, n=120
    python scripts/analysis/run_d4_probes.py --n 240 --n-boot 400
    python scripts/analysis/run_d4_probes.py --skip s3            # S7 rows only
    python scripts/analysis/run_d4_probes.py --work-dir /tmp/d4 --keep   # inspect the wavs

Outputs `results/d4_probes_<set>_<lang>.json` (every row, every gate reading,
the perturbation manifests) and `..._matrix.csv`, and prints the selectivity
matrix: one cell per (probe, dim) as a multiple of null, with the row verdict.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import soundfile as sf

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.prosody.common import ceiling, utt_of, w2  # noqa: E402
from utils.scp import load_text  # noqa: E402
from utils.gates import FAIL, PASS, UNRESOLVED, leaf_status, read_gate  # noqa: E402
from utils.perturb import PERTURBATIONS, integrated_lufs, lufs_normalize  # noqa: E402

SR = 16000
# F0 conventions of scripts/plots/plot_pitch_carpet.py: pyin 60-400 Hz on the 20 ms
# grid the rhythm views use, width-3 median filter to kill octave blips.
HOP = 320
FMIN, FMAX = 60.0, 400.0
S3_TARGET_LUFS = -23.0

#: The table's bars, in the table's own words. "< 3x null" fails a tempo/pause
#: row; "> 1.5x null" fails an at-null row; a bare "fails to move" is read at
#: 1.0x null (the pitch row -- see the module docstring). Never tuned per run.
MOVE_X = 3.0
NULL_X = 1.5
MOVES_X = 1.0

#: Dims computed from the waveform directly -- the ones §D.4 requires to be
#: noise-invariant ("rate, pitch register / contour, loudness").
SIGNAL_DIMS = ("char_rate", "f0_mean", "f0_range_st", "f0_slope_st_s", "lufs")
#: mHuBERT-147 k-means dims. `nc`, and exempt from the noise row `[E13]`.
TOKEN_DIMS = ("tok_rate", "burstiness", "npvi", "long_frac")
S3_DIMS = ("s3_dmean", "s3_dmean_raw")
ALL_S7 = SIGNAL_DIMS + TOKEN_DIMS
DIM_ORDER = SIGNAL_DIMS + TOKEN_DIMS + S3_DIMS

RATE_DIMS = ("char_rate", "tok_rate")
#: Register only. `f0_range_st` is scale-invariant under a transposition and is
#: published on the pitch row rather than gated (module docstring, point 4).
PITCH_DIMS = ("f0_mean",)
PAUSE_DIMS = ("long_frac", "burstiness")
LEVEL_DIMS = ("lufs",)
# The reversal row's group. Time reversal permutes frames and changes no
# marginal, so every distributional dim built from a marginal -- char/s
# (len(text)/duration), f0_mean, f0_range_st, lufs -- is invariant BY
# CONSTRUCTION and belongs nowhere near an "at least one moved" test.
# `f0_slope_st_s` is the one contour statistic here that carries direction: it
# is signed, and reversing the audio negates it (measured on 25 utterances of
# this corpus: forward -0.549 st/s, reversed +0.521 st/s, r = -0.957). The
# token dims are kept in the group because run-length ORDER is not a marginal;
# they respond weakly (~1.1-1.8x null), which is exactly why the row is an
# any-of and not an all-of.
REVERSAL_DIMS = ("f0_slope_st_s", "tok_rate", "npvi", "burstiness")

DIM_FAMILY = ({d: "signal" for d in SIGNAL_DIMS} | {d: "token" for d in TOKEN_DIMS}
              | {d: "s3" for d in S3_DIMS})
#: Dims that pass through an NC component (§A.1 `nc` tagging).
NC_DIMS = frozenset(TOKEN_DIMS)

NOT_RUN = "not_run"
REPORTED = "reported"
WITNESS = "witness"


def _row(name, op, params, **kw):
    """One §D.4 table row. `at_null` / `move` / `moves` / `any_move` name dim
    groups; every dim not named is published without a verdict.

    `monotone` maps a gated dim to its required sign of movement. W2 is
    unsigned, so a dim can clear a magnitude bar in the wrong direction --
    exactly the phase-vocoder failure `[E13]` records -- and the sign is read
    separately from the medians.

    `headroom_db` marks a probe that RAISES level: a file whose peak cannot
    absorb that many dB is not eligible, because past full scale the write
    quantiser turns a level probe into a distortion probe. `[E9]` ran its +3 dB
    condition on 32 of 80 clips for exactly this reason. A probe with no
    eligible file records `not_run`; it never reads as a pass.
    """
    d = dict(name=name, op=op, params=params, at_null=(), move=(), moves=(),
             any_move=(), monotone={}, witness=(), reported=(),
             headroom_db=None, note="")
    d.update(kw)
    return d


#: Every non-level row's at-null group: everything except the level dim, which
#: is a witness there (see the module docstring, point 1).
_AT_NULL_NO_LEVEL = tuple(d for d in ALL_S7 if d not in LEVEL_DIMS) + ("s3_dmean",)

#: The §D.4 probe table, transcribed. Order is the table's order.
PROBES = [
    # "1.0x ceiling on every S7 dim; S3 dmean inside dmean_band", and a Fails-if
    # of "--". The S7 half of this row is the CALIBRATION measurement, published
    # as x_ceiling [E20] rather than gated: x_null is 1.0 on it by construction,
    # and x_ceiling of an honest split is ~1.0 only on average -- its own spread
    # over 60 true null splits runs p5 0.53 to p95 1.39 at n = 60 per half, so a
    # pass/fail bar here would fail the harness for sampling noise. The S3 half
    # IS gated: `dmean` inside `dmean_band` is a real statement, the band is
    # computed at this exact n, and it is the row that catches a broken S3 path.
    _row("null", "null", {}, at_null=("s3_dmean",), reported=ALL_S7,
         witness=("s3_dmean_raw",),
         note="empirical null; S7 x_ceiling published (calibration, Fails-if "
              "is '--'), S3 dmean gated inside the band"),
    _row("tempo_1.25", "tempo", {"rate": 1.25}, move=RATE_DIMS,
         monotone={"char_rate": +1, "tok_rate": +1},
         note="WSOLA; a phase vocoder inverts this row [E13]"),
    _row("tempo_0.80", "tempo", {"rate": 0.80}, move=RATE_DIMS,
         monotone={"char_rate": -1, "tok_rate": -1},
         note="WSOLA; a phase vocoder inverts this row [E13]"),
    _row("pause_2x300", "insert_pauses", {"n_pauses": 2, "pause_s": 0.3},
         move=PAUSE_DIMS, note="interior only; long_frac threshold 200 ms [E13]"),
    # The pitch row's Fails-if is a bare "any fails to move" with no multiple,
    # so `moves` reads it at 1.0x null, not at the tempo row's 3x (§A.5: no
    # default thresholds exist). `f0_range_st` is published, not gated -- it is
    # algebraically invariant under a transposition (module docstring, point 4).
    _row("pitch_up_2st", "pitch_shift", {"semitones": 2.0}, moves=PITCH_DIMS,
         monotone={"f0_mean": +1},
         note="asetrate+atempo; 'fails if any fails to move'"),
    _row("pitch_down_2st", "pitch_shift", {"semitones": -2.0}, moves=PITCH_DIMS,
         monotone={"f0_mean": -1},
         note="asetrate+atempo; 'fails if any fails to move'"),
    _row("noise_snr20", "white_noise", {"snr_db": 20.0},
         move=("s3_dmean",), at_null=SIGNAL_DIMS, reported=TOKEN_DIMS,
         witness=("s3_dmean_raw",),
         note="token-domain dims cannot fail this row [E13]; a signal-domain "
              "failure here is a finding about §S7's trim, which the noise "
              "floor can lift above top_db -- diagnose before blaming the dim"),
    _row("gain_-6dB", "gain", {"db": -6.0}, at_null=_AT_NULL_NO_LEVEL,
         witness=LEVEL_DIMS + ("s3_dmean_raw",),
         note="loudness confound row; raw MOS is expected to fail it [E9]"),
    _row("gain_-12dB", "gain", {"db": -12.0}, at_null=_AT_NULL_NO_LEVEL,
         witness=LEVEL_DIMS + ("s3_dmean_raw",), note="deeper level probe [E9]"),
    _row("gain_+3dB", "gain", {"db": 3.0}, at_null=_AT_NULL_NO_LEVEL,
         witness=LEVEL_DIMS + ("s3_dmean_raw",), headroom_db=3.0,
         note="needs 3 dB of headroom; not_run where the reference is already "
              "at full scale [E9]"),
    _row("pad_sil_1s", "pad_silence", {"pad_s": 1.0},
         at_null=ALL_S7 + ("s3_dmean",), witness=("s3_dmean_raw",),
         note="padding footgun: TTSDS Allosaurus SR ranked lead/trail silence"),
    _row("pad_hiss_1s", "pad_hiss", {"pad_s": 1.0, "hiss_db": -45.0},
         at_null=ALL_S7 + ("s3_dmean",), witness=("s3_dmean_raw",),
         note="vocoder-floor padding: the case an energy trim can miss"),
    _row("reverse", "time_reverse", {}, any_move=REVERSAL_DIMS,
         reported=tuple(d for d in ALL_S7 if d not in REVERSAL_DIMS),
         note="'fails if none moves', read over the dims that can carry "
              "direction at all; every marginal-based dim (char/s, f0_mean, "
              "f0_range_st, lufs) is invariant by construction and published"),
    _row("peak_norm_-1dBFS", "peak_normalize", {"peak_dbfs": -1.0},
         at_null=_AT_NULL_NO_LEVEL, witness=LEVEL_DIMS + ("s3_dmean_raw",),
         note="per-clip level change: [E9] measured sd 0.083 MOS from this alone"),
]


# ------------------------------------------------------------ signal-domain

def _signal_worker(a):
    """One load per file -> (path, {dim: value} | error string).

    Trim first: §S7 scores trimmed audio, and the padding rows are precisely a
    test that the trim does its job.

    The error is RETURNED, never swallowed. A worker that silently returns None
    on every file turns a whole scorer family into `not_run` cells that look
    deliberate, which is the one failure mode this runner exists to prevent.
    """
    path, top_db = a
    try:
        import librosa
        from scipy.signal import medfilt
        wav, _ = librosa.load(path, sr=SR)
        if wav.size == 0:
            return path, "empty file"
        wav, _ = librosa.effects.trim(wav, top_db=top_db)
        if wav.size < int(0.5 * SR):
            return path, "< 0.5 s after trim"
        out = {"dur_trim_s": float(wav.size) / SR, "lufs": integrated_lufs(wav, SR)}
        f0, _, _ = librosa.pyin(wav, fmin=FMIN, fmax=FMAX, sr=SR,
                                frame_length=1024, hop_length=HOP)
        if f0 is None or np.all(np.isnan(f0)):
            return path, "no voiced frames"
        v = np.where(np.isnan(f0), 0.0, f0)
        vm = medfilt(v, 3)
        f0 = np.where(np.isnan(f0), np.nan, np.where(vm > 0, vm, f0))
        voiced_at = np.flatnonzero(np.isfinite(f0))
        voiced = f0[voiced_at]
        if voiced.size < 10:
            return path, f"only {voiced.size} voiced frames"
        out["f0_mean"] = float(voiced.mean())
        # p10-p90 in semitones around the utterance's own voiced median; the
        # median cancels in the ratio, so this is 12*log2(p90/p10).
        p10, p90 = np.percentile(voiced, [10, 90])
        out["f0_range_st"] = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else float("nan")
        # Declination slope: OLS of semitones-around-own-median on time, over the
        # voiced frames only. The one signal-domain statistic here that is SIGNED
        # in time, so it is what the reversal row reads; it is register- and
        # level-invariant (the median and the semitone conversion remove both).
        t = voiced_at * (HOP / SR)
        st = 12.0 * np.log2(voiced / np.median(voiced))
        out["f0_slope_st_s"] = (float(np.polyfit(t, st, 1)[0])
                                if t.size >= 20 and np.ptp(t) > 1.0 else float("nan"))
        return path, out
    except Exception as e:
        return path, f"{type(e).__name__}: {e}"


def signal_dims(files, textmap, top_db, workers):
    """-> ({dim: {uid: value}}, {reason: count}) for every SIGNAL_DIMS entry."""
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_signal_worker, [(f, top_db) for f in files], chunksize=1))
    out = {d: {} for d in SIGNAL_DIMS}
    errs = {}
    for path, vals in res:
        if isinstance(vals, str):
            errs[vals] = errs.get(vals, 0) + 1
            continue
        uid = utt_of(path)
        text = textmap.get(uid)
        if text and vals["dur_trim_s"] > 0:
            out["char_rate"][uid] = len(text) / vals["dur_trim_s"]
        for d in SIGNAL_DIMS:
            if d != "char_rate" and np.isfinite(vals.get(d, np.nan)):
                out[d][uid] = float(vals[d])
    return out, errs


# ------------------------------------------------------------- token-domain

def _trim_top_db(a):
    """Worker: 16 kHz mono with lead/trail silence trimmed at `top_db` (the energy trim
    this runner's dims were defined on; scripts/prosody/rhythm_dist.py now cuts to the
    Silero VAD speech span instead). (path, float32) or (path, None)."""
    path, top_db = a
    try:
        import librosa
        wav, _ = librosa.load(path, sr=SR)
        if wav.size == 0:
            return path, None
        wav, _ = librosa.effects.trim(wav, top_db=top_db)
        return path, wav.astype(np.float32)
    except Exception:
        return path, None


def load_dir_top_db(wav_dir, top_db, workers):
    """[(path, trimmed wav)] of a dir's wavs at least 0.5 s long after the trim."""
    files = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_trim_top_db, [(f, top_db) for f in files], chunksize=4))
    return [(p, w) for p, w in res if w is not None and len(w) >= int(0.5 * SR)]


def token_dims(tok, wav_dir, long_frames, top_db, workers, desc=""):
    """-> {dim: {uid: value}} from the real rhythm scorer's own path."""
    from scripts.prosody.rhythm_dist import DIMS, dims_for_wavs
    wavs = load_dir_top_db(wav_dir, top_db, workers)
    arrs, uids, _ = dims_for_wavs(tok, wavs, long_frames, desc=desc, with_uids=True)
    ids = [utt_of(u) for u in uids]
    ren = {"rate": "tok_rate", "burstiness": "burstiness",
           "npvi": "npvi", "long_frac": "long_frac"}
    return {ren[d]: dict(zip(ids, (float(v) for v in arrs[d]))) for d in DIMS}


# ----------------------------------------------------------------------- S3

def mos_scores(file_sets, device):
    """{tag: (files, normalize)} -> {tag: ({uid: MOS}, {uid: measured LUFS})}.

    `normalize` runs the §A.8 path. SOTA-MOS lives in its own venv
    (scripts/score/score_sota_mos.py re-execs into it), so every kept waveform is written
    to a scratch wav and the whole batch is scored by ONE scorer subprocess."""
    out = {tag: ({}, {}) for tag in file_sets}
    keys = {}
    with tempfile.TemporaryDirectory(prefix="d4_s3_") as tmp:
        scp = os.path.join(tmp, "wav.scp")
        with open(scp, "w", encoding="utf-8") as fs:
            for tag, (files, normalize) in file_sets.items():
                for f in files:
                    x, sr = sf.read(f, dtype="float32", always_2d=False)
                    if x.ndim > 1:
                        x = x.mean(axis=1)
                    if x.size < int(0.5 * sr):
                        continue
                    if normalize:
                        x, measured, _ = lufs_normalize(x, sr, S3_TARGET_LUFS)
                        if not np.isfinite(measured):
                            continue
                        out[tag][1][utt_of(f)] = float(measured)
                    k = f"k{len(keys)}"
                    p = os.path.join(tmp, k + ".wav")
                    sf.write(p, np.ascontiguousarray(x, dtype=np.float32), sr, subtype="FLOAT")
                    keys[k] = (tag, utt_of(f))
                    fs.write(f"{k} {p}\n")
        if not keys:
            return out
        res = os.path.join(tmp, "scores.txt")
        rc = subprocess.call(
            [sys.executable, os.path.join(REPO, "scripts", "score", "score_sota_mos.py"),
             "--wav-scp", scp, "--out", res, "--mean-out", os.path.join(tmp, "mean.txt"),
             "--ci-out", os.path.join(tmp, "ci.txt"), "--device", device],
            env={**os.environ, "SCORE_MIN_COVERAGE": "0"}, cwd=REPO)
        if rc != 0:
            raise RuntimeError(f"SOTA-MOS exited {rc}")
        with open(res, encoding="utf-8") as f:
            for line in f:
                k, _, s = line.rstrip("\n").split("\t")
                tag, uid = keys[k]
                out[tag][0][uid] = float(s)
    return out


def dmean_band(ref, n_draws=1000, seed=0):
    """p95 of |mean(A*) - mean(B*)| over independent size-n bootstrap re-draw
    pairs of the anchor: the n-vs-n null band `dmean` is read against (§S3).
    Same construction as scripts/mos_shift.dmean_band, on the anchor half."""
    rng = np.random.default_rng(seed)
    a = rng.choice(ref, size=(n_draws, ref.size), replace=True).mean(axis=1)
    b = rng.choice(ref, size=(n_draws, ref.size), replace=True).mean(axis=1)
    return float(np.percentile(np.abs(a - b), 95))


# ------------------------------------------------------------------ reading

def ratio_reading(probe, null, anchor, n_boot, seed, null_row=False):
    """-> (x, (lo, hi), d_probe, d_null, ceiling) for one S7 dim.

    `x` is `d(probe, A) / d(null, A)`: the response as a multiple of the
    harness's own sampling noise, which is what every §D.4 "3x null" / "1.5x
    null" bar is stated in. Nothing depends on the absolute distance scale.

    `probe` and `null` are ALIGNED over the same B utterances -- the same
    recordings under two transforms -- so B is resampled ONCE per draw and the
    index applied to both. The paired draw cancels the shared B-sample
    variation and leaves the variation that is actually about the perturbation;
    resampling them independently would inflate every interval with noise both
    sides share. A is resampled independently: it is a different half of the
    corpus, not a pairing.

    On the null row itself `x` is 1.0 by construction, so the row is read
    against the reference's own split-half ceiling instead (`d / ceiling`, the
    `x_ceiling` §S7 publishes) -- matched geometry, |A| = |B| `[E20]`. Its
    interval is the ceiling's own split-to-split spread, so a null row that
    sits above the ceiling is `fail`, not a silently passing 1.00x.

    `w2` runs at n_iter=1 inside the bootstrap: its own docstring records that
    iterations 2..n recompute an identical value once the shapes match, which
    they do here whenever |A| = |B|.
    """
    d_p = w2(probe, anchor)
    d_n = w2(null, anchor)
    ceil = ceiling(np.concatenate([anchor, null]))
    if null_row:
        # split-half spread of the ceiling statistic: the interval a perfect
        # system's d_ref occupies at this n
        rng = np.random.default_rng(seed)
        pool = np.concatenate([anchor, null])
        half = pool.size // 2
        draws = np.array([w2(pool[(i := rng.permutation(pool.size))[:half]],
                             pool[i[half:2 * half]], n_iter=1) for _ in range(n_boot)])
        lo, hi = np.percentile(draws, [2.5, 97.5])
        x = d_p / ceil if ceil > 0 else float("nan")
        return x, (float(d_p / hi), float(d_p / lo)) if lo > 0 else (float("nan"),) * 2, \
            d_p, d_n, ceil
    if not (d_n > 0):
        return float("nan"), (float("nan"),) * 2, d_p, d_n, ceil
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, probe.size, size=(n_boot, probe.size))
    ai = rng.integers(0, anchor.size, size=(n_boot, anchor.size))
    ratios = np.empty(n_boot)
    for i in range(n_boot):
        a = anchor[ai[i]]
        dn = w2(null[bi[i]], a, n_iter=1)
        ratios[i] = w2(probe[bi[i]], a, n_iter=1) / dn if dn > 0 else np.nan
    lo, hi = np.nanpercentile(ratios, [2.5, 97.5])
    return d_p / d_n, (float(lo), float(hi)), d_p, d_n, ceil


#: role -> (threshold, direction). The threshold is the table's own words; see
#: the module docstring for why `gate_moves` is 1.0x and `gate_move` is 3x.
GATE_THETA = {"gate_move": (MOVE_X, ">="), "gate_moves": (MOVES_X, ">="),
              "gate_at_null": (NULL_X, "<=")}


def verdict_for(role, x, ci, n, *, theta_at_null=NULL_X, note=""):
    """§A.5 interval reading of one cell. Roles without a threshold return no
    gate at all, so a published-only cell can never be mistaken for a pass.

    `theta_at_null` is NULL_X on every row except the null row, which is read
    against its own ceiling at 1.0x `[E20]`.
    """
    if role not in GATE_THETA:
        return None
    theta, direction = GATE_THETA[role]
    if role == "gate_at_null":
        theta = theta_at_null
    return read_gate(value=x, ci=ci, theta=theta, direction=direction, n=n, note=note)


# -------------------------------------------------------------------- driver

#: Clipped-sample share above which a probe file is discarded. Not zero: WSOLA
#: overlap-add and the pitch resampler overshoot a near-full-scale input by a
#: few samples (measured on this corpus: 32% of files clip under +noise, 5%
#: under +2 st, but the worst file's clipped share is 0.0018% of its samples).
#: Dropping every one of those would remove the LOUDEST third of the corpus and
#: introduce a loudness-selection confound on the rows built to detect one --
#: worse than the distortion it avoids. Above the tolerance the file really is
#: distorted and is dropped.
MAX_CLIPPED_SHARE = 1e-3


def build_probe_dir(spec, files, work_dir, seed):
    """Materialise one probe's wavs. -> (dir, manifests, n_skipped, n_clipped).

    Two different exclusions, and they mean different things:

    * `headroom_db` skips a file BEFORE the transform when its peak cannot
      absorb the level rise: a +3 dB row on a file already at full scale is a
      clipping probe, not a level probe. `[E9]` did the same (+3 dB on 32 of 80
      clips). Applies only to the rows that raise level.
    * a clipped share above `MAX_CLIPPED_SHARE` drops the file AFTER the
      transform, on any row.

    Both are counted into the row so the probe's real n is visible; a probe
    left with nothing to score is recorded `not_run`, never passed.
    """
    d = os.path.join(work_dir, spec["name"])
    os.makedirs(d, exist_ok=True)
    fn = PERTURBATIONS[spec["op"]]
    head = spec["headroom_db"]
    manifests, skipped, clipped = [], 0, 0
    for f in files:
        if head is not None:
            x, _ = sf.read(f, dtype="float32", always_2d=False)
            peak = float(np.abs(x).max()) if x.size else 0.0
            if peak * 10.0 ** (head / 20.0) > 1.0:
                skipped += 1
                continue
        out = os.path.join(d, os.path.basename(f))
        m = fn(f, out, seed=seed, **spec["params"])
        if m["clipped_samples"] > MAX_CLIPPED_SHARE * max(m["n_out"], 1):
            os.remove(out)
            clipped += 1
            continue
        manifests.append(m)
    return d, manifests, skipped, clipped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-set", default="clean")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--n", type=int, default=120,
                    help="total reference utts used (half anchor, half probe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-db", type=float, default=35.0)
    ap.add_argument("--long-ms", type=float, default=200.0,
                    help="long_frac run-length threshold; 200 ms, not 300 [E13]")
    ap.add_argument("--layer", type=int, default=9)
    ap.add_argument("--kmeans-k", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip", nargs="*", default=[], choices=["s3", "rhythm", "signal"],
                    help="record a scorer family's rows not_run instead of running it")
    ap.add_argument("--probes", nargs="*", default=None,
                    choices=[s["name"] for s in PROBES], metavar="NAME",
                    help="subset of probe names; a typo must not silently skip a row")
    ap.add_argument("--work-dir", default=None, help="where perturbed wavs go")
    ap.add_argument("--keep", action="store_true", help="keep the perturbed wavs")
    ap.add_argument("--out", default=None, help="JSON path; default results/d4_probes_<set>_<lang>.json")
    args = ap.parse_args()

    t0 = time.time()
    long_frames = max(1, round(args.long_ms / 1000.0 / 0.02))
    base = os.path.join(REPO, "data", args.test_set, args.lang)
    ref_dir = os.path.join(base, "waveform")
    if not os.path.isdir(ref_dir):
        raise SystemExit(f"missing {ref_dir}")
    textmap = load_text(os.path.join(base, "prompt_text"))

    all_files = sorted(glob.glob(os.path.join(ref_dir, "*.wav")))
    order = np.random.default_rng(args.seed).permutation(len(all_files))[:args.n]
    half = len(order) // 2
    A = [all_files[i] for i in order[:half]]
    B = [all_files[i] for i in order[half:2 * half]]
    specs = [s for s in PROBES if not args.probes or s["name"] in args.probes]
    print(f"reference {ref_dir}  |A| anchor {len(A)}  |B| probes {len(B)}  "
          f"probes {len(specs)}  seed {args.seed}")

    work_dir = args.work_dir or tempfile.mkdtemp(prefix="d4_probes_")
    os.makedirs(work_dir, exist_ok=True)
    anchor_dir = os.path.join(work_dir, "_anchor")
    os.makedirs(anchor_dir, exist_ok=True)
    for f in A:
        dst = os.path.join(anchor_dir, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy2(f, dst)

    # --- materialise every probe first: a transform failure must surface before
    #     any GPU time is spent, and the manifests are part of the result.
    probe_dirs, manifests, skipped, clipped = {}, {}, {}, {}
    for s in specs:
        n = s["name"]
        probe_dirs[n], manifests[n], skipped[n], clipped[n] = \
            build_probe_dir(s, B, work_dir, args.seed)
        extra = []
        if skipped[n]:
            extra.append(f"{skipped[n]} skipped: < {s['headroom_db']:.0f} dB headroom")
        if clipped[n]:
            extra.append(f"{clipped[n]} dropped: past full scale")
        print(f"  [perturb] {n:<18} {len(manifests[n]):3d} wavs"
              + (f"  ({'; '.join(extra)})" if extra else ""))

    scored = {}          # probe/anchor name -> {dim: {uid: value}}
    not_run = {}         # dim -> reason
    scorer_versions = {}

    # --- signal-domain ---------------------------------------------------
    if "signal" in args.skip:
        for d in SIGNAL_DIMS:
            not_run[d] = "--skip signal"
    else:
        print(f"[signal] {' / '.join(SIGNAL_DIMS)} "
              f"({args.workers} workers, pyin is the cost) ...", flush=True)
        scored["_anchor"], errs = signal_dims(A, textmap, args.top_db, args.workers)
        for reason, k in sorted(errs.items()):
            print(f"  anchor: {k} file(s) unscored -- {reason}", file=sys.stderr)
        for s in specs:
            files = sorted(glob.glob(os.path.join(probe_dirs[s["name"]], "*.wav")))
            vals, errs = signal_dims(files, textmap, args.top_db, args.workers)
            scored.setdefault(s["name"], {}).update(vals)
            print(f"  {s['name']:<18} n={len(vals['char_rate'])}"
                  + (f"  unscored: {errs}" if errs else ""), flush=True)
        scorer_versions["signal"] = f"librosa.pyin {FMIN}-{FMAX} Hz hop {HOP}; BS.1770-4 LUFS"

    # --- token-domain ----------------------------------------------------
    if "rhythm" in args.skip:
        for d in TOKEN_DIMS:
            not_run[d] = "--skip rhythm"
    else:
        try:
            from scripts.prosody.rhythm_dist import MODEL_ID, Tokenizer, fit_kmeans
            print(f"[rhythm] mHuBERT-147 layer {args.layer}, k-means k={args.kmeans_k} on A ...",
                  flush=True)
            tok = Tokenizer(args.layer, device=args.device)
            tok.set_centroids(fit_kmeans((tok.features(w) for _, w in
                                          load_dir_top_db(anchor_dir, args.top_db, args.workers)),
                                         args.kmeans_k, args.seed))
            scored.setdefault("_anchor", {}).update(
                token_dims(tok, anchor_dir, long_frames, args.top_db, args.workers, "anchor"))
            for s in specs:
                scored.setdefault(s["name"], {}).update(
                    token_dims(tok, probe_dirs[s["name"]], long_frames, args.top_db,
                               args.workers, s["name"]))
                print(f"  {s['name']:<18} n={len(scored[s['name']]['tok_rate'])}", flush=True)
            scorer_versions["rhythm"] = f"{MODEL_ID} layer {args.layer} k={args.kmeans_k}"
            del tok
        except Exception as e:
            for d in TOKEN_DIMS:
                not_run[d] = f"{type(e).__name__}: {e}"
            print(f"[rhythm] not_run -- {type(e).__name__}: {e}", file=sys.stderr)

    # --- S3 --------------------------------------------------------------
    s3_band = s3_band_raw = float("nan")
    if "s3" in args.skip:
        for d in S3_DIMS:
            not_run[d] = "--skip s3"
    else:
        try:
            from scripts.score.score_sota_mos import HF_REPO, HF_REVISION
            print(f"[s3] SOTA-MOS on {args.device}, two paths: raw and "
                  f"{S3_TARGET_LUFS:+.0f} LUFS (BS.1770-4, §A.8 [E9]) ...", flush=True)
            file_sets = {("_anchor", True): (A, True), ("_anchor", False): (A, False)}
            for s in specs:
                files = sorted(glob.glob(os.path.join(probe_dirs[s["name"]], "*.wav")))
                file_sets[(s["name"], True)] = (files, True)
                file_sets[(s["name"], False)] = (files, False)
            res = mos_scores(file_sets, args.device)
            a_norm, a_raw = res[("_anchor", True)][0], res[("_anchor", False)][0]
            s3_band = dmean_band(np.array(list(a_norm.values())), seed=args.seed)
            s3_band_raw = dmean_band(np.array(list(a_raw.values())), seed=args.seed)
            print(f"  anchor n={len(a_norm)}  mean(norm) {np.mean(list(a_norm.values())):.3f}"
                  f"  dmean_band {s3_band:.4f}   |  mean(raw) "
                  f"{np.mean(list(a_raw.values())):.3f}  band_raw {s3_band_raw:.4f}", flush=True)
            for s in specs:
                n_scores = res[(s["name"], True)][0]
                r_scores = res[(s["name"], False)][0]
                scored.setdefault(s["name"], {}).update(
                    {"s3_dmean": n_scores, "s3_dmean_raw": r_scores})
                print(f"  {s['name']:<18} n={len(n_scores)}", flush=True)
            scored.setdefault("_anchor", {}).update(
                {"s3_dmean": a_norm, "s3_dmean_raw": a_raw})
            scorer_versions["s3"] = (f"SOTA-MOS {HF_REPO}@{HF_REVISION}; "
                                     f"input lufs{S3_TARGET_LUFS:.0f}")
        except Exception as e:
            for d in S3_DIMS:
                not_run[d] = f"{type(e).__name__}: {e}"
            print(f"[s3] not_run -- {type(e).__name__}: {e}", file=sys.stderr)

    # --- read the matrix --------------------------------------------------
    null_name = "null"
    rows, probe_gates = [], {}
    bands = {"s3_dmean": s3_band, "s3_dmean_raw": s3_band_raw}

    for s in specs:
        name = s["name"]
        roles = ({d: "gate_at_null" for d in s["at_null"]}
                 | {d: "gate_move" for d in s["move"]}
                 | {d: "gate_moves" for d in s["moves"]}
                 | {d: "gate_any_move" for d in s["any_move"]}
                 | {d: REPORTED for d in s["reported"]}
                 | {d: WITNESS for d in s["witness"]})
        gates, any_move_hits = [], []
        for dim in DIM_ORDER:
            role = roles.get(dim, REPORTED)
            reason = not_run.get(dim)
            if reason is None and not manifests[name]:
                # the whole probe has no eligible input (e.g. +3 dB on a
                # reference already at full scale)
                reason = (f"no eligible wav: {skipped[name]} below the "
                          f"{s['headroom_db']} dB headroom bar, {clipped[name]} clipped"
                          if s["headroom_db"] else "no wav survived the transform")
            if reason is None and not scored.get(name, {}).get(dim):
                reason = "scorer produced no value on this probe"
            if reason is not None:
                rows.append(dict(probe=name, dim=dim, family=DIM_FAMILY[dim], role=role,
                                 nc=dim in NC_DIMS, n=0, verdict=NOT_RUN, note=reason))
                continue

            pv, av = scored[name][dim], scored["_anchor"][dim]
            nv = scored.get(null_name, {}).get(dim, {})
            if dim in S3_DIMS:
                # S3 is read as |dmean| / dmean_band. §S3 defines the band as
                # this statistic's own n-vs-n null, so it already plays the role
                # x_null plays for S7.
                #
                # The two directions are read differently, and must be. "moves
                # >= 3x band" is a §A.5 interval gate: the whole interval has to
                # clear 3x. "dmean inside dmean_band" is NOT -- the band is p95
                # of |dmean| under the null, and |dmean|'s own 95% interval
                # under that same null has an upper bound of about the band, so
                # requiring hi <= 1.0x is a bar the null itself clears 0.5% of
                # the time (simulated over 200 true-null splits; and in this
                # run's own output the bit-identical `null` probe, |dmean| =
                # 0.017x band, read `unresolved` under it). §S3's words are
                # "a system whose |dmean| sits inside the band is
                # indistinguishable from a re-draw of the reference" -- a
                # statement about the point estimate against a null band that
                # already carries the sampling uncertainty. It is read that way,
                # with the interval published beside it.
                common = sorted(set(pv))
                p = np.array([pv[u] for u in common])
                a = np.array(list(av.values()))
                band = bands[dim]
                dmean = float(p.mean() - a.mean())
                rng = np.random.default_rng(args.seed)
                bp = rng.choice(p, size=(args.n_boot, p.size), replace=True).mean(axis=1)
                ba = rng.choice(a, size=(args.n_boot, a.size), replace=True).mean(axis=1)
                x = abs(dmean) / band if band > 0 else float("nan")
                ci = tuple(float(v) / band for v in
                           np.percentile(np.abs(bp - ba), [2.5, 97.5]))
                if role == "gate_at_null":
                    g = read_gate(value=x, ci=(x, x), theta=1.0, direction="<=",
                                  n=int(p.size),
                                  note=f"|dmean| {abs(dmean):.4f} vs band {band:.4f}; "
                                       f"point-in-band per §S3, interval "
                                       f"[{ci[0]:.2f}, {ci[1]:.2f}]x published")
                else:
                    g = verdict_for(role, x, ci, int(p.size),
                                    note="|dmean| / dmean_band")
                rows.append(dict(probe=name, dim=dim, family="s3", role=role,
                                 nc=False, n=int(p.size), dmean=round(dmean, 5),
                                 dmean_band=round(band, 5),
                                 mean_probe=round(float(p.mean()), 4),
                                 mean_anchor=round(float(a.mean()), 4),
                                 x_null=round(x, 4), x_null_ci=[round(c, 4) for c in ci],
                                 verdict=(g.outcome if g else role),
                                 gate=(g.as_dict() if g else None), note=""))
                if g is not None:
                    gates.append(g)
                continue

            # S7: aligned over the utterances this dim produced under BOTH the
            # probe and the null, so every cell of a column has the same items.
            is_null = name == null_name
            common = sorted(set(pv)) if is_null else sorted(set(pv) & set(nv))
            if len(common) < 10:
                rows.append(dict(probe=name, dim=dim, family=DIM_FAMILY[dim], role=role,
                                 nc=dim in NC_DIMS, n=len(common), verdict=NOT_RUN,
                                 note=f"only {len(common)} utts shared with the null probe"))
                continue
            p = np.array([pv[u] for u in common])
            nul = np.array([nv[u] for u in common]) if not is_null else p
            a = np.array(list(av.values()))
            x, ci, d_ref, d_null, ceil = ratio_reading(
                p, nul, a, args.n_boot, args.seed, null_row=is_null)
            x_ceil = d_ref / ceil if ceil > 0 else float("nan")
            g = verdict_for(role, x, ci, len(common),
                            theta_at_null=(1.0 if is_null else NULL_X),
                            note=("x_ceiling [E20]" if is_null else ""))
            # Monotonicity is a separate requirement from magnitude ("non-monotone
            # OR < 3x null" fails), and W2 is unsigned: a dim can clear the bar
            # in the wrong direction, which is exactly the phase-vocoder failure
            # [E13] records. The sign is read from the medians, probe vs. null
            # (not vs. the anchor -- the anchor is a different half of the
            # corpus, so its offset is sampling noise, not the response), and a
            # wrong sign overrides a passing magnitude.
            note = ""
            sign = 0 if is_null else int(np.sign(np.median(p) - np.median(nul)))
            if g is not None and dim in s["monotone"] and sign != s["monotone"][dim]:
                note = (f"non-monotone: expected {s['monotone'][dim]:+d}, "
                        f"measured {sign:+d}")
                g = replace(g, outcome=FAIL, note=note)
            if role == REPORTED and name == "noise_snr20" and x > MOVE_X:
                # [E13]: the row cannot fail, but a token dim above 3x null is
                # labelled clean-path only in every table that prints it.
                note = "clean-path only"
            rows.append(dict(probe=name, dim=dim, family=DIM_FAMILY[dim], role=role,
                             nc=dim in NC_DIMS, n=len(common),
                             median_probe=round(float(np.median(p)), 4),
                             median_anchor=round(float(np.median(a)), 4),
                             median_null=round(float(np.median(nul)), 4),
                             sign=sign, d_ref=round(d_ref, 6),
                             d_ref_null=round(d_null, 6),
                             ceiling=round(ceil, 6), x_ceiling=round(x_ceil, 4),
                             x_null=round(x, 4), x_null_ci=[round(c, 4) for c in ci],
                             verdict=(g.outcome if g else role),
                             gate=(g.as_dict() if g else None), note=note))
            if g is not None:
                gates.append(g)
            if role == "gate_any_move":
                # A dim counts as moved only if its INTERVAL clears the bar. The
                # bar is MOVES_X: the reversal row's Fails-if is a bare "none
                # moves", like the pitch row's, and states no multiple.
                any_move_hits.append(bool(ci[0] >= MOVES_X))

        if s["any_move"]:
            k = int(sum(any_move_hits))
            # A count, read as a count: "fails if none moves" is satisfied by one
            # dim, so the group is a k >= 1 rollup rather than an interval on any
            # single dim -- each dim's own interval was already used to decide
            # whether it moved.
            g = read_gate(value=float(k), ci=(float(k), float(k)), theta=1.0,
                          direction=">=", n=len(any_move_hits),
                          note=f"'fails if none moves': {k}/{len(any_move_hits)} of "
                               f"{', '.join(s['any_move'])} moved >= {MOVES_X}x null")
            gates.append(g)
            rows.append(dict(probe=name, dim="__any_move__", family="rollup",
                             role="gate_any_move", nc=False, n=len(any_move_hits),
                             x_null=float(k), verdict=g.outcome, gate=g.as_dict(),
                             note=g.note))
        probe_gates[name] = gates

    # --- print -------------------------------------------------------------
    hdr = f"\n{'probe':<18}" + "".join(f"{d:>13}" for d in DIM_ORDER) + f"{'verdict':>12}"
    print(hdr)
    print("-" * len(hdr.strip("\n")))
    by = {(r["probe"], r["dim"]): r for r in rows}
    for s in specs:
        line = f"{s['name']:<18}"
        for d in DIM_ORDER:
            r = by[(s["name"], d)]
            if r["verdict"] == NOT_RUN:
                line += f"{'n/r':>13}"
                continue
            mark = {PASS: " ", FAIL: "!", UNRESOLVED: "?", REPORTED: "\u00b7",
                    WITNESS: "*"}.get(r["verdict"], " ")
            line += f"{r['x_null']:>11.2f}x{mark}"
        st = leaf_status(probe_gates[s["name"]])
        line += f"{st:>12}"
        print(line)
    print(f"\ncells: multiple of the null probe's W2 distance to the anchor "
          f"(S3: |dmean| / dmean_band; null row: x_ceiling [E20])")
    print(f"  blank = gate passed   ! = gate failed   ? = unresolved   "
          f"\u00b7 = reported only   * = witness (expected to move)   n/r = not_run")
    print(f"  bars, in the table's own words: '< {MOVE_X:.0f}x null' fails tempo "
          f"and pauses; a bare 'fails to move' is read at {MOVES_X:.0f}x "
          f"(pitch, reversal); '> {NULL_X}x null' fails an at-null cell; S3 "
          f"at-null = inside dmean_band")
    for s in specs:
        if s["note"]:
            print(f"  {s['name']:<18} {s['note']}")
    for d, reason in sorted(not_run.items()):
        print(f"  NOT RUN  {d:<14} {reason}")

    failures = [(r["probe"], r["dim"], r["note"]) for r in rows if r["verdict"] == FAIL]
    print(f"\n{len(failures)} failing cell(s):")
    for p, d, note in failures:
        r = by[(p, d)]
        print(f"  {p:<18} {d:<14} x_null {r.get('x_null')}  "
              f"CI {r.get('x_null_ci')}  {note or r['gate']['note']}")

    # --- write -------------------------------------------------------------
    out = args.out or os.path.join(REPO, "results",
                                   f"d4_probes_{args.test_set}_{args.lang}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    doc = dict(
        protocol="v2.0-core §D.4", test_set=args.test_set, lang=args.lang,
        seed=args.seed, n_anchor=len(A), n_probe=len(B), n_boot=args.n_boot,
        move_x=MOVE_X, null_x=NULL_X, s3_input=f"lufs{S3_TARGET_LUFS:.0f}",
        s3_dmean_band=s3_band, s3_dmean_band_raw=s3_band_raw,
        top_db=args.top_db, long_ms=args.long_ms,
        scorer_versions=scorer_versions, not_run=not_run,
        elapsed_s=round(time.time() - t0, 1),
        probe_status={s["name"]: leaf_status(probe_gates[s["name"]]) for s in specs},
        probes=[dict(spec=dict(s), n_wavs=len(manifests[s["name"]]),
                     n_skipped_headroom=skipped[s["name"]],
                     n_dropped_clipped=clipped[s["name"]],
                     manifest_sample=manifests[s["name"]][:2]) for s in specs],
        rows=rows,
    )
    with open(out, "w") as fh:
        json.dump(doc, fh, indent=2, default=float)
    csv_out = out.replace(".json", "_matrix.csv")
    fields = ["probe", "dim", "family", "role", "nc", "n", "x_null", "x_null_ci",
              "x_ceiling", "d_ref", "d_ref_null", "ceiling", "median_probe",
              "median_anchor", "dmean", "dmean_band", "mean_probe", "mean_anchor",
              "verdict", "note"]
    with open(csv_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {out}\n-> {csv_out}")

    if not args.keep and not args.work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)
    else:
        print(f"-> perturbed wavs kept in {work_dir}")

    blocked = [n for n, g in probe_gates.items() if leaf_status(g) in (FAIL, UNRESOLVED)]
    n_nr = sum(1 for r in rows if r["verdict"] == NOT_RUN)
    print(f"{len(specs) - len(blocked)}/{len(specs)} probe rows pass; "
          f"{n_nr} not_run cell(s); elapsed {time.time() - t0:.0f}s")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
