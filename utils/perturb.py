"""Deterministic perturbations with a known scorer response (protocol §D.4).

The retired protocol v2.0 (§D.4) validates every scorer against perturbations
whose correct answer is known *before* the scorer runs -- the only construction
with power at this n ("listener correlation over ~12 systems has no power and
is not a validation"). This module is the transform half of that; the driver
that reads the answers is scripts/analysis/run_d4_probes.py.

Every entry has one signature

    perturb(wav_in, wav_out, *, seed, **params) -> dict

and returns what it actually did -- parameters, durations, levels, clipped
sample count -- so a probe row can never be published without the evidence that
the transform was applied as claimed. `PERTURBATIONS` maps names to callables.

CLI (one file, for inspection):
    python utils/perturb.py --list
    python utils/perturb.py tempo in.wav out.wav -p rate=1.25
    python utils/perturb.py pad_hiss in.wav out.wav --seed 7 -p hiss_db=-45

Determinism. Every random draw (noise, hiss, pause positions) comes from a
stream keyed by (seed, op, basename of wav_in), never from call order, so one
file perturbed alone is bit-identical to the same file perturbed inside a batch
and re-running a subset reproduces the whole.

Tempo and pitch go through ffmpeg's `atempo` (WSOLA) and never a phase vocoder.
librosa's `time_stretch` smears transients enough to merge token boundaries, so
a 25% speed-up LOWERED the measured token rate (30.0 -> 27.9 tok/s) and
inverted the probe's expected response: the probe was broken, not the metric
`[E13]`. `[E13]` is also why the pause probe's gap is 300 ms and the rhythm
`long_frac` threshold is 200 ms -- a 300 ms threshold silently missed its own
probe because ~200 ms of stable frames survive tokenization.

Level changes are reported, not silently repaired. `gain` and `peak_normalize`
count the samples they push past full scale: clipping is distortion, not level,
and a clipped file is not a valid level probe (the `[E9]` level probe dropped
the clips it could not run: +3 dB ran on 32 of 80 clips).

BS.1770-4 integrated loudness lives here as well (`integrated_lufs`,
`lufs_normalize`). S3 scores loudness-normalized input at -23 LUFS `[E9]` and
pyloudnorm is not installed in this environment, so the K-weighting (two
biquads) and the gated mean-square are implemented directly on scipy; the
filter designs reproduce the spec's 48 kHz coefficient table (see
`k_weighting_sos`).
"""
import argparse
import hashlib
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy import signal

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


# ------------------------------------------------------------------ plumbing

def _rng(seed, op, wav_in):
    """Per-(seed, op, file) random stream.

    Keyed on the file's basename instead of its position in a list so a probe
    re-run over a subset of files reproduces the batch run bit-for-bit, and so
    two probes never share a noise realisation.
    """
    h = hashlib.blake2b(f"{op}\0{os.path.basename(wav_in)}".encode(),
                        digest_size=8).digest()
    return np.random.default_rng([int(seed), int.from_bytes(h, "big")])


def _read(path):
    """-> (mono float32, sample rate, subtype). One open, so the subtype the
    file was written with is what the output is written back as."""
    with sf.SoundFile(path) as f:
        sr, subtype = f.samplerate, f.subtype
        x = f.read(dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), int(sr), subtype


def _write(path, y, sr, subtype):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    sf.write(path, np.asarray(y, dtype=np.float32), sr, subtype=subtype)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def _manifest(op, wav_in, wav_out, x, y, sr, seed, **extra):
    """The row that proves the transform ran, carried into the probe report."""
    d = dict(
        op=op, wav_in=wav_in, wav_out=wav_out, seed=int(seed), sr=int(sr),
        n_in=int(x.size), n_out=int(y.size),
        dur_in_s=round(x.size / sr, 6), dur_out_s=round(y.size / sr, 6),
        peak_in=round(float(np.abs(x).max()) if x.size else 0.0, 6),
        peak_out=round(float(np.abs(y).max()) if y.size else 0.0, 6),
        rms_in=round(_rms(x), 8), rms_out=round(_rms(y), 8),
        # > 1.0 is past full scale: the write quantiser will flatten it. Counted
        # rather than avoided so the driver can drop the file from a level row.
        clipped_samples=int(np.count_nonzero(np.abs(y) > 1.0)),
    )
    d.update(extra)
    return d


def _atempo_chain(rate):
    """`atempo` filter string for an arbitrary rate.

    One stage accepts 0.5..100, so slow-downs below 0.5 are chained halvings.
    Written out even though the protocol's rates are 0.8 / 1.25 / 2^(±2/12):
    a silently clamped tempo probe reads as a metric that failed to respond.
    """
    r = float(rate)
    if not r > 0:
        raise ValueError(f"tempo rate must be positive, got {rate!r}")
    stages = []
    while r < 0.5:
        stages.append(0.5)
        r /= 0.5
    while r > 2.0:
        stages.append(2.0)
        r /= 2.0
    stages.append(r)
    return ",".join(f"atempo={s:.10f}" for s in stages)


def _ffmpeg(x, sr, filt):
    """Run one ffmpeg audio filter chain over an in-memory signal.

    Both temporaries are 32-bit float wav, so the only quantisation in a probe
    is the single write of the final file in the input's own subtype.
    """
    with tempfile.TemporaryDirectory(prefix="perturb_") as td:
        a, b = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
        sf.write(a, x, sr, subtype="FLOAT")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-nostdin",
                        "-i", a, "-filter:a", filt, "-c:a", "pcm_f32le", b],
                       check=True)
        y, _ = sf.read(b, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return np.ascontiguousarray(y, dtype=np.float32)


# -------------------------------------------------------------- BS.1770-4

# ITU-R BS.1770-4 K-weighting as two biquads. The spec tabulates coefficients at
# 48 kHz only; these are the analytic designs whose bilinear transform
# reproduces that table to machine precision (checked against Tables 1 and 2:
# max coefficient error 9e-16), so the filter is correct at the 16 / 22.05 / 24
# kHz rates this tree actually holds rather than only at 48 kHz.
_SHELF_G = 3.999843853973347      # dB, shelf gain
_SHELF_FC = 1681.974450955533     # Hz
_SHELF_Q = 0.7071752369554196
# The shelf's mid-band (`Vb`) exponent is not 1/2: the ITU design places the
# shelf's midpoint gain slightly off the geometric mean, and 1/2 misses the
# tabulated numerator by 2.6e-5 -- small, but it is a published coefficient
# table and reproducing it exactly is the only way this stays checkable.
_SHELF_VB_EXP = 0.4996667741545416
_HPF_FC = 38.13547087602444       # Hz, RLB high-pass
_HPF_Q = 0.5003270373238773

BLOCK_S = 0.400          # gating block, BS.1770-4 3.1
BLOCK_OVERLAP = 0.75     # 75% overlap -> 100 ms hop
ABS_GATE_LUFS = -70.0    # absolute gate
REL_GATE_LU = 10.0       # relative gate, 10 LU below the ungated mean
# -0.691 dB offset: it cancels the K-weighting's gain at 997 Hz, which is why a
# full-scale 997 Hz tone measures exactly -3.01 LUFS on one channel.
LUFS_OFFSET = -0.691


def k_weighting_sos(sr):
    """(2, 6) second-order sections of the BS.1770-4 K-weighting at `sr`.

    Both stages are designed by the bilinear transform with the pre-warp
    `K = tan(pi f / sr)`, which is what makes the 48 kHz output identical to
    the spec's table; `alpha = sin(w0)/2Q` (the RBJ cookbook form) does not,
    it lands 0.26 dB off at 997 Hz.
    """
    # stage 1: high-frequency shelving filter
    k = np.tan(np.pi * _SHELF_FC / sr)
    vh = 10.0 ** (_SHELF_G / 20.0)
    vb = vh ** _SHELF_VB_EXP
    a0 = 1.0 + k / _SHELF_Q + k * k
    b1 = np.array([(vh + vb * k / _SHELF_Q + k * k) / a0,
                   2.0 * (k * k - vh) / a0,
                   (vh - vb * k / _SHELF_Q + k * k) / a0])
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0,
                   (1.0 - k / _SHELF_Q + k * k) / a0])
    # stage 2: RLB high-pass (numerator is exactly [1, -2, 1] -- a double zero
    # at DC, so the filter has no DC response to trade off)
    k = np.tan(np.pi * _HPF_FC / sr)
    a0 = 1.0 + k / _HPF_Q + k * k
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2.0 * (k * k - 1.0) / a0,
                   (1.0 - k / _HPF_Q + k * k) / a0])
    return np.stack([np.concatenate([b1, a1]), np.concatenate([b2, a2])])


def integrated_lufs(x, sr):
    """BS.1770-4 gated integrated loudness of a mono signal, in LUFS.

    Mono is measured with channel weight G = 1, the pyloudnorm convention: the
    same signal duplicated to stereo reads 3.01 LU higher. Only *differences*
    are ever read here, and the normalisation target is applied under the same
    convention, so the offset cancels.

    Returns -inf for a signal with no block above the absolute gate (digital
    silence), which is the spec's own answer and keeps the caller from
    normalising a silent file by an infinite gain.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < int(BLOCK_S * sr):
        return float("-inf")
    y = signal.sosfilt(k_weighting_sos(sr), x)
    block = int(round(BLOCK_S * sr))
    hop = int(round(block * (1.0 - BLOCK_OVERLAP)))
    n_blocks = 1 + (y.size - block) // hop
    if n_blocks < 1:
        return float("-inf")
    # strided view: the 75%-overlapped blocks are a sliding window, not a copy
    frames = np.lib.stride_tricks.sliding_window_view(y, block)[::hop]
    ms = np.mean(np.square(frames), axis=1)
    with np.errstate(divide="ignore"):
        loud = LUFS_OFFSET + 10.0 * np.log10(ms)
    keep = loud > ABS_GATE_LUFS
    if not keep.any():
        return float("-inf")
    # relative gate is computed from the absolutely-gated mean square, not from
    # the mean of the block loudnesses (BS.1770-4 3.1 step 3)
    rel = LUFS_OFFSET + 10.0 * np.log10(ms[keep].mean()) - REL_GATE_LU
    keep &= loud > rel
    if not keep.any():
        return float("-inf")
    return float(LUFS_OFFSET + 10.0 * np.log10(ms[keep].mean()))


def lufs_normalize(x, sr, target=-23.0):
    """-> (scaled signal, measured LUFS, applied gain dB) at `target` LUFS.

    One pass, as pyloudnorm does. It is not exactly idempotent: the -70 LUFS
    absolute gate is an absolute threshold, so a large gain change can move a
    near-silent block across it. The residual is reported by the caller rather
    than iterated away, because iterating would hide exactly that effect.
    """
    lufs = integrated_lufs(x, sr)
    if not np.isfinite(lufs):
        return np.asarray(x, dtype=np.float32), lufs, 0.0
    gain_db = float(target) - lufs
    return (np.asarray(x, dtype=np.float32) * np.float32(10.0 ** (gain_db / 20.0)),
            lufs, gain_db)


# ------------------------------------------------------------- perturbations

def null(wav_in, wav_out, *, seed=0):
    """Untouched copy -- the empirical null every other row is read against.

    Deliberately a read/write round trip rather than a file copy: the anchor,
    the null and every perturbed probe then share one I/O path, so the null row
    measures the harness's own sampling noise and nothing else. `bit_exact`
    records that the round trip really was lossless.
    """
    x, sr, subtype = _read(wav_in)
    _write(wav_out, x, sr, subtype)
    back, _, _ = _read(wav_out)
    return _manifest("null", wav_in, wav_out, x, x, sr, seed,
                     bit_exact=bool(back.size == x.size and np.array_equal(back, x)))


def tempo(wav_in, wav_out, *, seed=0, rate=1.25):
    """Uniform tempo change at constant pitch, ffmpeg `atempo` (WSOLA).

    Never a phase vocoder: see the module docstring for the inverted-response
    failure this exists to avoid.
    """
    x, sr, subtype = _read(wav_in)
    y = _ffmpeg(x, sr, _atempo_chain(rate))
    _write(wav_out, y, sr, subtype)
    return _manifest("tempo", wav_in, wav_out, x, y, sr, seed,
                     rate=float(rate), method="ffmpeg atempo (WSOLA)",
                     dur_ratio=round(float(y.size) / max(x.size, 1), 6))


def insert_pauses(wav_in, wav_out, *, seed=0, n_pauses=2, pause_s=0.3):
    """Splice digital silences into the interior (10%..90% of the file).

    Interior only: a pause at either edge is padding, which the scoring path's
    trim removes, and the row would then measure the trim instead of the pause
    dims. Positions are drawn in the original signal and spliced back to front
    so every recorded position indexes the input.
    """
    x, sr, subtype = _read(wav_in)
    rng = _rng(seed, "insert_pauses", wav_in)
    lo, hi = int(0.1 * x.size), int(0.9 * x.size)
    pos = np.sort(rng.integers(lo, max(hi, lo + 1), size=int(n_pauses)))
    gap = np.zeros(int(round(pause_s * sr)), dtype=np.float32)
    y = x
    for p in pos[::-1]:
        y = np.concatenate([y[:p], gap, y[p:]])
    _write(wav_out, y, sr, subtype)
    return _manifest("insert_pauses", wav_in, wav_out, x, y, sr, seed,
                     n_pauses=int(n_pauses), pause_s=float(pause_s),
                     positions_s=[round(float(p) / sr, 4) for p in pos])


def pitch_shift(wav_in, wav_out, *, seed=0, semitones=2.0):
    """Pitch shift at constant duration: `asetrate` + `atempo` + `aresample`.

    asetrate takes an integer rate, so the realised shift is quantised; the
    atempo factor is derived from the *realised* ratio and `semitones_actual`
    is reported, because a probe that claims +2.000 st and applied +1.998 st
    would misstate the known answer it is validating against.
    """
    x, sr, subtype = _read(wav_in)
    rate = int(round(sr * 2.0 ** (float(semitones) / 12.0)))
    ratio = rate / sr
    y = _ffmpeg(x, sr, f"asetrate={rate},{_atempo_chain(1.0 / ratio)},aresample={sr}")
    _write(wav_out, y, sr, subtype)
    return _manifest("pitch_shift", wav_in, wav_out, x, y, sr, seed,
                     semitones=float(semitones),
                     semitones_actual=round(12.0 * float(np.log2(ratio)), 6),
                     asetrate=rate, method="ffmpeg asetrate+atempo",
                     dur_ratio=round(float(y.size) / max(x.size, 1), 6))


def white_noise(wav_in, wav_out, *, seed=0, snr_db=20.0):
    """Additive white gaussian noise at a per-file SNR.

    The SNR is against the file's whole-signal power, silence included, so the
    noise level is a property of the file and not of its pause structure.
    """
    x, sr, subtype = _read(wav_in)
    rng = _rng(seed, "white_noise", wav_in)
    p_sig = float(np.mean(np.square(x, dtype=np.float64))) or 1e-12
    sigma = float(np.sqrt(p_sig / 10.0 ** (float(snr_db) / 10.0)))
    y = x + rng.normal(0.0, sigma, x.size).astype(np.float32)
    _write(wav_out, y, sr, subtype)
    return _manifest("white_noise", wav_in, wav_out, x, y, sr, seed,
                     snr_db=float(snr_db), noise_sigma=round(sigma, 9))


def gain(wav_in, wav_out, *, seed=0, db=-6.0):
    """Pure level change. `clipped_samples` in the manifest is the row's own
    validity check: past full scale this is a distortion probe, not a level
    probe, and the driver drops those files `[E9]`."""
    x, sr, subtype = _read(wav_in)
    y = (x * np.float32(10.0 ** (float(db) / 20.0))).astype(np.float32)
    _write(wav_out, y, sr, subtype)
    return _manifest("gain", wav_in, wav_out, x, y, sr, seed, db=float(db))


def pad_silence(wav_in, wav_out, *, seed=0, pad_s=1.0):
    """Digital-silence lead + trail. The padding footgun: TTSDS's Allosaurus
    speaking rate *ranked* lead/trail silence (rho +0.6 with measured padding),
    so every dim is required to be invariant to this."""
    x, sr, subtype = _read(wav_in)
    n = int(round(float(pad_s) * sr))
    pad = np.zeros(n, dtype=np.float32)
    y = np.concatenate([pad, x, pad])
    _write(wav_out, y, sr, subtype)
    return _manifest("pad_silence", wav_in, wav_out, x, y, sr, seed,
                     pad_s=float(pad_s), pad_samples=n)


def pad_hiss(wav_in, wav_out, *, seed=0, pad_s=1.0, hiss_db=-45.0):
    """Lead + trail of low-level hiss instead of digital zeros -- the realistic
    vocoder-floor case, and the one an energy trim can actually miss.
    `hiss_db` is relative to the file's speech RMS."""
    x, sr, subtype = _read(wav_in)
    rng = _rng(seed, "pad_hiss", wav_in)
    n = int(round(float(pad_s) * sr))
    amp = (_rms(x) or 1e-9) * 10.0 ** (float(hiss_db) / 20.0)
    y = np.concatenate([rng.normal(0.0, amp, n).astype(np.float32), x,
                        rng.normal(0.0, amp, n).astype(np.float32)])
    _write(wav_out, y, sr, subtype)
    return _manifest("pad_hiss", wav_in, wav_out, x, y, sr, seed,
                     pad_s=float(pad_s), pad_samples=n, hiss_db=float(hiss_db),
                     hiss_sigma=round(float(amp), 9))


def time_reverse(wav_in, wav_out, *, seed=0):
    """Time-reversed audio. Duration and every marginal are held exactly, so a
    dim that moves here is reading temporal direction and a dim that cannot
    (char/s is a duration ratio) is expected not to."""
    x, sr, subtype = _read(wav_in)
    y = np.ascontiguousarray(x[::-1])
    _write(wav_out, y, sr, subtype)
    return _manifest("time_reverse", wav_in, wav_out, x, y, sr, seed)


def peak_normalize(wav_in, wav_out, *, seed=0, peak_dbfs=-1.0):
    """Peak-normalise to `peak_dbfs`. This is a *per-file* level change, not a
    fix for one: `[E9]` measured a per-clip sd of 0.083 MOS from peak
    normalisation alone, which is why S3 normalises loudness, not peak."""
    x, sr, subtype = _read(wav_in)
    peak = float(np.abs(x).max()) if x.size else 0.0
    db = (float(peak_dbfs) - 20.0 * float(np.log10(peak))) if peak > 0 else 0.0
    y = (x * np.float32(10.0 ** (db / 20.0))).astype(np.float32)
    _write(wav_out, y, sr, subtype)
    return _manifest("peak_normalize", wav_in, wav_out, x, y, sr, seed,
                     peak_dbfs=float(peak_dbfs), gain_db=round(db, 6))


#: Probe name -> callable. Every value takes (wav_in, wav_out, *, seed, **params).
PERTURBATIONS = {
    "null": null,
    "tempo": tempo,
    "insert_pauses": insert_pauses,
    "pitch_shift": pitch_shift,
    "white_noise": white_noise,
    "gain": gain,
    "pad_silence": pad_silence,
    "pad_hiss": pad_hiss,
    "time_reverse": time_reverse,
    "peak_normalize": peak_normalize,
}


def perturb(op, wav_in, wav_out, *, seed=0, **params):
    """Dispatch by registry name; unknown names fail loudly rather than
    silently writing an unperturbed copy that would read as a pass."""
    try:
        fn = PERTURBATIONS[op]
    except KeyError:
        raise KeyError(f"unknown perturbation {op!r}; have {sorted(PERTURBATIONS)}") from None
    return fn(wav_in, wav_out, seed=seed, **params)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("op", nargs="?", help=f"one of {', '.join(sorted(PERTURBATIONS))}")
    ap.add_argument("wav_in", nargs="?")
    ap.add_argument("wav_out", nargs="?")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-p", "--param", action="append", default=[],
                    metavar="NAME=VALUE", help="perturbation parameter; repeatable")
    ap.add_argument("--list", action="store_true", help="list the registry and exit")
    args = ap.parse_args()

    if args.list or not args.op:
        for name, fn in sorted(PERTURBATIONS.items()):
            print(f"{name:<16s} {(fn.__doc__ or '').splitlines()[0]}")
        return
    if not (args.wav_in and args.wav_out):
        raise SystemExit("wav_in and wav_out are required")

    params = {}
    for kv in args.param:
        k, _, v = kv.partition("=")
        try:
            params[k] = float(v)
        except ValueError:
            params[k] = v
    row = perturb(args.op, args.wav_in, args.wav_out, seed=args.seed, **params)
    for k, v in row.items():
        print(f"{k:<18s} {v}")


if __name__ == "__main__":
    main()
