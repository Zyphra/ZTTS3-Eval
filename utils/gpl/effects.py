"""Game-mix DSP chains via pedalboard. GPL-3.0 — see ./LICENSE.

Imports a GPL library, so it lives inside `utils/gpl/` and is only ever executed
as `python -m utils.gpl.effects` with JSON on stdin/stdout
(`utils/gpl/run.py`). The Apache-2.0 harness never links against it.

Chains are appendix 8.7's, applied to the system's own clean output:

    room        small-room reverb, then a limiter
    radio       300 Hz-3.4 kHz band, soft-clip distortion, -30 dB noise floor
    occlusion   1 kHz lowpass, -12 dB, long reverb tail

The mobile-codec chain is deliberately absent: 8.7 shares the core's GSM 06.10
implementation (ffmpeg `libgsm`, permissive) so that one chain does not exist in
two versions, and so the core never depends on copyleft.

Every chain is deterministic given its parameters -- the noise floor takes an
explicit seed -- because a channel that varies per run puts its variance inside
the floor it is compared against, the same reason S6's packet loss is seeded.

Input:   {"wav_in": .., "wav_out": .., "chain": "room", "seed": 0} or {"probe": true}
Output:  {"chain": .., "params": {..}, "duration_s": ..}
"""
import json
import sys

import numpy as np
import soundfile as sf
from pedalboard import (Distortion, Gain, HighpassFilter, Limiter,
                        LowpassFilter, Pedalboard, Reverb)

#: Room size chosen so the impulse's Schroeder-integrated RT60 is ~0.4 s, which
#: is the appendix's spec rather than pedalboard's arbitrary 0-1 knob.
ROOM_SIZE = 0.28
NOISE_FLOOR_DBFS = -30.0


def _board(chain: str) -> tuple[Pedalboard, dict]:
    if chain == "room":
        return (Pedalboard([Reverb(room_size=ROOM_SIZE), Limiter()]),
                {"room_size": ROOM_SIZE, "rt60_target_s": 0.4})
    if chain == "radio":
        return (Pedalboard([HighpassFilter(cutoff_frequency_hz=300),
                            LowpassFilter(cutoff_frequency_hz=3400),
                            Distortion(drive_db=12)]),
                {"band_hz": [300, 3400], "drive_db": 12,
                 "noise_floor_dbfs": NOISE_FLOOR_DBFS})
    if chain == "occlusion":
        return (Pedalboard([LowpassFilter(cutoff_frequency_hz=1000),
                            Gain(gain_db=-12),
                            Reverb(room_size=0.7, wet_level=0.4)]),
                {"lowpass_hz": 1000, "gain_db": -12, "room_size": 0.7})
    raise ValueError(f"unknown chain {chain!r}")


def apply_chain(wav_in: str, wav_out: str, chain: str, seed: int = 0) -> dict:
    x, sr = sf.read(wav_in, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    board, params = _board(chain)
    y = board(x.astype(np.float32), sr)
    if chain == "radio":
        rng = np.random.default_rng(seed)
        amp = 10 ** (NOISE_FLOOR_DBFS / 20)
        y = y + rng.normal(0, amp, y.shape).astype(np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:                      # never clip into the scorer
        y = y / peak
        params["normalized_by"] = peak
    sf.write(wav_out, y, sr)
    return {"chain": chain, "params": params, "seed": seed,
            "duration_s": len(y) / sr, "sr": sr}


def main() -> int:
    req = json.loads(sys.stdin.read() or "{}")
    if req.get("probe"):
        import pedalboard
        print(json.dumps({"ok": True, "tool": "effects",
                          "pedalboard": pedalboard.__version__,
                          "chains": ["room", "radio", "occlusion"]}))
        return 0
    try:
        out = apply_chain(req["wav_in"], req["wav_out"], req["chain"],
                          int(req.get("seed", 0)))
    except KeyError as e:
        print(json.dumps({"error": f"missing {e}"}), file=sys.stderr)
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
