"""Voice-texture measures via Praat (parselmouth). GPL-3.0 — see ./LICENSE.

This module imports a GPL library and therefore lives inside `utils/gpl/`. It is
never imported by the Apache-2.0 harness; it is executed as
`python -m utils.gpl.texture` with JSON on stdin and JSON on stdout
(`utils/gpl/run.py`).

Praat is used rather than a hand-rolled implementation because it is the
reference the CAPE-V / GRBAS and PVQD literature reports against: a jitter
number is only comparable to published clinical values if it is computed the way
those papers computed it. The measures feed appendix 5.2a's texture rows
(breathy / pressed / rough / creaky / whisper), each read as a delta against the
same voice's neutral rendering, never as an absolute.

Input:   {"wav": "path.wav"} or {"probe": true}
Output:  {"jitter_local": .., "shimmer_local": .., "hnr_db": .., "cpps_db": ..,
          "f0_median_hz": .., "voiced_fraction": ..}
"""
import json
import sys

import parselmouth
from parselmouth.praat import call as praat

#: Pitch search range. Wide enough for adult male to adult female without
#: admitting the octave errors a 500 Hz ceiling invites on creaky voice.
F0_MIN, F0_MAX = 60.0, 400.0


def measure(wav: str) -> dict:
    snd = parselmouth.Sound(wav)
    point = praat(snd, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
    pitch = praat(snd, "To Pitch", 0.0, F0_MIN, F0_MAX)
    harm = praat(snd, "To Harmonicity (cc)", 0.01, F0_MIN, 0.1, 1.0)
    cep = praat(snd, "To PowerCepstrogram", F0_MIN, 0.002, 5000.0, 50.0)

    n_frames = praat(pitch, "Get number of frames")
    voiced = sum(1 for i in range(1, int(n_frames) + 1)
                 if praat(pitch, "Get value in frame", i, "Hertz") > 0)

    return {
        # jitter/shimmer arguments are Praat's documented defaults: time range
        # 0..0 (whole file), period floor/ceiling 1e-4/0.02 s, max factor 1.3
        "jitter_local": praat(point, "Get jitter (local)", 0, 0, 1e-4, 0.02, 1.3),
        "jitter_rap": praat(point, "Get jitter (rap)", 0, 0, 1e-4, 0.02, 1.3),
        "shimmer_local": praat([snd, point], "Get shimmer (local)",
                               0, 0, 1e-4, 0.02, 1.3, 1.6),
        "shimmer_apq3": praat([snd, point], "Get shimmer (apq3)",
                              0, 0, 1e-4, 0.02, 1.3, 1.6),
        "hnr_db": praat(harm, "Get mean", 0, 0),
        "cpps_db": praat(cep, "Get CPPS", False, 0.01, 0.001, 60.0, 330.0,
                         0.05, "Parabolic", 0.001, 0.05,
                         "Straight", "Robust"),
        "f0_median_hz": praat(pitch, "Get quantile", 0, 0, 0.5, "Hertz"),
        "voiced_fraction": voiced / n_frames if n_frames else 0.0,
        "duration_s": snd.get_total_duration(),
    }


def main() -> int:
    req = json.loads(sys.stdin.read() or "{}")
    if req.get("probe"):
        print(json.dumps({"ok": True, "tool": "texture",
                          "praat": parselmouth.PRAAT_VERSION,
                          "parselmouth": parselmouth.VERSION}))
        return 0
    wav = req.get("wav")
    if not wav:
        print(json.dumps({"error": "no 'wav' in request"}), file=sys.stderr)
        return 2
    print(json.dumps(measure(wav)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
