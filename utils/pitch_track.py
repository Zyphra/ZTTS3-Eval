"""Pitch tracks for the paired style and prosody measures: SwiftF0 (MIT; ONNX, CPU).

    track(wav, trim)        SwiftF0 frames of a 16 kHz array, optionally edge-trimmed by the
                            Silero VAD
    load_16k(path)          a wav file as a 16 kHz mono array
    tracks(paths, workers)  track of many wav files, process-pool parallel

Callers: scripts/score/score_stylechan.py (voicing, F0 median), scripts/score/
score_punctprosody.py (terminal F0 slope, F0 range) and scripts/prep/extract_speaker_rarity.py
(F0 median, IQR, voiced fraction). The pitch-range metric keeps its own pYIN tracker
(utils/pitch_range.py), so its numbers do not move with this one.

A frame is voiced when SwiftF0's confidence is at least 0.5 (the model's calibration) and
its level is within 50 dB of the loudest frame (the pitch-range metric's gate: near-silent
frames are not voice). The search band is the model's full range (46.875-2093.75 Hz): on the
human shouted EARS prompts it moves no utterance's median F0 by more than 0.15 st against a
400 Hz ceiling, and it cannot clip a voice that does go higher.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from typing import NamedTuple

import numpy as np

from utils import vad

SR = 16000
FRAME_S = 0.016           # SwiftF0's 256-sample hop
MIN_SAMPLES = 8000        # audio shorter than 0.5 s (after any trim) is not tracked
VOICED_CONF = 0.5         # SwiftF0's voicing threshold
GATE_DB = -50.0           # frames this far below the loudest frame are not voice

_DETECTOR = None


class Track(NamedTuple):
    """SwiftF0 frames of one utterance; frame i is centred on i * FRAME_S s.

    f0     float32 Hz, NaN where the frame is not voiced (confidence or level gate)
    conf   SwiftF0's voicing confidence per frame (0-1)
    db     frame level in dB relative to the loudest frame
    """
    f0: np.ndarray
    conf: np.ndarray
    db: np.ndarray


def _detector():
    """One single-threaded detector per process (the pool supplies the parallelism)."""
    global _DETECTOR
    if _DETECTOR is None:
        from swift_f0 import SwiftF0
        _DETECTOR = SwiftF0(threads=1)
    return _DETECTOR


def track(wav, trim=True):
    """Track of a 16 kHz utterance, or None when it is shorter than MIN_SAMPLES. With `trim`,
    the utterance is first cut to its speech by the Silero VAD edge trim
    (utils.vad.trim_speech; None when the VAD finds no speech). Whispered speech defeats the
    VAD, so a caller measuring whisper tracks untrimmed and relies on the level gate."""
    if trim:
        wav = vad.trim_speech(wav)
    if wav is None or len(wav) < MIN_SAMPLES:
        return None
    r = _detector().detect(wav, SR)
    db = r.loudness_db - r.loudness_db.max()
    f0 = np.where((r.confidence >= VOICED_CONF) & (db >= GATE_DB), r.pitch_hz, np.nan)
    return Track(f0.astype(np.float32), r.confidence, db)


def load_16k(path):
    """A wav file as a 16 kHz mono float32 array (librosa), or None if unreadable or empty."""
    try:
        import librosa
        wav, _ = librosa.load(path, sr=SR)
    except Exception:
        return None
    return wav if wav.size else None


def _track_file(path, trim):
    wav = load_16k(path)
    return None if wav is None else track(wav, trim)


def tracks(paths, workers, trim=True):
    """track of each wav file (None: unreadable, empty, too short, or no speech found), in
    input order, yielded as a process pool of `workers` finishes them."""
    if trim:
        vad.load()                                 # once, before the pool forks
    with ProcessPoolExecutor(workers) as ex:
        yield from ex.map(_track_file, paths, repeat(trim), chunksize=4)
