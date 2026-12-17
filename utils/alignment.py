"""S4 — alignment, timestamps, and the rule that decides if a timing gate is readable.

One aligner answers every timing question in the protocol: MMS-1B-all through
`z-speech-alignment`, aligning output audio against its own input text. This
module is the harness-side wrapper — it shells out to that repo (a separate
checkout, deliberately: it carries its own pins and its own license) and turns
its JSON into the three things the leaves consume.

    word boundaries       start/end per word, plus per-word confidence
    insertion/repetition  audio the forced path leaves unclaimed (>= 200 ms)
    alignment failure     confidence below the correct-segment band, or a
                          gross (> 1 s) error

Deletion is deliberately NOT here. A forced path always consumes the reference,
so a forced aligner cannot see a deletion by construction; deletions come from
S1's edit decomposition and reading them off S4 would report zero forever.

**The readability rule is the reason this module exists.** A timing gate on
statistic Q of the SUT-vs-aligner offset is readable only if its threshold
exceeds 2 x the aligner's own Q on the *matching speech style*. Measured
2026-09-11 over 13,846 hand-labelled TIMIT word edges [E8]:

    median 21.7 ms   MAE 29.6 ms   p90 60.7 ms   p95 78.6 ms   (read speech)

so an MAE gate is readable at >= 59.2 ms and a **p95 gate only at >= 157.2 ms**
-- which retires both sides of the viseme gate (45 ms lead, 125 ms lag) and the
p95 caption gate as written. Buckeye conversational speech, measured the same
way over 30,178 edges (2026-09-12): median 24.0, MAE 56.9, p90 90.9, **p95
174.4 ms**, so a conversational p95 gate needs >= 348.8 ms -- far beyond any
caption or lip-sync tolerance, which is the honest reason no conversational
timing gate is offered rather than an omission. These are not opinions about
strictness: a gate below the instrument's own error measures the instrument.

CLI:
    python utils/alignment.py --check-gate p95 125 --style read
    python utils/alignment.py --align audio.wav --text "the transcript" --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils.gates import UNREADABLE, Reading, read_gate  # noqa: E402

#: The aligner checkout. Separate repo on purpose; overridable for CI.
ALIGNER_REPO = Path(os.environ.get(
    "Z_SPEECH_ALIGNMENT", str(Path.home() / "z-speech-alignment")))

#: Confidence band of a correctly aligned segment; below it the alignment is
#: suspect and the item counts toward the alignment-failure rate [E8].
CORRECT_SEGMENT_BAND = (0.933, 0.952)
#: Unclaimed audio at or beyond this is an insertion / repetition, not a pause.
UNCLAIMED_MS = 200.0
#: A gross error: the alignment is not merely imprecise, it is wrong.
GROSS_ERROR_S = 1.0
#: The aligner must place this share of a set's human recordings before it
#: judges any system on that set.
MIN_HUMAN_PLACEMENT = 0.99

#: The aligner's own error, per speech style, measured through the same path a
#: SUT is scored on. `p95` for read speech is the Phase 1 measurement; every
#: other cell is either measured or explicitly None so a gate cannot be read
#: against a number nobody computed.
ALIGNER_ERROR_MS: dict[str, dict[str, float | None]] = {
    "read": {           # TIMIT, 13,846 word edges, speech arm, 2026-09-11
        "median": 21.7, "mae": 29.6, "p90": 60.7, "p95": 78.6,
    },
    "conversational": {  # Buckeye, 30,178 word edges, speech arm, 2026-09-12
        "median": 24.0, "mae": 56.9, "p90": 90.9, "p95": 174.4,
    },
}
STYLES = tuple(ALIGNER_ERROR_MS)
#: A gate is readable only above this multiple of the aligner's own statistic.
READABILITY_FACTOR = 2.0


@dataclass(frozen=True)
class Readability:
    statistic: str
    style: str
    threshold_ms: float
    aligner_ms: float | None
    bar_ms: float | None
    readable: bool
    reason: str

    def as_dict(self) -> dict:
        return {"statistic": self.statistic, "style": self.style,
                "threshold_ms": self.threshold_ms, "aligner_ms": self.aligner_ms,
                "bar_ms": self.bar_ms, "readable": self.readable,
                "reason": self.reason}


def gate_readable(statistic: str, threshold_ms: float,
                  style: str = "read") -> Readability:
    """Is a timing gate on `statistic` readable at `threshold_ms`?

    Returns the verdict *and* the arithmetic behind it, because a leaf that
    reports `unreadable` has to be able to say why in the run report.
    """
    if style not in ALIGNER_ERROR_MS:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    stat = statistic.lower()
    if stat not in ALIGNER_ERROR_MS[style]:
        raise ValueError(f"no aligner measurement for statistic {statistic!r}; "
                         f"have {sorted(ALIGNER_ERROR_MS[style])}")
    own = ALIGNER_ERROR_MS[style][stat]
    if own is None:
        return Readability(stat, style, threshold_ms, None, None, False,
                           f"the aligner's own {stat} on {style} speech has not "
                           "been measured, so no gate on it can be read")
    bar = READABILITY_FACTOR * own
    ok = threshold_ms >= bar
    return Readability(
        stat, style, threshold_ms, own, bar, ok,
        (f"{threshold_ms:.1f} ms >= 2 x {own:.1f} ms" if ok else
         f"{threshold_ms:.1f} ms < 2 x {own:.1f} ms = {bar:.1f} ms -- the gate "
         f"would measure the aligner, not the system"))


def timing_gate(values_ms, statistic: str, threshold_ms: float,
                *, style: str = "read", note: str = "") -> Reading:
    """Read a timing gate, short-circuiting to `unreadable` when it must.

    `values_ms` are per-item |offset| values; the gate is `statistic <= threshold`.
    """
    r = gate_readable(statistic, threshold_ms, style)
    if not r.readable:
        return read_gate(values_ms, threshold_ms, "<=", readable=False,
                         note=note or r.reason)
    return read_gate(values_ms, threshold_ms, "<=", note=note or r.reason)


def align(audio: Path | str, text: Path | str | None = None, *,
          long_form: bool = False, timeout: int = 3600,
          extra: list[str] | None = None) -> dict:
    """Run the pinned aligner over one file and return its JSON.

    `long_form` selects `scripts/align_long_audio.py --annotations detect`,
    which is what 5.1's 30-minute chapters need; everything else goes through
    `main.py --mms --segment --json`.
    """
    if not ALIGNER_REPO.exists():
        raise FileNotFoundError(
            f"aligner checkout not found at {ALIGNER_REPO}; set "
            "$Z_SPEECH_ALIGNMENT. It is a separate repo by design (own pins, "
            "own license) and is never vendored into this one.")
    py = ALIGNER_REPO / ".venv" / "bin" / "python"
    py = str(py) if py.exists() else sys.executable
    if long_form:
        cmd = [py, str(ALIGNER_REPO / "scripts" / "align_long_audio.py"),
               "--annotations", "detect", str(audio)]
    else:
        cmd = [py, str(ALIGNER_REPO / "main.py"), "--mms", "--segment", "--json",
               str(audio)]
    if text is not None:
        cmd += ["--transcript-file", str(text)]
    cmd += list(extra or [])
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                         cwd=str(ALIGNER_REPO))
    if out.returncode != 0:
        raise RuntimeError(f"aligner failed ({out.returncode}): "
                           f"{out.stderr.strip()[-500:]}")
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        # The aligner prints progress before the payload; take the last object.
        start = out.stdout.rfind("{")
        if start < 0:
            raise
        return json.loads(out.stdout[start:])


def unclaimed_spans(words: list[dict], duration_s: float,
                    *, min_ms: float = UNCLAIMED_MS) -> list[tuple[float, float]]:
    """Audio the forced path never claimed -- the insertion / repetition signal.

    Leading and trailing gaps are included: a system that prepends 3 s of
    invented speech has produced an insertion, not a long `start_pause`.
    """
    spans: list[tuple[float, float]] = []
    prev = 0.0
    for w in sorted(words, key=lambda w: w.get("start", 0.0)):
        s, e = float(w.get("start", 0.0)), float(w.get("end", 0.0))
        if (s - prev) * 1000 >= min_ms:
            spans.append((prev, s))
        prev = max(prev, e)
    if (duration_s - prev) * 1000 >= min_ms:
        spans.append((prev, duration_s))
    return spans


def alignment_failed(words: list[dict], *,
                     band: tuple[float, float] = CORRECT_SEGMENT_BAND) -> bool:
    """True when this item counts toward the alignment-failure rate [E8]."""
    if not words:
        return True
    confs = [float(w["confidence"]) for w in words if "confidence" in w]
    if confs and min(confs) < band[0]:
        return True
    return any(float(w.get("end", 0)) - float(w.get("start", 0)) > GROSS_ERROR_S
               and float(w.get("confidence", 1.0)) < band[1] for w in words)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-gate", nargs=2, metavar=("STATISTIC", "THRESHOLD_MS"),
                    help="is a timing gate readable? e.g. --check-gate p95 125")
    ap.add_argument("--style", default="read", choices=STYLES)
    ap.add_argument("--align", default=None, help="audio file to align")
    ap.add_argument("--text", default=None, help="transcript file")
    ap.add_argument("--long-form", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--table", action="store_true",
                    help="print the aligner's own error and every implied bar")
    args = ap.parse_args()

    if args.table:
        print(f"aligner error and readability bars (factor {READABILITY_FACTOR}x) [E8]\n")
        print(f"{'style':16} {'statistic':10} {'aligner':>9} {'gate readable at':>18}")
        for style, stats in ALIGNER_ERROR_MS.items():
            for stat, v in stats.items():
                bar = f"{READABILITY_FACTOR * v:.1f} ms" if v is not None else "n/a (unmeasured)"
                own = f"{v:.1f} ms" if v is not None else "unmeasured"
                print(f"{style:16} {stat:10} {own:>9} {bar:>18}")
        return 0

    if args.check_gate:
        stat, thr = args.check_gate[0], float(args.check_gate[1])
        r = gate_readable(stat, thr, args.style)
        print(f"{stat} gate at {thr:.1f} ms on {args.style} speech: "
              f"{'READABLE' if r.readable else 'UNREADABLE'}")
        print(f"  {r.reason}")
        return 0 if r.readable else 1

    if args.align:
        res = align(args.align, args.text, long_form=args.long_form)
        words = res.get("words") or []
        dur = float(res.get("duration") or res.get("duration_s") or 0.0)
        summary = {
            "n_words": len(words),
            "unclaimed_spans": unclaimed_spans(words, dur),
            "alignment_failed": alignment_failed(words),
            "duration_s": dur,
        }
        print(json.dumps(summary, indent=2))
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
