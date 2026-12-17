"""Gate reading for the TTS evaluation protocol (retired protocol v2.0 §A.5).

Every gate in the protocol is read the same way, and it is read from an interval,
never from a point estimate:

    pass        the CI lower bound clears theta (mirror for a `<=` gate)
    fail        the CI upper bound falls below theta
    unresolved  otherwise -- including a value sitting exactly on theta

`unresolved` is not a pass. It blocks a release exactly as a failure does; the
remedies are more generations / items or a recorded sign-off, never a softer
reading (§E). Two further outcomes exist so that "we could not measure this" is
never silently rendered as a pass:

    unreadable  the gate's readability precondition failed (§D.4) -- e.g. the
                human floor's own CI half-width exceeds 5 points, or a timing
                threshold sits below 2x the aligner's error on that style
    not_gating  the leaf is informational or has no valid blocking measurement;
                the report records the reason and it contributes no gate

The generic floor-relative gate compares a *difference*. The statistic is
`delta = sut - floor` with a two-sample bootstrap CI (both sides resampled
independently) and the gate is `delta >= 0`. Floor uncertainty therefore widens
the unresolved band instead of lowering the bar -- the `theta_c = F_c - h_c`
form was withdrawn because the SUT's n (500 per 4.1 category) far exceeds the
floor's (AN4 ~100-200), so subtracting the floor's half-width let a system sit
up to 5 points below the human floor and still pass [E23].

This utility does not set leaf policy: §4.1 uses historical floor comparisons
only as condition-matched diagnostic references, and §4.2's original-audio
plain-text normalization results have no task-matched AN4 floor or measured
say-as compliance. Neither leaf uses these comparisons as a release gate.

The bootstrap constants come from utils/average_wer.py so every interval in the
repo is drawn the same way and re-aggregation stays byte-reproducible.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Iterable, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.average_wer import CI_BOOT, CI_SEED, boot_ci95  # noqa: E402,F401

# A category / class whose human floor is noisier than this cannot be gated
# against: at an exact-match rate near 85% a 5-point half-width needs ~200 human
# items, so a wider interval means the floor is the finding, not the system.
MAX_FLOOR_HALFWIDTH = 5.0

PASS = "pass"
FAIL = "fail"
UNRESOLVED = "unresolved"
UNREADABLE = "unreadable"
NOT_GATING = "not_gating"
BASELINE = "baseline"

#: Outcomes that permit a release. Everything else blocks or is reported as
#: non-gating; `unresolved` is deliberately absent (§E release actions).
PASSING = frozenset({PASS})
#: Outcomes that block a release when the leaf is blocking.
BLOCKING = frozenset({FAIL, UNRESOLVED})


def _clean(vals: Iterable[float]) -> np.ndarray:
    a = np.asarray(list(vals), dtype=float)
    return a[np.isfinite(a)]


@dataclass(frozen=True)
class Reading:
    """One gate's outcome, with everything a reader needs to audit it."""

    outcome: str
    value: float
    ci: tuple[float, float]
    theta: float
    direction: str  # ">=" or "<="
    n: int
    note: str = ""

    @property
    def blocks(self) -> bool:
        return self.outcome in BLOCKING

    @property
    def half_width(self) -> float:
        lo, hi = self.ci
        return float("nan") if not np.isfinite(lo) else (hi - lo) / 2.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["ci"] = list(self.ci)
        d["blocks"] = self.blocks
        return d


def read_gate(
    values: Sequence[float] | None = None,
    theta: float = 0.0,
    direction: str = ">=",
    *,
    ci: tuple[float, float] | None = None,
    value: float | None = None,
    n: int | None = None,
    readable: bool = True,
    note: str = "",
    scale: float = 1.0,
    seed: int = CI_SEED,
    boot: int = CI_BOOT,
) -> Reading:
    """Read one gate from an interval.

    Either pass `values` (per-item observations; the mean and its bootstrap CI
    are computed here) or pass a precomputed `value` + `ci` for a statistic the
    caller derived some other way -- a quantile, a curve crossing rate.

    `readable=False` short-circuits to `unreadable`: a gate whose §D.4
    precondition failed is never rendered as pass or fail.
    """
    if direction not in (">=", "<="):
        raise ValueError(f"direction must be '>=' or '<=', got {direction!r}")

    if values is not None:
        a = _clean(values)
        n = int(a.size) if n is None else n
        value = float(a.mean() * scale) if a.size else float("nan")
        ci = boot_ci95(a, scale=scale, B=boot, seed=seed, ndigits=6) if a.size else (float("nan"),) * 2
    if value is None or ci is None:
        raise ValueError("pass either `values` or both `value` and `ci`")
    n = 0 if n is None else int(n)

    if not readable:
        return Reading(UNREADABLE, value, tuple(ci), theta, direction, n, note)

    lo, hi = float(ci[0]), float(ci[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return Reading(UNRESOLVED, value, (lo, hi), theta, direction, n,
                       note or "interval not finite")

    if direction == ">=":
        outcome = PASS if lo >= theta else (FAIL if hi < theta else UNRESOLVED)
    else:
        outcome = PASS if hi <= theta else (FAIL if lo > theta else UNRESOLVED)
    return Reading(outcome, value, (lo, hi), theta, direction, n, note)


@dataclass(frozen=True)
class FloorReading:
    """A floor-relative gate: `delta = sut - floor`, gated at `delta >= -margin`.

    `floor_half_width` is the floor's *own* interval and is what decides
    readability (a floor too noisy to compare against is a data problem, not a
    reason to widen the band). The gate itself is read on the difference
    interval, which carries both samples' uncertainty.
    """

    outcome: str
    delta: float
    delta_ci: tuple[float, float]
    sut: float
    floor: float
    floor_half_width: float
    n_sut: int
    n_floor: int
    margin: float = 0.0
    note: str = ""

    @property
    def blocks(self) -> bool:
        return self.outcome in BLOCKING

    def as_dict(self) -> dict:
        d = asdict(self)
        d["delta_ci"] = list(self.delta_ci)
        d["blocks"] = self.blocks
        return d


def floor_relative_gate(
    sut_values: Sequence[float],
    floor_values: Sequence[float],
    *,
    margin: float = 0.0,
    max_floor_half_width: float = MAX_FLOOR_HALFWIDTH,
    scale: float = 1.0,
    seed: int = CI_SEED,
    boot: int = CI_BOOT,
    note: str = "",
) -> FloorReading:
    """Gate a system against a human floor measured through the identical pipeline.

    Both samples are resampled independently (they are different recordings of
    different material; they are not paired), giving the difference interval
    directly rather than adding half-widths in quadrature.

    `margin` is a recorded per-category product-spec slack: the gate becomes
    `delta >= -margin`. It defaults to 0 -- "no worse than a human through the
    same grader" -- and is never adjusted per run (§A.5 threshold discipline).
    """
    s = _clean(sut_values)
    f = _clean(floor_values)
    if s.size == 0 or f.size == 0:
        return FloorReading(UNREADABLE, float("nan"), (float("nan"),) * 2,
                            float("nan"), float("nan"), float("nan"),
                            int(s.size), int(f.size), margin,
                            note or "empty sample")

    f_lo, f_hi = boot_ci95(f, scale=scale, B=boot, seed=seed, ndigits=6)
    floor_hw = (f_hi - f_lo) / 2.0

    rng = np.random.default_rng(seed)
    deltas = np.empty(boot, dtype=float)
    step = max(1, 2_000_000 // max(s.size + f.size, 1))
    done = 0
    while done < boot:
        m = min(step, boot - done)
        si = rng.integers(0, s.size, size=(m, s.size))
        fi = rng.integers(0, f.size, size=(m, f.size))
        deltas[done:done + m] = s[si].mean(axis=1) - f[fi].mean(axis=1)
        done += m
    deltas *= scale
    d_lo = float(np.percentile(deltas, 2.5))
    d_hi = float(np.percentile(deltas, 97.5))
    delta = float(s.mean() * scale - f.mean() * scale)

    if floor_hw > max_floor_half_width:
        outcome = UNREADABLE
        note = note or f"floor half-width {floor_hw:.2f} > {max_floor_half_width}"
    else:
        theta = -float(margin)
        outcome = PASS if d_lo >= theta else (FAIL if d_hi < theta else UNRESOLVED)
    return FloorReading(outcome, delta, (d_lo, d_hi), float(s.mean() * scale),
                        float(f.mean() * scale), floor_hw, int(s.size),
                        int(f.size), margin, note)


def count_gate(count: int, *, limit: int = 0, name: str = "runaway_count") -> Reading:
    """A zero-tolerance count gate -- the protocol's single CI-reading exemption.

    5.1's `runaway_count = 0` on the long arm cannot be a rate. At the available
    n a single runaway's rate interval tops out near 0.25%, nowhere near a
    2-point bar, so a pooled rate gate would pass a system that produced one
    [E21]. The event is catastrophic (an item that never stops), so it is read
    as a count and the interval reading does not apply.
    """
    c = int(count)
    outcome = PASS if c <= limit else FAIL
    return Reading(outcome, float(c), (float(c), float(c)), float(limit), "<=",
                   c, note=f"{name}: product-spec count gate, §A.5 exemption")


def leaf_status(readings: Iterable[Reading | FloorReading], *, baseline: bool = False) -> str:
    """Roll per-row outcomes up to the leaf status printed in the report header.

    A blocking leaf whose every readable row passed is `pass`; one with any
    blocking row reports the worst of those; one with no readable row at all is
    `not_gating` -- stated in the header, not merely per row, so a release can
    never be read as gated on a leaf that measured nothing (§E).
    """
    rows = list(readings)
    if baseline:
        return BASELINE
    if not rows:
        return NOT_GATING
    outcomes = [r.outcome for r in rows]
    if all(o == UNREADABLE for o in outcomes):
        return NOT_GATING
    if FAIL in outcomes:
        return FAIL
    if UNRESOLVED in outcomes:
        return UNRESOLVED
    return PASS


def readable_share(readings: Iterable[Reading | FloorReading]) -> tuple[int, int]:
    """(readable rows, total rows) -- the `k readable / n` the reports state."""
    rows = list(readings)
    return sum(1 for r in rows if r.outcome != UNREADABLE), len(rows)
