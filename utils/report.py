"""Run-report assembly for the TTS evaluation protocol (§A.7).

One JSON per run, and nothing in it is optional. The schema exists so that a
number can never be read without the things that qualify it: the scorer version
that produced it, the coverage it rests on, the human floor it is compared
against, and whether its readability precondition held.

    {eval_id, sut, sut_version, conditioning, seeds, hardware{...},
     scorer_versions{...}, manifest_hash, dataset_versions{...},
     coverage{n_expected, n_scored, n_transcribed, n_imputed},
     metrics{...}, tails{...}, curves{..., bin_n[...]},
     terminal{halt_rate, runaway_count_long_arm, runaway_rate_pooled},
     floors{category: {F_c, h_c, n_c, delta_ci}}, channel_seeds{...},
     gate_results{...}, readability{...},
     gating{leaf: gating | baseline | not_gating | blocked_unresolved},
     regression_flags[...], nc_artifacts[...]}

Coverage rules are enforced here rather than trusted: below 0.98 scored/expected
the leaf fails coverage, above 2% imputation the header is flagged, and above 5%
the leaf is invalid for gating -- neither pass nor fail (§A.6). A leaf that is
largely imputed must never be mistaken for one that was largely transcribed.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.gates import (  # noqa: E402
    BASELINE, FloorReading, NOT_GATING, Reading, UNREADABLE, UNRESOLVED,
    leaf_status,
)

#: Minimum scored/expected before a leaf's aggregate is trusted (§A.6).
MIN_COVERAGE = 0.98
#: Imputed share above which the report header is flagged.
IMPUTED_WARN = 0.02
#: Imputed share above which the leaf is invalid for gating entirely.
IMPUTED_INVALID = 0.05

CONDITIONING_ARMS = ("reftext", "noref", "xvector_only")


def _git_rev(repo: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        rev = out.stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (rev or "unversioned") + ("-dirty" if dirty else "")
    except Exception:
        return "unversioned"


def hardware_snapshot() -> dict:
    """Host facts every latency number is meaningless without (§S5, appendix §R)."""
    hw: dict[str, Any] = {
        "host": socket.gethostname(),
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        q = ("name,driver_version,memory.total,persistence_mode,"
             "clocks.applications.graphics,power.limit")
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        gpus = [l.strip() for l in out.stdout.splitlines() if l.strip()]
        if gpus:
            fields = ["name", "driver", "memory_total", "persistence_mode",
                      "app_clock_graphics", "power_limit"]
            hw["gpu"] = [dict(zip(fields, [c.strip() for c in g.split(",")]))
                         for g in gpus]
            hw["gpu_count"] = len(gpus)
        # a co-tenant process invalidates any latency run (appendix §R)
        procs = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        hw["gpu_compute_apps"] = [l.strip() for l in procs.stdout.splitlines() if l.strip()]
    except Exception:
        hw["gpu"] = None
    return hw


@dataclass
class Coverage:
    n_expected: int = 0
    n_scored: int = 0
    n_transcribed: int = 0
    n_imputed: int = 0

    @property
    def scored_share(self) -> float:
        return self.n_scored / self.n_expected if self.n_expected else 0.0

    @property
    def imputed_share(self) -> float:
        return self.n_imputed / self.n_scored if self.n_scored else 0.0

    @property
    def ok(self) -> bool:
        return self.scored_share >= MIN_COVERAGE

    @property
    def valid_for_gating(self) -> bool:
        """False -> the leaf is neither pass nor fail this run (§A.6)."""
        return self.ok and self.imputed_share <= IMPUTED_INVALID

    def as_dict(self) -> dict:
        return {
            "n_expected": self.n_expected, "n_scored": self.n_scored,
            "n_transcribed": self.n_transcribed, "n_imputed": self.n_imputed,
            "scored_share": round(self.scored_share, 6),
            "imputed_share": round(self.imputed_share, 6),
            "coverage_ok": self.ok,
            "imputed_flagged": self.imputed_share > IMPUTED_WARN,
            "valid_for_gating": self.valid_for_gating,
        }


@dataclass
class Leaf:
    """One leaf's contribution to the report."""

    leaf_id: str
    tier: str = "blocking"          # blocking | blocking_after_baseline | informational
    coverage: Coverage = field(default_factory=Coverage)
    gates: dict[str, Reading | FloorReading] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    tails: dict[str, Any] = field(default_factory=dict)
    curves: dict[str, Any] = field(default_factory=dict)
    terminal: dict[str, Any] = field(default_factory=dict)
    floors: dict[str, Any] = field(default_factory=dict)
    readability: dict[str, Any] = field(default_factory=dict)
    regression_flags: list[dict] = field(default_factory=list)
    nc: bool = False
    baseline: bool = False
    notes: list[str] = field(default_factory=list)

    def add_gate(self, name: str, reading: Reading | FloorReading) -> None:
        self.gates[name] = reading

    def status(self) -> str:
        """The per-leaf release status printed in the header (§E)."""
        if not self.coverage.valid_for_gating and self.gates:
            return NOT_GATING
        st = leaf_status(self.gates.values(), baseline=self.baseline)
        return "blocked_unresolved" if st == UNRESOLVED else st

    def as_dict(self) -> dict:
        readable = [k for k, r in self.gates.items() if r.outcome != UNREADABLE]
        return {
            "leaf": self.leaf_id, "tier": self.tier, "nc": self.nc,
            "status": self.status(),
            "coverage": self.coverage.as_dict(),
            "gate_results": {k: r.as_dict() for k, r in self.gates.items()},
            "gates_readable": sorted(readable),
            "gates_unreadable": sorted(set(self.gates) - set(readable)),
            "metrics": self.metrics, "tails": self.tails, "curves": self.curves,
            "terminal": self.terminal, "floors": self.floors,
            "readability": self.readability,
            "regression_flags": self.regression_flags,
            "notes": self.notes,
        }


@dataclass
class RunReport:
    """The §A.7 report. Build it, add leaves, then `write()`."""

    sut: str
    sut_version: str
    conditioning: str
    eval_id: str = ""
    seeds: list[int] = field(default_factory=list)
    manifest_hash: str = ""
    dataset_versions: dict[str, str] = field(default_factory=dict)
    scorer_versions: dict[str, str] = field(default_factory=dict)
    channel_seeds: dict[str, Any] = field(default_factory=dict)
    nc_artifacts: list[str] = field(default_factory=list)
    hardware: dict = field(default_factory=hardware_snapshot)
    leaves: dict[str, Leaf] = field(default_factory=dict)
    protocol: str = "v2.0-core"
    started_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.conditioning not in CONDITIONING_ARMS:
            raise ValueError(
                f"conditioning must be one of {CONDITIONING_ARMS}, got "
                f"{self.conditioning!r} -- the arm moves SIM by +4 to +11 "
                "points on identical weights [E6] and is never omitted")
        if not self.eval_id:
            h = hashlib.sha256(
                f"{self.sut}|{self.sut_version}|{self.conditioning}|"
                f"{self.started_at}".encode()).hexdigest()[:12]
            self.eval_id = f"{self.sut}-{self.conditioning}-{h}"

    def leaf(self, leaf_id: str, **kw) -> Leaf:
        if leaf_id not in self.leaves:
            self.leaves[leaf_id] = Leaf(leaf_id, **kw)
        return self.leaves[leaf_id]

    def gating_header(self) -> dict[str, str]:
        """`{leaf: status}` -- the header a reader checks before any number."""
        return {lid: lf.status() for lid, lf in sorted(self.leaves.items())}

    def blockers(self) -> list[str]:
        """Leaves that block the release: a fail, or an unresolved blocking row."""
        out = []
        for lid, lf in sorted(self.leaves.items()):
            if lf.tier == "informational":
                continue
            if lf.status() in ("fail", "blocked_unresolved"):
                out.append(lid)
        return out

    def as_dict(self) -> dict:
        agg = Coverage()
        for lf in self.leaves.values():
            agg.n_expected += lf.coverage.n_expected
            agg.n_scored += lf.coverage.n_scored
            agg.n_transcribed += lf.coverage.n_transcribed
            agg.n_imputed += lf.coverage.n_imputed
        return {
            "eval_id": self.eval_id,
            "protocol": self.protocol,
            "sut": self.sut,
            "sut_version": self.sut_version,
            "conditioning": self.conditioning,
            "seeds": self.seeds,
            "hardware": self.hardware,
            "scorer_versions": self.scorer_versions,
            "manifest_hash": self.manifest_hash,
            "dataset_versions": self.dataset_versions,
            "channel_seeds": self.channel_seeds,
            "coverage": agg.as_dict(),
            "gating": self.gating_header(),
            "blockers": self.blockers(),
            "nc_artifacts": sorted(set(self.nc_artifacts)),
            "leaves": {lid: lf.as_dict() for lid, lf in sorted(self.leaves.items())},
            "harness_rev": _git_rev(Path(__file__).resolve().parent.parent),
            "started_at": self.started_at,
            "written_at": time.time(),
        }

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.as_dict(), indent=2, ensure_ascii=False,
                                sort_keys=False) + "\n", encoding="utf-8")
        return p

    def summary(self) -> str:
        """Human-readable header: the gating line plus the blockers."""
        lines = [f"{self.eval_id}  [{self.protocol}]  conditioning={self.conditioning}"]
        for lid, st in self.gating_header().items():
            lf = self.leaves[lid]
            k_readable = sum(1 for r in lf.gates.values() if r.outcome != UNREADABLE)
            tag = " nc" if lf.nc else ""
            lines.append(f"  {lid:12} {st:18} {k_readable}/{len(lf.gates)} readable"
                         f"  coverage {lf.coverage.scored_share:.3f}{tag}")
        b = self.blockers()
        lines.append(f"  blockers: {', '.join(b) if b else 'none'}")
        return "\n".join(lines)
