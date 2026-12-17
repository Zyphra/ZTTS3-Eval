"""The quanta probe catalog: every family's `QUANTA` (`scripts/prep/quanta/`), in family order."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.prep.quanta import FAMILIES, Quantum  # noqa: E402
from scripts.prep.quanta import abbreviations, counts, numbers, pronunciation  # noqa: E402

QUANTA: tuple[Quantum, ...] = numbers.QUANTA + abbreviations.QUANTA + pronunciation.QUANTA + counts.QUANTA
BY_ID: dict[str, Quantum] = {q.id: q for q in QUANTA}
assert len(BY_ID) == len(QUANTA), "duplicate quantum id"
assert all(q.family in FAMILIES for q in QUANTA)
