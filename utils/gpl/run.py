"""The one sanctioned way to call a copyleft tool from the Apache-2.0 harness.

Class A-CL (core §A.3) admits GPL-3.0 tools on the condition that the harness
never links against them: the importing code lives in this directory under its
own GPL-3.0 LICENSE and runs in a separate process, exchanging JSON. Copyleft
then attaches to nothing the harness distributes -- not to the numbers these
tools compute, nor to the audio they process `[E27]`.

This module sits on the Apache-2.0 side of that boundary on purpose: it spawns
the subprocess and parses its output, and it imports no GPL package itself.

    from utils.gpl.run import call
    out = call("texture", {"wav": "clip.wav"})

Authorised by the recorded A-CL sign-off (Sofian Mejjoute, 2026-09-12;
`a_cl_signoff` in assets/manifest/core.json). Calling before that sign-off
existed would have been a policy violation, so `call()` verifies it is present
rather than trusting the caller -- a missing sign-off is a hard error, not a
warning, because the whole point is that a person accepted the reversal.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
MANIFEST = REPO / "assets" / "manifest" / "core.json"

#: Tools that may be invoked here. A name not in this set is refused, so a
#: typo cannot silently execute an arbitrary module.
TOOLS = ("texture", "effects")


class SignOffMissing(RuntimeError):
    """Raised when class A-CL has not been authorised."""


def signoff() -> dict:
    """The recorded A-CL authorisation, or raise."""
    if not MANIFEST.exists():
        raise SignOffMissing(f"no manifest at {MANIFEST}")
    so = json.loads(MANIFEST.read_text(encoding="utf-8")).get("a_cl_signoff")
    if not so:
        raise SignOffMissing(
            "class A-CL is not signed off: copyleft tools are specification, "
            "not dependencies (core §A.3). Record `a_cl_signoff` in "
            "assets/manifest/core.json with an approver and date first.")
    return so


def call(tool: str, payload: dict, *, timeout: int = 300) -> dict:
    """Run a copyleft tool in its own process and return its JSON result."""
    if tool not in TOOLS:
        raise ValueError(f"unknown A-CL tool {tool!r}; have {TOOLS}")
    signoff()                      # refuse to run unauthorised
    proc = subprocess.run(
        [sys.executable, "-m", f"utils.gpl.{tool}"],
        input=json.dumps(payload), capture_output=True, text=True,
        timeout=timeout, cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"utils.gpl.{tool} failed ({proc.returncode}): "
                           f"{proc.stderr.strip()[-400:]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"utils.gpl.{tool} returned non-JSON: "
                           f"{proc.stdout[:200]!r}") from e


def available() -> dict[str, bool]:
    """Which A-CL tools can actually run here (probe, never import)."""
    out = {}
    for t in TOOLS:
        try:
            call(t, {"probe": True}, timeout=60)
            out[t] = True
        except Exception:
            out[t] = False
    return out


if __name__ == "__main__":
    so = signoff()
    print(f"A-CL signed off by {so['approved_by']} ({so['date']})")
    for t, ok in available().items():
        print(f"  {t:10} {'available' if ok else 'unavailable'}")
