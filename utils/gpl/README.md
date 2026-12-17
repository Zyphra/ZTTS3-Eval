# `utils/gpl/` — the copyleft boundary

Everything in this directory imports GPL-3.0 code (parselmouth / Praat,
pedalboard, espeak-ng). Nothing else in this repository does.

**Why the directory exists.** The harness is Apache-2.0. Copyleft attaches to
distributing a program *derived from* the library — not to numbers the library
computes, nor to audio it processes `[E27]`. Keeping the importing code here,
under its own GPL-3.0 LICENSE, and calling it only across a process boundary
means the Apache-2.0 harness never links against a GPL library, so the two
licences never have to be reconciled.

**The rule, concretely.** Callers never `import parselmouth` or `import
pedalboard`. They run:

    python -m utils.gpl.<tool>          # JSON on stdin, JSON on stdout

`utils/gpl/run.py` is the only sanctioned way to invoke these tools from the
Apache-2.0 side; it spawns the subprocess and parses the result. A module that
imports a GPL package directly outside this directory is a licensing bug, and
`tests/test_gpl_boundary.py` fails on it.

**Authorisation.** Class A-CL was admitted by a recorded sign-off — Sofian
Mejjoute, 2026-09-12 — stored as `a_cl_signoff` in `assets/manifest/core.json`
and stated in core §A.3. Before that date these tools were specification only.

**Scope.** A-CL reaches no core leaf. The core's GSM 06.10 chain uses ffmpeg
`libgsm` (permissive) precisely so that the release contract never depends on
copyleft. These tools serve appendix work: 5.2a voice texture (Praat is the
reference implementation the CAPE-V / PVQD literature reports against), 8.7 game
DSP chains, the 5.9 second MP3 encoder, and the optional espeak-ng G2P
cross-check in 5.5.
