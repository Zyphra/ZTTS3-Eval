"""Copyleft boundary: every module here imports GPL-3.0 code (see ./LICENSE).

Nothing outside this package imports a GPL library. Callers use
`utils.gpl.run.call(tool, payload)`, which spawns `python -m utils.gpl.<tool>`
and exchanges JSON, so the Apache-2.0 harness never links against copyleft code
(core §A.3, authorised by the recorded A-CL sign-off).
"""
