"""The copyleft boundary holds: no GPL import outside `utils/gpl/`.

Class A-CL (core §A.3) admits GPL-3.0 tools on one condition -- the Apache-2.0
harness never links against them, so copyleft attaches to nothing this repo
distributes [E27]. That condition is a property of the source tree, not a
promise in a document, so it is tested: a stray `import parselmouth` in a
harness module would silently void the reasoning the sign-off rests on.

The sign-off itself is also checked. It is a person accepting a policy
reversal, so its absence must be a hard failure rather than a default-on.
"""
import ast
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

#: Packages whose licence is copyleft. Importing any of these outside the
#: boundary directory is a licensing bug.
GPL_PACKAGES = {"parselmouth", "pedalboard", "phonemizer"}
BOUNDARY = REPO / "utils" / "gpl"
#: Trees that are not ours to police.
SKIP = {".venv", "vendor", "third_party", ".git", "__pycache__", "results",
        "data", ".venv-old-py310"}


def python_files():
    for p in REPO.rglob("*.py"):
        if any(part in SKIP for part in p.relative_to(REPO).parts):
            continue
        yield p


def imported_names(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module.split(".")[0])
    return out


class TestBoundary(unittest.TestCase):
    def test_no_gpl_import_outside_the_boundary(self):
        offenders = []
        for p in python_files():
            if BOUNDARY in p.parents:
                continue
            hit = imported_names(p) & GPL_PACKAGES
            if hit:
                offenders.append(f"{p.relative_to(REPO)}: {sorted(hit)}")
        self.assertEqual(offenders, [], "GPL imports outside utils/gpl/:\n" +
                         "\n".join(offenders))

    def test_boundary_ships_its_own_license(self):
        lic = BOUNDARY / "LICENSE"
        self.assertTrue(lic.exists(), "utils/gpl/ must carry its own LICENSE")
        text = lic.read_text(encoding="utf-8", errors="replace")
        self.assertIn("GNU GENERAL PUBLIC LICENSE", text.upper())
        self.assertIn("Version 3", text)

    def test_runner_itself_imports_no_gpl(self):
        """`utils/gpl/run.py` sits on the Apache-2.0 side: it spawns, never imports."""
        self.assertEqual(imported_names(BOUNDARY / "run.py") & GPL_PACKAGES, set())


class TestSignOff(unittest.TestCase):
    def test_signoff_is_recorded_with_a_person_and_a_date(self):
        from utils.gpl.run import signoff
        so = signoff()
        self.assertTrue(so.get("approved_by"))
        self.assertRegex(so.get("date", ""), r"^\d{4}-\d{2}-\d{2}$")

    def test_call_refuses_without_a_signoff(self):
        """A missing sign-off is an error, not a default-on."""
        import utils.gpl.run as run
        from utils.gpl.run import SignOffMissing
        original = run.MANIFEST
        try:
            run.MANIFEST = REPO / "assets" / "manifest" / "_absent.json"
            with self.assertRaises(SignOffMissing):
                run.call("texture", {"probe": True})
        finally:
            run.MANIFEST = original

    def test_unknown_tool_is_refused(self):
        from utils.gpl.run import call
        with self.assertRaises(ValueError):
            call("rm -rf", {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
