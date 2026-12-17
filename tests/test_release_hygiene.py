"""Release hygiene regression tests for ZTTS3-Eval."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS = (
    "/data/groups/",
    "/mnt/mfs/",
    "/data/home/",
    "zv3sub10",
    "z3final",
    "r2grpo",
)


class TestReleaseHygiene(unittest.TestCase):
    def test_no_cluster_paths_or_internal_run_leaks(self):
        out = subprocess.check_output(
            ["git", "-C", str(REPO), "grep", "-nF",
             *[arg for p in FORBIDDEN_PATTERNS for arg in ("-e", p)],
             "--", ":!tests/test_release_hygiene.py", ":!uv.lock"],
            text=True,
        ) if False else subprocess.run(
            ["git", "-C", str(REPO), "grep", "-nF",
             *[arg for p in FORBIDDEN_PATTERNS for arg in ("-e", p)],
             "--", ":!tests/test_release_hygiene.py", ":!uv.lock"],
            capture_output=True, text=True,
        )
        self.assertEqual(
            out.returncode, 1,
            f"Found forbidden internal/cluster strings in tracked files:\n{out.stdout[:2000]}",
        )

    def test_protocol_locks_match_sha256(self):
        for lock_path in sorted((REPO / "assets" / "locks").glob("*.json")):
            obj = json.loads(lock_path.read_text(encoding="utf-8"))
            h = hashlib.sha256()
            for rel in obj["files"]:
                h.update((REPO / rel).read_bytes())
            self.assertEqual(
                h.hexdigest(), obj["code_sha256"],
                f"Protocol lock hash mismatch in {lock_path.name}",
            )

    def test_static_explorer_builds_index_and_research(self):
        with tempfile.TemporaryDirectory(prefix="ztts3_static_test_") as tmp:
            r = subprocess.run(
                [sys.executable, str(REPO / "explorer" / "build_static.py"), "--out", tmp],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, f"build_static.py failed:\n{r.stderr}")
            self.assertTrue((Path(tmp) / "index.html").is_file())
            self.assertTrue((Path(tmp) / "research.html").is_file())
            self.assertTrue((Path(tmp) / "api" / "snapshot.json").is_file())
            self.assertTrue((Path(tmp) / "api" / "scaling.json").is_file())


if __name__ == "__main__":
    unittest.main()
