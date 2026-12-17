"""Tests for scripts/score/score_nvmos.py (NVMOS on the `nonverbal` family).

The model is not exercised here (scripts/setup/setup_nvmos_env.sh's warmup checks it
against NVMOS's own examples); these pin what the scorer adds around it:

* the tag comes from `provenance.json` and must be the one bracket span of the
  text, an NVMOS tag, in a `nonverbal` set;
* a failure is scored 0.0 ("absent NV"), a missing wav is not scored, and audio
  past NVMOS's 12 s window is counted;
* the `nvmos.txt` writer: the headline is the macro mean over tags, with the
  micro mean, coverage and per-tag / position / source footers beside it.
"""
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sn = _load("score_nvmos", "scripts/score/score_nvmos.py")


def _write_set(root, rows, family="nonverbal"):
    """A minimal data/<set>/<lang> dir. `rows`: (uttid, text, nv_tag)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "text").write_text("".join(f"{u} {t}\n" for u, t, _ in rows), encoding="utf-8")
    items = [{"uttid": u, "nv_tag": tag, "nv_position": "medial", "nv_source": "seamless"}
             for u, _, tag in rows]
    (root / "provenance.json").write_text(json.dumps({"text_family": family, "items": items}))
    return root


class TestLoadItems(unittest.TestCase):
    def test_order_follows_text_and_fields_come_from_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            d = _write_set(td, [("nonverbal_en_0002", "so [laugh] funny", "laugh"),
                                ("nonverbal_en_0001", "sorry [cough] go on", "cough")])
            self.assertEqual(sn.load_items(d), [
                ("nonverbal_en_0002", "so [laugh] funny", "laugh", "medial", "seamless"),
                ("nonverbal_en_0001", "sorry [cough] go on", "cough", "medial", "seamless")])

    def test_refusals(self):
        cases = {
            "other family": ([("u1", "so [laugh] funny", "laugh")], "emotion"),
            "no tag": ([("u1", "so funny", "laugh")], "nonverbal"),
            "two tags": ([("u1", "so [laugh] funny [laugh]", "laugh")], "nonverbal"),
            "tag differs from nv_tag": ([("u1", "so [cough] funny", "laugh")], "nonverbal"),
            "not an NVMOS tag": ([("u1", "so [giggle] funny", "giggle")], "nonverbal"),
        }
        for name, (rows, family) in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(SystemExit):
                    sn.load_items(_write_set(td, rows, family))


class TestRun(unittest.TestCase):
    ITEMS = [("a", "x [cough] y", "cough", "medial", "seamless"),
             ("b", "x [laugh]", "laugh", "final", "hifitts2"),
             ("c", "[sigh] x", "sigh", "initial", "emilia_en")]

    def test_failure_scores_zero_missing_is_unscored_long_is_truncated(self):
        with tempfile.TemporaryDirectory() as td:
            paths = {}
            for u in ("a", "b"):
                paths[u] = str(Path(td) / f"{u}.wav")
                Path(paths[u]).write_bytes(b"")
            paths["c"] = str(Path(td) / "missing.wav")

            def predict(path, text, tag):
                if path == paths["b"]:
                    raise RuntimeError("boom")
                return {"score": 3.5, "raw_score": 3.6, "audio_frames": 10,
                        "attention_peak_frame": 4}

            rows = sn.run(self.ITEMS, paths, predict,
                          duration=lambda p: 13.0 if p == paths["a"] else 5.0)
        self.assertEqual([r[0] for r in rows], ["a", "b"])
        a, b = rows
        self.assertEqual((a[1], a[2], a[6], a[7]), (3.5, 3.6, False, True))
        self.assertEqual(a[8], {"audio_frames": 10, "attention_peak_frame": 4})
        self.assertEqual((b[1], b[6], b[7]), (0.0, True, False))
        self.assertTrue(math.isnan(b[2]))


class TestRender(unittest.TestCase):
    ROWS = [("u1", 1.0, 1.0, "cough", "medial", "seamless", False, False, {}),
            ("u2", 3.0, 3.0, "cough", "final", "hifitts2", False, True, {}),
            ("u3", 4.0, math.nan, "laugh", "initial", "seamless", True, False, {})]

    def test_macro_headline_and_footers(self):
        lines = sn.render(self.ROWS, 4).splitlines()
        self.assertEqual(lines[:3], ["u1 1.0000 1.0000 cough medial seamless 0",
                                     "u2 3.0000 3.0000 cough final hifitts2 0",
                                     "u3 4.0000 nan laugh initial seamless 1"])
        self.assertEqual(lines[3], "avg 3.0000")          # mean of cough 2.0, laugh 4.0
        self.assertEqual(lines[4:15], [
            "#MICRO: 2.6667", "#N_SCORED: 3", "#N_EXPECTED: 4", "#N_FAILED: 1",
            "#N_TRUNCATED: 1",
            "#TAG: cough 2.0000 2", "#TAG: laugh 4.0000 1",
            "#POSITION: initial 4.0000 1", "#POSITION: medial 1.0000 1",
            "#POSITION: final 3.0000 1",
            "#SOURCE: hifitts2 3.0000 1"])
        self.assertEqual(lines[15], "#SOURCE: seamless 2.5000 2")
        self.assertTrue(lines[16].startswith("#MODEL: maimai11/NVMOS@"))

    def test_scores_jsonl_nulls_a_nan_raw_score(self):
        rows = [json.loads(l) for l in sn.render_scores(self.ROWS).splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertIsNone(rows[2]["raw_score"])
        self.assertEqual(rows[1]["truncated"], True)


if __name__ == "__main__":
    unittest.main()
