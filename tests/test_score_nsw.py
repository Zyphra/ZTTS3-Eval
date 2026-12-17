"""scripts/score/score_nsw.py: per-item value grades of the `nsw` family.

    .venv/bin/python -m unittest tests.test_score_nsw
"""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.score import score_nsw  # noqa: E402


def write_items(data_dir, items):
    data_dir.mkdir(parents=True)
    (data_dir / "provenance.json").write_text(json.dumps({"items": items}), encoding="utf-8")


def read_outputs(decode_dir):
    rows = [json.loads(l) for l in (decode_dir / "nsw_eval.items.jsonl").read_text().splitlines()]
    return rows, (decode_dir / "nsw_eval.txt").read_text().splitlines()


class OtherLanguageTests(unittest.TestCase):
    """Non-English leaves: `utils.nsw_value.grade` on the WER pass's transcripts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data, self.dec = root / "data/nsw_clean/de", root / "res/nsw_clean/de"
        write_items(self.data, [
            {"uttid": "nsw_de_0000", "class": "digits", "value": "4711"},
            {"uttid": "nsw_de_0001", "class": "money", "value": 12.5},
            {"uttid": "nsw_de_0002", "class": "digits", "value": "0815"},
            {"uttid": "nsw_de_0003", "class": "money", "value": 3.0},
        ])
        self.dec.mkdir(parents=True)
        wav = str(self.dec / "wavs")
        (self.dec / "wav_res_ref_text.wer.raw").write_text("".join(
            f"{wav}/{u}.wav\t0.1\tref\t{h}\t0\t0\t0\n" for u, h in (
                ("nsw_de_0000", "vier sieben eins eins"),
                ("nsw_de_0001", "zwölf Euro"),
                ("nsw_de_0002", "<UNSCOREABLE:runaway>"))), encoding="utf-8")
        self.calls = []

        def grade(lang, cls, value, hyp):
            self.calls.append((lang, cls, value, hyp))
            return (True, "ok") if cls == "digits" else (False, "value")
        self.fake = types.ModuleType("utils.nsw_value")
        self.fake.grade = grade

    def tearDown(self):
        self.tmp.cleanup()

    def run_scorer(self, *extra):
        with mock.patch.dict(sys.modules, {"utils.nsw_value": self.fake}):
            return score_nsw.main(["--data", str(self.data), "--decode", str(self.dec), *extra])

    def test_grades_and_footer(self):
        self.assertEqual(self.run_scorer(), 0)
        rows, txt = read_outputs(self.dec)
        self.assertEqual([(r["uttid"], r["class"], r["ok"], r["reason"]) for r in rows], [
            ("nsw_de_0000", "digits", True, "ok"),
            ("nsw_de_0001", "money", False, "value"),
            ("nsw_de_0002", "digits", False, "empty"),
            ("nsw_de_0003", "money", False, "empty"),
        ])
        self.assertEqual(rows[0]["heard"], "vier sieben eins eins")
        self.assertIsNone(rows[2]["heard"])
        self.assertEqual(self.calls, [("de", "digits", "4711", "vier sieben eins eins"),
                                      ("de", "money", 12.5, "zwölf Euro")])
        self.assertEqual(txt, ["avg 0.2500", "#N_SCORED: 2", "#N_EXPECTED: 4",
                               "#CLASS: digits 0.5000 1/2", "#CLASS: money 0.0000 0/2"])

    def test_scored_leaf_is_skipped_unless_overwrite(self):
        self.run_scorer()
        self.calls.clear()
        self.assertEqual(self.run_scorer(), 0)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.run_scorer("--overwrite"), 0)
        self.assertEqual(len(self.calls), 2)

    def test_missing_transcripts_mean_not_ready(self):
        (self.dec / "wav_res_ref_text.wer.raw").unlink()
        self.assertEqual(self.run_scorer(), 75)
        self.assertFalse((self.dec / "nsw_eval.txt").exists())


class EnglishTests(unittest.TestCase):
    """en leaves: `utils.nsw_value.grade` on the spoken transcript for the spoken
    classes, else `utils.nsw_value.grade_en` on norm_eval.json's transcripts and units."""

    @staticmethod
    def span(verdict, group=None):
        return {"verdict": verdict, "class": "money", "strict": True, "group": group,
                "auto": verdict, "adjudicated": None, "known_wrong": False}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data, self.dec = root / "data/nsw_clean/en", root / "res/nsw_clean/en"
        write_items(self.data, [
            {"uttid": f"nsw_en_{i:04d}", "class": c, "value": i}
            for i, c in enumerate(("money", "money", "date", "date", "time"))])
        self.dec.mkdir(parents=True)
        s = self.span
        graded = [
            {"uttid": "nsw_en_0000", "hyp": "one dollar", "unscoreable": False,
             "spans": [s("correct"), s("wording")]},
            {"uttid": "nsw_en_0001", "hyp": "two", "unscoreable": False,
             "spans": [s("wording"), s("value")]},
            {"uttid": "nsw_en_0002", "hyp": "it is", "unscoreable": False,
             "spans": [s("missing"), s("asr_artifact")]},
            {"uttid": "nsw_en_0003", "hyp": "<UNSCOREABLE:missing_wav>", "unscoreable": True,
             "spans": [s("missing")]},
        ]
        (self.dec / "norm_eval.json").write_text(json.dumps({"items": graded}), encoding="utf-8")

        self.calls = []

        def grade_en(item, hyp, units=None):
            self.calls.append((item["uttid"], hyp, [u["verdict"] for u in units]))
            verdicts = {u["verdict"] for u in units}
            if verdicts == {"missing"}:
                return False, "missing"
            return (True, "ok") if verdicts <= {"correct", "wording"} else (False, "value")
        self.fake = types.ModuleType("utils.nsw_value")
        self.fake.grade_en = grade_en

        def grade(lang, cls, value, hyp):
            self.calls.append(("spoken", lang, cls, hyp))
            return (True, "ok") if hyp in ("one dollar", "nine") else (False, "value")
        self.fake.grade = grade

    def tearDown(self):
        self.tmp.cleanup()

    def run_scorer(self):
        with mock.patch.dict(sys.modules, {"utils.nsw_value": self.fake}):
            return score_nsw.main(["--data", str(self.data), "--decode", str(self.dec)])

    def test_grade_en_gets_the_norm_eval_units_and_empty_is_wrong(self):
        self.assertEqual(self.run_scorer(), 0)
        rows, txt = read_outputs(self.dec)
        self.assertEqual([(r["ok"], r["reason"]) for r in rows], [
            (True, "ok"), (False, "value"), (False, "value"),
            (False, "empty"), (False, "empty")])
        self.assertEqual(self.calls, [
            ("nsw_en_0000", "one dollar", ["correct", "wording"]),
            ("nsw_en_0001", "two", ["wording", "value"]),
            ("nsw_en_0002", "it is", ["missing", "asr_artifact"])])
        self.assertEqual(txt[:3], ["avg 0.2000", "#N_SCORED: 3", "#N_EXPECTED: 5"])
        self.assertIn("#CLASS: money 0.5000 1/2", txt)
        self.assertIn("#CLASS: time 0.0000 0/1", txt)

    def test_missing_norm_eval_means_not_ready(self):
        (self.dec / "norm_eval.json").unlink()
        self.assertEqual(self.run_scorer(), 75)

    def write_spoken(self, rows):
        wav = str(self.dec / "wavs")
        (self.dec / "wav_res_ref_text.spoken.raw").write_text("".join(
            f"{wav}/{u}.wav\t0.1\tref\t{h}\t0\t0\t0\n" for u, h in rows), encoding="utf-8")

    def test_spoken_channel_grades_its_classes_and_falls_back_to_written(self):
        (self.data / "provenance.json").write_text(json.dumps({"items": [
            {"uttid": f"nsw_en_{i:04d}", "class": c, "value": i}
            for i, c in enumerate(("money", "money", "date", "date", "time", "characters"))]}),
            encoding="utf-8")
        self.write_spoken([("nsw_en_0000", "one dollar"), ("nsw_en_0001", "two dollars"),
                           ("nsw_en_0003", "<UNSCOREABLE:runaway>"), ("nsw_en_0004", "nine"),
                           ("nsw_en_0005", "a b c")])
        self.assertEqual(self.run_scorer(), 0)
        rows, txt = read_outputs(self.dec)
        self.assertEqual([(r["channel"], r["ok"], r["reason"], r["ok_written"], r["ok_spoken"])
                          for r in rows], [
            ("spoken", True, "ok", True, True),
            ("spoken", False, "value", False, False),
            ("written", False, "value", False, None),       # no spoken row
            ("written", False, "empty", False, None),       # spoken row unscoreable
            ("spoken", True, "ok", False, True),            # no norm_eval row
            ("written", False, "empty", False, False),      # characters stay written
        ])
        self.assertEqual([r["heard_spoken"] for r in rows],
                         ["one dollar", "two dollars", None, None, "nine", "a b c"])
        self.assertEqual(rows[0]["heard"], "one dollar")
        self.assertEqual(txt[:5], ["avg 0.3333", "#N_SCORED: 4", "#N_EXPECTED: 6",
                                   "#CHANNEL: spoken 3", "#CHANNEL: written 3"])
        self.assertIn("#CLASS: money 0.5000 1/2", txt)

    def test_a_newer_spoken_transcript_regrades_the_leaf(self):
        self.assertEqual(self.run_scorer(), 0)
        rows, _ = read_outputs(self.dec)
        self.assertEqual({r["channel"] for r in rows}, {"written"})
        self.write_spoken([("nsw_en_0004", "nine")])
        future = (self.dec / "nsw_eval.txt").stat().st_mtime + 10
        os.utime(self.dec / "wav_res_ref_text.spoken.raw", (future, future))
        self.calls.clear()
        self.assertEqual(self.run_scorer(), 0)
        rows, _ = read_outputs(self.dec)
        self.assertEqual((rows[4]["channel"], rows[4]["ok"]), ("spoken", True))


class ScoreJobTests(unittest.TestCase):
    """slurm/set_score_job.sh wires the new steps."""

    def test_steps_present_and_script_parses(self):
        import subprocess
        p = REPO / "slurm/set_score_job.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(p)]).returncode, 0)
        body = p.read_text()
        for needle in ("want xrec", "spk_simi_scores.xrec.txt", "want nsw",
                       "scripts/score/score_nsw.py", "scripts/score/serve_parakeet.py",
                       "--asr spoken --transcribe", 'slurm_role_port "${port_base}" parakeet'):
            self.assertIn(needle, body)


if __name__ == "__main__":
    unittest.main()
