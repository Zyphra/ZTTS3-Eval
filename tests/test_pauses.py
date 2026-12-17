"""pauses (scripts/prep/families/pauses.py) and its grade (scripts/score/score_pauses.py): every sentence is a marked
and a control twin under ⟨pauses⟩, marks sit at legal word gaps with their bucket's lower-edge surface, buckets and
positions are balanced; a mark hits inside its bucket widened by the tolerance, an unmarked gap of 0.35 s + tolerance
fails the item, and an item whose transcript lost a run of words fails whatever its gaps."""
import bisect
import collections
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.families import pauses as P  # noqa: E402
from scripts.score import score_pauses as S  # noqa: E402

SURFACE = re.compile(r"\[pause:(\d+(?:\.\d+)?)\]")
WORDS = ("the river mill and field stone harvest lantern near a meadow orchard bridge with valley shepherd "
         "market under winter chapel garden letter council summer harbour fortune").split()


def synthetic_sentences(n=300):
    rng = __import__("random").Random(0)
    out = []
    for i in range(n):
        ws = rng.sample(WORDS, rng.randint(12, 24))
        if i % 3:
            ws[rng.randint(3, len(ws) - 5)] += ","
        out.append((f"uttid_{i + 1}", " ".join(ws).capitalize() + "."))
    return out


def chat_bucket(seconds):
    """chat_format.pause_bucket."""
    return bisect.bisect_right(P.PAUSE_EDGES, float(seconds) + 1e-9) or None


class BuilderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = P.make_items(synthetic_sentences(), seed=5)

    def test_sentence_filter(self):
        ok = "Each country also has unique laws requiring what emergency items need to be in the car, they said."
        self.assertTrue(P.sentence_ok(ok))
        for bad in (ok.replace("car", "car 4"), ok.replace("laws", "laws;"), ok.replace("unique", "NATO"),
                    ok.replace(".", "!"), "Too short to use here, really.", " ".join([ok[:-1]] * 2) + "."):
            self.assertFalse(P.sentence_ok(bad), bad)

    def test_twins_and_counts(self):
        items = self.items
        self.assertEqual(len(items), P.FAMILY_N["pauses"])
        self.assertEqual([it["uttid"] for it in items], [f"uttid_{i}" for i in range(1, len(items) + 1)])
        pairs = collections.defaultdict(dict)
        for it in items:
            pairs[it["sentence_id"]][it["form"]] = it
            self.assertTrue(it["gen"]["pauses"])
            self.assertNotIn("[", it["text"])
        self.assertEqual(len(pairs), P.N_SENTENCES)
        self.assertEqual(len({p["marked"]["text"] for p in pairs.values()}), P.N_SENTENCES)
        for p in pairs.values():
            self.assertEqual(sorted(p), ["control", "marked"])
            self.assertEqual(p["marked"]["text"], p["control"]["text"])
            self.assertEqual(p["control"]["marks"], [])
            self.assertNotIn("text", p["control"]["gen"])
        self.assertEqual(P.make_items(synthetic_sentences(), seed=5), items)

    def test_marks(self):
        marks = [m for it in self.items for m in it["marks"]]
        self.assertEqual(collections.Counter(m["bucket"] for m in marks),
                         {k: P.MARKS_PER_BUCKET for k in P.BUCKETS})
        self.assertEqual(collections.Counter(m["at"] for m in marks), {"comma": len(marks) // 2,
                                                                         "phrase": len(marks) // 2})
        for it in self.items:
            if it["form"] != "marked":
                continue
            words = it["text"].split()
            self.assertIn(len(it["marks"]), (1, 2))
            if len(it["marks"]) == 2:
                a, b = it["marks"]
                self.assertGreaterEqual(b["after_word"] - a["after_word"], P.MIN_MARK_SPACING)
            # the model's text: the plain words with each surface glued to the word it follows
            self.assertEqual(SURFACE.sub("", it["gen"]["text"]), it["text"])
            surfaces = SURFACE.findall(it["gen"]["text"])
            self.assertEqual([chat_bucket(s) for s in surfaces], [m["bucket"] for m in it["marks"]])
            gw = it["gen"]["text"].split()
            for m in it["marks"]:
                i = m["after_word"]
                self.assertTrue(P.EDGE_WORDS - 1 <= i < len(words) - P.EDGE_WORDS - 1)
                self.assertEqual(words[i], m["word"])
                self.assertEqual(words[i].endswith(","), m["at"] == "comma")
                self.assertTrue(gw[i].endswith(P.pause_surface(m["bucket"])))
                self.assertEqual((m["lo"], m["hi"]), (P.PAUSE_EDGES[m["bucket"] - 1], P.PAUSE_EDGES[m["bucket"]]))
                self.assertEqual(chat_bucket(m["lo"]), m["bucket"])


def item(marks=(), n_words=8):
    return {"uttid": "u", "text": " ".join(f"w{i}" for i in range(n_words)),
            "marks": [{"after_word": i, "bucket": k, "lo": P.bucket_range(k)[0], "hi": P.bucket_range(k)[1],
                       "at": "phrase"} for i, k in marks]}


def timeline(gaps=None, n=8, word=0.3, lead=0.5, tail=0.6):
    """`(words, quiet)` of a clip of `n` 0.3 s words with a quiet run of `gaps[j]` (default 0.04 s) after word j,
    plus leading / trailing silence."""
    words, quiet, t = [], [[0.0, lead]], lead
    for i in range(n):
        words.append([f"w{i}", round(t, 4), round(t + word, 4), 0.95])
        t += word
        if i < n - 1:
            g = (gaps or {}).get(i, 0.04)
            quiet.append([round(t, 4), round(t + g, 4)])
            t += g
    quiet.append([round(t, 4), round(t + tail, 4)])
    return words, quiet


class GradeTest(unittest.TestCase):
    T = S.TOL_S

    def grade(self, it, gaps=None, intact=True):
        return S.grade_item(it, *timeline(gaps), intact=intact)

    def test_mark_window(self):
        it = item([(3, 4)])                                     # bucket 4: [0.85, 1.15)
        eff = max(self.T, 0.2 * 0.85)
        for gap, hit in ((1.0, True), (0.85 - eff + 0.01, True), (0.85 - eff - 0.01, False),
                         (1.15 + eff - 0.01, True), (1.15 + eff + 0.01, False), (0.04, False)):
            g = self.grade(it, {3: gap})
            self.assertAlmostEqual(g["marks"][0]["gap"], gap)
            self.assertEqual(g["marks"][0]["hit"], hit, gap)
            self.assertEqual(g["ok"], hit, gap)
        self.assertTrue(self.grade(item([(3, 10)]), {3: 9.0})["ok"])          # uncapped last bucket

    def test_unmarked_gaps(self):
        thr = S.MIN_PAUSE + self.T
        ctl = item()
        g = self.grade(ctl, {5: thr - 0.01})
        self.assertTrue(g["ok"])                               # leading / trailing silence is no gap
        self.assertAlmostEqual(g["max_unmarked_gap"], thr - 0.01)
        g = self.grade(ctl, {5: thr + 0.01})
        self.assertFalse(g["ok"])
        self.assertTrue(g["false_gap"])
        # a marked item fails on a gap it did not ask for, even with its mark hit
        g = self.grade(item([(3, 4)]), {3: 1.0, 6: 0.6})
        self.assertTrue(g["marks"][0]["hit"])
        self.assertFalse(g["ok"])
        # a pause two words late misses the mark and is a false gap
        g = self.grade(item([(3, 4)]), {5: 1.0})
        self.assertEqual(g["marks"][0]["gap"], 0.04)
        self.assertTrue(g["false_gap"])

    def test_stretched_word(self):
        # the aligner ran word 4 over the silence after word 3 (no word gap): the quiet run is still the mark's
        words, quiet = timeline({3: 1.0})
        words[4][1] = words[3][2]
        g = S.grade_item(item([(3, 4)]), words, quiet, intact=True)
        self.assertAlmostEqual(g["marks"][0]["gap"], 1.0)
        self.assertTrue(g["ok"])

    def test_not_intact_or_misaligned(self):
        g = self.grade(item([(3, 4)]), {3: 1.0}, intact=False)
        self.assertFalse(g["ok"])
        self.assertFalse(g["marks"][0]["hit"])
        words, quiet = timeline({3: 1.0}, n=7)
        g = S.grade_item(item([(3, 4)]), words, quiet, intact=True)
        self.assertFalse(g["aligned"])
        self.assertFalse(g["ok"])
        self.assertFalse(S.grade_item(item(), None, None, intact=True)["ok"])

    def test_rank_corr(self):
        self.assertEqual(S.rank_corr([2, 3, 4, 5], [0.5, 0.7, 0.9, 1.3]), 1.0)
        self.assertEqual(S.rank_corr([2, 3, 4, 5], [1.3, 0.9, 0.7, 0.5]), -1.0)
        self.assertIsNone(S.rank_corr([2, 2, 2], [0.1, 0.2, 0.3]))


class LeafTest(unittest.TestCase):
    def test_leaf(self):
        text = "one two three four five six seven eight"
        items = [
            {**item([(3, 4)]), "uttid": "uttid_1", "text": text, "sentence_id": "s001", "form": "marked"},
            {**item(), "uttid": "uttid_2", "text": text, "sentence_id": "s001", "form": "control"},
            {**item([(2, 7)]), "uttid": "uttid_3", "text": text, "sentence_id": "s002", "form": "marked"},
            {**item(), "uttid": "uttid_4", "text": text, "sentence_id": "s002", "form": "control"},
            {**item(), "uttid": "uttid_5", "text": text, "sentence_id": "s003", "form": "control"},
        ]

        timing = {"uttid_1": timeline({3: 1.0}), "uttid_2": timeline({3: 0.1}),       # hit, clean control
                  "uttid_3": timeline({2: 0.9}), "uttid_4": timeline({5: 0.7}),       # bucket 7 missed; control pauses
                  "uttid_5": timeline()}                                              # dropped words: not intact
        with tempfile.TemporaryDirectory() as tmp:
            data, dec = Path(tmp, "data"), Path(tmp, "dec")
            data.mkdir()
            (dec / "wavs").mkdir(parents=True)
            (data / "provenance.json").write_text(json.dumps({"lang": "en", "items": items}))
            rows = []
            for it in items:
                (dec / "wavs" / f"{it['uttid']}.wav").write_bytes(b"")
                hyp = text if it["uttid"] != "uttid_5" else "one two eight"
                rows.append(f"{it['uttid']}.wav\t{0.0 if hyp == text else 0.62}\t{text}\t{hyp}\n")
            (dec / "wav_res_ref_text.wer.raw").write_text("".join(rows))
            got, n = S.score_leaf(data, dec, align_fn=lambda jobs: {
                j["key"]: dict(zip(("words", "quiet"), timing[j["key"]])) for j in jobs})
            self.assertEqual(n, 5)
            by = {r["uttid"]: r for r in got}
            self.assertEqual([by[u]["ok"] for u in sorted(by)], [True, True, False, False, False])
            self.assertFalse(by["uttid_5"]["intact"])
            self.assertTrue(by["uttid_4"]["false_gap"])
            m = by["uttid_1"]["marks"][0]
            self.assertAlmostEqual(m["control_gap"], 0.1)
            self.assertAlmostEqual(m["added"], 0.9)
            txt = S.render(got, n)
            self.assertIn("#PASS_PCT: 40.00", txt)
            self.assertIn("#MARK_HIT_PCT: 50.00", txt)
            self.assertIn("#CONTROL_PASS_PCT: 33.33", txt)
            self.assertIn("#BUCKET: 0.85 hi=1.15 hit=100.00% median_gap=1.000 median_added=0.900 n=1", txt)
            self.assertIn("#CONTROL: pass=33.33% false_gap=50.00%", txt)
            self.assertTrue(txt.splitlines()[0].startswith("uttid_1 100.00 form=marked intact=1 marks=0.85:1.000:1"))

    def test_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([sys.executable, str(REPO / "scripts/score/score_pauses.py"), "--data", tmp,
                                "--decode", tmp], capture_output=True, text=True)
            self.assertEqual(r.returncode, S.NOT_READY)


if __name__ == "__main__":
    unittest.main()
