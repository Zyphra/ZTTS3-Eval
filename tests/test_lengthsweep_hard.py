"""lengthsweep_hard (scripts/prep/families/lengthsweep_hard.py) and the intact grade of
scripts/score/score_lengthsweep.py: a refrain twin reads its written window with the refrain inserted, windows hold
whole eligible sentences within tolerance, and a clip that stops early, skips a phrase or loops is not intact
while scattered ASR slips are."""
import collections
import random
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.families import lengthsweep_hard as L  # noqa: E402
from scripts.score.score_lengthsweep import EDGE_S, MAX_RUN, SR, VOICE_DRIFT_MAX, edit_runs, voice_drift  # noqa: E402
from utils.freq import FreqTable, prepare_tokens_fast  # noqa: E402

WORDS = ("river mill field stone harvest lantern meadow orchard bridge valley shepherd market winter "
         "chapel garden letter council summer harbour fortune").split()


def synthetic_docs(n_docs=11, n_sents=600):
    rng = random.Random(0)
    docs = []
    for d in range(n_docs):
        sents = [f"The {' and the '.join(rng.sample(WORDS, 5))} were spoken of again." for _ in range(n_sents)]
        sents[7] = "In 1775 the council met at noon."              # a digit: never in a window
        sents[40] = "Simul alba nautis stella refulsit, they said."  # a rare-word run: never in a window
        sents[60] = "Their names are Macnamara, at Tralee; Mahony, Tralee; Molloy, Tralee."  # a name list: never
        docs.append({"doc_id": f"d{d:02d}", "title": f"Doc {d}", "author": "A", "paragraphs": [" ".join(sents)]})
    return docs


class RefrainTest(unittest.TestCase):
    def test_refrain_after_every_third_sentence_but_the_last(self):
        sents = ["Too short.", "The second sentence has exactly seven words.", "Three.", "Four.", "Five.", "Six."]
        r = L.refrain_of(sents)
        self.assertEqual(r, sents[1])
        self.assertEqual(L.with_refrain(sents, r), " ".join(sents[:3] + [r] + sents[3:]))
        self.assertEqual(L.with_refrain(sents + ["Seven."], r), " ".join(sents[:3] + [r] + sents[3:] + [r, "Seven."]))
        self.assertIsNone(L.refrain_of(["Too short.", "Also short."]))

    def test_foreign_and_rare_runs_are_alien(self):
        # rows (relative freq, _, sub10 count, _): English words common in English; Italian ones far more frequent in
        # Italian; "segui" barely seen in English
        common = {w: (1e-4, 0, 5e5, 0) for w in ("follow", "thy", "star", "he", "wrote")}
        en = {**common, "se": (1e-5, 0, 1e5, 0), "tu": (1e-5, 0, 6e4, 0), "segui": (1e-8, 0, 15, 0),
              "tua": (2e-6, 0, 7e3, 0), "stella": (1e-6, 0, 5e3, 0)}
        it = {"se": (3e-3, 0, 1e6, 0), "tu": (2e-3, 0, 1e6, 0), "tua": (1e-3, 0, 5e5, 0),
              "stella": (5e-5, 0, 2e4, 0), "star": (1e-6, 0, 5e2, 0)}
        alien = L.alien_words(FreqTable({"en": en, "it": it}, {}))
        self.assertTrue(L.sentence_ok("Follow thy star, he wrote.", alien))
        self.assertTrue(L.sentence_ok("Follow thy star, tua stella, he wrote.", alien))   # two alien words in a row
        self.assertFalse(L.sentence_ok("Follow thy star, Se tu segui tua stella, he wrote.", alien))


class WindowTest(unittest.TestCase):
    def test_windows(self):
        rare = {"simul", "alba", "nautis", "stella", "refulsit"}
        items = L.make_items(synthetic_docs(), lambda t: t in rare, seed=3)
        self.assertEqual(len(items), L.FAMILY_N["lengthsweep_hard"])
        rate = L.LENGTHSWEEP_CHAR_RATE["en"]
        twins = {}
        for it in items:
            twins.setdefault(it["window_id"], {})[it["form"]] = it
            for bad in ("1775", "nautis", "Mahony"):
                self.assertNotIn(bad, it["text"])
            self.assertEqual(it["text_units"], L.text_units(it["text"]))
        spans = {}
        for pair in twins.values():
            self.assertEqual(sorted(pair), sorted(L.FORMS))
            w, r = pair["written"], pair["refrain"]
            b = w["target_bucket_s"]
            self.assertLessEqual(abs(w["text_units"] - b * rate), L.TOLERANCE * b * rate)
            self.assertIn(r["refrain"], w["text"])
            # the refrain twin is the written window plus one refrain copy per `REFRAIN_EVERY` sentences but the last
            n_copies = (w["sentence_span"][1] - w["sentence_span"][0] - 1) // L.REFRAIN_EVERY
            wt = collections.Counter(prepare_tokens_fast(w["text"], "en"))
            rt = collections.Counter(prepare_tokens_fast(r["text"], "en"))
            self.assertGreater(n_copies, 0)
            self.assertFalse(wt - rt)
            self.assertEqual(rt - wt, collections.Counter(
                {t: c * n_copies for t, c in collections.Counter(prepare_tokens_fast(r["refrain"], "en")).items()}))
            spans.setdefault(w["doc_id"], []).append(tuple(w["sentence_span"]))
        for doc_spans in spans.values():                            # no two windows of a document overlap
            doc_spans.sort()
            for (_a, end), (start, _b) in zip(doc_spans, doc_spans[1:]):
                self.assertLessEqual(end, start)
        for b in L.BUCKETS_S:                                       # a bucket's windows come from distinct documents
            docs = [it["doc_id"] for it in items if it["target_bucket_s"] == b and it["form"] == "written"]
            self.assertEqual(len(docs), len(set(docs)))


class IntactTest(unittest.TestCase):
    REF = " ".join(f"{w} {v}" for w, v in zip(WORDS, reversed(WORDS))) + " the end of the speech"

    def runs(self, hyp):
        return edit_runs(self.REF, hyp, "en")

    def test_scattered_slips_stay_intact(self):
        hyp = self.REF.replace("lantern", "lanterns").replace("harbour", "harbor").replace("chapel", "chapels")
        self.assertLess(max(self.runs(hyp)), MAX_RUN)

    def test_early_stop_skip_and_loop_are_caught(self):
        words = self.REF.split()
        early = " ".join(words[:-6])
        skipped = " ".join(words[:10] + words[10 + MAX_RUN:])
        looped = " ".join(words[:12] + words[6:12] + words[12:])
        self.assertEqual(self.runs(early)[0], 6)
        self.assertEqual(self.runs(skipped)[0], MAX_RUN)
        self.assertGreaterEqual(self.runs(looped)[1], MAX_RUN)
        self.assertIsNone(edit_runs("你好", "你好", "zh"))


class VoiceDriftTest(unittest.TestCase):
    """`voice_drift` compares the first and the last `EDGE_S` seconds, whatever lies between."""

    @staticmethod
    def embed(wav):                       # a toy embedder: the sign of the window's mean sets its direction
        import torch
        return torch.tensor([1.0, 0.0]) if float(wav.mean()) > 0 else torch.tensor([0.0, 1.0])

    def drift(self, parts):
        import tempfile
        import numpy as np
        import soundfile as sf
        wav = np.concatenate([np.full(int(s * SR), v, dtype=np.float32) for s, v in parts])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.wav"
            sf.write(path, wav, SR)
            return voice_drift(path, self.embed)

    def test_ends_decide(self):
        self.assertEqual(self.drift([(2 * EDGE_S + 40, 0.1)]), 0.0)
        self.assertEqual(self.drift([(EDGE_S, 0.1), (40, -0.1), (EDGE_S, 0.1)]), 0.0)    # a dip between: held
        self.assertGreater(self.drift([(EDGE_S + 40, 0.1), (EDGE_S, -0.1)]), VOICE_DRIFT_MAX)
        self.assertIsNone(self.drift([(2 * EDGE_S - 1, 0.1)]))


if __name__ == "__main__":
    unittest.main()
