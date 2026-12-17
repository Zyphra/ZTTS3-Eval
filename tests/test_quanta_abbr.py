"""`abbreviations` quanta: each fills its pairs deterministically with items carrying its check's contract; asr
readings are words-only sentences that differ only at the target; phone IPA fits the scorer's inventory and the
foil differs from every accepted reading; targets are unique and each quantum's regex finds its own targets."""
import json
import random
import re
import sys
import os
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.prep.quanta import abbreviations as m  # noqa: E402
from scripts.prep.suite_family_items import IRREGULAR_BANK  # noqa: E402
from utils.kokoro_pairs import MISAKI_VOWELS, ipa_to_misaki  # noqa: E402
from utils.pron import IpaTokenizer, load_vocab, misaki_to_ipa, normalize_ipa  # noqa: E402

K = 84
try:
    TOK = IpaTokenizer(load_vocab())
except FileNotFoundError:
    TOK = None
MISAKI_GOLD = Path(os.environ.get("MISAKI_GOLD", "")) if os.environ.get("MISAKI_GOLD") else Path("/nonexistent/misaki/us_gold.json")
FIELDS = {
    "asr": {"uid", "text", "correct_spoken", "foil_spoken", "correct_target", "foil_target", "contrast"},
    "phone": {"uid", "text", "span", "word", "correct_ipa", "foil_ipa", "accepted_ipa", "stress_nucleus",
              "contrast"},
}
WORDS_ONLY = re.compile(r"[A-Z][A-Za-z ,.'?!-]*[.?!]")


def phones(ipa: str) -> list[str]:
    out = [TOK.inv[i] for i in TOK(ipa)]
    if "".join(out) != normalize_ipa(ipa):
        raise AssertionError(f"/{ipa}/ has characters outside the recognizer vocabulary")
    return out


INVENTORY = ({p for _w, c, f, _ in IRREGULAR_BANK for s in (c, f) for p in phones(s)} | {"ð"}) if TOK else set()
ALL = {q.id: q.make(random.Random(1), 10_000) for q in m.QUANTA}


def written(it: dict) -> str:
    return it["contrast"].split(": ", 1)[0]


@unittest.skipIf(TOK is None, "vendor/phonetic_xeus/ipa_vocab.json not fetched")
class AbbreviationQuantaTest(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(m.QUANTA), 10)
        self.assertEqual(len({q.id for q in m.QUANTA}), 10)
        for q in m.QUANTA:
            self.assertEqual(q.family, "abbreviations")
            self.assertTrue(q.id.startswith("abbr."))
            self.assertIn(q.check, FIELDS)

    def test_fills_and_is_deterministic(self):
        for q in m.QUANTA:
            items = q.make(random.Random(1), K)
            self.assertEqual(len(items), K, q.id)
            self.assertEqual(items, q.make(random.Random(1), K), q.id)
            self.assertNotEqual(items, q.make(random.Random(2), K), q.id)
            by_uid = {it["uid"]: it for it in ALL[q.id]}
            for it in items:   # uids name asset rows, not draw positions
                self.assertEqual(by_uid[it["uid"]], it)

    def test_contract_and_uniqueness(self):
        for q in m.QUANTA:
            items = ALL[q.id]
            self.assertGreaterEqual(len(items), K, q.id)
            self.assertEqual(len({it["uid"] for it in items}), len(items), q.id)
            self.assertEqual(len({it["text"] for it in items}), len(items), q.id)
            for it in items:
                self.assertEqual(set(it), FIELDS[q.check], it["uid"])
                target = written(it)
                self.assertEqual(len(re.findall(rf"(?<!\w){re.escape(target)}(?!\w)", it["text"])), 1, it["uid"])
                self.assertFalse(re.search(r"\d", it["text"].replace(target, "")), it["uid"])

    def test_asr_sentences_differ_only_at_target(self):
        for q in m.QUANTA:
            if q.check != "asr":
                continue
            for it in ALL[q.id]:
                c, f = it["correct_spoken"], it["foil_spoken"]
                for s in (c, f):
                    self.assertRegex(s, WORDS_ONLY, it["uid"])
                self.assertNotEqual(it["correct_target"], it["foil_target"], it["uid"])
                ct, ft = it["correct_target"].split(), it["foil_target"].split()
                for t in ct + ft:
                    self.assertRegex(t, r"^[a-z]+$", it["uid"])
                cw, fw = m.asr_form(c).split(), m.asr_form(f).split()
                p = 0
                while p < min(len(cw), len(fw)) and cw[p] == fw[p]:
                    p += 1
                s = 0
                while s < min(len(cw), len(fw)) - p and cw[-1 - s] == fw[-1 - s]:
                    s += 1
                self.assertEqual(cw[:p] + cw[len(cw) - s:], fw[:p] + fw[len(fw) - s:], it["uid"])
                # the differing words lie inside each target, which sits once in its sentence
                for words, tgt in ((cw, ct), (fw, ft)):
                    hits = [i for i in range(len(words) - len(tgt) + 1) if words[i:i + len(tgt)] == tgt]
                    self.assertEqual(len(hits), 1, (it["uid"], tgt))
                    lo = hits[0]
                    self.assertLessEqual(lo, p, it["uid"])
                    self.assertGreaterEqual(lo + len(tgt), len(words) - s, it["uid"])
                if " ".join(ft) not in " ".join(ct):
                    self.assertNotIn(f" {' '.join(ct)} ", f" {' '.join(fw)} ", it["uid"])
                    self.assertNotIn(f" {' '.join(ft)} ", f" {' '.join(cw)} ", it["uid"])

    def test_phone_ipa(self):
        for q in m.QUANTA:
            if q.check != "phone":
                continue
            for it in ALL[q.id]:
                a, b = it["span"]
                self.assertEqual(it["text"][a:b], it["word"], it["uid"])
                self.assertEqual(it["accepted_ipa"][0], it["correct_ipa"], it["uid"])
                foil = phones(it["foil_ipa"])
                self.assertLessEqual(set(foil), INVENTORY, it["uid"])
                for ipa in it["accepted_ipa"]:
                    self.assertLessEqual(set(phones(ipa)), INVENTORY, (it["uid"], ipa))
                    self.assertNotEqual(phones(ipa), foil, it["uid"])
                nuclei = sum(ch in MISAKI_VOWELS for ch in ipa_to_misaki(it["correct_ipa"]))
                self.assertLess(it["stress_nucleus"], nuclei, it["uid"])
                self.assertNotRegex(it["text"][:a], r"(?i)\b(?:the|to)\s$", it["uid"])

    def test_targets_and_readings_owned_by_one_quantum(self):
        owner_t, owner_c = {}, {}
        for q in m.QUANTA:
            for it in ALL[q.id]:
                self.assertIn(owner_t.setdefault(written(it).lower(), q.id), (q.id,), it["uid"])
                if q.check == "asr":
                    self.assertIn(owner_c.setdefault(it["correct_target"], q.id), (q.id,), it["uid"])

    @unittest.skipUnless(MISAKI_GOLD.exists(), "misaki US gold lexicon not installed")
    def test_readings_agree_with_misaki_gold(self):
        """Acronyms read as their gold word; an initialism is either absent from gold or spelled there."""
        gold = json.loads(MISAKI_GOLD.read_text(encoding="utf-8"))

        def ipa(word: str, ps) -> str:
            ps = ps["DEFAULT"] if isinstance(ps, dict) else ps
            s = misaki_to_ipa(ps.replace("ᵻ", "ɪ")).replace("ɾ", "t" if "t" in word.lower() else "d")
            return s.replace("əɹ", "ə˞").replace("ɜɹ", "ɜ˞")

        spelled = {it["word"]: it["correct_ipa"] for it in ALL["abbr.initialism"]}
        for word, c in spelled.items():
            if word in gold:
                self.assertEqual(ipa(word, gold[word]), c, word)
            self.assertEqual(c, "".join(ipa(ch, gold[ch]) for ch in word), word)
        for it in ALL["abbr.acronym_word"]:
            w = it["word"]
            ps = gold.get(w) or gold.get(w.lower())
            self.assertIsNotNone(ps, w)
            self.assertEqual(it["correct_ipa"], ipa(w, ps), w)
            self.assertEqual(it["foil_ipa"], "".join(ipa(ch, gold[ch]) for ch in w), w)

    def test_freq_regex_matches_every_target(self):
        for q in m.QUANTA:
            rx = re.compile(q.freq_regex)
            for it in ALL[q.id]:
                self.assertTrue(rx.search(written(it)), (q.id, written(it)))
                self.assertTrue(rx.search(it["text"]), (q.id, it["text"]))


if __name__ == "__main__":
    unittest.main()
