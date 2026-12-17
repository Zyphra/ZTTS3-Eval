"""The invariants of the `<text family> x <reference condition>` sets.

These are the things that break silently -- a set stays well-formed and every
scoring script keeps running while the comparison it supports has quietly
stopped being a comparison:

  * if the reference conditions of a family stop sharing uttids or target
    texts, a refcond "delta" is two different benchmarks subtracted;
  * if the builder stops being deterministic, a rebuild silently replaces the
    items a published number was measured on;
  * if a longform passage is cut mid-sentence, its WER is the cut's, not the
    model's;
  * if a `short` prompt is not actually short, the condition is not applied;
  * if `ref_wav.scp` dangles, clean-reference speaker similarity scores nothing;
  * if a homograph loses one of its two senses, or the names collapse onto a
    few origins, or the emotion grid loses a cell, the family no longer
    measures what it is named after.
"""
import collections
import hashlib
import json
import os
import re
import unittest

import soundfile as sf

from scripts.prep.build_eval_sets import (BANK_FAMILIES, COTTTS_PREV_S, DEGRADING,
                                     DIALOGUE_EMOTIONS,
                                     DIALOGUE_FAMILIES, EMOTION_LEVELS,
                                     ENTITYX_CARRIERS, ENTITYX_PER_CATEGORY,
                                     EMOTIONS, FAMILY_LANGS, IMPORTED_PROMPTS,
                                     MELD_ROLL_SPLITS, NONVERBAL_N, NONVERBAL_SOURCES,
                                     POOL_FOR, REF_CHAINS,
                                     SENTENCE_FINAL, SHORT_SECONDS,
                                     TERMINAL_CLOSERS, UNIT_SEP, XLING_PARTNER,
                                     REPO, SEED_DEFAULT, _windows, apply_short,
                                     build_items, char_window, expand, family_n,
                                     family_refs, longform_docs, read_pairs,
                                     read_whd, set_dir, split_sentences, vendor_docs)


#: The families built through `build_items`; the item-bank families write their
#: own provenance (tests/test_suite_families.py).
GENERIC = {fam: langs for fam, langs in FAMILY_LANGS.items() if fam not in BANK_FAMILIES}
BUILT = [(fam, cond, lang) for fam in GENERIC
         for lang in GENERIC[fam] for cond in family_refs(fam)]


def _dir(fam, cond, lang):
    return set_dir(fam, cond, lang)


def _provenance(fam, cond, lang):
    with open(os.path.join(_dir(fam, cond, lang), "provenance.json"),
              encoding="utf-8") as f:
        return json.load(f)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class SetShapeTests(unittest.TestCase):
    """Every set is the four-file set contract, with equal line counts."""

    def test_every_set_has_the_four_files_and_equal_line_counts(self):
        for fam, cond, lang in BUILT:
            with self.subTest(set=f"{fam}_{cond}", lang=lang):
                d = _dir(fam, cond, lang)
                self.assertTrue(os.path.isdir(d), d)
                ids = None
                for name in ("prompt_text", "prompt_wav.scp", "text"):
                    rows = read_pairs(os.path.join(d, name))
                    self.assertEqual(len(rows), family_n(fam, lang), name)
                    got = [u for u, _ in rows]
                    if ids is None:
                        ids = got
                    self.assertEqual(got, ids, f"{name} uttid order")
                self.assertEqual(len(set(ids)), family_n(fam, lang), "duplicate uttids")
                self.assertEqual(
                    len(os.listdir(os.path.join(d, "waveform"))), family_n(fam, lang))

    def test_provenance_carries_one_entry_per_uttid(self):
        for fam, cond, lang in BUILT:
            with self.subTest(set=f"{fam}_{cond}", lang=lang):
                prov = _provenance(fam, cond, lang)
                ids = [u for u, _ in read_pairs(os.path.join(
                    _dir(fam, cond, lang), "text"))]
                self.assertEqual([it["uttid"] for it in prov["items"]], ids)
                self.assertEqual(prov["ref_condition"], cond)
                self.assertEqual(prov["text_family"], fam)
                self.assertEqual(prov["lang"], lang)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class CrossRefcondTests(unittest.TestCase):
    """The same uttid is the same (speaker, target text) in every refcond;
    `xling` keeps the target text and swaps the prompt."""

    def test_uttids_and_texts_are_identical_across_refconds(self):
        for fam in GENERIC:
            for lang in GENERIC[fam]:
                base = None
                for cond in family_refs(fam):
                    d = _dir(fam, cond, lang)
                    rows = {name: read_pairs(os.path.join(d, name))
                            for name in ("text", "prompt_text")}
                    if base is None:
                        base = (cond, rows)
                        continue
                    with self.subTest(family=fam, lang=lang, cond=cond):
                        self.assertEqual(rows["text"], base[1]["text"])
                        if cond != "xling":
                            self.assertEqual(rows["prompt_text"],
                                             base[1]["prompt_text"])

    def test_same_uttid_means_the_same_clean_source_recording(self):
        for fam in GENERIC:
            for lang in GENERIC[fam]:
                base = None
                for cond in family_refs(fam):
                    if cond == "xling":
                        continue
                    prov = _provenance(fam, cond, lang)
                    got = {it["uttid"]: it["clean_source_wav"]
                           for it in prov["items"]}
                    if base is None:
                        base = got
                    with self.subTest(family=fam, lang=lang, cond=cond):
                        self.assertEqual(got, base)

    def test_xling_prompt_is_a_partner_language_clean_prompt(self):
        for fam in GENERIC:
            if "xling" not in family_refs(fam):
                continue
            for lang in FAMILY_LANGS[fam]:
                partner = XLING_PARTNER[lang]
                clean = {it["uttid"]: it for it in _provenance(fam, "clean", partner)["items"]}
                for it in _provenance(fam, "xling", lang)["items"]:
                    with self.subTest(family=fam, lang=lang, uttid=it["uttid"]):
                        src = clean.get(it["prompt_source_uttid"])
                        self.assertIsNotNone(src)
                        self.assertEqual(it["xling_prompt_lang"], partner)
                        self.assertEqual(it["prompt_text"], src["prompt_text"])
                        self.assertEqual(_sha(os.path.join(REPO, it["prompt_wav"])),
                                         _sha(os.path.join(REPO, src["prompt_wav"])))
                        if fam == "emotionx":
                            self.assertEqual(it["emotion"], src["emotion"])


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class DeterminismTests(unittest.TestCase):
    """A fixed seed reproduces the items; the files on disk are those items."""

    def test_build_items_is_reproducible_and_seed_sensitive(self):
        for fam in GENERIC:
            for lang in GENERIC[fam]:
                with self.subTest(family=fam, lang=lang):
                    n = min(24, family_n(fam, lang))   # `normcase` has only its cases
                    a, _ = build_items(fam, lang, n, SEED_DEFAULT)
                    b, _ = build_items(fam, lang, n, SEED_DEFAULT)
                    self.assertEqual(a, b)
                    if fam == "multidialogroll":
                        # built on `multidialog`'s targets, which only its
                        # published seed fills (another seed runs out of angry
                        # items); archived, never re-seeded
                        continue
                    c, _ = build_items(fam, lang, n, SEED_DEFAULT + 1)
                    if fam == "emotion":
                        # CV3's set taken whole: nothing is sampled.
                        self.assertEqual(a, c)
                        continue
                    if fam == "cottts":
                        # every case of the split, in order; the seed draws
                        # only the control (mismatched) context
                        self.assertEqual([i["source_uttid"] for i in a],
                                         [i["source_uttid"] for i in c])
                        self.assertNotEqual(a, c)
                        continue
                    self.assertNotEqual([i["source_uttid"] for i in a],
                                        [i["source_uttid"] for i in c])

    def test_disk_matches_a_fresh_build_at_the_recorded_seed(self):
        for fam in GENERIC:
            for lang in GENERIC[fam]:
                with self.subTest(family=fam, lang=lang):
                    prov = _provenance(fam, "clean", lang)
                    items, _ = build_items(fam, lang, prov["n_items"],
                                           prov["seed"])
                    want = [(it["uttid"], it["text"]) for it in items]
                    got = read_pairs(os.path.join(_dir(fam, "clean", lang), "text"))
                    self.assertEqual(got, want)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class LongformTests(unittest.TestCase):
    """Passages are whole-unit cuts inside the length cap."""

    def test_items_are_within_the_length_cap(self):
        for lang in FAMILY_LANGS["longform"]:
            lo, hi = char_window("longform", lang)
            for uid, text in read_pairs(os.path.join(
                    _dir("longform", "clean", lang), "text")):
                with self.subTest(lang=lang, uttid=uid):
                    self.assertGreaterEqual(len(text), lo)
                    self.assertLessEqual(len(text), hi)

    def test_prose_items_end_on_a_sentence_boundary(self):
        for lang in FAMILY_LANGS["longform"]:
            prov = _provenance("longform", "clean", lang)
            for it in prov["items"]:
                if it["boundary"] != "sentence":
                    continue
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    self.assertIn(it["text"].rstrip(TERMINAL_CLOSERS)[-1], SENTENCE_FINAL)
                    # ... and the whole item is a run of whole sentences.
                    self.assertEqual(
                        UNIT_SEP.get(lang, " ").join(
                            split_sentences(it["text"], lang)), it["text"])

    def test_unpunctuated_items_end_on_a_source_utterance_boundary(self):
        """MLS has no punctuation at all; its utterances are the only boundary
        there is, so an item must be a run of whole ones."""
        for lang in FAMILY_LANGS["longform"]:
            prov = _provenance("longform", "clean", lang)
            spans = {d["doc_id"]: d for d in longform_docs(lang)}
            for it in prov["items"]:
                if it["boundary"] != "utterance":
                    continue
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    units = spans[it["doc_id"]]["units"]
                    lo, hi = it["unit_span"]
                    self.assertEqual(" ".join(units[lo:hi]), it["text"])
                    self.assertEqual(hi - lo, it["n_units"])

    def test_windows_never_cut_inside_a_unit(self):
        units = ["a" * 100, "b" * 100, "c" * 100, "d" * 500, "e" * 300]
        got = _windows(units, " ", 150, 400)
        # a+b reaches the floor and closes. c alone is 100 chars and the only
        # thing that could extend it is the 500-char unit, which is over the cap
        # -- so the run is dropped rather than padded by slicing d. d itself is
        # skipped whole, and e is a window on its own.
        self.assertEqual([w["text"] for w in got],
                         ["a" * 100 + " " + "b" * 100, "e" * 300])
        self.assertTrue(all("d" not in w["text"] for w in got))
        self.assertEqual([(w["start"], w["end"]) for w in got], [(0, 2), (4, 5)])

    def test_window_lengths_respect_both_bounds(self):
        for lang in FAMILY_LANGS["longform"]:
            lo, hi = char_window("longform", lang)
            for d in longform_docs(lang):
                for w in _windows(d["units"], d["sep"], lo, hi):
                    self.assertEqual(len(w["text"]), w["n_chars"])
                    self.assertGreaterEqual(w["n_chars"], lo)
                    self.assertLessEqual(w["n_chars"], hi)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class ShortPromptTests(unittest.TestCase):
    """`short` is at most 3 s, and is a true prefix of the clean prompt."""

    def test_every_short_prompt_is_at_most_three_seconds(self):
        for fam in GENERIC:
            if "short" not in family_refs(fam):
                continue
            for lang in FAMILY_LANGS[fam]:
                for uid, path in read_pairs(os.path.join(
                        _dir(fam, "short", lang), "prompt_wav.scp")):
                    with self.subTest(family=fam, lang=lang, uttid=uid):
                        info = sf.info(os.path.join(REPO, path))
                        self.assertLessEqual(info.duration, SHORT_SECONDS + 1e-6)
                        self.assertEqual(info.samplerate, 16000)

    def test_untruncated_prompts_are_recorded_as_whole(self):
        for fam in GENERIC:
            if "short" not in family_refs(fam):
                continue
            for lang in FAMILY_LANGS[fam]:
                for it in _provenance(fam, "short", lang)["items"]:
                    r = it["realization"]
                    with self.subTest(family=fam, lang=lang, uttid=it["uttid"]):
                        if r["truncated"]:
                            self.assertLessEqual(r["kept_s"], SHORT_SECONDS)
                        else:
                            self.assertEqual(r["kept_s"], r["source_s"])

    def test_cut_lands_on_a_zero_crossing(self):
        import numpy as np
        import tempfile
        sr = 16000
        t = np.arange(5 * sr, dtype=np.float32) / sr
        x = (0.5 * np.sin(2 * np.pi * 97.0 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.wav")
            dst = os.path.join(td, "out.wav")
            sf.write(src, x, sr, subtype="PCM_16")
            r = apply_short(src, dst, item_id="t")
            y, _ = sf.read(dst, dtype="float32")
            self.assertTrue(r["truncated"])
            self.assertLessEqual(y.size, int(SHORT_SECONDS * sr))
            # 97 Hz: a crossing is always within 50 ms of the 3 s mark.
            self.assertGreater(y.size, int(SHORT_SECONDS * sr) - int(0.05 * sr))
            self.assertLess(abs(float(y[-1])), 0.05)

    def test_a_prompt_shorter_than_the_cap_is_kept_whole(self):
        import numpy as np
        import tempfile
        sr = 16000
        x = (0.3 * np.sin(2 * np.pi * 200.0
                          * np.arange(sr, dtype=np.float32) / sr)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.wav")
            dst = os.path.join(td, "out.wav")
            sf.write(src, x, sr, subtype="PCM_16")
            r = apply_short(src, dst, item_id="t")
            self.assertFalse(r["truncated"])
            self.assertEqual(sf.info(dst).frames, sr)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class DegradedReferenceTests(unittest.TestCase):
    """Degraded sets keep a resolvable pointer to the clean original."""

    def test_ref_wav_scp_exists_and_resolves(self):
        for fam, cond, lang in BUILT:
            d = _dir(fam, cond, lang)
            path = os.path.join(d, "ref_wav.scp")
            if cond not in DEGRADING:
                with self.subTest(set=f"{fam}_{cond}", lang=lang):
                    self.assertFalse(os.path.exists(path),
                                     "clean and xling sets have no ref_wav.scp")
                continue
            with self.subTest(set=f"{fam}_{cond}", lang=lang):
                self.assertTrue(os.path.exists(path), path)
                rows = read_pairs(path)
                self.assertEqual([u for u, _ in rows],
                                 [u for u, _ in read_pairs(os.path.join(d, "text"))])
                for uid, val in rows:
                    self.assertTrue(os.path.exists(os.path.join(REPO, val)),
                                    f"{uid}: {val}")

    def test_ref_wav_is_the_clean_original_not_the_degraded_prompt(self):
        for fam, cond, lang in BUILT:
            if cond not in DEGRADING:
                continue
            origin = ("data/clean/" if fam not in IMPORTED_PROMPTS
                      else f"data/{fam}_clean/{lang}/waveform/")
            with self.subTest(set=f"{fam}_{cond}", lang=lang):
                d = _dir(fam, cond, lang)
                ref = dict(read_pairs(os.path.join(d, "ref_wav.scp")))
                prompt = dict(read_pairs(os.path.join(d, "prompt_wav.scp")))
                for uid, val in ref.items():
                    self.assertNotEqual(val, prompt[uid])
                    self.assertTrue(val.startswith(origin), val)

    def test_realizations_are_recorded_for_every_item(self):
        for fam, cond, lang in BUILT:
            with self.subTest(set=f"{fam}_{cond}", lang=lang):
                for it in _provenance(fam, cond, lang)["items"]:
                    r = it["realization"]
                    self.assertIn("sha256", r)
                    self.assertEqual(len(r["sha256"]), 64)
                    self.assertEqual(r["chain"],
                                     {"tel": "telephony"}.get(cond, cond))

    def test_room_realization_is_seeded_and_within_snr(self):
        import tempfile
        from utils.channels import apply_room
        lo, hi = REF_CHAINS["room"]["params"]["snr_db"]
        for fam in GENERIC:
            if "room" not in family_refs(fam):
                continue
            lang = FAMILY_LANGS[fam][0]
            it = _provenance(fam, "room", lang)["items"][0]
            r = it["realization"]
            with self.subTest(family=fam):
                self.assertTrue(lo <= r["snr_db"] <= hi)
                src = os.path.join(REPO, it["clean_source_wav"])
                with tempfile.TemporaryDirectory() as td:
                    again = apply_room(src, os.path.join(td, "x.wav"), item_id=it["uttid"],
                                       snr_db=(lo, hi), sr_out=16000)
                    self.assertEqual(again["sha256"], r["sha256"])
                    self.assertEqual(_sha(os.path.join(td, "x.wav")),
                                     _sha(os.path.join(REPO, it["prompt_wav"])))
                self.assertEqual(sf.info(os.path.join(REPO, it["prompt_wav"])).frames,
                                 sf.info(src).frames)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class FamilyMetadataTests(unittest.TestCase):
    """What a per-family scorer needs is in provenance, per uttid."""

    def test_entity_items_carry_entity_category_and_carrier(self):
        for cond in family_refs("entity"):
            prov = _provenance("entity", cond, "en")
            for it in prov["items"]:
                with self.subTest(cond=cond, uttid=it["uttid"]):
                    self.assertIn(it["category"],
                                  {"digits", "telephone", "characters",
                                   "money", "date", "address"})
                    # The carrier plus the written span reconstructs the target
                    # text exactly, so a scorer can locate the span by string
                    # surgery alone.
                    self.assertEqual(it["carrier"].format(it["written"]),
                                     it["text"])
                    # The raw arm spaces digit strings, so the gold entity is
                    # recoverable from the sentence only up to that spacing.
                    self.assertIn(it["entity"].replace(" ", ""),
                                  it["text"].replace(" ", ""))

    def test_norm_items_carry_a_gold_spoken_form(self):
        for cond in family_refs("norm"):
            for it in _provenance("norm", cond, "en")["items"]:
                with self.subTest(cond=cond, uttid=it["uttid"]):
                    self.assertTrue(it["gold_spoken"].strip())
                    self.assertTrue(it["semiotic_class"])


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class NormTests(unittest.TestCase):
    """`norm` is what published results are keyed to."""

    def test_norm_stays_frozen(self):
        """Not one byte of its texts or prompt transcripts may move."""
        want = {"text": "23362ae28cd4547c697861cd16f301c145b5c45698f4a7e6f9cef2cd375321d9",
                "prompt_text": "7be8a4122711de65b65b2487dd2f9c43b6c8f2d8c4df9f69dafcb2ccc6fd0424"}
        for name, digest in want.items():
            with self.subTest(file=name):
                self.assertEqual(
                    _sha(os.path.join(_dir("norm", "clean", "en"), name)), digest)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class EntityxTests(unittest.TestCase):
    """`entityx` is `entity` at 1,500 items per category, each item its own
    authored carrier. The gold must still be exact: the grader has to read every
    item's entity in its own sentence, and nothing about the sentence may choose
    its value."""

    def _items(self, cond="clean"):
        return _provenance("entityx", cond, "en")["items"]

    def test_every_category_has_its_count_and_a_prefix_stays_balanced(self):
        from utils.entity_items import CATEGORIES
        items = self._items()
        got = collections.Counter(it["category"] for it in items)
        self.assertEqual(dict(got), {c: ENTITYX_PER_CATEGORY for c in CATEGORIES})
        self.assertEqual(dict(collections.Counter(it["category"] for it in items[:24])),
                         {c: 4 for c in CATEGORIES})

    def test_no_carrier_is_used_twice_in_a_category(self):
        # the same plain sentence may hold a code in one category and a number in
        # another; within a category every item is its own sentence
        from utils.entity_carriers import dedupe_key
        keys = [(it["category"], dedupe_key(it["carrier"])) for it in self._items()]
        self.assertEqual(len(set(keys)), len(keys))

    def test_the_grader_reads_every_gold_in_its_own_sentence(self):
        from utils.entity_items import spell_out
        from utils.entity_match import matches
        for it in self._items():
            cat, ent = it["category"], it["entity"]
            with self.subTest(uttid=it["uttid"]):
                self.assertEqual(it["text"], it["carrier"].replace("{}", it["written"]))
                self.assertTrue(matches(ent, it["text"], cat))
                self.assertTrue(matches(ent, it["carrier"].replace("{}", spell_out(ent, cat)), cat))

    def test_frozen_carriers_are_the_ones_the_set_was_built_from(self):
        src = _provenance("entityx", "clean", "en")["text_source"]
        self.assertEqual(src["carriers_sha256"], _sha(os.path.join(REPO, ENTITYX_CARRIERS)))

    def test_prompts_are_reused_evenly(self):
        uses = collections.Counter(it["source_uttid"] for it in self._items())
        self.assertLessEqual(max(uses.values()) - min(uses.values()), 1)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class OrationTests(unittest.TestCase):
    """Every language: runs of whole sentences inside one speech."""

    def test_windowed_orations_are_whole_sentences_inside_one_speech(self):
        for lang in FAMILY_LANGS["oration"]:
            prov = _provenance("oration", "clean", lang)
            lo_c, hi_c = char_window("oration", lang)
            units = {d["doc_id"]: d["units"] for d in vendor_docs("oration", lang)}
            sep = UNIT_SEP.get(lang, " ")
            self.assertEqual(len(prov["items"]), 40, lang)
            for it in prov["items"]:
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    self.assertGreaterEqual(len(it["text"]), lo_c)
                    self.assertLessEqual(len(it["text"]), hi_c)
                    lo, hi = it["unit_span"]
                    self.assertEqual(sep.join(units[it["doc_id"]][lo:hi]), it["text"])
                    self.assertEqual(it["n_sentences"], hi - lo)

    def test_windows_spread_evenly_over_every_author(self):
        """Every author with a window is in the set, and no author has two more
        items than another unless the other has run out of windows."""
        for lang in FAMILY_LANGS["oration"]:
            lo_c, hi_c = char_window("oration", lang)
            docs = vendor_docs("oration", lang)
            author_of = {d["doc_id"]: d["author"] for d in docs}
            room = collections.Counter()
            for d in docs:
                room[d["author"]] += len(_windows(d["units"], d["sep"], lo_c, hi_c))
            items = _provenance("oration", "clean", lang)["items"]
            got = collections.Counter(it["author"] for it in items)
            with self.subTest(lang=lang):
                self.assertEqual([it["author"] for it in items],
                                 [author_of[it["doc_id"]] for it in items])
                self.assertEqual(set(got), {a for a in room if room[a]})
                for a in got:
                    for b in got:
                        if got[a] < got[b] - 1:
                            self.assertEqual(got[a], room[a], f"{a} vs {b}")


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class HomographTests(unittest.TestCase):
    """Minimal pairs: consecutive items read one homograph in two readings;
    English gold from WHD, homograph locatable."""

    def test_each_pair_is_one_word_in_two_readings(self):
        for lang in FAMILY_LANGS["homograph"]:
            items = _provenance("homograph", "clean", lang)["items"]
            with self.subTest(lang=lang):
                self.assertEqual(len(items), family_n("homograph", lang))
                self.assertEqual(len(items) % 2, 0)
            for k, (a, b) in enumerate(zip(items[::2], items[1::2]), 1):
                with self.subTest(lang=lang, pair=k):
                    pid = f"homograph_{lang}_p{k:04d}"
                    self.assertEqual(a["homograph"], b["homograph"])
                    if "pair_dissolved" in a:   # a relabelled member asks for its partner's reading
                        self.assertEqual((a["pair_dissolved"], b["pair_dissolved"]), (pid, pid))
                        self.assertNotIn("pair_id", b)
                        self.assertEqual(a["wordid"], b["wordid"])
                        self.assertTrue("relabel" in a or "relabel" in b)
                        continue
                    self.assertEqual(a["pair_id"], pid)
                    self.assertEqual(b["pair_id"], a["pair_id"])
                    self.assertNotEqual(a["wordid"], b["wordid"])
                    if lang == "en":        # the sorted-first sense comes first
                        self.assertLess(a["wordid"], b["wordid"])

    def test_gold_matches_whd_and_span_points_at_the_homograph(self):
        from utils.whd import SENTENCE_FIXES, pronunciation
        wordids, sentences = read_whd()
        for it in _provenance("homograph", "clean", "en")["items"]:
            with self.subTest(uttid=it["uttid"]):
                whd = wordids[it["wordid"]]
                self.assertEqual(whd["homograph"], it["homograph"])
                self.assertEqual(it["pron_whd"], pronunciation(it["wordid"], whd["pronunciation"]))
                fix = SENTENCE_FIXES.get(it["whd_sentence_id"])
                self.assertEqual(it["pos"], fix[1] if fix else whd["label"])
                self.assertEqual(it["category"], it["homograph"])
                self.assertTrue(it["pron_arpabet"])
                lo, hi = it["span"]
                self.assertEqual(it["text"][lo:hi].lower(), it["homograph"].lower())
                split = it["whd_sentence_id"].split("/", 1)[0]
                self.assertEqual(split, it["whd_split"])
                asked = it["relabel"]["from"] if fix else it["wordid"]   # the reading WHD files it under
                rows = sentences[(split, it["homograph"], asked)]
                self.assertIn(it["text"], [" ".join(r["sentence"].split())
                                           for r in rows])

    def test_relabel_and_drop_follow_the_whd_corrections(self):
        """A relabelled sentence takes the corrected reading and dissolves its pair when both members then ask for
        one reading; a dropped sentence keeps its slot and pair id, marked `excluded`."""
        from scripts.prep.build_eval_sets import relabel_homograph_items
        from utils.whd import SENTENCE_DROPS
        wordids, _ = read_whd()
        items = [{"uttid": "a", "pair_id": "p1", "wordid": "transport_nou", "pos": "noun",
                  "whd_sentence_id": "eval/transport.tsv:0"},
                 {"uttid": "b", "pair_id": "p1", "wordid": "transport_vrb", "pos": "verb",
                  "whd_sentence_id": "train/transport.tsv:31"},
                 {"uttid": "c", "pair_id": "p2", "wordid": "buffet_nou", "pos": "noun",
                  "whd_sentence_id": "eval/buffet.tsv:0"},
                 {"uttid": "d", "pair_id": "p2", "wordid": "buffet_vrb", "pos": "strike / last name",
                  "whd_sentence_id": "train/buffet.tsv:30"}]
        a, b, c, d = relabel_homograph_items(items, wordids)
        self.assertEqual((b["wordid"], b["pos"], b["pron_ipa"]), ("transport_nou", "noun", "ˈtɹænsˌpɔːɹt"))
        self.assertEqual(b["relabel"]["from"], "transport_vrb")
        self.assertEqual((a.get("pair_id"), a["pair_dissolved"], b["pair_dissolved"]), (None, "p1", "p1"))
        self.assertEqual(d["excluded"], SENTENCE_DROPS["train/buffet.tsv:30"])
        self.assertEqual((c["pair_id"], d["pair_id"], d["wordid"]), ("p2", "p2", "buffet_vrb"))
        self.assertNotIn("excluded", c)

    def test_built_set_carries_every_correction(self):
        from utils.whd import SENTENCE_DROPS, SENTENCE_FIXES
        prov = _provenance("homograph", "clean", "en")
        items = prov["items"]
        # an excluded item is a sentence that cannot test its reading (SENTENCE_DROPS) or, since 2026-12-13, an
        # item of a word the grader does not hear reliably (the word gate; a dropped sentence keeps its own reason)
        from scripts.prep.suite_family_items import homograph_word_gate
        gate = homograph_word_gate()
        excluded = {it["whd_sentence_id"]: it["excluded"] for it in items if "excluded" in it}
        self.assertEqual({k: v for k, v in excluded.items() if k in SENTENCE_DROPS}, SENTENCE_DROPS)
        gated = {it["whd_sentence_id"]: gate[it["homograph"]] for it in items
                 if it["homograph"] in gate and it["whd_sentence_id"] not in SENTENCE_DROPS}
        self.assertEqual({k: v for k, v in excluded.items() if k not in SENTENCE_DROPS}, gated)
        self.assertEqual(prov["text_source"].get("word_gate", {}).get("words_not_graded", []),
                         sorted({it["homograph"] for it in items} & set(gate)))
        self.assertEqual({it["whd_sentence_id"] for it in items if "relabel" in it}, set(SENTENCE_FIXES))
        self.assertEqual(prov["text_source"]["corrections"]["excluded"], SENTENCE_DROPS)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class NamesTests(unittest.TestCase):
    """Names spread over many origins, each inside an authored English carrier."""

    def test_origin_coverage_and_type_mix(self):
        items = _provenance("names", "clean", "en")["items"]
        self.assertGreaterEqual(len({it["origin"] for it in items}), 30)
        types = collections.Counter(it["name_type"] for it in items)
        self.assertEqual(types, {"person": 1125, "place": 375})
        self.assertEqual([it["name_type"] for it in items[3::4]], ["place"] * 375)

    def test_carrier_reconstructs_the_text_with_the_name_mid_sentence(self):
        from utils.name_carriers import check_carrier
        for it in _provenance("names", "clean", "en")["items"]:
            with self.subTest(uttid=it["uttid"]):
                self.assertEqual(it["carrier"].replace("{}", it["name"]), it["text"])
                self.assertEqual(check_carrier(it["carrier"], it["name_type"]), [])
                lo, hi = it["span"]
                self.assertGreater(lo, 0)
                self.assertEqual(it["text"][lo:hi], it["name"])
                self.assertEqual(it["category"], it["name_type"])
                for k in ("source_id", "ipa", "name_native", "origin_kind"):
                    self.assertIn(k, it)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class VbsentTests(unittest.TestCase):
    """In-The-Wild (YODAS3) sentences: the speaker reference is the prompt speaker's
    own reading of the target text, same video, distinct segment."""

    def test_vbsent_reference_is_the_target_segment_of_the_prompt_video(self):
        for lang in FAMILY_LANGS["vbsent"]:
            for it in _provenance("vbsent", "clean", lang)["items"]:
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    self.assertEqual(it["prompt_vid"], it["target_vid"])
                    self.assertNotEqual(it["prompt_seg"], it["target_seg"])
                    self.assertEqual(it["spk_ref_source"]["path"],
                                     f"data/in-the-wild/{lang}/target_wav/{it['source_uttid']}.wav")
                    self.assertEqual(it["category"], it["speaker"])

    def test_spk_ref_scp_resolves_for_every_condition(self):
        for lang in FAMILY_LANGS["vbsent"]:
            for cond in family_refs("vbsent"):
                d = _dir("vbsent", cond, lang)
                rows = read_pairs(os.path.join(d, "spk_ref_wav.scp"))
                prov = {it["uttid"]: it for it in _provenance("vbsent", cond, lang)["items"]}
                with self.subTest(lang=lang, cond=cond):
                    self.assertEqual([u for u, _ in rows],
                                     [u for u, _ in read_pairs(os.path.join(d, "text"))])
                    for uid, path in rows:
                        self.assertTrue(os.path.isfile(os.path.join(REPO, path)), path)
                        src = prov[uid].get("prompt_source_uttid", uid)
                        self.assertTrue(path.endswith(f"/spk_ref/{src}.wav"), path)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class EmotionxTests(unittest.TestCase):
    """ESD acted emotion: balanced, alternating, never the prompt's own sentence."""

    def test_emotionx_is_balanced_and_never_reuses_the_prompt_sentence(self):
        for lang in FAMILY_LANGS["emotionx"]:
            items = _provenance("emotionx", "clean", lang)["items"]
            with self.subTest(lang=lang):
                self.assertEqual(collections.Counter(it["emotion"] for it in items),
                                 {e: family_n("emotionx", lang) // 3 for e in EMOTIONS})
                self.assertEqual([it["emotion"] for it in items[:3]], list(EMOTIONS))
                for it in items:
                    self.assertNotEqual(it["text"], it["prompt_text"], it["uttid"])


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class EmotionTests(unittest.TestCase):
    """CV3's emotion grid, intact, with its prompts imported into the repo."""

    def test_twenty_five_items_per_emotion_and_level(self):
        for lang in FAMILY_LANGS["emotion"]:
            for cond in family_refs("emotion"):
                items = _provenance("emotion", cond, lang)["items"]
                with self.subTest(lang=lang, cond=cond):
                    got = collections.Counter((it["emotion"], it["level"])
                                              for it in items)
                    self.assertEqual(got, {(e, lv): 25 for e in EMOTIONS
                                           for lv in EMOTION_LEVELS})
                    for it in items:
                        self.assertEqual(it["category"],
                                         f"{it['emotion']}·{it['level']}")
                        self.assertTrue(it["cv3_uttid"].startswith(
                            f"{it['emotion']}_{it['level']}_uttid_"))

    def test_clean_prompts_are_copies_of_the_cv3_recordings(self):
        for lang in FAMILY_LANGS["emotion"]:
            for it in _provenance("emotion", "clean", lang)["items"]:
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    dst = os.path.join(REPO, it["prompt_wav"])
                    self.assertFalse(os.path.islink(dst))
                    self.assertEqual(it["prompt_wav"], it["clean_source_wav"])
                    if it["realization"]["copied_verbatim"]:
                        self.assertEqual(_sha(dst), _sha(expand(it["cv3_source_wav"])))


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class DialogueTests(unittest.TestCase):
    """Real dialogue windows (MELD, MultiDialog): balanced golds, the turns right
    before the target as context, a neutral voice prompt of the target speaker;
    `multidialogroll`, the same windows with every usable turn a target; and
    `cottts`, which has no turn rows and is checked on its own terms."""

    #: Families built from labelled turn rows (`POOL_FOR` gives conv / utt /
    #: speaker / label per turn); `cottts` releases one history clip per case.
    TURN_FAMILIES = tuple(f for f in DIALOGUE_FAMILIES if f != "cottts")

    @staticmethod
    def _rows(fam):
        return {r["id"]: r for r in POOL_FOR[fam]("en")}

    def test_balanced_golds_one_item_per_dialogue(self):
        for fam in ("dialogue", "multidialog"):     # the rolling family is unbalanced
            rows = self._rows(fam)
            per = family_n(fam, "en") // len(DIALOGUE_EMOTIONS)
            for cond in family_refs(fam):
                items = _provenance(fam, cond, "en")["items"]
                with self.subTest(family=fam, cond=cond):
                    self.assertEqual(collections.Counter(it["emotion"] for it in items),
                                     {e: per for e in DIALOGUE_EMOTIONS})
                    convs = [rows[it["source_uttid"]]["conv"] for it in items]
                    self.assertEqual(len(set(convs)), len(convs))

    def test_context_is_the_turns_right_before_the_target(self):
        for fam in self.TURN_FAMILIES:
            rows = self._rows(fam)
            for it in _provenance(fam, "clean", "en")["items"]:
                with self.subTest(family=fam, uttid=it["uttid"]):
                    t, ctx = rows[it["source_uttid"]], it["context"]
                    self.assertTrue(t["target_ok"])
                    self.assertEqual(t["label"], it["emotion"])
                    got = [rows[c["source_id"]] for c in ctx]
                    self.assertEqual([(r["conv"], r["utt"]) for r in got],
                                     [(t["conv"], u) for u in range(t["utt"] - len(ctx),
                                                                    t["utt"])])
                    self.assertEqual(len(ctx), min(3, t["utt"]))
                    self.assertNotEqual(ctx[-1]["name"], it["source_speaker"])
                    carry = got[-1]["label"] == it["emotion"]
                    self.assertEqual(it["level"], "carry" if carry else "shift")
                    order = []
                    for name in [c["name"] for c in ctx] + [it["source_speaker"]]:
                        if name not in order:
                            order.append(name)
                    self.assertEqual(it["target_speaker"], order.index(it["source_speaker"]))
                    self.assertEqual([c["speaker"] for c in ctx],
                                     [order.index(c["name"]) for c in ctx])

    def test_prompt_is_a_neutral_turn_of_the_target_speaker_elsewhere(self):
        for fam in self.TURN_FAMILIES:
            rows = self._rows(fam)
            for it in _provenance(fam, "clean", "en")["items"]:
                with self.subTest(family=fam, uttid=it["uttid"]):
                    p, t = rows[it["prompt_source_id"]], rows[it["source_uttid"]]
                    self.assertEqual(p["speaker"], t["speaker"])
                    self.assertEqual(p["label"], "neutral")
                    self.assertNotEqual(p["conv"], t["conv"])

    def test_dialogue_index_is_shared_by_every_refcond(self):
        for fam in DIALOGUE_FAMILIES:
            def raw(cond):
                with open(os.path.join(_dir(fam, cond, "en"), "dialogue.jsonl"), "rb") as f:
                    return f.read()
            base = raw("clean")
            for cond in family_refs(fam):
                with self.subTest(family=fam, cond=cond):
                    self.assertEqual(raw(cond), base)
            for line in base.decode("utf-8").splitlines():
                for c in json.loads(line)["context"]:
                    self.assertTrue(c["wav"].startswith(f"data/{fam}_clean/en/dialogue/"),
                                    c["wav"])

    def test_rolling_set_is_the_base_targets_plus_their_context_turns(self):
        base = _provenance("multidialog", "clean", "en")["items"]
        roll = {it["source_uttid"]: it for it in
                _provenance("multidialogroll", "clean", "en")["items"]}
        allowed = set()
        for it in base:
            with self.subTest(uttid=it["uttid"]):
                r = roll.get(it["source_uttid"])
                self.assertIsNotNone(r, "a base target is missing")
                self.assertEqual(r["prompt_source_id"], it["prompt_source_id"])
                self.assertEqual([c["source_id"] for c in r["mismatch_context"] or []],
                                 [c["source_id"] for c in it["mismatch_context"] or []])
            allowed |= {it["source_uttid"]} | {c["source_id"] for c in it["context"]}
        self.assertLessEqual(set(roll), allowed)
        self.assertEqual(len(roll), family_n("multidialogroll", "en"))

    def test_confirmation_set_uses_no_turn_of_the_exploratory_split(self):
        # `dialogueroll` confirms what was designed on `dialogue` (MELD test): no
        # target, context, control or prompt turn may come from the test split.
        items = _provenance("dialogueroll", "clean", "en")["items"]
        self.assertEqual(len(items), family_n("dialogueroll", "en"))
        for it in items:
            ids = ([it["source_uttid"], it["prompt_source_id"]]
                   + [c["source_id"] for c in it["context"] + (it["mismatch_context"] or [])])
            with self.subTest(uttid=it["uttid"]):
                self.assertTrue(all(i.split("/")[0] in MELD_ROLL_SPLITS for i in ids), ids)

    def test_cottts_items_are_whole_cases_with_a_tail_previous_turn(self):
        # every case once, its history as the single context turn of the other
        # side, another case's history as the control, the previous turn a tail
        # of the history no longer than COTTTS_PREV_S
        rows = self._rows("cottts")
        d = _dir("cottts", "clean", "en")
        items = _provenance("cottts", "clean", "en")["items"]
        self.assertEqual(len(items), family_n("cottts", "en"))
        self.assertEqual(len({it["source_uttid"] for it in items}), len(items))
        prev = dict(read_pairs(os.path.join(d, "previous_turn.scp")))
        for it in items:
            with self.subTest(uttid=it["uttid"]):
                r = rows[it["source_uttid"]]
                self.assertEqual(it["text"], r["text"])
                self.assertEqual([c["speaker"] for c in it["context"]], [0])
                self.assertEqual(it["target_speaker"], 1)
                self.assertEqual(it["context"][0]["text"], r["history_text"])
                self.assertNotEqual(it["mismatch_context"][0]["source_id"], it["source_uttid"])
                hist = sf.info(r["history"]).duration
                tail = sf.info(os.path.join(REPO, prev[it["uttid"]])).duration
                self.assertLessEqual(tail, min(COTTTS_PREV_S, hist) + 0.01)
                self.assertGreater(tail, 0.0)


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class NonverbalTests(unittest.TestCase):
    """Real NV clips: one NVMOS tag per text where the event is, the per-tag
    counts, one item per speaker and tag, a same-speaker prompt."""

    BRACKETS = re.compile(r"\[[^\[\]]+\]")

    def _items(self, lang):
        return _provenance("nonverbal", "clean", lang)["items"]

    def test_each_text_carries_exactly_its_tag_at_its_position(self):
        for lang in FAMILY_LANGS["nonverbal"]:
            for it in self._items(lang):
                tag = f"[{it['nv_tag']}]"
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    self.assertEqual(self.BRACKETS.findall(it["text"]), [tag])
                    self.assertEqual(it["category"], f"{it['nv_tag']}·{it['nv_position']}")
                    if it["nv_position"] == "initial":
                        self.assertTrue(it["text"].startswith(tag))
                    elif it["nv_position"] == "final":
                        self.assertTrue(it["text"].endswith(tag))
                    else:
                        self.assertFalse(it["text"].startswith(tag)
                                         or it["text"].endswith(tag))

    def test_tag_counts_and_one_item_per_speaker_and_tag(self):
        for lang in FAMILY_LANGS["nonverbal"]:
            items = self._items(lang)
            with self.subTest(lang=lang):
                self.assertEqual(collections.Counter(it["nv_tag"] for it in items),
                                 NONVERBAL_N[lang])
                pairs = [(it["nv_tag"], it["speaker"]) for it in items]
                self.assertEqual(len(set(pairs)), len(pairs))

    def test_laughs_rest_on_the_silver_rule_and_the_rest_on_a_judge(self):
        for lang in FAMILY_LANGS["nonverbal"]:
            for it in self._items(lang):
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    if it["nv_tag"] == "laugh":
                        self.assertEqual(it["nv_verified"], "silver")
                    else:
                        self.assertIn(it["nv_verified"], ("listened", "model"))
                    if it["nv_verified"] == "model":
                        self.assertGreaterEqual(it["nv_omni_p_yes"], 0.5)

    def test_targets_are_the_real_clips_and_the_event_lies_inside(self):
        for lang in FAMILY_LANGS["nonverbal"]:
            d = _dir("nonverbal", "clean", lang)
            ids = [u for u, _ in read_pairs(os.path.join(d, "text"))]
            self.assertEqual([u for u, _ in read_pairs(os.path.join(d, "target_wav.scp"))],
                             ids)
            for it in self._items(lang):
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    self.assertLessEqual(it["target_duration_s"], 9.05)
                    self.assertLessEqual(0.0, it["nv_start"])
                    self.assertLess(it["nv_start"], it["nv_end"])
                    self.assertLessEqual(it["nv_end"], it["target_duration_s"] + 0.01)

    def test_prompts_are_the_same_speaker_from_a_listed_source(self):
        for lang in FAMILY_LANGS["nonverbal"]:
            for it in self._items(lang):
                with self.subTest(lang=lang, uttid=it["uttid"]):
                    self.assertGreaterEqual(it["prompt_spk_cos"], 0.60)
                    self.assertIn(it["nv_source"], NONVERBAL_SOURCES)
                    self.assertTrue(it["nv_license"])


@unittest.skipUnless(os.path.isdir(os.path.join(REPO, "data", "nsw_clean")), "generated condition-cross sets not built")
class CoresetPanelTests(unittest.TestCase):
    """A committed coreset panel (data/<task>_mini, data/<task>_delta) symlinks its prompts
    into the source task's waveform/; a renamed source task leaves every link dangling
    and the panel's speaker similarity scores nothing."""

    def test_every_panel_prompt_resolves(self):
        panels = [name for name in sorted(os.listdir(os.path.join(REPO, "data")))
                  if os.path.isfile(os.path.join(REPO, "data", name, "panel.json"))]
        self.assertTrue(panels)
        for name in panels:
            root = os.path.join(REPO, "data", name)
            for lang in sorted(os.listdir(root)):
                scp = os.path.join(root, lang, "prompt_wav.scp")
                if not os.path.isfile(scp):
                    continue
                with self.subTest(panel=name, lang=lang):
                    missing = [u for u, path in read_pairs(scp)
                               if not os.path.exists(os.path.join(REPO, path))]
                    self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
