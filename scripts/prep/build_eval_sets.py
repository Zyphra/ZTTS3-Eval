#!/usr/bin/env python3
"""Build the `<text family> x <reference condition>` eval sets under `data/`.

One set is one directory per language holding the four files every generation
and scoring script in this repo already consumes, plus provenance:

    data/<textfamily>_<refcond>/<lang>/
        prompt_text      <uttid> <transcript of the prompt recording>
        prompt_wav.scp   <uttid> <repo-relative prompt wav>   (-> waveform/)
        text             <uttid> <target text to synthesize>
        waveform/        the prompt wavs the model is conditioned on
        ref_wav.scp      <uttid> <repo-relative CLEAN original wav>  (degraded sets)
        spk_ref_wav.scp  <uttid> <same speaker, another recording>   (`vbsent`)
        provenance.json  how the set was derived, per item

Two axes, each family on the part of the cross that measures something:

  * READING families are built `clean` only (the reference condition moves
    reading metrics only within noise): `nsw` (numbers and written forms in nine
    languages, twelve classes, authored carriers), `entity` (alphanumeric spans
    in carrier sentences; the instrument-validation set), `entityx` (`entity` at
    1,500 items per category, every item its own authored carrier sentence),
    `norm` (EngConf sentences with ambiguous semiotic tokens), `normcase`
    (reported reading failures kept as regression cases), `homograph` (minimal
    pairs: one word in two readings), `names` (person and place names of many
    origins in authored English carriers), `longform` (passages of ~16-25 s of
    speech, scaled per language by FLEURS-R char rate), `oration` (40
    whole-sentence windows of ~4-6 min inside one speech), `joyo` (the Joyo
    Kanji Yomi Benchmark), `emotion` (CV3-Eval's emotion-congruent texts with
    emotional prompts), `nonverbal`, and the archived dialogue families
    (`dialogue`, `multidialog` and their analysis samples);
  * PROMPT-ROBUSTNESS families are built for every REFERENCE CONDITION -- what
    the model hears: `clean`, `tel` (G.711), `gsm` (GSM 06.10), `short` (first
    3 s), `room` (a measured room response plus that room's noise), `xling` (a
    clean prompt in another language, `XLING_PARTNER`): `vbsent` (In-The-Wild
    (YODAS3) sentences; the speaker reference is the prompt speaker's own reading
    of the target text, same video, a distinct segment) and `emotionx` (ESD acted
    angry / happy / sad prompts).
  * ITEM-BANK families (`BANK_FAMILIES`) take their items from the banks of
    `scripts/prep/suite_family_items.py` and write their own provenance (the
    item fields their scorers read; uttids `uttid_<N>`): `irregular` (English
    G2P exception words with a rule-regularized foil reading), `pseudoword`
    (regular controls and nonce words unseen in the `corpus_10pct` corpus),
    `phoneseq` (common / mid / rare consonant clusters), `repetition` (exact
    counts N=2..5, near-loop clauses, shared-prefix lists), `lengthsweep`
    (single-request passages of ~3-100 s in nine languages, cut from the
    `LENGTHSWEEP_PROSE` sets), `lengthsweep_hard` (2-8 min windows of one
    speech or lecture, each read as printed and with a refrain, one prompt per window;
    scripts/prep/families/lengthsweep_hard.py), `punctprosody` (minimal pairs
    that differ only in punctuation, one prompt per pair) -- all `clean`,
    FLEURS-R prompts -- and
    `stylechan`, built for its own conditions (`FAMILY_REFS`): `clean` /
    `whisper` / `shout` are one EARS speaker's regular / whispered / loud reading
    of the same passage, `room` / `tel` the `clean` prompt through
    utils/channels.py; all five read the same target lines.

Families with their own prompts (`IMPORTED_PROMPTS`) copy them into
`data/<family>_clean/<lang>/waveform/`, so no set depends on another
repository at read time; the rest draw from the FLEURS-R pool
(`data/clean/<lang>`). The uttid of an item is fixed by (family, lang,
seed) alone, so the same uttid names the same (reference speaker, target text)
in every degrading condition of a family, and the same target text under
`xling`. That is what makes a refcond comparison a paired comparison instead of
two different benchmarks.

Item counts are per family (`family_n`): 120 by default; see `FAMILY_N`.

Degraded sets carry `ref_wav.scp` pointing at the clean original, so speaker
similarity can be scored both against the degraded prompt the model actually
heard and against the clean recording the voice really is.

Corpora outside the repo are read from env-overridable paths: `ESD_META` and
`ESD_AUDIO` (ESD, `emotionx`), `EARS_ROOT` (EARS, `stylechan`).

Usage:
    python scripts/prep/build_eval_sets.py --all
    python scripts/prep/build_eval_sets.py --all --text homograph --overwrite
    python scripts/prep/build_eval_sets.py --text vbsent --ref room --lang en
    python scripts/prep/build_eval_sets.py --all --text stylechan --overwrite
    python scripts/prep/build_eval_sets.py --all --verify-only
"""
import argparse
import collections
import csv
import functools
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.prep.families.lengthsweep_hard import FAMILY_N as LENGTHSWEEP_HARD_N  # noqa: E402
from scripts.prep.families.lengthsweep_hard import items_lengthsweep_hard  # noqa: E402
from scripts.prep.families.duet import FAMILY_N as DUET_N, items_duet  # noqa: E402
from scripts.prep.families.instruct import FAMILY_N as INSTRUCT_N, items_instruct, items_instruct_v2  # noqa: E402
from scripts.prep.families.pauses import FAMILY_N as PAUSES_N, items_pauses  # noqa: E402
from scripts.prep.families.stream import FAMILY_N as STREAM_N, items_stream  # noqa: E402
from scripts.prep.families.norm_tail import FAMILY_N as NORM_TAIL_N, texts_norm_tail  # noqa: E402
from scripts.prep.families.nsw_ladders import FAMILY_N as NSW_LADDERS_N  # noqa: E402
from scripts.prep.families.nsw_ladders import (                    # noqa: E402
    texts_nsw_magnitude, texts_nsw_money, texts_nsw_units)
from scripts.prep.suite_family_items import (                     # noqa: E402
    LENGTHSWEEP_BUCKETS_S, LENGTHSWEEP_CHAR_RATE, LENGTHSWEEP_LANGS, LENGTHSWEEP_PER_BUCKET,
    PHONESEQ_BANK, PUNCT_PAIRS, STYLECHAN_TARGETS, make_irregular_hard_items, make_irregular_items,
    make_lengthsweep_passages, make_phoneseq_items, make_pseudoword_items,
    make_punctprosody_items, make_repetition_hard_items, make_repetition_items,
    homograph_word_gate, make_nonce_v2_items, names_pron, names_readings, nonce_v2_rows)
from utils.atomic import write_json_atomic                         # noqa: E402
from utils.channels import apply_gsm, apply_room, apply_telephony  # noqa: E402
from utils.channels import ffmpeg_version                          # noqa: E402
from utils.entity_carriers import draw_entity, load_carriers      # noqa: E402
from utils.entity_items import CARRIERS, CATEGORIES, make_items    # noqa: E402
from utils.freq import load_freq_table                             # noqa: E402
from utils.longform_harness import (SENTENCE_FINAL, _CLOSERS,      # noqa: E402,F401
                                    split_sentences)
from utils.name_carriers import FREEZE_CMD as NAME_CARRIERS_FREEZE  # noqa: E402
from utils.name_carriers import load_carriers as load_name_carriers  # noqa: E402
from utils.per_uid import parse_scp, parse_text                    # noqa: E402
from utils.scp import load_scp_items, load_text                    # noqa: E402
from utils.whd import PRON_FIXES, SENTENCE_DROPS, SENTENCE_FIXES, pronunciation    # noqa: E402

BUILDER = "scripts/prep/build_eval_sets.py"
BUILDER_VERSION = "eval-sets-v1"

N_DEFAULT = 120
SEED_DEFAULT = 0
SR = 16000

TEXT_FAMILIES = ("vbsent", "emotionx", "nsw", "entity", "entityx", "norm",
                 "normcase", "longform",
                 "oration", "names", "homograph", "emotion", "dialogue", "multidialog",
                 "multidialogroll", "dialogueroll", "cottts", "nonverbal", "joyo",
                 "irregular", "pseudoword", "phoneseq", "repetition", "lengthsweep",
                 "punctprosody", "stylechan", "nsw_hard", "repetition_hard", "norm_hard",
                 "homograph_hard", "irregular_hard", "norm_tail", "nsw_units", "nsw_magnitude",
                 "nsw_money", "pseudoword_v2", "lengthsweep_hard", "stream", "pauses", "duet", "instruct", "instruct_v2")
REF_CONDS = ("clean", "tel", "gsm", "short", "room", "xling")
#: Conditions that degrade the clean prompt: their sets carry `ref_wav.scp`
#: (the clean original). `xling` swaps the prompt for a clean one in another
#: language, so it has no degraded copy.
DEGRADING = ("tel", "gsm", "short", "room")
#: The prompt-robustness families, built for every condition; every other
#: family reads text and is built `clean` only (the condition moves reading
#: metrics only within noise).
ROBUST_FAMILIES = ("vbsent", "emotionx")
#: Families whose items come from scripts/prep/suite_family_items.py and whose
#: sets `build_bank_set` writes.
BANK_FAMILIES = ("irregular", "pseudoword", "phoneseq", "repetition", "lengthsweep",
                 "punctprosody", "stylechan", "repetition_hard", "irregular_hard", "pseudoword_v2",
                 "lengthsweep_hard", "stream", "pauses", "duet", "instruct", "instruct_v2")
#: Prompt conditions of `stylechan` beyond REF_CONDS: the same speaker reading the
#: same passage whispered / loud. Like `xling` they swap the prompt recording, so
#: their prompt transcripts differ from the `clean` set's.
STYLE_CONDS = ("whisper", "shout")
#: Families built for their own list of conditions (else `family_refs`' rule).
FAMILY_REFS = {"stylechan": ("clean", "whisper", "shout", "room", "tel")}
#: `xling`: target language -> the language of the prompt it gets.
XLING_PARTNER = {"en": "zh", "zh": "en", "de": "en", "es": "en", "fr": "en",
                 "it": "en", "ja": "en", "ko": "en", "ru": "en"}
#: Which languages each family has real material for.
FAMILY_LANGS = {"vbsent": ("en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru"),
                "emotionx": ("en", "zh"),
                "nsw": ("en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru"),
                "entity": ("en",), "entityx": ("en",),
                "norm": ("en",), "normcase": ("en",),
                "longform": ("en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru"),
                "oration": ("en", "zh", "de", "es", "fr", "it", "ja", "ru"),
                "names": ("en",), "homograph": ("en", "zh", "ja"),
                "emotion": ("en", "zh"), "dialogue": ("en",), "multidialog": ("en",),
                "multidialogroll": ("en",), "dialogueroll": ("en",), "cottts": ("en",),
                "nonverbal": ("en", "zh"), "joyo": ("ja",),
                "irregular": ("en",), "pseudoword": ("en",), "phoneseq": ("en",),
                "repetition": ("en",), "repetition_hard": ("en",), "nsw_hard": ("en",),
                "norm_hard": ("en",), "homograph_hard": ("en",), "irregular_hard": ("en",),
                "norm_tail": ("en",), "nsw_units": ("en",), "nsw_magnitude": ("en",),
                "nsw_money": ("en",), "pseudoword_v2": ("en",), "lengthsweep_hard": ("en",),
                "stream": ("en",), "pauses": ("en",), "duet": ("en",), "instruct": ("en",), "instruct_v2": ("en",),
                "lengthsweep": LENGTHSWEEP_LANGS,
                "punctprosody": ("en",), "stylechan": ("en",)}
#: Items per set where the source fixes the count; every other family is
#: `N_DEFAULT`.
#: The dialogue families are the largest their corpus gives under the
#: one-item-per-dialogue fill: MELD 56 per gold emotion (angry runs out at 57),
#: MultiDialog's held-out splits 55 (angry runs out at 56).
FAMILY_N = {"oration": 40, "emotion": 150, "dialogue": 224, "multidialog": 220,
            # `multidialog`'s 220 targets + the 365 context turns that qualify as targets
            "multidialogroll": 585,
            # a sample of MELD dev + train's ~4,800 usable turns, sized for 2-point
            # context gains in scripts/analysis/confirm_tone_following.py
            "dialogueroll": 2000,
            # every case of the CoT-TTS English evaluation split
            "cottts": 400, "joyo": 13095,
            # 500 ESD prompts per emotion (angry, happy, sad)
            "emotionx": 1500,
            # 1,125 persons + 375 places, each in an authored carrier
            "names": 1500,
            # 12 classes x 125 (utils/nsw_items.CLASSES)
            "nsw": 1500,
            # utils/nsw_items.HARD_PER_CLASS
            "nsw_hard": 600,
            # every WHD sense pair texts_homograph_hard finds eligible at its 0.20 hardness floor (177)
            "homograph_hard": 354}
#: Families kept in their own modules (scripts/prep/families/).
FAMILY_N.update(NORM_TAIL_N)
FAMILY_N.update(NSW_LADDERS_N)
FAMILY_N.update(LENGTHSWEEP_HARD_N)
FAMILY_N.update(STREAM_N)
FAMILY_N.update(PAUSES_N)
FAMILY_N.update(DUET_N)
FAMILY_N.update(INSTRUCT_N)
#: The item-bank families: their banks fix the counts.
PSEUDOWORD_PER_ARM = 120
STYLECHAN_SPEAKERS = 100
FAMILY_N.update({"irregular": len(make_irregular_items()),
                 "pseudoword": 2 * PSEUDOWORD_PER_ARM,
                 # the rebuilt set (2026-12-13): the checked invented words and regular control sentences
                 "pseudoword_v2": sum(map(len, nonce_v2_rows())),
                 "phoneseq": len(PHONESEQ_BANK),
                 "repetition": len(make_repetition_items()),
                 "repetition_hard": len(make_repetition_hard_items()),
                 "irregular_hard": len(make_irregular_hard_items()),
                 "lengthsweep": len(LENGTHSWEEP_BUCKETS_S) * LENGTHSWEEP_PER_BUCKET,
                 "punctprosody": 2 * len(PUNCT_PAIRS),
                 "stylechan": STYLECHAN_SPEAKERS})
#: `vbsent`: items per language, capped by the In-The-Wild pool (`family_n`).
VBSENT_N = 500
#: The In-The-Wild (YODAS3) set `vbsent` draws from, and its selection manifest.
ITW_SET = "data/in-the-wild"
ITW_MANIFEST = "data/in-the-wild/_selection/manifest.tsv"
#: ESD (Emotional Speech Dataset) as unpacked in the VoxBox store; research use only.
ESD_META = os.environ.get("ESD_META", "")
ESD_AUDIO = os.environ.get("ESD_AUDIO", "")
ESD_EMOTIONS = {"ANGRY": "angry", "HAPPY": "happy", "SAD": "sad"}
ESD_LICENSE = "ESD (Zhou et al. 2021): non-commercial research use only, not redistributed"
#: `entityx`: the authored carriers, one per item (utils/entity_carriers.py).
ENTITYX_CARRIERS = "assets/entity/entityx_carriers.jsonl"
ENTITYX_PER_CATEGORY = 1500
FAMILY_N["entityx"] = ENTITYX_PER_CATEGORY * len(CATEGORIES)

#: The FLEURS-R prompt pool every family draws from unless it brings its own.
PROMPT_SET = "data/clean"
#: Families whose prompts come from outside the repo. The clean set imports
#: them into its `waveform/`, and that copy is the clean original every
#: degraded refcond of the family is derived from and points `ref_wav.scp` at.
IMPORTED_PROMPTS = ("vbsent", "emotionx", "emotion", "dialogue", "multidialog",
                    "multidialogroll", "dialogueroll", "cottts", "nonverbal")

NORM_SRC = "vendor/nemo_tn/EngConf.txt"
#: Hand audit of the EngConf readings of the 120 `norm` sentences.
NORM_AUDIT = "assets/norm/engconf_audit.json"
NORM_MIN_CHARS, NORM_MAX_CHARS = 30, 300

LONGFORM_CONTROLS = "data/longform51_controls"
LONGFORM_MLS = "data/longform51_mls"
LONGFORM_MLS_PARQUET = "data/longform51_mls/_src/data/dev-00000-of-00001.parquet"
#: FLEURS-R speech-only median char/s (len(prompt_text) / trimmed duration,
#: scripts/prosody/speaking_rate_dist.py; explorer/snapshot/speaking_rate.json panel
#: `clean|<lang>` ref.median). Frozen here so a later snapshot cannot move items.
CHAR_RATE = {"en": 15.90, "zh": 5.19, "de": 17.67, "es": 16.69, "fr": 18.82,
             "it": 17.18, "ja": 6.03, "ko": 7.20, "ru": 15.31}
#: English reference windows; every other language gets the same speaking time.
ENGLISH_WINDOWS = {"longform": (250, 400), "oration": (3800, 5400)}
#: What joins two sentences of one item; scripts without word spaces join bare.
UNIT_SEP = {"zh": "", "ja": ""}
#: What may trail a sentence-final mark at the end of a unit or item: the
#: splitter's `_CLOSERS` plus German and French guillemets. `_CLOSERS` itself
#: stays untouched -- HARNESS_VERSION binds it into the audio cache identity.
TERMINAL_CLOSERS = _CLOSERS + "«»"
LONG_TEXTS = "vendor/long_texts"
#: Languages whose longform passages come from `vendor/long_texts/longform/`.
LONGFORM_VENDORED = ("de", "es", "fr", "it", "ja", "ko", "ru")


def char_window(family, lang):
    """`(min, max)` characters of a `family` item in `lang`: the English window
    scaled by the language's FLEURS-R char rate, so items last as long as English."""
    lo, hi = ENGLISH_WINDOWS[family]
    k = CHAR_RATE[lang] / CHAR_RATE["en"]
    return round(lo * k), round(hi * k)


WHD_DIR = "vendor/whd/data"
HOMOGRAPH_MIN_CHARS, HOMOGRAPH_MAX_CHARS = 30, 250
#: zh / ja heteronym minimal pairs, staged by scripts/prep/build_hetero_candidates.py
#: (selection rules in its docstring); `FAMILY_N["homograph"]` is set from them
#: next to `texts_homograph_hetero`.
HETERO_SETS = os.environ.get("ZTTS3_HETERO_SETS") or "assets/gop/hetero_sets"
#: Staging a rebuild before it replaces a live set: `ZTTS3_HETERO_SETS` (above) names another folder of staged
#: heteronym sets and `ZTTS3_DATA_OUT` another root for the sets written (prompts are still read from data/).
DATA_OUT = os.environ.get("ZTTS3_DATA_OUT") or os.path.join(REPO, "data")
#: Most pairs a homograph set takes (round-robin over words); ja takes every pair.
HOMOGRAPH_MAX_PAIRS = {"en": 750, "zh": 750}
#: zh pairs are kept only when the scorer's exemplar bank grades both readings.
HOMOGRAPH_EXC_BANK = {"zh": "assets/gop/exc_bank_zh.npz"}

#: Joyo Kanji Yomi Benchmark (sbintuitions, MIT; arXiv 2606.25369), pinned HF
#: dataset revision in `DATASET_REVISION` next to it.
JOYO_DIR = "vendor/joyo_kanji_yomi"
JOYO_SRC = f"{JOYO_DIR}/common_kanji_source.jsonl"

NAMES_INVENTORY = "vendor/names/names_inventory_v1.jsonl"

CV3_ROOT = "~/CV3-Eval"
CV3_EMOTION = "data/emotion_zeroshot"
EMOTIONS = ("angry", "happy", "sad")
EMOTION_LEVELS = ("high", "low")

#: Families built from real conversations (`texts_dialogue`): each carries
#: `dialogue.jsonl` and `target_wav.scp` next to the four set files.
#: `multidialogroll` is `multidialog`'s windows with every usable turn a target;
#: `dialogueroll` a sample of every usable turn of MELD dev + train; `cottts` the
#: CoT-TTS English evaluation split (films, TV, radio dramas).
DIALOGUE_FAMILIES = ("dialogue", "multidialog", "multidialogroll", "dialogueroll", "cottts")
MELD_DIR = "vendor/meld"
MELD_CSV = "vendor/meld/test_sent_emo.csv"
MELD_AUDIO = "vendor/meld/audio/test"
#: MELD splits of `dialogueroll`: disjoint from the test split `dialogue` is built
#: from, so it confirms on conversations the analysis was not designed on.
MELD_ROLL_SPLITS = ("dev", "train")
MELD_LICENSE = ("annotations GPL-3.0 (declare-lab/MELD); audio: Friends excerpts, "
                "research use only, not redistributed")
MELD_EMOTION_MAP = {"anger": "angry", "disgust": "disgusted", "fear": "fearful",
                    "joy": "happy", "neutral": "neutral", "sadness": "sad",
                    "surprise": "surprised"}          # MELD label -> emotion2vec+ label
MULTIDIALOG_DIR = "vendor/multidialog"
MULTIDIALOG_LICENSE = ("dataset card: 'cc' (variant unspecified); loading script: Apache-2.0; "
                       "texts from Amazon Topical-Chat (CDLA-Sharing-1.0). Research use, "
                       "not redistributed")
#: MultiDialog label -> emotion2vec+ label. "Curious to dive deeper" is Topical-Chat's
#: engagement label, not an emotion; it is never a gold and never carries one.
MULTIDIALOG_EMOTION_MAP = {"Angry": "angry", "Disgusted": "disgusted", "Fearful": "fearful",
                           "Happy": "happy", "Neutral": "neutral", "Sad": "sad",
                           "Surprised": "surprised", "Curious to dive deeper": "curious"}
#: The actors whose acted emotion the MultiDialog authors validated (their "gold
#: emotion" subset: above 40% emotion accuracy); only they speak target turns.
MULTIDIALOG_GOLD_ACTORS = ("a", "b", "c", "e", "f", "g", "i", "j", "k")
COTTTS_DIR = "vendor/cottts"
COTTTS_DATASET = "HKUSTAudio/ISCSLP2026-CoT-TTS"
COTTTS_REVISION = "968bbb0e624413702a25fc1c5fd1327ed3b97783"
COTTTS_LICENSE = ("ISCSLP 2026 CoT-TTS Dataset licence v1.0: non-commercial research use "
                  "only; no redistribution; no reconstruction of the source media")
#: Seconds at the end of a CoT-TTS history taken as the item's previous turn: the
#: release has no turn boundaries, and MELD's previous turns run a median ~2.8 s.
COTTTS_PREV_S = 3.0
DIALOGUE_EMOTIONS = ("angry", "happy", "neutral", "sad")   # gold classes, n/4 each
DIALOGUE_LEVELS = ("carry", "shift")
DIALOGUE_FILL_ORDER = ("sad", "angry", "happy", "neutral")  # rarest first
DIALOGUE_MAX_CONTEXT = 3
DIALOGUE_CONTEXT_TURN_S = (0.5, 15.0)
DIALOGUE_CONTEXT_TOTAL_S = 25.0
DIALOGUE_TARGET_S = (1.0, 10.0)
DIALOGUE_PROMPT_S = (2.0, 10.0)
DIALOGUE_MIN_WORDS = 3
DIALOGUE_TEXT_MAP = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                                   "\u2026": "...", "\u2014": "-", "\u2013": "-"})
#: What `ref_wav.scp` calls the clean original of an imported-prompt family.
IMPORTED_PROMPT_ORIGIN = {"vbsent": "In-The-Wild (YODAS3) prompt",
                          "emotionx": "ESD prompt (VoxBox)",
                          "emotion": "CV3-Eval prompt", "dialogue": "MELD prompt",
                          "multidialog": "MultiDialog prompt",
                          "multidialogroll": "MultiDialog prompt",
                          "dialogueroll": "MELD prompt", "cottts": "CoT-TTS reference"}

NONVERBAL_DIR = "vendor/nonverbal"
NONVERBAL_SOURCES = ("hifitts2", "voxblink2", "emilia_en", "emilia_zh", "seamless")
NONVERBAL_TAGS = ("laugh", "cough", "ahem", "sigh", "pant", "inhale", "exhale", "cry")
#: Items per NVMOS tag; the family's count is their sum. Targets en laugh 90 /
#: other 20, zh laugh 60 / other 10; a tag with fewer verified items takes that
#: count when it has at least 5 and is absent from the language otherwise
#: (vendor/nonverbal/provenance.json `listening`: en laugh 88, inhale 13, cry 6;
#: zh laugh 30; zh pant 4 and inhale 1, so dropped).
NONVERBAL_N = {"en": {"laugh": 88, "cough": 20, "ahem": 20, "sigh": 20, "pant": 20,
                      "inhale": 13, "exhale": 20, "cry": 6},
               "zh": {"laugh": 30, "cough": 10, "ahem": 10, "sigh": 10, "exhale": 10,
                      "cry": 10}}
FAMILY_N["nonverbal"] = {lang: sum(q.values()) for lang, q in NONVERBAL_N.items()}

SHORT_SECONDS = 3.0
#: How far back from the 3 s mark `short` may look for a zero crossing. 50 ms is
#: under a phone, so the cut never moves far enough to drop audible content.
SHORT_ZC_WINDOW_S = 0.05

#: Non-silence floor for the verifier: a prompt whose peak is below this is a
#: dead file, not quiet speech.
SILENCE_PEAK = 1e-3


# --------------------------------------------------------------------------
# Small shared helpers
# --------------------------------------------------------------------------
def rel(path):
    """Repo-relative, forward-slash path -- the form every scp file stores."""
    return os.path.relpath(os.path.abspath(path), REPO).replace(os.sep, "/")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand(path):
    """Absolute path of a source given as `~/...` (another checkout) or repo-relative."""
    path = os.path.expanduser(path)
    return path if os.path.isabs(path) else os.path.join(REPO, path)


def family_n(family, lang):
    """Default items per set of `family` in `lang`."""
    if family == "vbsent":
        return min(VBSENT_N, len(yodas3_pool(lang)))
    v = FAMILY_N.get(family, N_DEFAULT)
    return v[lang] if isinstance(v, dict) else v


def family_refs(family):
    """The reference conditions `family` is built for."""
    if family in FAMILY_REFS:
        return FAMILY_REFS[family]
    return REF_CONDS if family in ROBUST_FAMILIES else ("clean",)


def rng_for(*parts):
    """A `random.Random` keyed by the build coordinates.

    Seeding from the joined string rather than from the integer seed alone keeps
    families independent: `sent` and `norm` at seed 0 must not draw the same
    prompt permutation just because they share a counter.
    """
    return random.Random("|".join(str(p) for p in parts))


def natural_key(s):
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s))


def write_lines(path, rows):
    """`<uttid> <value>` file, one record per line, trailing newline."""
    with open(path, "w", encoding="utf-8") as f:
        for uid, val in rows:
            f.write(f"{uid} {val}\n")


def read_pairs(path):
    """`[(uttid, value)]` in file order, splitting on the first space only.

    Unlike `utils.scp.load_scp_items` this never tries to resolve the value as a
    path, which is what `text` and `prompt_text` need: their values are prose.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            uid, _, val = line.partition(" ")
            rows.append((uid, val))
    return rows


# --------------------------------------------------------------------------
# Prompt pool
# --------------------------------------------------------------------------
def prompt_pool(lang):
    """The FLEURS-R prompts for `lang`, in natural uttid order.

    Each entry carries the published target text as well, which is what the
    `sent` control family reuses verbatim.
    """
    base = os.path.join(REPO, PROMPT_SET, lang)
    if not os.path.isdir(base):
        raise SystemExit(f"[build] no prompt pool at {rel(base)}")
    ptext = load_text(os.path.join(base, "prompt_text"))
    target = load_text(os.path.join(base, "text"))
    wavs = dict(load_scp_items(os.path.join(base, "prompt_wav.scp")))
    uids = sorted((u for u in wavs if u in ptext and u in target), key=natural_key)
    pool = []
    for uid in uids:
        wav = wavs[uid]
        if not os.path.exists(wav):
            continue
        pool.append({"source_uttid": uid, "prompt_text": ptext[uid],
                     "source_text": target[uid], "clean_source_wav": rel(wav)})
    if not pool:
        raise SystemExit(f"[build] prompt pool {PROMPT_SET}/{lang} is empty")
    return pool


def _short_prompt_silent(wav_path):
    """True when the `short` cut of this prompt (an absolute path) would be silent.

    Some FLEURS-R recordings open with 3+ s of near-silence; as a `short`
    reference they would condition the model on nothing. The window stops one
    zero-crossing search short of 3 s, so a prompt whose cut is silent is always
    flagged (the converse may over-flag by a hair, which only costs a spare).
    """
    with sf.SoundFile(wav_path) as f:
        x = f.read(int((SHORT_SECONDS - SHORT_ZC_WINDOW_S) * f.samplerate))
    return x.size == 0 or float(np.max(np.abs(x))) < SILENCE_PEAK


def pick_prompts(pool, n, rng):
    """`n` distinct prompts, kept in pool order so the set reads naturally.

    A pick whose `short` cut would be silent is replaced by a random spare that
    is not; a set without such picks is exactly the plain sample.
    """
    if n > len(pool):
        raise SystemExit(f"[build] need {n} prompts, pool has {len(pool)}")
    idx = sorted(rng.sample(range(len(pool)), n))
    bad = [i for i in idx if "clean_source_wav" in pool[i]
           and _short_prompt_silent(os.path.join(REPO, pool[i]["clean_source_wav"]))]
    if bad:
        taken = set(idx)
        spare = [i for i in range(len(pool)) if i not in taken]
        rng.shuffle(spare)
        for b in bad:
            while True:
                if not spare:
                    raise SystemExit("[build] prompt pool has too few non-silent prompts")
                r = spare.pop()
                if not _short_prompt_silent(os.path.join(REPO, pool[r]["clean_source_wav"])):
                    break
            idx[idx.index(b)] = r
        idx.sort()
    return [pool[i] for i in idx]


def pick_prompts_cycled(pool, n, rng):
    """`n` prompts for a family larger than the pool: every usable prompt once per
    cycle, each cycle in its own seeded order, so no prompt is used more than
    once more than any other. Prompts whose `short` cut would be silent are left
    out of the cycles altogether."""
    usable = [p for p in pool if not _short_prompt_silent(
        os.path.join(REPO, p["clean_source_wav"]))]
    if not usable:
        raise SystemExit("[build] prompt pool has no non-silent prompts")
    out = []
    while len(out) < n:
        cycle = usable[:]
        rng.shuffle(cycle)
        out += cycle
    return out[:n]


def cv3_emotion_pool(lang):
    """CV3-Eval's emotional prompts for `lang`, in CV3's own uttid order.

    Entries keep CV3's prompt/target pairing: the target text is written to be
    congruent with the emotion the prompt is spoken in. `cv3_source_wav` is the
    portable `~/CV3-Eval/...` form recorded in provenance; `cv3_source_abs` is
    where the builder reads it from.
    """
    base = os.path.join(CV3_EMOTION, lang)
    root = os.path.expanduser(CV3_ROOT)
    scp_path = os.path.join(root, base, "prompt_wav.scp")
    if not os.path.exists(scp_path):
        raise SystemExit(f"[build] no CV3 emotion prompts at {CV3_ROOT}/{base}")
    ptext = dict(read_pairs(os.path.join(root, base, "prompt_text")))
    target = dict(read_pairs(os.path.join(root, base, "text")))
    pool = []
    for uid, wav in read_pairs(scp_path):
        if uid not in ptext or uid not in target:
            raise SystemExit(f"[build] CV3 {base}: {uid} lacks prompt_text or text")
        pool.append({"cv3_uttid": uid, "prompt_text": ptext[uid],
                     "source_text": target[uid],
                     "cv3_source_wav": f"{CV3_ROOT}/{wav}",
                     "cv3_source_abs": os.path.join(root, wav)})
    return pool


def _dialogue_text(s):
    return re.sub(r"\s+", " ", s.translate(DIALOGUE_TEXT_MAP)).strip()


def _meld_rows(split, conv_of):
    """MELD `split` as dialogue-pool rows (`meld_pool`), conversation `conv_of(d)`."""
    path = os.path.join(REPO, MELD_DIR, f"{split}_sent_emo.csv")
    if not os.path.exists(path):
        raise SystemExit(f"[build] no MELD {split} split at vendor/meld; "
                         "run python scripts/prep/acquire_meld.py")
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d, u = int(r["Dialogue_ID"]), int(r["Utterance_ID"])
            wav = os.path.join(REPO, MELD_DIR, "audio", split, f"dia{d}_utt{u}.flac")
            speaker = r["Speaker"]
            rows.append({
                "id": f"{split}/dia{d}_utt{u}", "conv": conv_of(d), "utt": u,
                "group": [int(r["Season"]), int(r["Episode"])],
                "speaker": speaker, "emotion": r["Emotion"],
                "label": MELD_EMOTION_MAP[r["Emotion"]],
                "text": _dialogue_text(r["Utterance"]), "path": wav,
                "duration_s": sf.info(wav).duration if os.path.exists(wav) else None,
                "target_ok": (speaker not in ("All", "Both")
                              and " and " not in speaker.lower())})
    return rows


@functools.lru_cache(maxsize=None)
def meld_pool(lang):
    """Every row of MELD's test split as a dialogue-pool row, sorted by `(conv, utt)`.

    Pool rows (shared with `multidialog_pool`): `id`, `conv`, `utt`, `group` (the
    prompt search prefers the same group: here the episode), `speaker`, `emotion`
    (the corpus label), `label` (its emotion2vec+ name), `text`, `path`,
    `duration_s` (None without audio) and `target_ok` (may speak a target turn:
    one named person, not "All" or "Ross and Joey"). The tuple is cached and shared
    by every caller: entries are read-only, a builder copies what it needs.
    """
    if lang != "en":
        raise SystemExit(f"[build] MELD is English; no {lang!r} material")
    rows = _meld_rows("test", lambda d: d)
    rows.sort(key=lambda r: (r["conv"], r["utt"]))
    return tuple(rows)


@functools.lru_cache(maxsize=None)
def meld_roll_pool(lang):
    """MELD dev + train (`MELD_ROLL_SPLITS`) as `meld_pool` rows; the conversation
    is `<split>/dia<D>` (dialogue ids restart in every split)."""
    if lang != "en":
        raise SystemExit(f"[build] MELD is English; no {lang!r} material")
    rows = [r for split in MELD_ROLL_SPLITS
            for r in _meld_rows(split, lambda d, s=split: f"{s}/dia{d}")]
    rows.sort(key=lambda r: (r["conv"], r["utt"]))
    return tuple(rows)


@functools.lru_cache(maxsize=None)
def multidialog_pool(lang):
    """Every turn of MultiDialog's four held-out splits as a dialogue-pool row
    (`meld_pool` has the schema), sorted by `(conv, utt)`.

    The speaker is the actor letter that ends the wav name; `target_ok` holds for
    the authors' gold-emotion actors only. There is no grouping above the
    conversation (`group` None), so the prompt is any of the speaker's turns.
    """
    if lang != "en":
        raise SystemExit(f"[build] MultiDialog is English; no {lang!r} material")
    path = os.path.join(REPO, MULTIDIALOG_DIR, "metadata.jsonl")
    if not os.path.exists(path):
        raise SystemExit("[build] no MultiDialog at vendor/multidialog; run "
                         "python scripts/prep/acquire_multidialog.py")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            label = MULTIDIALOG_EMOTION_MAP.get(r["emotion"])
            if label is None:
                raise SystemExit(f"[build] MultiDialog: unknown emotion {r['emotion']!r} "
                                 f"({r['audpath']})")
            name = os.path.basename(r["audpath"])[:-len(".wav")]
            wav = os.path.join(REPO, MULTIDIALOG_DIR, "audio", r["audpath"])
            rows.append({
                "id": f"{r['split']}/{name}", "conv": f"{r['split']}/{r['conv_id']}",
                "utt": int(r["utterance_id"]), "group": None, "speaker": name[-1],
                "emotion": r["emotion"], "label": label, "text": _dialogue_text(r["value"]),
                "path": wav,
                "duration_s": sf.info(wav).duration if os.path.exists(wav) else None,
                "target_ok": name[-1] in MULTIDIALOG_GOLD_ACTORS})
    rows.sort(key=lambda r: (r["conv"], r["utt"]))
    return tuple(rows)


@functools.lru_cache(maxsize=None)
def nonverbal_pool(lang):
    """The verified NV items of `lang`, sorted by `(tag order, nv_id)`.

    `vendor/nonverbal/candidates.jsonl` holds one row per kept speaker and tag:
    every silver laugh and every other item a listener judged right.
    """
    path = os.path.join(REPO, NONVERBAL_DIR, "candidates.jsonl")
    if not os.path.exists(path):
        raise SystemExit("[build] no vendor/nonverbal/candidates.jsonl; it is produced by the "
                         "internal acquisition script scripts/prep/acquire_nonverbal.py, which is "
                         "not in the repository")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r["lang"] == lang and r["source"] in NONVERBAL_SOURCES]
    return tuple(sorted(rows, key=lambda r: (NONVERBAL_TAGS.index(r["nv_tag"]), r["nv_id"])))


#: How an imported prompt reaches the clean set (`import_prompt`).
IMPORT_RULE = ("copied verbatim when already 16 kHz mono PCM_16, "
               "else downmixed + resampled (scipy resample_poly)")


def prompt_source(family, lang):
    """The provenance `prompt_source` block of a family."""
    if family == "emotion":
        return {"set": f"{CV3_ROOT}/{CV3_EMOTION}/{lang}",
                "corpus": "CV3-Eval emotion_zeroshot",
                "selection": "every item in CV3 uttid order, CV3's own "
                             "prompt/target pairing",
                "imported_to": rel(os.path.join(
                    set_dir(family, "clean", lang), "waveform")),
                "import": IMPORT_RULE}
    if family in ("dialogue", "dialogueroll"):
        splits = ("test split" if family == "dialogue"
                  else " + ".join(MELD_ROLL_SPLITS) + " splits")
        return {"set": MELD_DIR, "corpus": f"MELD {splits} (Friends)",
                "selection": "per item: a neutral-labelled 2-10 s utterance by the "
                             "target speaker outside the item's dialogue, same "
                             "episode preferred, seeded choice",
                "imported_to": rel(os.path.join(
                    set_dir(family, "clean", lang), "waveform")),
                "import": IMPORT_RULE}
    if family in ("multidialog", "multidialogroll"):
        return {"set": MULTIDIALOG_DIR,
                "corpus": "MultiDialog test_freq/test_rare/valid_freq/valid_rare",
                "selection": "per item: a neutral-acted 2-10 s turn by the target actor "
                             "outside the item's conversation, seeded choice",
                "imported_to": rel(os.path.join(
                    set_dir(family, "clean", lang), "waveform")),
                "import": IMPORT_RULE}
    if family == "cottts":
        return {"set": COTTTS_DIR, "corpus": f"{COTTTS_DATASET} eval-dataset/{lang}",
                "selection": "per item: the release's own reference clip of the "
                             "target speaker, its Whisper transcript as prompt text",
                "imported_to": rel(os.path.join(
                    set_dir(family, "clean", lang), "waveform")),
                "import": IMPORT_RULE}
    if family == "nonverbal":
        return {"set": NONVERBAL_DIR,
                "corpus": "same-speaker clips of the NV sources (Emilia via VoxBox, VoxBlink2, "
                          "HiFiTTS-2, seamless-interaction)",
                "selection": "per item: same book/video/participant/neighbour first, "
                             "ReDimNet2-B6 cosine >= 0.60 to the target clip",
                "imported_to": rel(os.path.join(
                    set_dir(family, "clean", lang), "waveform")),
                "import": IMPORT_RULE}
    if family == "vbsent":
        return {"set": f"{ITW_SET}/{lang}", "corpus": "YODAS3 (In-The-Wild)",
                "selection": "each item's own published prompt (the same video as the "
                             "reference recording, a distinct segment)",
                "imported_to": rel(os.path.join(set_dir(family, "clean", lang), "waveform")),
                "import": IMPORT_RULE}
    if family == "emotionx":
        return {"set": ESD_AUDIO, "corpus": "ESD (VoxBox store)",
                "selection": "per emotion a seeded sample of acted angry / happy / sad "
                             "utterances", "license": ESD_LICENSE,
                "imported_to": rel(os.path.join(set_dir(family, "clean", lang), "waveform")),
                "import": IMPORT_RULE}
    if family == "entityx":
        return {"set": f"{PROMPT_SET}/{lang}", "corpus": "FLEURS-R",
                "selection": "seeded cycles over every prompt whose `short` cut is not "
                             "silent, each cycle in its own order (the set is larger than "
                             "the pool, so a prompt is reused about seven times)"}
    return {"set": f"{PROMPT_SET}/{lang}", "corpus": "FLEURS-R",
            "selection": "seeded sample without replacement, pool order preserved"}


# --------------------------------------------------------------------------
# Text family: entity
# --------------------------------------------------------------------------
def texts_entity(lang, n, seed, pool):
    """Alphanumeric spans in carrier sentences, `utils/entity_items.make_items`.

    Items are taken round-robin across the six categories so that any prefix of
    the set -- a truncated run, a smoke test at `--n 12` -- is still balanced.
    """
    cats = list(CARRIERS)
    per_cat = -(-n // len(cats))
    generated = make_items(per_cat, int(seed), arm="raw")
    by_cat = {c: [it for it in generated if it["category"] == c] for c in cats}
    ordered = [by_cat[c][k] for k in range(per_cat) for c in cats][:n]

    prompts = pick_prompts(pool, n, rng_for("entity", lang, seed, "prompts"))
    items = []
    for i, (ent, p) in enumerate(zip(ordered, prompts), 1):
        items.append({"uttid": f"entity_{lang}_{i:04d}", "text": ent["text"],
                      "entity": ent["entity"], "written": ent["written"],
                      "category": ent["category"],
                      "carrier": ent["carrier"], "arm": ent["arm"],
                      **{k: p[k] for k in
                         ("source_uttid", "prompt_text", "clean_source_wav")}})
    src = {"kind": "alphanumeric_carriers", "module": "utils/entity_items.py",
           "generator": "make_items", "arm": "raw", "seed": int(seed),
           "categories": cats, "per_category": per_cat,
           "order": "round-robin over categories"}
    return items, src


# --------------------------------------------------------------------------
# Text family: entityx
# --------------------------------------------------------------------------
def texts_entityx(lang, n, seed, pool):
    """`entity` at scale: 1,500 items per category, each with its own carrier.

    The carriers were written by independent authors over thirty service domains
    and admitted by `utils.entity_carriers.check_carrier` (no number words, no
    words the grader reads, and the grader provably reads a correct entity in them
    and rejects a one-symbol-wrong one); `ENTITYX_CARRIERS` freezes them. Per
    category a seeded shuffle picks the carriers and a separate seeded stream
    draws the values (`utils.entity_carriers.draw_entity`), so a carrier never
    chose its value. Items are taken round-robin over the categories, as in
    `entity`, so any prefix is balanced. The set is larger than the prompt pool,
    so prompts come from `pick_prompts_cycled`.
    """
    path = os.path.join(REPO, ENTITYX_CARRIERS)
    if not os.path.exists(path):
        raise SystemExit(f"[build] entityx: no carrier file at {ENTITYX_CARRIERS}")
    carriers = load_carriers(path)
    per_cat = -(-n // len(CATEGORIES))
    by_cat = {}
    for cat in CATEGORIES:
        recs = list(carriers[cat])
        if len(recs) < per_cat:
            raise SystemExit(f"[build] entityx: {len(recs)} {cat} carriers in "
                             f"{ENTITYX_CARRIERS}, need {per_cat}")
        rng_for("entityx", lang, seed, cat, "carriers").shuffle(recs)
        values = rng_for("entityx", lang, seed, cat, "values")
        by_cat[cat] = [(rec, *draw_entity(values, cat)) for rec in recs[:per_cat]]
    ordered = [(cat, *by_cat[cat][k]) for k in range(per_cat) for cat in CATEGORIES][:n]

    prompts = pick_prompts_cycled(pool, n, rng_for("entityx", lang, seed, "prompts"))
    items = []
    for i, ((cat, rec, entity, written), p) in enumerate(zip(ordered, prompts), 1):
        items.append({"uttid": f"entityx_{lang}_{i:04d}",
                      "text": rec["carrier"].replace("{}", written),
                      "entity": entity, "written": written, "category": cat,
                      "carrier": rec["carrier"], "domain": rec["domain"],
                      "author": rec["author"], "arm": "raw",
                      **{k: p[k] for k in
                         ("source_uttid", "prompt_text", "clean_source_wav")}})
    uses = collections.Counter(p["source_uttid"] for p in prompts)
    src = {"kind": "authored_carriers", "carriers": ENTITYX_CARRIERS,
           "carriers_sha256": sha256_file(path),
           "carriers_available": {c: len(carriers[c]) for c in CATEGORIES},
           "validator": "utils/entity_carriers.py check_carrier",
           "values": "utils/entity_carriers.py draw_entity", "arm": "raw",
           "seed": int(seed), "categories": list(CATEGORIES), "per_category": per_cat,
           "selection": "per category: seeded shuffle of the admitted carriers, the "
                        "first per_category taken, one carrier per item; values from a "
                        "separate seeded stream",
           "order": "round-robin over categories",
           "prompt_reuse": {"distinct_prompts": len(uses),
                            "max_uses": max(uses.values()), "min_uses": min(uses.values())}}
    return items, src


# --------------------------------------------------------------------------
# Text family: norm
# --------------------------------------------------------------------------
#: Semiotic classes, first match wins. The order is the order a reader resolves
#: them in: a currency mark beats the bare number inside it, a phone number beats
#: the digit groups it is made of.
NORM_CLASSES = [
    ("money", re.compile(r"[$€£¥₩]\s?\d|\b\d[\d,.]*\s?"
                         r"(?:dollars?|cents?|euros?|pounds?|yen|won)\b", re.I)),
    ("telephone", re.compile(r"\b(?:\+\d\s?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")),
    ("date", re.compile(
        r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
        r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+\d{1,2}\b"
        r"|\b\d{1,2}(?:st|nd|rd|th)\s+of\s+\w+"
        r"|\b\d{4}'?s\b|\b(?:19|20)\d{2}\b|'\d{2}\b", re.I)),
    ("time", re.compile(r"\b\d{1,2}[:.]\d{2}\s?(?:[ap]\.?\s?m\.?)?\b"
                        r"|\b\d{1,2}\s?[ap]\.?\s?m\.?\b", re.I)),
    ("measure", re.compile(r"\b\d[\d,.]*\s?(?:kg|km|cm|mm|oz|lbs?|ft|in|mi|ml|l|g|"
                           r"°\s?[CF]|%|hours?|minutes?|miles?|grams?|drams?|"
                           r"ounces?|inches|feet|degrees?)\b", re.I)),
    ("fraction", re.compile(r"\b\d+\s?/\s?\d+\b")),
    ("decimal", re.compile(r"\b\d+\.\d+\b")),
    ("ordinal", re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.I)),
    ("cardinal", re.compile(r"\b\d[\d,]*\b")),
    ("electronic", re.compile(r"\S+@\S+\.\S+|\bwww\.|\bhttps?://"
                              r"|\.(?:com|org|net)\b", re.I)),
    ("serial", re.compile(r"\b(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+)*\b")),
    ("roman", re.compile(r"\b(?=[MDCLXVI]{2,}\b)M*(?:C[MD]|D?C{0,3})"
                         r"(?:X[CL]|L?X{0,3})(?:I[XV]|V?I{0,3})\b")),
    ("abbreviation", re.compile(r"\b[A-Z][a-z]{0,3}\.(?:\s|$)|\b[A-Z]\.[A-Z]\.")),
]
#: The classes the family is actually about; they are filled first. The rest are
#: real normalization classes too and only ever act as filler.
NORM_PREFERRED = ("money", "date", "decimal", "cardinal", "measure", "telephone",
                  "time", "fraction", "ordinal")


def norm_class(text):
    for name, rx in NORM_CLASSES:
        if rx.search(text):
            return name
    return None


def read_engconf(path):
    """Parse NeMo's EngConf.txt into `[{raw, gold, accepted, rejected}]` in file order.

    The file is blank-line separated groups: one `<sentence>~~RAW` line followed
    by candidate normalizations labelled `~~1` (correct in context) or `~~0`.
    `accepted` / `rejected` are every `~~1` / `~~0` candidate in file order;
    `gold` is `accepted[0]`, the reading the sets have always carried. A
    sentence usually has several correct readings ("january fourth" / "the
    fourth of january"), and a grader that only knows one scores the other as
    an error.
    """
    groups, cur = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("#"):
                continue
            if not line.strip():
                cur = None
                continue
            text, sep, label = line.rpartition("~~")
            if not sep:
                continue
            if label == "RAW":
                cur = {"raw": text.strip(), "gold": None,
                       "accepted": [], "rejected": []}
                groups.append(cur)
            elif label in ("0", "1") and cur is not None:
                cur["accepted" if label == "1" else "rejected"].append(text.strip())
                if label == "1" and cur["gold"] is None:
                    cur["gold"] = text.strip()
    return groups


def texts_norm(lang, n, seed, pool):
    """Sentences whose reading depends on resolving a semiotic token.

    Candidates are stratified by class and taken round-robin, preferred classes
    first, so the set cannot collapse onto the one class that happens to be most
    common in the source (dates are ~40% of EngConf on their own).
    """
    path = os.path.join(REPO, NORM_SRC)
    groups = read_engconf(path)
    cands = []
    for g in groups:
        raw = g["raw"]
        if not g["gold"] or not NORM_MIN_CHARS <= len(raw) <= NORM_MAX_CHARS:
            continue
        cls = norm_class(raw)
        if cls is None:
            continue
        cands.append({"raw": raw, "gold": g["gold"], "semiotic_class": cls,
                      "accepted": g["accepted"], "rejected": g["rejected"]})

    by_cls = {}
    for c in cands:
        by_cls.setdefault(c["semiotic_class"], []).append(c)
    order = [c for c in NORM_PREFERRED if c in by_cls]
    order += [c for c, _ in NORM_CLASSES if c in by_cls and c not in order]
    picked, depth = [], 0
    while len(picked) < n and any(len(by_cls[c]) > depth for c in order):
        for c in order:
            if depth < len(by_cls[c]):
                picked.append(by_cls[c][depth])
                if len(picked) == n:
                    break
        depth += 1
    if len(picked) < n:
        raise SystemExit(f"[build] norm: only {len(picked)} usable sentences in "
                         f"{NORM_SRC}, need {n}")

    prompts = pick_prompts(pool, n, rng_for("norm", lang, seed, "prompts"))
    audit = apply_norm_audit(picked, cands)
    items = []
    for i, (c, p) in enumerate(zip(picked, prompts), 1):
        items.append({"uttid": f"norm_{lang}_{i:04d}", "text": c["raw"],
                      "gold_spoken": c["accepted"][0],
                      "accepted_spoken": c["accepted"],
                      "rejected_spoken": c["rejected"],
                      **({"gold_excluded": c["gold_excluded"]}
                         if "gold_excluded" in c else {}),
                      "semiotic_class": c["semiotic_class"],
                      **{k: p[k] for k in
                         ("source_uttid", "prompt_text", "clean_source_wav")}})
    src = {"kind": "nemo_text_normalization", "file": NORM_SRC,
           "sha256": sha256_file(path), "license": "CC-BY-4.0",
           "gold": "every `~~1` candidate is an accepted reading (`accepted_spoken`), "
                   "`gold_spoken` is the first; `~~0` candidates are `rejected_spoken`; "
                   "then the audit in `audit` is applied",
           "audit": audit,
           "n_candidates": len(cands),
           "min_chars": NORM_MIN_CHARS, "max_chars": NORM_MAX_CHARS,
           "selection": "round-robin over semiotic classes, preferred first",
           "preferred_classes": list(NORM_PREFERRED)}
    return items, src


def apply_norm_audit(picked, cands):
    """Apply `NORM_AUDIT` to the picked EngConf groups in place; return its
    provenance. Every entry must name a candidate sentence (and a `drop_accepted`
    one of its readings): an entry that matches nothing is a stale audit, not a
    no-op. Entries for sentences outside a smaller `--n` simply do not apply."""
    path = os.path.join(REPO, NORM_AUDIT)
    with open(path, encoding="utf-8") as f:
        audit = json.load(f)
    known = {c["raw"]: c for c in cands}
    by_raw = {c["raw"]: c for c in picked}
    counts = collections.Counter()
    for e in audit["entries"]:
        if e["raw"] not in known:
            raise SystemExit(f"[build] norm: audit entry matches no EngConf candidate: "
                             f"{e['raw'][:60]!r}")
        act = e["action"]
        if act not in ("exclude", "drop_accepted", "add_accepted"):
            raise SystemExit(f"[build] norm: unknown audit action {act!r}")
        if act == "drop_accepted" and (e["reading"] not in known[e["raw"]]["accepted"]
                                       or len(known[e["raw"]]["accepted"]) < 2):
            raise SystemExit(f"[build] norm: cannot drop {e['reading'][:60]!r}")
        c = by_raw.get(e["raw"])
        if c is None:
            continue
        if act == "exclude":
            c["gold_excluded"] = e["reason"]
        elif act == "drop_accepted":
            c["accepted"] = [a for a in c["accepted"] if a != e["reading"]]
        else:
            c["accepted"] = c["accepted"] + [e["reading"]]
        counts[act] += 1
    return {"file": NORM_AUDIT, "sha256": sha256_file(path), **dict(sorted(counts.items()))}


# --------------------------------------------------------------------------
# Text family: normcase
# --------------------------------------------------------------------------
#: Reported reading failures, kept as regression cases. Each is a hand-written
#: sentence with its own gold: `accepted` lists the correct readings of the whole
#: sentence (the first is the reference the regions are derived from),
#: `rejected` the failure that was heard, which the grader then flags as a
#: known-wrong reading. `nsw` annotates each graded token with its class; a
#: token's `written` must occur once in its sentence (repeat context words to
#: tell "Dr. Smith" from "Oak Dr."). A token whose correct reading is the
#: written word itself ("No," in case 4) is graded through its rejected reading.
#: Append new cases at the end: uttids follow the order, so existing uttids keep
#: their text.
NORMCASE_ITEMS = (
    {"text": "Read pages 5\u201310. The temperature is -5\u00b0C.",
     "nsw": (("5\u201310", "range"), ("-5\u00b0C", "measure")),
     "accepted": ("Read pages five to ten. The temperature is minus five degrees Celsius.",
                  "Read pages five through ten. The temperature is minus five degrees Celsius.",
                  "Read pages five to ten. The temperature is negative five degrees Celsius."),
     "rejected": ("Read pages five ten. The temperature is minus five degrees Celsius.",),
     "reported": "2026-11-01, ZONOS: \"read pages five ten.\" (NeMo leaves the en dash: "
                 "\"five\u2013 ten\")"},
    {"text": "Dr. Smith lives on Oak Dr. St. Paul is near Main St.",
     "nsw": (("Dr. Smith", "abbreviation"), ("Oak Dr.", "abbreviation"),
             ("St. Paul", "abbreviation"), ("Main St.", "abbreviation")),
     "accepted": ("Doctor Smith lives on Oak Drive. Saint Paul is near Main Street.",),
     "rejected": ("Drive Smith lives on Oak Doctor. Street Paul is near Main Saint.",),
     "reported": "2026-11-01, ZONOS: mixes up Doctor/Drive and Saint/Street (NeMo: "
                 "\"doctor Smith lives on Oak doctor Saint Paul is near Main St.\")"},
    {"text": "Please install version 1.2.3.",
     "nsw": (("1.2.3", "serial"),),
     "accepted": ("Please install version one point two point three.",
                  "Please install version one dot two dot three."),
     "rejected": ("Please install version one two point three.",),
     "reported": "2026-11-01, ZONOS: \"please install version one two point three.\" "
                 "(NeMo: \"version one. two point three.\")"},
    {"text": "Order No. 5 is ready. No, order No. 6 is not ready.",
     "nsw": (("No. 5", "abbreviation"), ("No, order", "abbreviation"),
             ("No. 6", "abbreviation")),
     "accepted": ("Order number five is ready. No, order number six is not ready.",),
     "rejected": ("Order no five is ready. No, order no six is not ready.",
                  "Order number five is ready. Number, order number six is not ready."),
     "reported": "2026-11-01, ZONOS: did not read No. 5 / No. 6 as \"number five\" / "
                 "\"number six\" (NeMo: \"Order No. five\")"},
)
FAMILY_N["normcase"] = len(NORMCASE_ITEMS)


def texts_normcase(lang, n, seed, pool):
    """Every reported case, in table order, each with a seeded voice prompt."""
    if n > len(NORMCASE_ITEMS):
        raise SystemExit(f"[build] normcase: only {len(NORMCASE_ITEMS)} cases, need {n}")
    prompts = pick_prompts(pool, n, rng_for("normcase", lang, seed, "prompts"))
    items, reported = [], {}
    for i, (case, p) in enumerate(zip(NORMCASE_ITEMS[:n], prompts), 1):
        uttid = f"normcase_{lang}_{i:04d}"
        for written, _ in case["nsw"]:
            if case["text"].count(written) != 1:
                raise SystemExit(f"[build] normcase {uttid}: {written!r} must occur once "
                                 f"in {case['text']!r}")
        items.append({"uttid": uttid, "text": case["text"],
                      "nsw": [{"written": w, "class": c} for w, c in case["nsw"]],
                      "gold_spoken": case["accepted"][0],
                      "accepted_spoken": list(case["accepted"]),
                      "rejected_spoken": list(case["rejected"]),
                      **{k: p[k] for k in
                         ("source_uttid", "prompt_text", "clean_source_wav")}})
        reported[uttid] = case["reported"]
    src = {"kind": "hand_written_regression_cases",
           "cases": "NORMCASE_ITEMS in scripts/prep/build_eval_sets.py",
           "gold": "hand-written: `accepted_spoken` are the correct readings of the "
                   "whole sentence, `rejected_spoken` the failure that was heard",
           "reported": reported,
           "seed": int(seed),
           "selection": "every case, in table order"}
    return items, src


# --------------------------------------------------------------------------
# Text family: norm_hard
# --------------------------------------------------------------------------
#: Authored sentences (2026-12-07: written by LLM agents per category, every item checked
#: against utils/norm_eval -- each accepted reading grades all-correct, each rejected one
#: does not, every grader region is an annotated token -- then cross-reviewed) whose
#: non-standard words TTS front ends misread: context-dependent abbreviations, symbols,
#: roman numerals, compound units, currencies and magnitudes, date and time formats,
#: alphanumeric codes, acronyms vs initialisms, ranges and ratios. `norm` (NeMo EngConf)
#: had saturated. One JSON object per line: {id, category, text, nsw: [{written, class}],
#: accepted, rejected}.
NORM_HARD_ITEMS = "assets/norm/hard_items_en.jsonl"


def _norm_hard_items():
    path = os.path.join(REPO, NORM_HARD_ITEMS)
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


FAMILY_N["norm_hard"] = len(_norm_hard_items())


def texts_norm_hard(lang, n, seed, pool):
    """Every authored `NORM_HARD_ITEMS` sentence, in file order, each with a seeded voice prompt."""
    cases = _norm_hard_items()
    if not 0 < n <= len(cases):
        raise SystemExit(f"[build] norm_hard: {len(cases)} items in {NORM_HARD_ITEMS}, need {n}")
    prompts = pick_prompts(pool, n, rng_for("norm_hard", lang, seed, "prompts"))
    items = []
    for i, (case, p) in enumerate(zip(cases[:n], prompts), 1):
        uttid = f"normhard_{lang}_{i:04d}"
        for tok in case["nsw"]:
            if case["text"].count(tok["written"]) != 1:
                raise SystemExit(f"[build] norm_hard {uttid}: {tok['written']!r} must occur once "
                                 f"in {case['text']!r}")
        items.append({"uttid": uttid, "text": case["text"],
                      "nsw": [{"written": t["written"], "class": t["class"]} for t in case["nsw"]],
                      "gold_spoken": case["accepted"][0],
                      "accepted_spoken": list(case["accepted"]),
                      "rejected_spoken": list(case["rejected"]),
                      "semiotic_class": case["category"], "source_id": case["id"],
                      **{k: p[k] for k in ("source_uttid", "prompt_text", "clean_source_wav")}})
    path = os.path.join(REPO, NORM_HARD_ITEMS)
    src = {"kind": "authored_norm_items", "file": NORM_HARD_ITEMS, "sha256": sha256_file(path),
           "categories": dict(collections.Counter(c["category"] for c in cases[:n])),
           "gold": "authored: `accepted_spoken` are every correct reading of the whole sentence, "
                   "`rejected_spoken` plausible misreadings; each checked against utils/norm_eval",
           "seed": int(seed),
           "selection": "every item, in file order"}
    return items, src


# --------------------------------------------------------------------------
# Text family: longform
# --------------------------------------------------------------------------
def _windows(units, sep, min_chars, max_chars):
    """Non-overlapping runs of consecutive whole `units` of length in range.

    Units are never split, so an item always ends where its source does -- a
    sentence boundary for prose, an utterance boundary for MLS. A unit already
    longer than `max_chars` is skipped rather than cut.
    """
    out, i, n = [], 0, len(units)
    while i < n:
        parts, length, j = [], 0, i
        while j < n:
            add = len(units[j]) + (len(sep) if parts else 0)
            if parts and length + add > max_chars:
                break
            if not parts and len(units[j]) > max_chars:
                break
            parts.append(units[j])
            length += add
            j += 1
            if length >= min_chars:
                break
        if parts and min_chars <= length <= max_chars:
            out.append({"start": i, "end": j, "text": sep.join(parts),
                        "n_units": len(parts), "n_chars": length})
            i = j
        else:
            i = j if parts else i + 1
    return out


@functools.lru_cache(maxsize=1)
def _mls_utterances():
    """`{utterance_id: transcript}` recovered from the MLS dev parquet.

    index.json stores a passage as one concatenated string plus its utterance
    ids; the transcripts themselves live only in the parquet, and they are the
    only boundaries MLS has (the text is lowercase and unpunctuated). The read
    costs a few seconds, and `--all` builds longform five times per language, so
    the table is cached for the life of the process.
    """
    import pyarrow.parquet as pq
    table = pq.read_table(os.path.join(REPO, LONGFORM_MLS_PARQUET),
                          columns=["audio.path", "transcript"])
    paths = table.column("path").to_pylist()
    texts = table.column("transcript").to_pylist()
    return {os.path.splitext(p)[0]: t for p, t in zip(paths, texts)}


def vendor_docs(family, lang):
    """`[{doc_id, author, source, units, sep, boundary}]` from the vendored long
    texts (`scripts/prep/acquire_long_texts.py`), in file order.

    A unit is a sentence ending on a sentence-final mark. One that does not
    (a paragraph ending in `:` before a quotation) is carried onto the front
    of the next unit, so an item never ends on `:` or `,`; a carry left at the
    end of a document is dropped.
    """
    path = os.path.join(REPO, LONG_TEXTS, family, lang, "docs.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"[build] {family}: no vendored source for {lang} at "
                         f"{rel(path)}; run scripts/prep/acquire_long_texts.py")
    sep = UNIT_SEP.get(lang, " ")
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            units, carry = [], None
            for para in rec["paragraphs"]:
                for u in split_sentences(para, lang):
                    if carry is not None:
                        u, carry = carry + sep + u, None
                    if u.rstrip(TERMINAL_CLOSERS)[-1:] in SENTENCE_FINAL:
                        units.append(u)
                    else:
                        carry = u
            docs.append({"doc_id": rec["doc_id"], "author": rec["author"],
                         "source": rel(path), "units": units, "sep": sep,
                         "boundary": "sentence"})
    return docs


def longform_docs(lang):
    """`[{doc_id, source, units, sep, boundary}]` in a fixed order."""
    if lang in LONGFORM_VENDORED:
        return vendor_docs("longform", lang)
    docs = []
    chapters = os.path.join(REPO, LONGFORM_CONTROLS, lang, "chapters")
    sep = UNIT_SEP.get(lang, " ")
    for doc_id in sorted(os.listdir(chapters)) if os.path.isdir(chapters) else []:
        ref = os.path.join(chapters, doc_id, "reference.txt")
        if not os.path.exists(ref):
            continue
        with open(ref, encoding="utf-8") as f:
            units = split_sentences(f.read())
        docs.append({"doc_id": doc_id, "source": rel(ref), "units": units,
                     "sep": sep, "boundary": "sentence"})

    index = os.path.join(REPO, LONGFORM_MLS, lang, "index.json")
    if os.path.exists(index) and os.path.exists(os.path.join(REPO, LONGFORM_MLS_PARQUET)):
        utt = _mls_utterances()
        with open(index, encoding="utf-8") as f:
            idx = json.load(f)
        for p in idx["passages"]:
            units = [utt[u] for u in p["utterance_ids"] if u in utt]
            if len(units) != len(p["utterance_ids"]):
                continue
            docs.append({"doc_id": p["passage_id"], "source": rel(index),
                         "units": units, "sep": " ", "boundary": "utterance"})
    if not docs:
        raise SystemExit(f"[build] longform: no source documents for {lang}")
    return docs


def _spread(seq, k):
    """Up to `k` entries of `seq`, evenly spaced, order preserved, no repeats."""
    if k >= len(seq):
        return list(range(len(seq)))
    return sorted({min(len(seq) - 1, i * len(seq) // k) for i in range(k)})


def _pick_spread(docs, wins, n, rng, label):
    """Up to `per_doc` evenly spaced windows of every document, then `n` of those
    uniformly at random."""
    per_doc = max(1, -(-n * 2 // len(docs)))
    cands = [(i, wins[i][k]) for i in range(len(docs)) for k in _spread(wins[i], per_doc)]
    if len(cands) < n:
        raise SystemExit(f"[build] {label}: only {len(cands)} passages, need {n}")
    picked = [cands[j] for j in sorted(rng.sample(range(len(cands)), n))]
    return picked, {"windows_per_document": per_doc, "n_candidates": len(cands)}


def _fill(capacity, n, order):
    """`n` slots handed out one per key per round, keys in `order`; a key whose
    capacity is used up drops out, so the counts differ by at most one among the
    keys that still have room."""
    quota = dict.fromkeys(order, 0)
    while n:
        room = [k for k in order if quota[k] < capacity[k]]
        if not room:
            break
        for k in room[:n]:
            quota[k] += 1
        n -= min(n, len(room))
    return quota


def _pick_by_author(docs, wins, n, rng, label):
    """`n` windows over as many authors as possible, then as many documents.

    Slots go one per author per round (authors in random order), an author's
    slots one per document per round the same way, and a document's windows are
    evenly spaced through it from a random phase, so one pick is not always the
    opening of the speech.
    """
    authors = list(dict.fromkeys(d["author"] for d in docs))
    by_author = {a: [i for i, d in enumerate(docs) if d["author"] == a] for a in authors}
    total = sum(len(w) for w in wins)
    if total < n:
        raise SystemExit(f"[build] {label}: only {total} passages, need {n}")
    order = rng.sample(authors, len(authors))
    a_quota = _fill({a: sum(len(wins[i]) for i in by_author[a]) for a in authors}, n, order)
    picked = []
    for a in authors:
        ds = rng.sample(by_author[a], len(by_author[a]))
        for i, q in _fill({i: len(wins[i]) for i in ds}, a_quota[a], ds).items():
            phase, size = rng.random(), len(wins[i])
            picked += [(i, wins[i][int((j + phase) * size / q)]) for j in range(q)]
    picked.sort(key=lambda p: (p[0], p[1]["start"]))
    return picked, {"selection": "author-balanced: one window per author per round, "
                                 "then per document; evenly spaced inside a document",
                    "n_windows": total, "n_authors_available": len(authors),
                    "n_authors": sum(1 for a in authors if a_quota[a])}


def _windowed_items(family, lang, n, seed, pool, docs, kind):
    """`n` whole-unit windows of `char_window(family, lang)` characters, spread
    over `docs`, each paired with a FLEURS-R prompt. `oration` spreads them over
    authors; `longform` keeps its uniform draw, which its published numbers use."""
    lo, hi = char_window(family, lang)
    wins = [_windows(d["units"], d["sep"], lo, hi) for d in docs]
    pick = _pick_by_author if family == "oration" else _pick_spread
    picked, selection = pick(docs, wins, n, rng_for(family, lang, seed, "passages"),
                             f"{family}/{lang}")

    prompts = pick_prompts(pool, n, rng_for(family, lang, seed, "prompts"))
    items = []
    for j, ((i, w), p) in enumerate(zip(picked, prompts), 1):
        d = docs[i]
        item = {"uttid": f"{family}_{lang}_{j:04d}", "text": w["text"],
                "doc_id": d["doc_id"], "source": d["source"],
                "boundary": d["boundary"], "unit_span": [w["start"], w["end"]],
                "n_units": w["n_units"], "n_chars": w["n_chars"]}
        if family == "oration":
            item["n_sentences"] = w["n_units"]
            item["author"] = d["author"]
        item.update({k: p[k] for k in
                     ("source_uttid", "prompt_text", "clean_source_wav")})
        items.append(item)
    documents = [{"doc_id": d["doc_id"], "source": d["source"],
                  "n_units": len(d["units"]), "boundary": d["boundary"]} for d in docs]
    if family == "oration":
        for entry, d in zip(documents, docs):
            entry["author"] = d["author"]
    src = {"kind": kind, "documents": documents,
           "min_chars": lo, "max_chars": hi,
           "char_rate": CHAR_RATE[lang], "char_rate_en": CHAR_RATE["en"],
           "window_rule": "English window x FLEURS-R char-rate ratio (CHAR_RATE)",
           **selection,
           "cut_rule": "whole source units only; never inside a sentence"}
    return items, src


def texts_longform(lang, n, seed, pool):
    """Passages of ~16-25 s of speech that always end where a source unit ends."""
    return _windowed_items("longform", lang, n, seed, pool,
                           longform_docs(lang), "longform_passages")


# --------------------------------------------------------------------------
# Text family: oration
# --------------------------------------------------------------------------
def texts_oration(lang, n, seed, pool):
    """`n` runs of whole sentences, ~4-6 minutes of speech, cut inside one vendored
    speech, sermon or lecture (`vendor_docs("oration", lang)`)."""
    return _windowed_items("oration", lang, n, seed, pool,
                           vendor_docs("oration", lang), "oration_windows")


# --------------------------------------------------------------------------
# Text family: homograph
# --------------------------------------------------------------------------
#: WHD transcriptions are broad US IPA with `'`/`ˌ` stress marks before the
#: stressed syllable. This table is the CMU ARPAbet reading of each symbol;
#: longest match wins so diphthongs and long vowels are read as one phone.
_IPA_VOWELS = {"aɪ": "AY", "aʊ": "AW", "eɪ": "EY", "oʊ": "OW", "ɔɪ": "OY",
               "iː": "IY", "uː": "UW", "ɑː": "AA", "ɔː": "AO", "ɜː": "ER",
               "i": "IY", "u": "UW", "ɑ": "AA", "æ": "AE", "ɛ": "EH",
               "ɪ": "IH", "ʊ": "UH", "ʌ": "AH", "ə": "AH", "ɔ": "AO",
               "ɚ": "ER", "ɝ": "ER", "e": "EY", "o": "OW", "a": "AA"}
_IPA_CONSONANTS = {"b": "B", "d": "D", "f": "F", "h": "HH", "j": "Y", "k": "K",
                   "ɡ": "G", "g": "G", "l": "L", "m": "M", "n": "N", "ŋ": "NG",
                   "p": "P", "s": "S", "t": "T", "v": "V", "w": "W", "z": "Z",
                   "ð": "DH", "θ": "TH", "ʃ": "SH", "ʒ": "ZH", "ʤ": "JH",
                   "dʒ": "JH", "ʧ": "CH", "tʃ": "CH", "ɹ": "R", "r": "R"}
_IPA_STRESS = {"'": 1, "ˈ": 1, "ˌ": 2}


def ipa_to_arpabet(ipa):
    """ARPAbet with stress digits for a WHD IPA string, or None if any symbol is
    outside the table (a gold that silently dropped a phone would be wrong)."""
    out, stress, i = [], 0, 0
    while i < len(ipa):
        ch = ipa[i]
        if ch in _IPA_STRESS:
            stress = _IPA_STRESS[ch]
            i += 1
            continue
        if ch in "ː.":
            i += 1
            continue
        for size in (2, 1):
            sym = ipa[i:i + size]
            if len(sym) == size and sym in _IPA_VOWELS:
                out.append(f"{_IPA_VOWELS[sym]}{stress}")
                stress = 0
                break
            if len(sym) == size and sym in _IPA_CONSONANTS:
                out.append(_IPA_CONSONANTS[sym])
                break
        else:
            return None
        i += size
    return " ".join(out)


def read_whd():
    """`(wordids, sentences)` from Wikipedia Homograph Data.

    `wordids` maps wordid -> its `wordids.tsv` row; `sentences` maps
    `(split, homograph, wordid)` -> `[{sentence, sentence_id}]` in file order.
    """
    base = os.path.join(REPO, WHD_DIR)
    with open(os.path.join(base, "wordids.tsv"), encoding="utf-8", newline="") as f:
        wordids = {r["wordid"]: r for r in csv.DictReader(f, delimiter="\t")}
    sentences = {}
    for split in ("eval", "train"):
        for name in sorted(os.listdir(os.path.join(base, split))):
            with open(os.path.join(base, split, name), encoding="utf-8",
                      newline="") as f:
                for k, r in enumerate(csv.DictReader(f, delimiter="\t"), 1):
                    key = (split, r["homograph"], r["wordid"])
                    sentences.setdefault(key, []).append(
                        {"sentence": r["sentence"],
                         "sentence_id": f"{split}/{name}:{k}"})
    return wordids, sentences


def _homograph_rx(word):
    return re.compile(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", re.I)


def _homograph_items(lang, n, seed, pool, picked):
    """`picked` (consecutive minimal pairs) with uttids, `pair_id` and prompts."""
    pick = pick_prompts if n <= len(pool) else pick_prompts_cycled
    prompts = pick(pool, n, rng_for("homograph", lang, seed, "prompts"))
    return [{"uttid": f"homograph_{lang}_{i:04d}",
             "pair_id": f"homograph_{lang}_p{(i + 1) // 2:04d}", **c,
             **{k: p[k] for k in ("source_uttid", "prompt_text", "clean_source_wav")}}
            for i, (c, p) in enumerate(zip(picked, prompts), 1)]


def texts_homograph(lang, n, seed, pool):
    """Heteronym minimal pairs: two consecutive items read one homograph in its two
    senses, sharing `pair_id`.

    English (WHD): a sentence is usable if it is 30-250 characters and the
    homograph occurs in it exactly once, so the scorer knows which token to listen
    for. Homographs whose WHD transcription carries stray digits (a published
    annotation artifact) are not eligible: their gold pronunciation is not
    trustworthy. A homograph is a candidate when its two senses with the most
    usable sentences (ties by wordid) both have one; each sense's sentences are its
    eval sentences in a seeded shuffle, then its train sentences shuffled the same
    way. Homographs are shuffled; round r takes sentence r of both senses from every
    homograph that still has both, until n / 2 pairs. Pairs are emitted by
    (homograph, round), the sorted-first wordid first.
    Chinese and Japanese: `texts_homograph_hetero`.
    """
    if lang != "en":
        return texts_homograph_hetero(lang, n, seed, pool)
    if n % 2:
        raise SystemExit(f"[build] homograph: items are sense pairs, n={n} is odd")
    wordids, sentences = read_whd()
    usable = {}
    for (split, hom, wid), rows in sentences.items():
        rx = _homograph_rx(hom)
        keep = [r for r in rows
                if HOMOGRAPH_MIN_CHARS <= len(re.sub(r"\s+", " ", r["sentence"]).strip())
                <= HOMOGRAPH_MAX_CHARS
                and len(rx.findall(r["sentence"])) == 1]
        if keep:
            usable[(split, hom, wid)] = keep
    by_hom, malformed = {}, set()
    for wid, row in sorted(wordids.items()):
        by_hom.setdefault(row["homograph"], []).append(wid)
        if any(c.isdigit() for c in row["pronunciation"]):
            malformed.add(row["homograph"])
    for hom in malformed:
        del by_hom[hom]

    senses = {}                             # homograph -> {wordid: [(split, row)]}
    for hom, wids in sorted(by_hom.items()):
        count = {w: sum(len(usable.get((s, hom, w), ())) for s in ("eval", "train")) for w in wids}
        top = sorted(sorted(wids, key=lambda w: (-count[w], w))[:2])
        if len(top) < 2 or not all(count[w] for w in top):
            continue
        senses[hom] = {}
        for w in top:
            r = rng_for("homograph", lang, seed, hom, w)
            lists = []
            for split in ("eval", "train"):
                rows = [(split, x) for x in usable.get((split, hom, w), ())]
                r.shuffle(rows)
                lists += rows
            senses[hom][w] = lists
    order = sorted(senses)
    rng_for("homograph", lang, seed, "homographs").shuffle(order)
    n_pairs, pairs, rnd = n // 2, [], 0
    while len(pairs) < n_pairs:
        live = [h for h in order if all(len(v) > rnd for v in senses[h].values())]
        if not live:
            raise SystemExit(f"[build] homograph: only {len(pairs)} sense pairs, need {n_pairs}")
        pairs += [(h, rnd) for h in live[:n_pairs - len(pairs)]]
        rnd += 1

    picked = []
    for hom, rnd in sorted(pairs):
        for wid in sorted(senses[hom]):
            split, row = senses[hom][wid][rnd]
            text = re.sub(r"\s+", " ", row["sentence"]).strip()
            m = _homograph_rx(hom).search(text)
            whd = wordids[wid]
            pron = pronunciation(wid, whd["pronunciation"])
            ipa = pron.replace("'", "ˈ")
            picked.append({"text": text, "homograph": hom, "wordid": wid,
                           "pos": whd["label"], "pron_whd": pron,
                           "pron_ipa": ipa,
                           "pron_arpabet": ipa_to_arpabet(pron),
                           "homograph_type": whd["homograph_type"],
                           "span": [m.start(), m.end()],
                           "whd_split": split,
                           "whd_sentence_id": row["sentence_id"],
                           "category": hom})
    gate = homograph_word_gate()
    items = relabel_homograph_items(_homograph_items(lang, n, seed, pool, picked), wordids, gate)
    src = {"kind": "wikipedia_homograph_data", "dir": WHD_DIR,
           "sha256_wordids": sha256_file(os.path.join(REPO, WHD_DIR, "wordids.tsv")),
           "license": "Apache-2.0 (vendor/whd/LICENSE)",
           "min_chars": HOMOGRAPH_MIN_CHARS, "max_chars": HOMOGRAPH_MAX_CHARS,
           "n_pairs": n_pairs, "n_homographs": len({h for h, _ in pairs}),
           "n_candidates": len(senses), "rounds": rnd,
           "selection": "homographs whose two most-sentenced senses (ties by wordid) "
                        "both have a usable sentence, seeded shuffle; round r takes "
                        "sentence r of both senses (eval sentences in a seeded "
                        "shuffle, then train) from every homograph that still has "
                        "both, until n / 2 pairs",
           "order": "minimal pairs by (homograph, round), senses by wordid; the two "
                    "items of a pair share `pair_id`",
           "gold": "`pron_whd` as published, corrected where WHD is wrong (`corrections`); "
                   "`pron_ipa` = it with `'` -> `ˈ`; `pron_arpabet` via the explicit "
                   "IPA->ARPAbet table in the builder (null when a symbol is outside it); "
                   "`span` = char offsets of the homograph in `text`",
           "corrections": {"pronunciation": PRON_FIXES,
                           "sentences": {k: {"wordid": w, "pos": p, "why": why}
                                         for k, (w, p, why) in SENTENCE_FIXES.items()},
                           "excluded": SENTENCE_DROPS},
           "word_gate": {"file": "assets/gop/homograph_word_gate_en.json",
                         "what": "items of a word the grader does not hear reliably on the forced-reading "
                                 "control keep their slot and carry `excluded`: the scorer grades them NA",
                         "words_not_graded": sorted({it["homograph"] for it in items} & set(gate))}}
    return items, src


#: `homograph_hard` (English): the base set whose WHD sentences it never reuses, and the exemplar bank
#: both tested readings of a word must have a usable class in (score_gop.exc_candidates).
HOMOGRAPH_HARD_BASE = "data/homograph_clean/en"
HOMOGRAPH_HARD_EXC_BANK = "assets/gop/exc_bank_en.npz"
#: Word gates, measured on homograph_clean/en on 2026-12-07 (exemplar bank 014c48135a49, bounded spans):
#: hardness = the macro mean over systems of a reading's failure rate on sentence-medial items (every
#: results/*/ and results/_draws/*/* leaf: kokoro, omni_qwen3-tts-0.6b / -1.7b, zonos3-mini_embedding /
#: _reference, zonos3-final steps 6.6k-48.4k pooled as one system); a word's hardness is its harder
#: reading's and must reach 0.20 (at the set-wide medial failure rate, 0.12, read/consummate/articulate
#: filled 119 of 290 pairs and the tier was only ~3 points harder than homograph_clean for zonos3-final).
#: Reliability: EXC's verdict on Kokoro equals the reading Kokoro was fed (misaki G2P,
#: assets/gop/kokoro_homograph_senses_en.json, ties of its mapping resolved by vowel merging then stress
#: position) on >= 90% of >= 5 such items of the word, and each tested reading's held-out-speaker accuracy
#: on human speech (assets/gop/bench_exc_loso_en_reading.json) is >= 0.75.
HOMOGRAPH_HARD_MIN_FAIL, HOMOGRAPH_HARD_KOKORO_MIN, HOMOGRAPH_HARD_KOKORO_N = 0.20, 0.90, 5
HOMOGRAPH_HARD_LOSO_MIN = 0.75
#: The words passing those gates, hardest first: word -> (reading a, reading b, hardness,
#: (failure rate of a, of b), (Kokoro agreements, Kokoro known-answer items), (human accuracy of a, of b)).
#: Left out although it passes: correlate (both readings are dictionary nouns, qual-pron.md 1.5 c).
HOMOGRAPH_HARD_WORDS = {
    "bow": ("bow_nou-knot", "bow_nou-ship", 0.7593, (0.0667, 0.7593), (12, 12), (0.8861, 0.8526)),
    "tear": ("tear_nou", "tear_vrb", 0.7111, (0.0741, 0.7111), (12, 12), (0.8701, 0.7815)),
    "axes": ("axes_nou", "axes_nou-vrb", 0.4139, (0.3289, 0.4139), (12, 12), (0.9048, 0.7624)),
    "bass": ("bass", "bass_corp", 0.3889, (0.2289, 0.3889), (12, 12), (0.8605, 0.9009)),
    "invalid": ("invalid_adj", "invalid_nou", 0.3533, (0.2178, 0.3533), (12, 12), (0.9103, 0.8505)),
    "wound": ("wound_nou-vrb", "wound_vrb", 0.3016, (0.1556, 0.3016), (13, 14), (0.9286, 0.9167)),
    "read": ("read_past", "read_present", 0.2844, (0.1222, 0.2844), (12, 12), (0.8590, 0.8824)),
    "sow": ("sow", "sow_nou", 0.2481, (0.1067, 0.2481), (12, 12), (0.9074, 0.8714)),
    "degenerate": ("degenerate_adj-nou", "degenerate_vrb", 0.2370, (0.0926, 0.2370), (12, 12),
                   (0.9518, 0.8308)),
    "defect": ("defect_nou", "defect_vrb", 0.2361, (0.2361, 0.0278), (12, 12), (0.8021, 0.9608)),
    "wind": ("wind_nou", "wind_vrb", 0.2333, (0.0000, 0.2333), (12, 12), (0.9800, 0.9583)),
    "combine": ("combine_nou", "combine_vrb", 0.2306, (0.2306, 0.0722), (12, 12), (0.9839, 0.9457)),
    "escort": ("escort_nou", "escort_vrb", 0.2143, (0.2000, 0.2143), (13, 14), (0.9459, 0.8605)),
    "content": ("content_adj-nou-vrb", "content_nou", 0.2028, (0.2028, 0.0185), (8, 8), (0.8391, 0.8471)),
    "resume": ("resume_nou", "resume_vrb", 0.1806, (0.1806, 0.1111), (12, 12), (0.9800, 0.9865)),
    "analyses": ("analyses_nou", "analyses_vrb", 0.1759, (0.0889, 0.1759), (12, 12), (0.8939, 0.7895)),
    "convict": ("convict_nou", "convict_vrb", 0.1733, (0.1733, 0.0000), (11, 12), (0.9905, 0.9848)),
    "articulate": ("articulate_adj", "articulate_vrb", 0.1619, (0.1619, 0.0000), (13, 14), (0.8161, 0.9469)),
    "produce": ("produce_nou", "produce_vrb", 0.1489, (0.1489, 0.0000), (12, 12), (0.9533, 0.9682)),
    "compound": ("compound_nou", "compound_vrb", 0.1481, (0.0000, 0.1481), (6, 6), (0.9535, 0.7500)),
    "consummate": ("consummate_adj", "consummate_vrb", 0.1349, (0.1349, 0.0079), (14, 14), (0.7903, 0.9500)),
    "advocate": ("advocate_nou", "advocate_vrb", 0.1289, (0.0000, 0.1289), (11, 12), (0.9769, 0.8174)),
    "refuse": ("refuse_nou", "refuse_vrb", 0.1250, (0.1250, 0.0178), (11, 12), (0.9375, 0.8052)),
    "abuse": ("abuse_nou", "abuse_vrb", 0.1222, (0.0241, 0.1222), (12, 12), (0.9013, 0.9052)),
    "dove": ("dove", "dove_vrb", 0.1222, (0.1089, 0.1222), (12, 12), (0.9739, 0.9626)),
}


def texts_homograph_hard(lang, n, seed, pool):
    """English heteronym minimal pairs on the words systems get wrong and the grader hears right
    (`HOMOGRAPH_HARD_WORDS`, its gates above), in WHD sentences `homograph_clean/en` does not use.

    A word is kept when its table row passes the gates (`HOMOGRAPH_HARD_MIN_FAIL`, `_KOKORO_MIN`,
    `_KOKORO_N`, `_LOSO_MIN`; raising one gives a smaller, harder set) and both its readings have a
    usable class in `HOMOGRAPH_HARD_EXC_BANK`, so no item grades NA. A sentence is usable when it is
    30-250 characters, holds the word exactly once, in lower
    case (a capitalised one is a title or name) and neither first nor last (another word on each side
    of its token), is not used by `HOMOGRAPH_HARD_BASE` and is neither excluded nor relabelled
    (utils.whd). Each reading's sentences are its eval sentences in a seeded shuffle, then its train
    sentences shuffled the same way; pair r of a word is sentence r of both readings. Words are taken
    hardest first (ties by word), each with every pair it has, the last one cut to reach n / 2 pairs.
    Pairs are emitted by (word, pair), the sorted-first wordid first; the item fields are
    `texts_homograph`'s, so scripts/score/score_gop.py grades the set unchanged.
    """
    if lang != "en":
        raise SystemExit(f"[build] homograph_hard: English only, not {lang}")
    if n % 2:
        raise SystemExit(f"[build] homograph_hard: items are sense pairs, n={n} is odd")
    base_path = os.path.join(REPO, HOMOGRAPH_HARD_BASE, "provenance.json")
    if not os.path.isfile(base_path):
        raise SystemExit(f"[build] homograph_hard: build {HOMOGRAPH_HARD_BASE} first (its sentences are excluded)")
    with open(base_path, encoding="utf-8") as f:
        used = {it["whd_sentence_id"] for it in json.load(f)["items"]}
    from utils.awe import ExemplarBank
    bank = ExemplarBank(os.path.join(REPO, HOMOGRAPH_HARD_EXC_BANK))
    wordids, sentences = read_whd()

    def medial(text, m):
        left, right = text[:m.start()], text[m.end():]
        cut = right.find(" ")
        return (re.search(r"\w", left[:left.rfind(" ") + 1]) is not None
                and cut >= 0 and re.search(r"\w", right[cut:]) is not None)

    senses = {}                             # word -> {wordid: [(split, row)]}
    for hom, (wa, wb, hard, _fail, (k_ok, k_n), (la, lb)) in HOMOGRAPH_HARD_WORDS.items():
        if (hard < HOMOGRAPH_HARD_MIN_FAIL or k_n < HOMOGRAPH_HARD_KOKORO_N
                or k_ok < HOMOGRAPH_HARD_KOKORO_MIN * k_n or min(la, lb) < HOMOGRAPH_HARD_LOSO_MIN):
            continue
        if not all(bank.usable(f"hom:{w}") and not any(c.isdigit() for c in wordids[w]["pronunciation"])
                   for w in (wa, wb)):
            continue
        rx = _homograph_rx(hom)
        senses[hom] = {}
        for w in (wa, wb):
            r = rng_for("homograph_hard", lang, seed, hom, w)
            lists = []
            for split in ("eval", "train"):
                rows = []
                for x in sentences.get((split, hom, w), ()):
                    text = re.sub(r"\s+", " ", x["sentence"]).strip()
                    ms = list(rx.finditer(text))
                    sid = x["sentence_id"]
                    if (HOMOGRAPH_MIN_CHARS <= len(text) <= HOMOGRAPH_MAX_CHARS and len(ms) == 1
                            and text[ms[0].start()].islower() and medial(text, ms[0])
                            and sid not in used and sid not in SENTENCE_DROPS and sid not in SENTENCE_FIXES):
                        rows.append((split, x))
                r.shuffle(rows)
                lists += rows
            senses[hom][w] = lists
    order = sorted(senses, key=lambda h: (-HOMOGRAPH_HARD_WORDS[h][2], h))
    n_pairs, take = n // 2, {}
    for hom in order:
        k = min(n_pairs - sum(take.values()), *map(len, senses[hom].values()))
        if k > 0:
            take[hom] = k
    if sum(take.values()) < n_pairs:
        raise SystemExit(f"[build] homograph_hard: only {sum(take.values())} sense pairs, need {n_pairs}")

    picked = []
    for hom in sorted(take):
        for rnd in range(take[hom]):
            for wid in sorted(senses[hom]):
                split, row = senses[hom][wid][rnd]
                text = re.sub(r"\s+", " ", row["sentence"]).strip()
                m = _homograph_rx(hom).search(text)
                whd = wordids[wid]
                pron = pronunciation(wid, whd["pronunciation"])
                picked.append({"text": text, "homograph": hom, "wordid": wid,
                               "pos": whd["label"], "pron_whd": pron,
                               "pron_ipa": pron.replace("'", "ˈ"),
                               "pron_arpabet": ipa_to_arpabet(pron),
                               "homograph_type": whd["homograph_type"],
                               "span": [m.start(), m.end()],
                               "whd_split": split,
                               "whd_sentence_id": row["sentence_id"],
                               "category": hom})
    pick = pick_prompts if n <= len(pool) else pick_prompts_cycled
    prompts = pick(pool, n, rng_for("homograph_hard", lang, seed, "prompts"))
    items = relabel_homograph_items(
        [{"uttid": f"homographhard_{lang}_{i:04d}",
          "pair_id": f"homographhard_{lang}_p{(i + 1) // 2:04d}", **c,
          **{k: p[k] for k in ("source_uttid", "prompt_text", "clean_source_wav")}}
         for i, (c, p) in enumerate(zip(picked, prompts), 1)], wordids, homograph_word_gate())
    src = {"kind": "wikipedia_homograph_data", "dir": WHD_DIR,
           "sha256_wordids": sha256_file(os.path.join(REPO, WHD_DIR, "wordids.tsv")),
           "license": "Apache-2.0 (vendor/whd/LICENSE)",
           "min_chars": HOMOGRAPH_MIN_CHARS, "max_chars": HOMOGRAPH_MAX_CHARS,
           "base_set": HOMOGRAPH_HARD_BASE, "base_provenance_sha256": sha256_file(base_path),
           "exc_bank": HOMOGRAPH_HARD_EXC_BANK,
           "exc_bank_sha256": sha256_file(os.path.join(REPO, HOMOGRAPH_HARD_EXC_BANK)),
           "n_pairs": n_pairs, "n_homographs": len(take), "n_candidates": len(senses),
           "pairs_available": {h: min(map(len, senses[h].values())) for h in order},
           "pairs_taken": {h: take.get(h, 0) for h in order},
           "gates": {"min_fail": HOMOGRAPH_HARD_MIN_FAIL, "kokoro_min": HOMOGRAPH_HARD_KOKORO_MIN,
                     "kokoro_n": HOMOGRAPH_HARD_KOKORO_N, "loso_min": HOMOGRAPH_HARD_LOSO_MIN,
                     "measured_on": "homograph_clean/en, 2026-12-07, exc bank 014c48135a49, span=bounded"},
           "words": {h: {"readings": [ev[0], ev[1]], "hardness": ev[2],
                         "fail_medial": {ev[0]: ev[3][0], ev[1]: ev[3][1]},
                         "kokoro_agree": list(ev[4]),
                         "human_loso_acc": {ev[0]: ev[5][0], ev[1]: ev[5][1]}}
                     for h, ev in HOMOGRAPH_HARD_WORDS.items()},
           "selection": "words of HOMOGRAPH_HARD_WORDS whose two readings have usable exemplar classes, "
                        "hardest first, each with every sense pair it has (sentence r of both readings), "
                        "until n / 2 pairs; sentences unused by the base set, lower-case and sentence-medial",
           "order": "minimal pairs by (homograph, pair), senses by wordid; the two items of a pair share "
                    "`pair_id`",
           "gold": "`pron_whd` as published, corrected where WHD is wrong (`corrections`); "
                   "`pron_ipa` = it with `'` -> `ˈ`; `pron_arpabet` via the explicit "
                   "IPA->ARPAbet table in the builder (null when a symbol is outside it); "
                   "`span` = char offsets of the homograph in `text`",
           "corrections": {"pronunciation": PRON_FIXES,
                           "sentences_excluded": "every sentence of utils.whd SENTENCE_FIXES and SENTENCE_DROPS"}}
    return items, src


def relabel_homograph_items(items, wordids, gate=None):
    """`items` with the WHD corrections of their sentences applied in place (utils.whd), and the word gate.

    A sentence that asks for another reading (SENTENCE_FIXES) gets that reading's wordid and
    pronunciation, the fixed category and `relabel` = {from, why}. A pair whose two members then
    ask for one reading is no minimal pair: both lose `pair_id` (kept as `pair_dissolved`).
    A sentence that cannot test its reading (SENTENCE_DROPS) keeps its slot and pair id and gets
    `excluded` = why: the scorer grades it NA, so its pair drops out of pair accuracy. So does every item of
    a word in `gate` (suite_family_items.homograph_word_gate: {word: why}), unless its sentence is already
    excluded."""
    for it in items:
        sid = it["whd_sentence_id"]
        if sid in SENTENCE_DROPS:
            it["excluded"] = SENTENCE_DROPS[sid]
        elif gate and it["homograph"] in gate:
            it["excluded"] = gate[it["homograph"]]
        fix = SENTENCE_FIXES.get(sid)
        if fix is None:
            continue
        wid, pos, why = fix
        pron = pronunciation(wid, wordids[wid]["pronunciation"])
        it["relabel"] = {"from": it["wordid"], "why": why}
        it.update(wordid=wid, pos=pos, pron_whd=pron, pron_ipa=pron.replace("'", "ˈ"),
                  pron_arpabet=ipa_to_arpabet(pron))
    readings = collections.defaultdict(set)
    for it in items:
        readings[it["pair_id"]].add(it["wordid"])
    for it in items:
        if len(readings[it["pair_id"]]) < 2:
            it["pair_dissolved"] = it.pop("pair_id")
    return items


@functools.lru_cache(maxsize=None)
def hetero_pairs(lang):
    """`{word: [(item, item), ...]}` from the staged set (HETERO_SETS/<lang>.jsonl),
    each pair one word in two readings, in `pair` order. With a
    `HOMOGRAPH_EXC_BANK` (zh), a word is kept only when both its readings are
    usable in the bank (`hom:<word>:<reading>`), so no item is ungradeable."""
    with open(os.path.join(REPO, HETERO_SETS, f"{lang}.jsonl"), encoding="utf-8") as f:
        staged = [json.loads(line) for line in f if line.strip()]
    by = {}
    for it in staged:
        by.setdefault(it["word"], {}).setdefault(it["pair"], []).append(it)
    bank = None
    if lang in HOMOGRAPH_EXC_BANK:
        from utils.awe import ExemplarBank
        bank = ExemplarBank(os.path.join(REPO, HOMOGRAPH_EXC_BANK[lang]))
    out = {}
    for w in sorted(by):
        pairs = [tuple(sorted(by[w][k], key=lambda x: x["gold"])) for k in sorted(by[w])]
        for p in pairs:
            if len(p) != 2 or p[0]["gold"] == p[1]["gold"]:
                raise SystemExit(f"[build] homograph {lang}: {w!r} pair {p[0]['pair']} is not "
                                 "two readings of the word")
        if bank is not None:
            prons = {r["id"]: r["pron"] for r in pairs[0][0]["readings"]}
            golds = {it["gold"] for p in pairs for it in p}
            if not all(bank.usable(f"hom:{w}:{prons[g]}") for g in golds):
                continue
        out[w] = pairs
    return out


def texts_homograph_hetero(lang, n, seed, pool):
    """Chinese and Japanese heteronym minimal pairs from the staged set
    (`hetero_pairs`): human-labelled or human-written sentences (zh: CPP, Chinese
    Wikipedia; ja: Beam-JA-Yomi, ja-tts-g2p-bench, English Wiktionary usage
    examples, Aozora); the staged set fixes words, sentences, pairs and gold.
    Words are shuffled and pairs taken round-robin over them (pair 0 of every word,
    then pair 1, ...) up to `HOMOGRAPH_MAX_PAIRS` (ja: every pair), then emitted in
    (word, pair) order, two consecutive items per pair sharing `pair_id`. `wordid`
    is `<word>:<reading>` (pinyin with tone number for zh, kana for ja) and `senses`
    lists every reading of the word, so the scorer needs no external inventory.
    Japanese items also carry `gold_pron`, the sentence's katakana with the gold
    reading tagged `<...>` (HETERO_SETS/ja_pron.json, scripts/analysis/homograph_kana_check.py
    pron): the kana-transcription grade's gold.
    """
    path = os.path.join(REPO, HETERO_SETS, f"{lang}.jsonl")
    by_word = hetero_pairs(lang)
    order = sorted(by_word)
    rng_for("homograph", lang, seed, "homographs").shuffle(order)
    robin = [(w, k) for k in range(max(map(len, by_word.values()), default=0))
             for w in order if k < len(by_word[w])]
    cap = min(len(robin), HOMOGRAPH_MAX_PAIRS.get(lang, len(robin)))
    if n % 2 or n // 2 > cap:
        raise SystemExit(f"[build] homograph {lang}: n={n}; the staged set gives {cap} pairs "
                         "(n must be even, at most 2 x pairs)")
    chosen = sorted(robin[:n // 2])
    kana = {}
    if lang == "ja":
        with open(os.path.join(REPO, HETERO_SETS, "ja_pron.json"), encoding="utf-8") as f:
            kana = json.load(f)["items"]
    picked = []
    for w, k in chosen:
        for it in by_word[w][k]:
            s, e = it["span"]
            if it["text"][s:e].lower() != it["word"].lower():
                raise SystemExit(f"[build] homograph {lang}: span of {it['word']!r} does not match its text")
            senses = [{"wordid": f"{it['word']}:{r['pron']}", "pron": r["pron"], "pron_ipa": r.get("ipa"),
                       **({"tone": r["tone"]} if "tone" in r else {}),
                       **({"pron_kana": kana[it["text"]]["readings"][r["id"]]} if lang == "ja" else {})}
                      for r in it["readings"]]
            gold = next(r for r in it["readings"] if r["id"] == it["gold"])
            picked.append({"text": it["text"], "homograph": it["word"],
                           "wordid": f"{it['word']}:{gold['pron']}", "pos": "",
                           "pron_ipa": gold.get("ipa"), "gloss": gold["gloss"],
                           **({"pinyin": gold["pron"], "tone": gold["tone"]} if lang == "zh" else {}),
                           **({"gold_pron": kana[it["text"]]["gold_pron"]} if lang == "ja" else {}),
                           "senses": senses, "span": [s, e], "source": it["source"],
                           "category": it["word"]})
    items = _homograph_items(lang, n, seed, pool, picked)
    words = {w for w, _ in chosen}
    src = {"kind": "hetero_sets", "path": f"{HETERO_SETS}/{lang}.jsonl",
           "sha256": sha256_file(path), "builder": "scripts/prep/build_hetero_candidates.py",
           "license": sorted({it["license"] for w in words for p in by_word[w] for it in p}),
           "n_pairs": n // 2, "n_homographs": len(words),
           "n_staged_pairs": len(robin), "max_pairs": HOMOGRAPH_MAX_PAIRS.get(lang),
           "selection": "seeded word shuffle, pairs round-robin over words (pair 0 of every "
                        "word, then pair 1, ...)"
                        + (f"; words whose two readings are both usable in "
                           f"{HOMOGRAPH_EXC_BANK[lang]} only" if lang in HOMOGRAPH_EXC_BANK else ""),
           "order": "minimal pairs by (word, pair), readings by id; the two items of a pair "
                    "share `pair_id`",
           "gold": "`wordid` = <word>:<reading>; `pron_ipa` = the reading's segmental IPA "
                   "(zh: from pinyin, tone in `tone`; ja: none); `senses` = every reading; `span` = "
                   "char offsets of the word in `text`; ja: `gold_pron` = OpenJTalk katakana of the "
                   "sentence with the gold reading tagged, `senses[].pron_kana` = each reading in "
                   "that spelling"}
    if lang in HOMOGRAPH_EXC_BANK:
        src["exc_bank_sha256"] = sha256_file(os.path.join(REPO, HOMOGRAPH_EXC_BANK[lang]))
    if lang == "ja":
        src["gold_pron_file"] = f"{HETERO_SETS}/ja_pron.json"
        src["gold_pron_sha256"] = sha256_file(os.path.join(REPO, HETERO_SETS, "ja_pron.json"))
    return items, src


FAMILY_N["homograph"] = {
    "en": 2 * HOMOGRAPH_MAX_PAIRS["en"],
    **{lang: 2 * min(sum(map(len, hetero_pairs(lang).values())),
                     HOMOGRAPH_MAX_PAIRS.get(lang, math.inf))
       for lang in ("zh", "ja")}}


# --------------------------------------------------------------------------
# Text family: nsw (numbers and written forms, nine languages)
# --------------------------------------------------------------------------
NSW_CARRIERS = "assets/nsw/carriers_{lang}.jsonl"


def texts_nsw(lang, n, seed, pool):
    """One written form per item in an authored carrier sentence of `lang`.

    Per class, the carriers are shuffled (`rng_for(..., cls, "carriers")`) and
    dealt in that order, re-dealt when a class has fewer carriers than items,
    and the values are drawn from `rng_for(..., cls, "values")`
    (`utils.nsw_items.draw_value`; an author never chooses a value). Items
    alternate classes in `CLASSES` order, so any prefix of 12 is balanced.
    English items also carry the norm-family gold (`nsw`, `accepted_spoken`),
    so `utils/norm_eval` grades them.
    """
    from utils import nsw_items as NI                      # noqa: E402
    from utils.nsw_carriers import load_carriers as load_nsw_carriers  # noqa: E402
    path = os.path.join(REPO, NSW_CARRIERS.format(lang=lang))
    if not os.path.isfile(path):
        raise SystemExit(f"[build] nsw/{lang}: no carrier file at {rel(path)}; freeze the "
                         f"drafts with `python -m utils.nsw_carriers freeze "
                         f"assets/nsw/drafts/{lang} {rel(path)} --lang {lang}`")
    carriers = load_nsw_carriers(lang)
    per = n // len(NI.CLASSES)
    if per * len(NI.CLASSES) != n:
        raise SystemExit(f"[build] nsw/{lang}: n={n} is not a multiple of {len(NI.CLASSES)}")
    decks, values = {}, {}
    for cls in NI.CLASSES:
        recs = list(carriers.get(cls, []))
        if not recs:
            raise SystemExit(f"[build] nsw/{lang}: no admitted {cls} carriers in {rel(path)}")
        rng_for("nsw", lang, seed, cls, "carriers").shuffle(recs)
        decks[cls] = [recs[k % len(recs)] for k in range(per)]
        vrng = rng_for("nsw", lang, seed, cls, "values")
        values[cls] = [NI.draw_value(vrng, cls, lang) for _ in range(per)]
    prompts = pick_prompts_cycled(pool, n, rng_for("nsw", lang, seed, "prompts"))
    items = []
    for k in range(per):
        for cls in NI.CLASSES:
            rec = decks[cls][k]
            value, written = values[cls][k]
            p = prompts[len(items)]
            carrier = rec["carrier"]
            it = {"uttid": f"nsw_{lang}_{len(items) + 1:04d}",
                  "text": carrier.replace("{}", written), "class": cls, "category": cls,
                  "carrier": carrier, "written": written, "value": value,
                  "domain": rec.get("domain", ""), "author": rec.get("author", ""),
                  **{f: p[f] for f in ("source_uttid", "prompt_text", "clean_source_wav")}}
            if lang == "en":
                # the fields utils/nsw_carriers' probes grade (utils/norm_eval gold)
                it.update({**NI.en_norm_fields(carrier, cls, value), "semiotic_class": cls})
            items.append(it)
    available = {c: len(carriers.get(c, [])) for c in NI.CLASSES}
    src = {"kind": "nsw_authored_carriers", "carriers": rel(path),
           "carriers_sha256": sha256_file(path), "carriers_available": available,
           "per_class": per,
           "carrier_shortfall": {c: per - a for c, a in available.items() if a < per},
           "classes": list(NI.CLASSES),
           "grader": ({c: NI.EN_GRADER[c] for c in NI.CLASSES}
                      if lang == "en" else "utils.nsw_value.grade"),
           "selection": "per class: carriers in a seeded order (re-dealt when fewer than "
                        "items), values drawn by utils.nsw_items.draw_value; items "
                        "alternate classes; FLEURS-R prompts in seeded cycles"}
    return items, src


def texts_nsw_hard(lang, n, seed, pool):
    """`nsw_hard`: the English nsw carriers with hard-tier values
    (`utils.nsw_items.draw_value(..., tier="hard")`) in the class counts of
    `utils.nsw_items.HARD_PER_CLASS`. Per class the carriers are dealt in a seeded order
    (re-dealt when fewer than items) and the values drawn from their own seeded stream;
    items take the classes round-robin, so any prefix keeps the class mix."""
    from utils import nsw_items as NI                      # noqa: E402
    from utils.nsw_carriers import load_carriers as load_nsw_carriers  # noqa: E402
    total = sum(NI.HARD_PER_CLASS.values())
    if n != total:
        raise SystemExit(f"[build] nsw_hard/{lang}: n={n}, the hard tier has {total} items")
    path = os.path.join(REPO, NSW_CARRIERS.format(lang=lang))
    carriers = load_nsw_carriers(lang)
    queues = {}
    for cls, k in NI.HARD_PER_CLASS.items():
        recs = list(carriers.get(cls, []))
        if not recs:
            raise SystemExit(f"[build] nsw_hard/{lang}: no admitted {cls} carriers in {rel(path)}")
        rng_for("nsw_hard", lang, seed, cls, "carriers").shuffle(recs)
        vrng = rng_for("nsw_hard", lang, seed, cls, "values")
        queues[cls] = [(recs[i % len(recs)], NI.draw_value(vrng, cls, lang, tier="hard"))
                       for i in range(k)]
    order = []
    while any(queues.values()):
        for cls in NI.HARD_PER_CLASS:
            if queues[cls]:
                order.append((cls, *queues[cls].pop(0)))
    prompts = pick_prompts_cycled(pool, n, rng_for("nsw_hard", lang, seed, "prompts"))
    items = []
    for (cls, rec, (value, written)), p in zip(order, prompts):
        carrier = rec["carrier"]
        it = {"uttid": f"nswhard_{lang}_{len(items) + 1:04d}",
              "text": carrier.replace("{}", written), "class": cls, "category": cls,
              "carrier": carrier, "written": written, "value": value,
              "domain": rec.get("domain", ""), "author": rec.get("author", ""),
              **{f: p[f] for f in ("source_uttid", "prompt_text", "clean_source_wav")}}
        it.update({**NI.en_norm_fields(carrier, cls, value), "semiotic_class": cls})
        items.append(it)
    src = {"kind": "nsw_authored_carriers", "tier": "hard", "carriers": rel(path),
           "carriers_sha256": sha256_file(path), "per_class": dict(NI.HARD_PER_CLASS),
           "units": list(NI.HARD_UNITS), "classes": list(NI.HARD_PER_CLASS),
           "grader": {c: NI.EN_GRADER[c] for c in NI.HARD_PER_CLASS},
           "selection": "per class: carriers in a seeded order (re-dealt when fewer than "
                        "items), values drawn by utils.nsw_items.draw_value(tier='hard'); "
                        "items take the classes round-robin; FLEURS-R prompts in seeded "
                        "cycles"}
    return items, src


# --------------------------------------------------------------------------
# Text family: names
# --------------------------------------------------------------------------
#: The authored English carriers, admitted by `utils.name_carriers.check_carrier`
#: (the name never opens the sentence, so the ASR has left context; no other
#: capitalized word, so the name is the only proper noun) and frozen by
#: `python -m utils.name_carriers freeze`.
NAMES_CARRIERS = "assets/names/carriers.jsonl"
#: Within an origin, names are drawn from its most notable `NAMES_TOP_K` of a
#: type (Wikidata sitelinks for persons, population for places): a name
#: nobody has heard of has no pronunciation anyone could check.
NAMES_TOP_K = 60
NAMES_MAX_CHARS = 40
#: One place per this many items, the rest persons (1,500 -> 1,125 + 375).
NAMES_PLACE_EVERY = 4


def _latin_name(name):
    """A name an English sentence can carry: Latin letters (diacritics allowed),
    spaces, hyphens, apostrophes and periods only."""
    if not 2 <= len(name) <= NAMES_MAX_CHARS or not re.fullmatch(r"[\w .'’-]+", name):
        return False
    return all("LATIN" in unicodedata.name(c, "") for c in name if c.isalpha()) \
        and not any(c.isdigit() or c == "_" for c in name)


def read_names_inventory():
    path = os.path.join(REPO, NAMES_INVENTORY)
    if not os.path.exists(path):
        raise SystemExit(f"[build] names: no inventory at {NAMES_INVENTORY}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()], path


def texts_names(lang, n, seed, pool):
    """Person and place names stratified over origins, in authored English carriers.

    Origins are visited in a seeded order, round-robin, one name per origin per
    round, so the set spreads over as many origins as it has room for before
    any origin gets a second name. Persons and places are interleaved
    (three persons, one place) so any prefix of the set is balanced too. Each
    item takes the next carrier of its type from that type's seeded shuffle of
    `NAMES_CARRIERS`, reshuffled and dealt again when the deck runs out. The set
    is larger than the prompt pool, so prompts come from `pick_prompts_cycled`.
    """
    carriers_path = os.path.join(REPO, NAMES_CARRIERS)
    if not os.path.exists(carriers_path):
        raise SystemExit(f"[build] names: no carrier file at {NAMES_CARRIERS}; author "
                         f"drafts in assets/names/drafts/ and run `{NAME_CARRIERS_FREEZE}`")
    carriers = load_name_carriers(carriers_path)
    for ntype, recs in carriers.items():
        if not recs:
            raise SystemExit(f"[build] names: no {ntype} carriers in {NAMES_CARRIERS}")
    rows, path = read_names_inventory()
    n_place = n // NAMES_PLACE_EVERY
    want = {"person": n - n_place, "place": n_place}
    rng = rng_for("names", lang, seed, "names")
    picked = {}
    for ntype in ("person", "place"):
        by_origin = {}
        for r in rows:
            if r["name_type"] == ntype and _latin_name(r["name"]):
                by_origin.setdefault(r["origin"], []).append(r)
        for origin, rs in by_origin.items():
            rs.sort(key=lambda r: (-(r.get("notability") or 0), r["source_id"]))
            seen, top = set(), []
            for r in rs:
                if r["name"].casefold() not in seen:
                    seen.add(r["name"].casefold())
                    top.append(r)
            top = top[:NAMES_TOP_K]
            rng.shuffle(top)
            by_origin[origin] = top
        origins = sorted(by_origin)
        rng.shuffle(origins)
        out, depth, used = [], 0, set()
        while len(out) < want[ntype] and any(len(by_origin[o]) > depth for o in origins):
            for o in origins:
                if depth < len(by_origin[o]) and len(out) < want[ntype]:
                    r = by_origin[o][depth]
                    if r["name"].casefold() not in used:
                        used.add(r["name"].casefold())
                        out.append(r)
            depth += 1
        if len(out) < want[ntype]:
            raise SystemExit(f"[build] names: only {len(out)} usable {ntype} names "
                             f"in {NAMES_INVENTORY}, need {want[ntype]}")
        picked[ntype] = out

    decks = {t: [] for t in carriers}
    deal_rng = {t: rng_for("names", lang, seed, t, "carriers") for t in carriers}
    seq, k = [], {"person": 0, "place": 0}
    for i in range(n):
        ntype = ("place" if i % NAMES_PLACE_EVERY == NAMES_PLACE_EVERY - 1
                 and k["place"] < n_place else "person")
        r = picked[ntype][k[ntype]]
        k[ntype] += 1
        if not decks[ntype]:
            decks[ntype] = list(carriers[ntype])
            deal_rng[ntype].shuffle(decks[ntype])
            decks[ntype].reverse()
        rec = decks[ntype].pop()
        carrier = rec["carrier"]
        text = carrier.replace("{}", r["name"])
        start = carrier.index("{}")
        seq.append({"text": text, "name": r["name"],
                    "name_native": r.get("name_native"), "name_type": ntype,
                    "origin": r["origin"], "origin_kind": r.get("origin_kind"),
                    "source_id": r["source_id"], "name_source": r.get("source"),
                    "ipa": r.get("ipa"), "ipa_source": r.get("ipa_source"),
                    "carrier": carrier, "domain": rec.get("domain", ""),
                    "author": rec.get("author", ""),
                    "span": [start, start + len(r["name"])], "category": ntype})

    prompts = pick_prompts_cycled(pool, n, rng_for("names", lang, seed, "prompts"))
    items = []
    for i, (c, p) in enumerate(zip(seq, prompts), 1):
        items.append({"uttid": f"names_{lang}_{i:04d}", **c,
                      **{k2: p[k2] for k2 in
                         ("source_uttid", "prompt_text", "clean_source_wav")}})
    # `pron`: the pronunciation contract of the names with an authored, Kokoro-checked reading
    # (assets/names/readings_en.jsonl), graded by scripts/score/score_irregular.py --contract pron
    readings = names_readings()
    for it in items:
        contract = names_pron(it, readings)
        if contract is not None:
            it["pron"] = contract
    carrier_uses = collections.Counter((c["name_type"], c["carrier"]) for c in seq)
    prompt_uses = collections.Counter(p["source_uttid"] for p in prompts)
    src = {"kind": "names_in_carriers", "inventory": NAMES_INVENTORY,
           "sha256": sha256_file(path), "n_inventory_rows": len(rows),
           "origin_code": "ISO 3166-1 alpha-2 country (inventory `origin`)",
           "source_id": "Wikidata QID (persons) or GeoNames id (places)",
           "n_person": want["person"], "n_place": want["place"],
           "n_origins": len({c["origin"] for c in seq}),
           "top_k_per_origin": NAMES_TOP_K, "max_chars": NAMES_MAX_CHARS,
           "carriers": NAMES_CARRIERS, "carriers_sha256": sha256_file(carriers_path),
           "carriers_available": {t: len(recs) for t, recs in carriers.items()},
           "carriers_needed": dict(want),
           "carrier_max_uses": {t: max(u for (tt, _), u in carrier_uses.items() if tt == t)
                                for t in carriers if want[t]},
           "validator": "utils/name_carriers.py check_carrier",
           "selection": "seeded origin order, round-robin one name per origin "
                        "per round, from each origin's most notable names",
           "order": "three persons then one place, repeating; carriers dealt per "
                    "name type from a seeded shuffle, reshuffled when exhausted "
                    "(reused cyclically when fewer than needed); `span` = char "
                    "offsets of the name in `text`",
           "prompt_reuse": {"distinct_prompts": len(prompt_uses),
                            "max_uses": max(prompt_uses.values()),
                            "min_uses": min(prompt_uses.values())}}
    return items, src


# --------------------------------------------------------------------------
# Text family: emotion
# --------------------------------------------------------------------------
_CV3_EMOTION_UID = re.compile(r"(%s)_(%s)_uttid_\d+" % ("|".join(EMOTIONS),
                                                       "|".join(EMOTION_LEVELS)))


def texts_emotion(lang, n, seed, pool):
    """CV3-Eval's emotion set as published: prompt, its transcript and the
    emotion-congruent target, in CV3 order. Nothing is sampled, so the seed has
    no effect; the clean set's imported copy is the clean original."""
    if n > len(pool):
        raise SystemExit(f"[build] emotion/{lang}: CV3 has {len(pool)} items, need {n}")
    clean_dir = os.path.join(set_dir("emotion", "clean", lang), "waveform")
    items = []
    for i, p in enumerate(pool[:n], 1):
        m = _CV3_EMOTION_UID.fullmatch(p["cv3_uttid"])
        if not m:
            raise SystemExit(f"[build] emotion/{lang}: cannot parse CV3 uttid "
                             f"{p['cv3_uttid']!r}")
        emo, level = m.groups()
        uid = f"emotion_{lang}_{i:04d}"
        items.append({"uttid": uid, "text": p["source_text"],
                      "prompt_text": p["prompt_text"],
                      "source_uttid": p["cv3_uttid"], "cv3_uttid": p["cv3_uttid"],
                      "emotion": emo, "level": level, "category": f"{emo}·{level}",
                      "cv3_source_wav": p["cv3_source_wav"],
                      "import_source": p["cv3_source_abs"],
                      "clean_source_wav": rel(os.path.join(clean_dir, uid + ".wav"))})
    src = {"kind": "cv3_emotion_zeroshot", "set": f"{CV3_ROOT}/{CV3_EMOTION}/{lang}",
           "sha256_text": sha256_file(os.path.join(
               os.path.expanduser(CV3_ROOT), CV3_EMOTION, lang, "text")),
           "emotions": list(EMOTIONS), "levels": list(EMOTION_LEVELS),
           "selection": "every item, CV3 uttid order; emotion and level parsed "
                        "from the CV3 uttid (`<emotion>_<level>_uttid_<k>`)"}
    return items, src


# --------------------------------------------------------------------------
# Prompt-robustness families: vbsent (In-The-Wild, YODAS3), emotionx (ESD)
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _itw_manifest():
    """{(lang, uid): row} of the In-The-Wild selection manifest (raw TSV: captions
    contain '"', so no quoting)."""
    with open(os.path.join(REPO, ITW_MANIFEST), encoding="utf-8", newline="") as f:
        return {(r["lang"], r["uid"]): r
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


@functools.lru_cache(maxsize=None)
def yodas3_pool(lang):
    """The `data/in-the-wild/<lang>` items that have a held-out target recording
    (`target_wav.scp`), in uid order.

    YODAS3 has no speaker ids, so a video is the speaker: each row is the item's
    prompt clip, its target text and the real recording of that text, two
    non-overlapping segments of one video >= 1 s apart (`PAIR_GAP_MS`,
    scripts/prep/prepare_yodas3.py make_pairs), joined to the selection manifest
    for the segment bounds.
    """
    base = os.path.join(REPO, ITW_SET, lang)
    if not os.path.isfile(os.path.join(base, "text")):
        raise SystemExit(f"[build] no In-The-Wild set at {ITW_SET}/{lang}")
    manifest = _itw_manifest()
    text = dict(read_pairs(os.path.join(base, "text")))
    ptext = dict(read_pairs(os.path.join(base, "prompt_text")))
    target = dict(read_pairs(os.path.join(base, "target_wav.scp")))
    pool = []
    for uid, wav in read_pairs(os.path.join(base, "prompt_wav.scp")):
        r = manifest.get((lang, uid))
        if r is None or uid not in text or uid not in ptext or uid not in target:
            continue
        pool.append({"source_uttid": uid, "text": text[uid], "prompt_text": ptext[uid],
                     "prompt_wav": os.path.join(base, "waveform", os.path.basename(wav.strip())),
                     "speaker": r["video"], "prompt_vid": r["video"],
                     "prompt_seg": f"{r['prompt_start_ms']}-{r['prompt_end_ms']}",
                     "target_vid": r["video"],
                     "target_seg": f"{r['target_start_ms']}-{r['target_end_ms']}",
                     "target_start": int(r["target_start_ms"]) / 1000.0,
                     "target_end": int(r["target_end_ms"]) / 1000.0,
                     "target_wav": f"{ITW_SET}/{lang}/target_wav/{uid}.wav"})
    pool.sort(key=lambda p: natural_key(p["source_uttid"]))
    return tuple(pool)


def texts_vbsent(lang, n, seed, pool):
    """In-The-Wild (YODAS3) sentences with their own prompts; the speaker reference
    is the prompt speaker's own reading of the target text, same video, a distinct
    segment.

    A seeded sample of `n` pool items in pool order. `spk_ref_source` is the held-out
    target recording (`data/in-the-wild/<lang>/target_wav/<uid>.wav`, the segment
    `start`-`end` s of the video); the clean set copies it into `spk_ref/`
    (`write_spk_ref`).
    """
    if n > len(pool):
        raise SystemExit(f"[build] vbsent/{lang}: {len(pool)} usable In-The-Wild items, need {n}")
    picked = sorted(rng_for("vbsent", lang, seed, "items").sample(range(len(pool)), n))
    clean_dir = os.path.join(set_dir("vbsent", "clean", lang), "waveform")
    items = []
    for i, k in enumerate(picked, 1):
        p = pool[k]
        uid = f"vbsent_{lang}_{i:04d}"
        items.append({"uttid": uid, "text": p["text"], "prompt_text": p["prompt_text"],
                      "source_uttid": p["source_uttid"],
                      "speaker": p["speaker"], "category": p["speaker"],
                      "prompt_vid": p["prompt_vid"], "prompt_seg": p["prompt_seg"],
                      "target_vid": p["target_vid"], "target_seg": p["target_seg"],
                      "import_source": p["prompt_wav"],
                      "spk_ref_source": {"path": p["target_wav"],
                                         "start": p["target_start"], "end": p["target_end"]},
                      "clean_source_wav": rel(os.path.join(clean_dir, uid + ".wav"))})
    src = {"kind": "yodas3", "set": f"{ITW_SET}/{lang}",
           "sha256_text": sha256_file(os.path.join(REPO, ITW_SET, lang, "text")),
           "manifest": ITW_MANIFEST, "pool": len(pool),
           "selection": f"seeded sample of {n} of the {len(pool)} items with a held-out "
                        "target recording, uid order",
           "spk_ref": "the target text's own recording by the prompt speaker: the same "
                      "video, a distinct segment >= 1 s from the prompt "
                      "(data/in-the-wild/<lang>/target_wav), copied into "
                      "data/vbsent_clean/<lang>/spk_ref/ at 16 kHz"}
    return items, src


def write_spk_ref(family, cond, lang, out, items):
    """`spk_ref_wav.scp` of a `vbsent` set: each item's same-speaker reference
    recording. The clean set copies the held-out target recordings into its
    `spk_ref/` (16 kHz mono PCM_16, verbatim when already so); every other
    condition points at them (an `xling` item at its partner prompt's)."""
    if cond == "clean":
        sdir = os.path.join(out, "spk_ref")
        if os.path.isdir(sdir):
            shutil.rmtree(sdir)
        os.makedirs(sdir)
        for it in items:
            import_prompt(os.path.join(REPO, it["spk_ref_source"]["path"]),
                          os.path.join(sdir, it["uttid"] + ".wav"), item_id=it["uttid"])
    for it in items:
        src_lang = it.get("xling_prompt_lang", lang)
        src_uid = it.get("prompt_source_uttid", it["uttid"])
        it["spk_ref_wav"] = rel(os.path.join(set_dir(family, "clean", src_lang), "spk_ref",
                                             src_uid + ".wav"))
    write_lines(os.path.join(out, "spk_ref_wav.scp"),
                [(it["uttid"], it["spk_ref_wav"]) for it in items])


@functools.lru_cache(maxsize=None)
def esd_pool(lang):
    """ESD's angry / happy / sad utterances of `lang` (VoxBox metadata) whose wav
    is on disk, in index order."""
    if not os.path.isfile(ESD_META):
        raise SystemExit(f"[build] no ESD metadata at {ESD_META} (set ESD_META)")
    pool = []
    with open(ESD_META, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            emo = ESD_EMOTIONS.get(r["emotion"])
            if r["language"] != lang or emo is None:
                continue
            wav = os.path.join(ESD_AUDIO, r["index"].split("_")[1], r["index"] + ".wav")
            if not os.path.isfile(wav):
                continue
            pool.append({"esd_index": r["index"], "emotion": emo,
                         "text": r["text"].strip(), "wav": wav})
    pool.sort(key=lambda p: p["esd_index"])
    return tuple(pool)


def texts_emotionx(lang, n, seed, pool):
    """ESD acted emotion: `n / 3` prompts per emotion, items alternating angry,
    happy, sad. The target text is another ESD sentence of the language, never
    the prompt's own, dealt from a seeded shuffle of the distinct sentences and
    re-dealt only once the shuffle is used up."""
    per = n // len(EMOTIONS)
    if per * len(EMOTIONS) != n:
        raise SystemExit(f"[build] emotionx/{lang}: n={n} is not a multiple of {len(EMOTIONS)}")
    by_emo = {}
    for e in EMOTIONS:
        rows = [p for p in pool if p["emotion"] == e]
        if len(rows) < per:
            raise SystemExit(f"[build] emotionx/{lang}: {len(rows)} {e} prompts, need {per}")
        by_emo[e] = rng_for("emotionx", lang, seed, e).sample(rows, per)
    sentences = sorted({p["text"] for p in pool})
    deal_rng = rng_for("emotionx", lang, seed, "texts")
    deck = []
    clean_dir = os.path.join(set_dir("emotionx", "clean", lang), "waveform")
    items = []
    for k in range(per):
        for e in EMOTIONS:
            p = by_emo[e][k]
            if not deck:
                deck = sentences[:]
                deal_rng.shuffle(deck)
            # the prompt's own sentence is set aside for the next item
            j = next((i for i, s in enumerate(deck) if s != p["text"]), None)
            if j is None:
                deck += sentences[:]
                j = next(i for i, s in enumerate(deck) if s != p["text"])
            text = deck.pop(j)
            uid = f"emotionx_{lang}_{len(items) + 1:04d}"
            items.append({"uttid": uid, "text": text, "prompt_text": p["text"],
                          "source_uttid": p["esd_index"], "esd_index": p["esd_index"],
                          "emotion": e, "level": "acted", "category": e,
                          "import_source": p["wav"],
                          "clean_source_wav": rel(os.path.join(clean_dir, uid + ".wav"))})
    src = {"kind": "esd", "metadata": ESD_META, "audio": ESD_AUDIO,
           "license": ESD_LICENSE, "emotions": list(EMOTIONS), "per_emotion": per,
           "pool": {e: sum(p["emotion"] == e for p in pool) for e in EMOTIONS},
           "n_sentences": len(sentences),
           "selection": "per emotion a seeded sample of prompts; items alternate "
                        "angry, happy, sad; target text dealt from a seeded shuffle of the "
                        "language's distinct ESD sentences, never the prompt's own"}
    return items, src


# --------------------------------------------------------------------------
# Text families: dialogue (MELD), multidialog (MultiDialog)
# --------------------------------------------------------------------------
def _in_window(window, seconds):
    return seconds is not None and window[0] <= seconds <= window[1]


def _window(by_id, conv, end, k):
    """Turns `end-k .. end-1` of `conv`, chronological, or None when one is
    missing or outside the context duration windows."""
    ctx = [by_id.get((conv, u)) for u in range(end - k, end)]
    if any(c is None or not c["text"] or not _in_window(DIALOGUE_CONTEXT_TURN_S, c["duration_s"])
           for c in ctx):
        return None
    if sum(c["duration_s"] for c in ctx) > DIALOGUE_CONTEXT_TOTAL_S:
        return None
    return ctx


def _dialogue_context(t, by_id):
    """The `min(3, utt)` turns right before pool row `t` (`_window`)."""
    return _window(by_id, t["conv"], t["utt"], min(DIALOGUE_MAX_CONTEXT, t["utt"]))


def _windows_by_speakers(pool, by_id):
    """Every valid 1-3 turn context window of the pool, keyed by its speaker
    sequence, in `(conv, utt)` order: the mismatched-context candidates."""
    out = collections.defaultdict(list)
    for r in pool:
        for k in range(1, min(DIALOGUE_MAX_CONTEXT, r["utt"]) + 1):
            w = _window(by_id, r["conv"], r["utt"], k)
            if w is not None:
                out[tuple(c["speaker"] for c in w)].append(w)
    return out


def _mismatch_context(family, t, ctx, windows, lang, seed):
    """The control context of target `t`: a seeded pick among the windows of
    another conversation whose speakers are `ctx`'s, in the same order -- the
    same voices saying something else. None when there is none."""
    cands = [w for w in windows.get(tuple(c["speaker"] for c in ctx), ())
             if w[0]["conv"] != t["conv"]]
    return rng_for(family, lang, seed, "mismatch", t["id"]).choice(cands) if cands else None


def _dialogue_prompt(family, t, neutral, lang, seed):
    """The voice prompt of target `t`: a seeded pick among `neutral` (the
    speaker's neutral 2-10 s rows, `(conv, utt)` order) outside `t`'s
    conversation, same group (MELD: episode) first; a pick whose `short` cut is
    silent is dropped and drawn again. None when nothing is left."""
    rng = rng_for(family, lang, seed, "prompt", t["id"])
    cands = [r for r in neutral if r["conv"] != t["conv"]]
    dropped = set()
    for tier in ([r for r in cands if r["group"] == t["group"]], cands):
        left = [r for r in tier if r["id"] not in dropped]
        while left:
            p = rng.choice(left)
            if not _short_prompt_silent(p["path"]):
                return p
            dropped.add(p["id"])
            left.remove(p)
    return None


def _dialogue_corpus(family, pool):
    """The corpus half of a dialogue family's provenance `text_source`."""
    if family in ("dialogue", "dialogueroll"):
        splits = ("test",) if family == "dialogue" else MELD_ROLL_SPLITS
        csvs = [f"{MELD_DIR}/{s}_sent_emo.csv" for s in splits]
        if family == "dialogue":
            files = {"csv": MELD_CSV, "sha256_csv": sha256_file(os.path.join(REPO, MELD_CSV)),
                     "audio": MELD_AUDIO, "split": "test"}
        else:
            files = {"csv": csvs,
                     "sha256_csv": [sha256_file(os.path.join(REPO, c)) for c in csvs],
                     "audio": [f"{MELD_DIR}/audio/{s}" for s in splits],
                     "split": list(splits)}
        return {"kind": "meld", **files, "license": MELD_LICENSE,
                "emotion_map": MELD_EMOTION_MAP,
                "target_speakers": "one named person (not All / Both / 'X and Y')"}
    meta = f"{MULTIDIALOG_DIR}/metadata.jsonl"
    return {"kind": "multidialog", "metadata": meta,
            "sha256_metadata": sha256_file(os.path.join(REPO, meta)),
            "audio": f"{MULTIDIALOG_DIR}/audio",
            "splits": sorted({r["id"].split("/")[0] for r in pool}),
            "license": MULTIDIALOG_LICENSE, "emotion_map": MULTIDIALOG_EMOTION_MAP,
            "target_speakers": list(MULTIDIALOG_GOLD_ACTORS)}


def _usable_target(r):
    """A turn that may be a target: past the first of its conversation, by one
    target speaker, `DIALOGUE_TARGET_S` long, at least `DIALOGUE_MIN_WORDS` words."""
    return (r["utt"] >= 1 and r["target_ok"] and _in_window(DIALOGUE_TARGET_S, r["duration_s"])
            and len(r["text"].split()) >= DIALOGUE_MIN_WORDS)


def _dialogue_picks(family, lang, n, seed, pool, by_id, neutral):
    """`(picks, per)`: `n / 4` `(target, context, prompt, gold)` per gold emotion,
    at most one per conversation, rarest class filled first, in `(conv, utt)`
    order; seeded by `family`."""
    if n % len(DIALOGUE_EMOTIONS):
        raise SystemExit(f"[build] {family}/{lang}: n={n} is not a multiple of "
                         f"{len(DIALOGUE_EMOTIONS)} emotions")
    per = n // len(DIALOGUE_EMOTIONS)

    cands = collections.defaultdict(list)
    for t in pool:
        if t["label"] not in DIALOGUE_EMOTIONS or not _usable_target(t):
            continue
        ctx = _dialogue_context(t, by_id)
        if ctx is None or ctx[-1]["speaker"] == t["speaker"]:
            continue
        cands[t["label"]].append((t, ctx))

    used, picks = set(), []
    for cls in DIALOGUE_FILL_ORDER:
        order = sorted(cands[cls], key=lambda tc: (tc[0]["conv"], tc[0]["utt"]))
        rng_for(family, lang, seed, "items", cls).shuffle(order)
        got = 0
        for t, ctx in order:
            if got == per:
                break
            if t["conv"] in used:
                continue
            p = _dialogue_prompt(family, t, neutral[t["speaker"]], lang, seed)
            if p is None:
                continue
            picks.append((t, ctx, p, cls))
            used.add(t["conv"])
            got += 1
        if got < per:
            raise SystemExit(f"[build] {family}/{lang}: {got} {cls} items in distinct "
                             f"dialogues, need {per}")
    picks.sort(key=lambda x: (x[0]["conv"], x[0]["utt"]))
    return picks, per


def _dialogue_index(pool):
    """`(by_id, neutral)`: pool rows by `(conv, utt)`, and every speaker's neutral
    2-10 s rows (the voice-prompt candidates)."""
    by_id = {(r["conv"], r["utt"]): r for r in pool}
    neutral = collections.defaultdict(list)
    for r in pool:
        if r["label"] == "neutral" and _in_window(DIALOGUE_PROMPT_S, r["duration_s"]):
            neutral[r["speaker"]].append(r)
    return by_id, neutral


def _dialogue_items(family, key, lang, seed, pool, by_id, picks):
    """Set items of `(target, context, prompt, gold)` picks, in pick order. `key`
    names the family whose seeded streams pick the control contexts, so a family
    built from another's picks gets the same controls for the same targets."""
    windows = _windows_by_speakers(pool, by_id)
    clean_dir = set_dir(family, "clean", lang)
    items = []
    for i, (t, ctx, p, gold) in enumerate(picks, 1):
        uid = f"{family}_{lang}_{i:04d}"
        index = {}
        for r in ctx + [t]:
            index.setdefault(r["speaker"], len(index))
        context, sources = [], []
        for k, c in enumerate(ctx, 1):
            wav = rel(os.path.join(clean_dir, "dialogue", f"{uid}_c{k}.wav"))
            context.append({"speaker": index[c["speaker"]], "name": c["speaker"],
                            "text": c["text"], "source_id": c["id"],
                            "source_emotion": c["emotion"], "wav": wav})
            sources.append((c["path"], wav))
        target_wav = rel(os.path.join(clean_dir, "dialogue", f"{uid}_target.wav"))
        sources.append((t["path"], target_wav))
        mismatch = None
        alt = _mismatch_context(key, t, ctx, windows, lang, seed)
        if alt is not None:
            mismatch = []
            for k, c in enumerate(alt, 1):
                wav = rel(os.path.join(clean_dir, "dialogue", f"{uid}_m{k}.wav"))
                mismatch.append({"speaker": index[c["speaker"]], "name": c["speaker"],
                                 "text": c["text"], "source_id": c["id"],
                                 "source_emotion": c["emotion"], "wav": wav})
                sources.append((c["path"], wav))
        level = "carry" if ctx[-1]["label"] == gold else "shift"
        items.append({"uttid": uid, "text": t["text"], "prompt_text": p["text"],
                      "source_uttid": t["id"], "conversation": t["conv"],
                      "emotion": gold, "level": level, "category": f"{gold}·{level}",
                      "source_speaker": t["speaker"], "source_emotion": t["emotion"],
                      "source_group": t["group"], "prompt_source_id": p["id"],
                      "target_speaker": index[t["speaker"]],
                      "context": context, "mismatch_context": mismatch,
                      "target_wav": target_wav,
                      "clean_source_wav": rel(os.path.join(clean_dir, "waveform",
                                                           uid + ".wav")),
                      "import_source": p["path"], "dialogue_sources": sources})
    return items


def _dialogue_rules():
    """The selection rules every dialogue family shares, for provenance."""
    return {"max_context_turns": DIALOGUE_MAX_CONTEXT,
            "context_turn_s": list(DIALOGUE_CONTEXT_TURN_S),
            "context_total_s": DIALOGUE_CONTEXT_TOTAL_S,
            "target_s": list(DIALOGUE_TARGET_S), "prompt_s": list(DIALOGUE_PROMPT_S),
            "min_words": DIALOGUE_MIN_WORDS,
            "level_rule": "carry: the turn right before the target carries the target's "
                          "emotion (corpus labels, mapped); shift: it does not",
            "mismatch_rule": "control context: a seeded pick among the valid 1-3 turn "
                             "windows of another conversation with the same speakers in "
                             "the same order (none when no such window exists)"}


def texts_dialogue(family, lang, n, seed, pool):
    """Real dialogue windows of a conversation corpus (`POOL_FOR[family]`): a
    target turn whose corpus emotion is the gold, its 1-3 preceding turns as
    audio, and a neutral clip of the target speaker from another conversation as
    the voice prompt. `n / 4` items per gold emotion, at most one per
    conversation, rarest class filled first."""
    by_id, neutral = _dialogue_index(pool)
    picks, per = _dialogue_picks(family, lang, n, seed, pool, by_id, neutral)
    items = _dialogue_items(family, family, lang, seed, pool, by_id, picks)
    src = {**_dialogue_corpus(family, pool),
           "emotions": list(DIALOGUE_EMOTIONS),
           "levels": list(DIALOGUE_LEVELS), "targets_per_emotion": per,
           "one_item_per_dialogue": True, **_dialogue_rules(),
           "n_mismatch": sum(it["mismatch_context"] is not None for it in items)}
    return items, src


def cottts_pool(lang):
    """The CoT-TTS English evaluation split (scripts/prep/acquire_cottts.py) joined with
    its Whisper transcripts (scripts/prep/transcribe_cottts.py), in case-id order."""
    if lang != "en":
        raise SystemExit(f"[build] cottts is built for en only; no {lang!r} material")
    root = os.path.join(REPO, COTTTS_DIR, "eval-dataset")
    tpath = os.path.join(REPO, COTTTS_DIR, "transcripts.jsonl")
    for p in (os.path.join(root, "metadata.jsonl"), tpath):
        if not os.path.exists(p):
            raise SystemExit(f"[build] {rel(p)} missing; run scripts/prep/acquire_cottts.py "
                             "and scripts/prep/transcribe_cottts.py")
    with open(tpath, encoding="utf-8") as f:
        tr = {r["case_id"]: r for r in map(json.loads, f)}
    rows = []
    with open(os.path.join(root, "metadata.jsonl"), encoding="utf-8") as f:
        for c in map(json.loads, f):
            if c["lang"] != lang:
                continue
            t = tr.get(c["case_id"])
            if t is None:
                raise SystemExit(f"[build] {c['case_id']} has no transcript")
            with open(os.path.join(root, c["target_text"]), encoding="utf-8") as g:
                text = _dialogue_text(g.read())
            rows.append({"id": c["case_id"], "text": text,
                         "history": os.path.join(root, c["history_audio"]),
                         "reference": os.path.join(root, c["reference_audio"]),
                         "target": os.path.join(root, c["target_audio"]),
                         "history_text": _dialogue_text(t["history_text"]),
                         "reference_text": _dialogue_text(t["reference_text"]),
                         "history_words": t["history_words"]})
    rows.sort(key=lambda r: r["id"])
    return tuple(rows)


def _cottts_tail(row, wav_out):
    """Write the last `COTTTS_PREV_S` seconds of a history, cut at the start of
    the first Whisper word that begins inside them, as the item's previous turn."""
    x, sr = sf.read(row["history"], dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    end = len(x) / sr
    starts = [w[0] for w in row["history_words"] if w[0] >= end - COTTTS_PREV_S]
    start = starts[0] if starts else max(0.0, end - COTTTS_PREV_S)
    os.makedirs(os.path.dirname(wav_out), exist_ok=True)
    sf.write(wav_out, x[int(start * sr):], sr, subtype="PCM_16")
    return round(start, 3)


def texts_cottts(lang, n, seed, pool):
    """The CoT-TTS English evaluation cases as dialogue items. The release has no
    turn boundaries or speaker labels, so the history is one context turn of the
    other side (speaker 0, its Whisper transcript as text) and the target line is
    speaker 1, prompted with the release's reference clip of its speaker. The
    control context is another case's history (seeded). `previous_turn_wav` is
    the history's last `COTTTS_PREV_S` seconds, the turn the tone-following
    analysis measures against. No gold emotion: `emotion` is "unlabelled"."""
    if n > len(pool):
        raise SystemExit(f"[build] cottts/{lang}: {len(pool)} cases, fewer than {n}")
    clean_dir = set_dir("cottts", "clean", lang)
    others = list(range(len(pool)))
    items = []
    for i, r in enumerate(pool[:n], 1):
        uid = f"cottts_{lang}_{i:04d}"
        ctx_wav = rel(os.path.join(clean_dir, "dialogue", f"{uid}_c1.wav"))
        target_wav = rel(os.path.join(clean_dir, "dialogue", f"{uid}_target.wav"))
        rng = rng_for("cottts", lang, seed, "mismatch", r["id"])
        alt = pool[rng.choice([j for j in others if pool[j]["id"] != r["id"]])]
        mm_wav = rel(os.path.join(clean_dir, "dialogue", f"{uid}_m1.wav"))
        items.append({
            "uttid": uid, "text": r["text"], "prompt_text": r["reference_text"],
            "source_uttid": r["id"], "conversation": r["id"],
            "emotion": "unlabelled", "level": "unlabelled", "category": "cottts",
            "target_speaker": 1,
            "context": [{"speaker": 0, "name": "other", "text": r["history_text"],
                         "source_id": r["id"], "source_emotion": None, "wav": ctx_wav}],
            "mismatch_context": [{"speaker": 0, "name": "other", "text": alt["history_text"],
                                  "source_id": alt["id"], "source_emotion": None,
                                  "wav": mm_wav}],
            "target_wav": target_wav,
            "clean_source_wav": rel(os.path.join(clean_dir, "waveform", uid + ".wav")),
            "import_source": r["reference"],
            "dialogue_sources": [(r["history"], ctx_wav), (r["target"], target_wav),
                                 (alt["history"], mm_wav)],
            "previous_turn": r})
    src = {"kind": "cottts", "dataset": COTTTS_DATASET, "revision": COTTTS_REVISION,
           "split": "eval-dataset/en", "license": COTTTS_LICENSE,
           "transcripts": f"{COTTTS_DIR}/transcripts.jsonl (Whisper large-v3, "
                          "scripts/prep/transcribe_cottts.py)",
           "context_rule": "the whole history audio as one turn of speaker 0, its "
                           "Whisper transcript as text",
           "mismatch_rule": "another case's history, seeded per case",
           "previous_turn_rule": f"the history's last {COTTTS_PREV_S:g} s, from the "
                                 "first Whisper word starting inside them"}
    return items, src


def texts_dialogue_rolling(family, base, lang, n, seed, pool):
    """Every usable turn of `base`'s dialogue windows as a target of its own: the
    base set's targets plus each context turn that a target speaker of the corpus
    (`target_ok`) spoke, each with its own 1-3 real preceding turns as context
    (the base family's rules, prompts and control contexts). The gold is the
    turn's corpus label, whatever it is, so the set is not balanced; it is the
    larger, conversation-clustered sample for the context analyses
    (`scripts/analysis/analyze_dialogue_context.py`). The first `n` in `(conv, utt)` order;
    `FAMILY_N` is the full count."""
    by_id, neutral = _dialogue_index(pool)
    base_picks, _ = _dialogue_picks(base, lang, family_n(base, lang), seed, pool,
                                    by_id, neutral)
    picks = []
    for t, ctx, p, gold in base_picks:
        picks.append((t, ctx, p, gold))
        for r in ctx:
            if not _usable_target(r):
                continue
            rctx = _dialogue_context(r, by_id)
            if rctx is None or rctx[-1]["speaker"] == r["speaker"]:
                continue
            rp = _dialogue_prompt(base, r, neutral[r["speaker"]], lang, seed)
            if rp is not None:
                picks.append((r, rctx, rp, r["label"]))
    picks.sort(key=lambda x: (x[0]["conv"], x[0]["utt"]))
    if n > len(picks):
        raise SystemExit(f"[build] {family}/{lang}: the {base} windows yield {len(picks)} "
                         f"targets, fewer than {n}")
    picks = picks[:n]
    items = _dialogue_items(family, base, lang, seed, pool, by_id, picks)
    src = {**_dialogue_corpus(base, pool), "base_family": base,
           "golds": dict(sorted(collections.Counter(it["emotion"] for it in items).items())),
           "levels": list(DIALOGUE_LEVELS),
           "selection": f"the {family_n(base, lang)} `{base}` targets plus every turn of "
                        "their context windows spoken by a target speaker that meets the "
                        "target rules; gold = the turn's corpus label (unbalanced)",
           **_dialogue_rules(),
           "n_mismatch": sum(it["mismatch_context"] is not None for it in items)}
    return items, src


def write_cottts_previous_turns(out, items):
    """`previous_turn/<uttid>.wav` and `previous_turn.scp`: each item's last
    history seconds (`_cottts_tail`), the turn tone following is measured
    against. Written once by the clean set; other refconds point at it."""
    lines = []
    for it in items:
        wav = os.path.join(out, "previous_turn", it["uttid"] + ".wav")
        it["previous_turn_start_s"] = _cottts_tail(it.pop("previous_turn"), wav)
        lines.append((it["uttid"], rel(wav)))
    write_lines(os.path.join(out, "previous_turn.scp"), lines)


def texts_dialogue_turns(family, lang, n, seed, pool):
    """A seeded sample of `n` of every turn of a conversation corpus that can be a
    target (`_usable_target`, the turn before it by someone else), each with its
    own 1-3 real preceding turns as context and a neutral prompt of its speaker
    from another conversation (the base rules, `_dialogue_items`). The gold is
    the turn's corpus label, unbalanced. `dialogueroll` draws it from MELD dev +
    train, disjoint from the test split of `dialogue`: the confirmation sample of
    scripts/analysis/confirm_tone_following.py, sized for 2-point context gains."""
    by_id, neutral = _dialogue_index(pool)
    cands = []
    for t in pool:
        if not _usable_target(t):
            continue
        ctx = _dialogue_context(t, by_id)
        if ctx is not None and ctx[-1]["speaker"] != t["speaker"]:
            cands.append((t, ctx))
    rng_for(family, lang, seed, "items").shuffle(cands)
    picks = []
    for t, ctx in cands:
        if len(picks) == n:
            break
        p = _dialogue_prompt(family, t, neutral[t["speaker"]], lang, seed)
        if p is not None:
            picks.append((t, ctx, p, t["label"]))
    if len(picks) < n:
        raise SystemExit(f"[build] {family}/{lang}: {len(picks)} usable turns with a "
                         f"prompt, fewer than {n}")
    picks.sort(key=lambda x: (x[0]["conv"], x[0]["utt"]))
    items = _dialogue_items(family, family, lang, seed, pool, by_id, picks)
    src = {**_dialogue_corpus(family, pool),
           "golds": dict(sorted(collections.Counter(it["emotion"] for it in items).items())),
           "levels": list(DIALOGUE_LEVELS),
           "selection": f"a seeded sample of {n} of the {len(cands)} turns that meet the "
                        "target rules with a turn by someone else before them, each with a "
                        "prompt; several per conversation; gold = the turn's corpus label "
                        "(unbalanced)",
           **_dialogue_rules(),
           "n_mismatch": sum(it["mismatch_context"] is not None for it in items)}
    return items, src


# --------------------------------------------------------------------------
# Text family: nonverbal
# --------------------------------------------------------------------------
def nonverbal_quotas(lang, n):
    """Items per tag: one at a time round the tags (`NONVERBAL_TAGS` order), each
    capped at its `NONVERBAL_N` count, until `n`. `n == family_n` gives the counts."""
    caps = {t: NONVERBAL_N[lang][t] for t in NONVERBAL_TAGS if t in NONVERBAL_N[lang]}
    if n > sum(caps.values()):
        raise SystemExit(f"[build] nonverbal/{lang}: n={n} exceeds the "
                         f"{sum(caps.values())} items the tag counts allow")
    quotas, total = dict.fromkeys(caps, 0), 0
    while total < n:
        for t in caps:
            if total < n and quotas[t] < caps[t]:
                quotas[t] += 1
                total += 1
    return quotas


def texts_nonverbal(lang, n, seed, pool):
    """Real non-verbal vocalizations: a <= 9 s clip's transcript with one NVMOS tag
    where the event is, voiced by another clip of the same speaker. Per-tag
    quotas (`nonverbal_quotas`), a seeded sample of the verified items of each
    tag (one per speaker already), items in `(tag order, nv_id)` order."""
    quotas = nonverbal_quotas(lang, n)
    by_tag = collections.defaultdict(list)
    for r in pool:
        by_tag[r["nv_tag"]].append(r)
    picks = []
    for tag, q in quotas.items():
        rows = by_tag[tag]
        if len(rows) < q:
            raise SystemExit(f"[build] nonverbal/{lang}: {len(rows)} verified {tag} items, "
                             f"need {q}")
        picks += [rows[i] for i in sorted(rng_for("nonverbal", lang, seed, tag)
                                          .sample(range(len(rows)), q))]

    clean_dir = set_dir("nonverbal", "clean", lang)
    items = []
    for i, r in enumerate(picks, 1):
        uid = f"nonverbal_{lang}_{i:04d}"
        items.append({
            "uttid": uid, "text": r["text"], "prompt_text": r["prompt_text"],
            "source_uttid": r["nv_id"], "category": f"{r['nv_tag']}·{r['position']}",
            "nv_tag": r["nv_tag"], "nv_detector_tag": r["detector_tag"],
            "nv_verified": r["verified"], "nv_position": r["position"],
            "nv_word_index": r["word_index"], "nv_source": r["source"],
            "nv_license": r["license"], "nv_key": r["key"], "nv_window": r["window"],
            "nv_start": r["nv_start"], "nv_end": r["nv_end"],
            "nv_confidence": r["confidence"], "nv_likely": r["likely"],
            "nv_evidence": r["evidence"], "nv_omni_p_yes": r.get("omni_p_yes"),
            "speaker": r["speaker"], "speaker_basis": r["speaker_basis"],
            "prompt_key": r["prompt_key"], "prompt_spk_cos": r["prompt_spk_cos"],
            "prompt_nv_checked": r["prompt_nv_checked"],
            "target_duration_s": r["target_duration_s"],
            "import_source": os.path.join(REPO, r["prompt_wav"]),
            "clean_source_wav": rel(os.path.join(clean_dir, "waveform", uid + ".wav")),
            "target_wav": rel(os.path.join(clean_dir, "target", uid + ".wav")),
            "target_source": os.path.join(REPO, r["target_wav"]),
        })
    cand_path = os.path.join(REPO, NONVERBAL_DIR, "candidates.jsonl")
    with open(os.path.join(REPO, NONVERBAL_DIR, "provenance.json"), encoding="utf-8") as f:
        vprov = json.load(f)
    src = {"kind": "nonverbal", "candidates": f"{NONVERBAL_DIR}/candidates.jsonl",
           "sha256_candidates": sha256_file(cand_path),
           "acquisition_version": vprov["acquisition_version"],
           "silver_sha256": vprov["silver"]["sha256"],
           "verdicts_sha256": vprov["verdicts"]["sha256"],
           "listening": vprov["listening"],
           "quotas": quotas,
           "pool_size": {t: len(by_tag[t]) for t in NONVERBAL_TAGS if by_tag[t]},
           "licenses": {r["source"]: r["license"] for r in pool},
           "selection": "per-tag quotas filled one item at a time round the tags in "
                        f"{'/'.join(NONVERBAL_TAGS)} order up to NONVERBAL_N; per tag a "
                        "seeded sample without replacement of the verified items (at most "
                        "one per speaker); items in (tag order, nv_id) order",
           "verification": "laugh: silver rule (confidence >= 0.50, listening audit lower90 "
                           "0.899); every other tag: judged right by a listener "
                           "(nv_verified=listened), else, if no listener judged it right "
                           "or wrong, a yes from the Qwen3-Omni judge (nv_verified=model)",
           "model_judge": vprov["model_judge"]}
    return items, src


# --------------------------------------------------------------------------
# Text family: joyo
# --------------------------------------------------------------------------
def cycle_prompts(pool, n, rng):
    """`n` prompts when `n` exceeds the pool: whole seeded permutations of the
    pool, back to back, so every prompt is used floor(n/pool) or ceil(n/pool)
    times and no two neighbouring items share a voice except at a seam."""
    out = []
    while len(out) < n:
        idx = list(range(len(pool)))
        rng.shuffle(idx)
        out += [pool[i] for i in idx]
    return out[:n]


def texts_joyo(lang, n, seed, pool):
    """The Joyo Kanji Yomi Benchmark as published: every reading of every
    regular-use kanji in three native-speaker-verified sentences, benchmark order.
    The gold reading of the target kanji is tagged with `<>` in the katakana
    `gold_pron`; Kana-CER is scored on that span (scripts/score/score_joyo.py)."""
    path = os.path.join(REPO, JOYO_SRC)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if n < len(rows):
        keep = sorted(rng_for("joyo", lang, seed, "items").sample(range(len(rows)), n))
        rows = [rows[i] for i in keep]
    elif n > len(rows):
        raise SystemExit(f"[build] joyo: the benchmark has {len(rows)} items, asked for {n}")
    n_readings = {}
    for r in rows:
        kanji, reading, _ = r["key"].rsplit("_", 2)
        n_readings.setdefault(kanji, set()).add(reading)
    prompts = cycle_prompts(pool, len(rows), rng_for("joyo", lang, seed, "prompts"))
    items = []
    for i, (r, p) in enumerate(zip(rows, prompts), 1):
        kanji, reading, _ = r["key"].rsplit("_", 2)
        items.append({"uttid": f"joyo_{lang}_{i:05d}", "text": r["normalized_text"],
                      "joyo_key": r["key"], "kanji": kanji, "reading": reading,
                      "reading_type": "on" if re.fullmatch(r"[ァ-ヺー]+", reading) else "kun",
                      "n_kanji_readings": len(n_readings[kanji]),
                      "gold_pron": r["normalized_pron"], "category": kanji,
                      **{k: p[k] for k in ("source_uttid", "prompt_text", "clean_source_wav")}})
    with open(os.path.join(REPO, JOYO_DIR, "DATASET_REVISION"), encoding="utf-8") as f:
        revision = f.read().strip()
    src = {"kind": "joyo_kanji_yomi_benchmark", "file": JOYO_SRC,
           "hf_dataset": "sbintuitions/joyo-kanji-yomi-benchmark", "revision": revision,
           "sha256": sha256_file(path), "license": "MIT",
           "paper": "arXiv:2606.25369 (Sarashina2.2-TTS)",
           "selection": "every item, benchmark order" if n == len(rows) else
                        f"seeded sample of {n}, benchmark order",
           "prompts": "FLEURS-R ja pool in back-to-back seeded permutations "
                      f"(each prompt used {len(rows) // len(pool)}-{-(-len(rows) // len(pool))} times)",
           "gold": "`gold_pron`: katakana reading of the sentence with the target "
                   "kanji's reading tagged <...>; `reading_type`: on (katakana key) / kun"}
    return items, src


# --------------------------------------------------------------------------
# Item-bank families (BANK_FAMILIES)
# --------------------------------------------------------------------------
#: The EARS corpus (Richter et al. 2024, CC-BY-NC-4.0): per speaker
#: `p<NNN>/rainbow_01_<reading>.wav` and its `_trans.json` chunk timestamps.
EARS_ROOT = os.environ.get("EARS_ROOT", "")
EARS_LICENSE = "EARS (Richter et al., 2024): CC-BY-NC-4.0 (non-commercial; never committed)"
#: `stylechan` condition -> the EARS reading its prompt is cut from; `room` and
#: `tel` put the `clean` prompt through a channel instead.
STYLECHAN_READING = {"clean": "regular", "whisper": "whisper", "shout": "loud"}
#: A `stylechan` prompt ends with the last transcript chunk that ends by this time.
STYLECHAN_PROMPT_S = 8.0
#: Prompt transcript of an EARS clip without a usable transcript (the passage's
#: first sentence).
EARS_RAINBOW_LINE = ("When the sunlight strikes raindrops in the air, they act as a prism "
                     "and form a rainbow.")
#: `stylechan_tel` packet loss (the robustness families' `tel` has none, REF_CHAINS).
STYLECHAN_TEL_LOSS = 0.03
#: `corpus_10pct` frequency tables, both internal and never committed (per-token training
#: counts written by the internal scripts/prep/extract_corpus_freq.py; gitignored):
#: item frequency bands come from `ZTTS3_FREQ_TABLE` when set, else the full table, else
#: the eval-vocabulary one (`bank_freq_table`). The eval-vocabulary table holds only the
#: tokens of the eval texts at the time it was cut plus each language's top 5,000, so a
#: bank word it lacks reads as count 0 ("unseen") there: until 2026-12-12 it was read
#: first and 150 of 261 `irregular`, 49 of the 120 regular `pseudoword` and 95 of 180
#: `phoneseq` words carried that wrong band. Nonce words must be unseen in the full
#: table, else in the eval vocabulary. `irregular`, `pseudoword` and `phoneseq` cannot be
#: rebuilt without a table (`bank_freq_table` stops the build); the built sets record
#: every item's band in provenance.json, so verifying them does not.
FREQ_EVAL = (os.environ.get("ZTTS3_FREQ_TABLE")
             or os.path.join(REPO, "assets", "freq", "corpus_10pct_eval_vocab.tsv.gz"))
FREQ_FULL = os.path.join(REPO, "scripts", "results_doc", "_cache", "corpus_10pct_freq.tsv.gz")
#: The sets `lengthsweep` cuts its passages from, in this order.
LENGTHSWEEP_PROSE = ("oration_clean", "longform_clean", "clean", "in-the-wild")
#: Added to --seed per family: seeds the prompt order and the bank's own draws.
BANK_SEED = {"irregular": 11, "pseudoword": 22, "phoneseq": 33, "repetition": 44,
             "lengthsweep": 55, "punctprosody": 66, "repetition_hard": 77, "irregular_hard": 88,
             "pseudoword_v2": 99, "lengthsweep_hard": 110, "stream": 120, "pauses": 121, "duet": 132,
             "instruct": 143, "instruct_v2": 144}
#: Item field whose items share one prompt (a `punctprosody` pair differs only in
#: punctuation, so both members get the same speaker; so do a `lengthsweep_hard`
#: window's written and refrain forms, a `stream` passage's whole and streamed
#: forms, a `pauses` sentence's marked and control forms, and an `instruct` base's
#: neutral and instructed takes).
BANK_SHARED_PROMPT = {"punctprosody": "pair_id", "lengthsweep_hard": "window_id", "stream": "passage_id",
                      "pauses": "sentence_id", "instruct": "base_id", "instruct_v2": "base_id"}


def bank_prompt_pool(lang):
    """The FLEURS-R prompts of `lang` as `[(uttid, absolute wav, prompt text)]`, in
    plain string order of uttid (the order the item-bank sets draw from, not
    `prompt_pool`'s natural order)."""
    base = os.path.join(REPO, PROMPT_SET, lang)
    scp = parse_scp(os.path.join(base, "prompt_wav.scp"))
    ptext = parse_text(os.path.join(base, "prompt_text"))
    pool = []
    for uid in sorted(scp):
        wav = expand(scp[uid])
        if os.path.isfile(wav) and ptext.get(uid, "").strip():
            pool.append((uid, wav, ptext[uid].strip()))
    if not pool:
        raise SystemExit(f"[build] prompt pool {PROMPT_SET}/{lang} is empty")
    return pool


def ears_speakers(lang):
    """The first `STYLECHAN_SPEAKERS` EARS speakers, in name order, with passage 01
    recorded in every reading of `STYLECHAN_READING`."""
    if not os.path.isdir(EARS_ROOT):
        raise SystemExit(f"[build] no EARS corpus at {EARS_ROOT} (set EARS_ROOT)")
    spks = [d for d in sorted(os.listdir(EARS_ROOT)) if d.startswith("p") and all(
        os.path.isfile(os.path.join(EARS_ROOT, d, f"rainbow_01_{r}.wav"))
        for r in STYLECHAN_READING.values())]
    if not spks:
        raise SystemExit(f"[build] no EARS speaker under {EARS_ROOT} has every reading")
    return spks[:STYLECHAN_SPEAKERS]


@functools.lru_cache(maxsize=None)
def bank_freq_table():
    """The `corpus_10pct` table that annotates item frequency bands: `ZTTS3_FREQ_TABLE` when
    set, else the full table, else the eval-vocabulary one (which lacks most bank words
    unless it was cut after the bank sets were built)."""
    paths = (FREQ_EVAL, FREQ_FULL) if os.environ.get("ZTTS3_FREQ_TABLE") else (FREQ_FULL, FREQ_EVAL)
    for path in paths:
        if os.path.isfile(path):
            return load_freq_table(path)
    raise SystemExit(f"[build] no corpus_10pct frequency table ({rel(FREQ_EVAL)} or "
                     f"{rel(FREQ_FULL)}; internal, set ZTTS3_FREQ_TABLE): irregular, "
                     "pseudoword and phoneseq cannot be rebuilt without it")


def nonce_seen_vocab():
    """The English tokens a `pseudoword` nonce word must not be (call after
    `bank_freq_table`, which stops the build when neither table exists)."""
    vocab = set()
    path = next(p for p in (FREQ_FULL, FREQ_EVAL) if os.path.isfile(p))
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        if len(fh.readline().rstrip("\n").split("\t")) < 2:
            return vocab
        for line in fh:
            if line.startswith("en\t"):
                vocab.add(line.split("\t", 2)[1])
    return vocab


def lengthsweep_prose(lang):
    """Every non-empty target text of the `LENGTHSWEEP_PROSE` sets in `lang`."""
    texts = []
    for name in LENGTHSWEEP_PROSE:
        path = os.path.join(REPO, "data", name, lang, "text")
        if os.path.isfile(path):
            d = parse_text(path)
            texts += [d[u].strip() for u in sorted(d) if d[u].strip()]
    return texts


def bank_items(family, lang, seed):
    """The items of a FLEURS-R-prompted item-bank family in `lang` (no prompts yet)."""
    if family == "irregular":
        return make_irregular_items(freq_table=bank_freq_table(), seed=seed)
    if family == "pseudoword":
        return make_pseudoword_items(freq_table=bank_freq_table(), seen_vocab=nonce_seen_vocab(),
                                     n_per_arm=PSEUDOWORD_PER_ARM,
                                     seed=seed + BANK_SEED[family])
    if family == "pseudoword_v2":
        bank, regular = nonce_v2_rows()
        return make_nonce_v2_items(bank, regular, freq_table=bank_freq_table())
    if family == "phoneseq":
        return make_phoneseq_items(freq_table=bank_freq_table())
    if family == "repetition":
        return make_repetition_items()
    if family == "repetition_hard":
        return make_repetition_hard_items()
    if family == "irregular_hard":
        return make_irregular_hard_items(freq_table=bank_freq_table(), seed=seed)
    if family == "punctprosody":
        return make_punctprosody_items()
    if family == "lengthsweep":
        return make_lengthsweep_passages(lengthsweep_prose(lang), lang,
                                         LENGTHSWEEP_CHAR_RATE[lang],
                                         per_bucket=LENGTHSWEEP_PER_BUCKET,
                                         buckets_s=LENGTHSWEEP_BUCKETS_S,
                                         seed=seed + BANK_SEED[family])
    if family == "lengthsweep_hard":
        return items_lengthsweep_hard(bank_freq_table(), seed + BANK_SEED[family])
    if family == "stream":
        return items_stream(bank_freq_table(), seed + BANK_SEED[family], seed + BANK_SEED["lengthsweep_hard"])
    if family == "pauses":
        return items_pauses(seed + BANK_SEED[family])
    if family == "duet":
        return items_duet(bank_freq_table(), seed + BANK_SEED[family])
    if family == "instruct":
        return items_instruct()
    if family == "instruct_v2":
        return items_instruct_v2()
    raise SystemExit(f"[build] {family} is not an item-bank family")


def write_bank_provenance(out, family, cond, lang, items, **extra):
    """An item-bank set's provenance.json: the items with every field its scorer reads."""
    prov = {"builder": BUILDER, "builder_version": BUILDER_VERSION, "family": family,
            "ref_cond": cond, "lang": lang, **extra, "n_items": len(items), "items": items}
    write_json_atomic(os.path.join(out, "provenance.json"), prov, ensure_ascii=False)
    return prov


def write_bank_set(family, lang, out, items, pool, seed):
    """A `clean` item-bank set: each item gets the next prompt of a `seed`-shuffled
    cycle over `pool` (items sharing a `BANK_SHARED_PROMPT` value share one), its
    wav hard-linked into `waveform/`. An item that brings its own references
    (`voice_wavs` / `voice_texts`, one per speaker: `duet`) gets them linked as
    `waveform/<uttid>_spk<k>.wav`, speaker 1's as its prompt, and their paths as
    `gen.voices`."""
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    share = BANK_SHARED_PROMPT.get(family)
    slot, nxt, rows, prov_items = {}, 0, [], []
    for it in items:
        if it.get("voice_wavs"):
            voices = []
            for k, src in enumerate(it["voice_wavs"], start=1):
                dst = os.path.join(out, "waveform", f"{it['uttid']}_spk{k}.wav")
                link_or_copy(src, dst)
                voices.append(rel(dst))
            rows.append((it["uttid"], it["text"], it["voice_texts"][0], voices[0]))
            item = {k: v for k, v in it.items() if k != "voice_wavs"}
            prov_items.append({**item, "voice_sources": [rel(p) if os.path.abspath(p).startswith(REPO + os.sep) else p
                                                         for p in it["voice_wavs"]],
                               "gen": {**(it.get("gen") or {}), "voices": voices}})
            continue
        key = str(it[share]) if share and share in it else None
        if key is None or key not in slot:
            idx = order[nxt % len(order)]
            nxt += 1
            if key is not None:
                slot[key] = idx
        else:
            idx = slot[key]
        p_uid, p_wav, p_txt = pool[idx]
        dst = os.path.join(out, "waveform", it["uttid"] + ".wav")
        link_or_copy(p_wav, dst)
        rows.append((it["uttid"], it["text"], p_txt, rel(dst)))
        prov_items.append({**it, "prompt_source_uid": p_uid})
    write_lines(os.path.join(out, "text"), [(u, t) for u, t, _, _ in rows])
    write_lines(os.path.join(out, "prompt_text"), [(u, p) for u, _, p, _ in rows])
    write_lines(os.path.join(out, "prompt_wav.scp"), [(u, w) for u, _, _, w in rows])
    return write_bank_provenance(out, family, "clean", lang, prov_items)


def ears_prompt(wav_path, trans_json):
    """`(16 kHz mono audio, transcript)` of an EARS clip, cut after the last
    transcript chunk that ends by `STYLECHAN_PROMPT_S` (+0.15 s) and limited to a
    0.99 peak."""
    x, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(axis=1))
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    max_s = STYLECHAN_PROMPT_S
    txt, end_s = "", min(len(x) / float(SR), max_s)
    if os.path.isfile(trans_json):
        try:
            with open(trans_json, encoding="utf-8") as f:
                d = json.load(f)
            picked, picked_end = [], 0.0
            for ch in d.get("chunks") or []:
                ts = ch.get("timestamp") or [0.0, 0.0]
                t1 = float(ts[1]) if (ts and ts[1] is not None) else 0.0
                if picked and t1 > max_s:
                    break
                if ch.get("text"):
                    picked.append(ch["text"].strip())
                    picked_end = max(picked_end, t1)
            if picked:
                txt = " ".join(picked).strip()
                if 2.0 <= picked_end <= max_s + 1.5:
                    end_s = min(len(x) / float(SR), picked_end + 0.15)
            elif d.get("text"):
                txt = str(d["text"]).strip()
        except (OSError, ValueError, TypeError):
            pass
    seg = x[:int(round(end_s * SR))]
    peak = float(np.max(np.abs(seg))) if seg.size else 0.0
    if peak > 0.99:
        seg = seg * (0.99 / peak)
    return seg, txt or EARS_RAINBOW_LINE


def write_stylechan_set(cond, out):
    """One `stylechan_<cond>/en` set. Every condition reads the same target lines;
    all but `clean` carry `ref_wav.scp` -> the `clean` prompt of the same speaker."""
    spks = POOL_FOR["stylechan"]("en")
    clean_out = set_dir("stylechan", "clean", "en")
    clean_wav = {f"uttid_{i}": rel(os.path.join(clean_out, "waveform", f"uttid_{i}.wav"))
                 for i in range(1, len(spks) + 1)}
    if cond != "clean":
        missing = [w for w in clean_wav.values() if not os.path.exists(os.path.join(REPO, w))]
        if missing:
            raise SystemExit(f"[build] stylechan_{cond}/en: clean prompts missing (first: "
                             f"{missing[0]}); build stylechan_clean/en first")
    clean_ptext = (parse_text(os.path.join(clean_out, "prompt_text"))
                   if cond not in STYLECHAN_READING else None)
    rows, items = [], []
    for i, spk in enumerate(spks):
        uid = f"uttid_{i + 1}"
        target = STYLECHAN_TARGETS[i % len(STYLECHAN_TARGETS)]
        dst = os.path.join(out, "waveform", uid + ".wav")
        if cond in STYLECHAN_READING:
            src = os.path.join(EARS_ROOT, spk, f"rainbow_01_{STYLECHAN_READING[cond]}")
            seg, ptxt = ears_prompt(src + ".wav", src + "_trans.json")
            sf.write(dst, seg, SR, subtype="PCM_16")
            items.append({"uttid": uid, "speaker": spk, "condition": cond,
                          "source_corpus": "EARS",
                          "source_file": f"{spk}/rainbow_01_{STYLECHAN_READING[cond]}.wav",
                          "prompt_dur_s": round(len(seg) / float(SR), 3),
                          "text": target, "prompt_text": ptxt})
        else:
            src, item_id = os.path.join(REPO, clean_wav[uid]), f"stylechan_{cond}|en|{uid}"
            meta = (apply_room(src, dst, item_id=item_id) if cond == "room" else
                    apply_telephony(src, dst, item_id=item_id, loss=STYLECHAN_TEL_LOSS))
            ptxt = clean_ptext[uid]
            items.append({"uttid": uid, "speaker": spk, "condition": cond,
                          "source_corpus": "EARS+" + cond, "text": target, "prompt_text": ptxt,
                          "channel_meta": {k: v for k, v in meta.items()
                                           if k != "dropped_packets"}})
        rows.append((uid, target, ptxt, rel(dst)))
    write_lines(os.path.join(out, "text"), [(u, t) for u, t, _, _ in rows])
    write_lines(os.path.join(out, "prompt_text"), [(u, p) for u, _, p, _ in rows])
    write_lines(os.path.join(out, "prompt_wav.scp"), [(u, w) for u, _, _, w in rows])
    if cond != "clean":
        write_lines(os.path.join(out, "ref_wav.scp"), [(u, clean_wav[u]) for u, *_ in rows])
    lic = (EARS_LICENSE if cond in STYLECHAN_READING
           else "EARS (CC-BY-NC-4.0) + OpenSLR 28 / G.711 channel chain")
    return write_bank_provenance(out, "stylechan", cond, "en", items, license=lic)


def build_bank_set(family, cond, lang, n, seed):
    """Write `data/<family>_<cond>/<lang>/` of an item-bank family; returns its provenance."""
    if n != family_n(family, lang):
        raise SystemExit(f"[build] {family}: its item bank fixes {family_n(family, lang)} "
                         "items; --n does not apply")
    out = set_dir(family, cond, lang)
    wav_dir = os.path.join(out, "waveform")
    if os.path.isdir(wav_dir):
        shutil.rmtree(wav_dir)
    os.makedirs(wav_dir)
    if family == "stylechan":
        return write_stylechan_set(cond, out)
    items = bank_items(family, lang, seed)
    if not items:
        raise SystemExit(f"[build] {family}_{cond}/{lang}: the item bank produced no items")
    return write_bank_set(family, lang, out, items, POOL_FOR[family](lang),
                          seed + BANK_SEED[family])


TEXT_BUILDERS = {"vbsent": texts_vbsent, "emotionx": texts_emotionx, "nsw": texts_nsw,
                 "entity": texts_entity, "entityx": texts_entityx,
                 "norm": texts_norm, "normcase": texts_normcase,
                 "longform": texts_longform,
                 "oration": texts_oration, "names": texts_names,
                 "homograph": texts_homograph, "emotion": texts_emotion,
                 "dialogue": functools.partial(texts_dialogue, "dialogue"),
                 "multidialog": functools.partial(texts_dialogue, "multidialog"),
                 "multidialogroll": functools.partial(texts_dialogue_rolling,
                                                      "multidialogroll", "multidialog"),
                 "dialogueroll": functools.partial(texts_dialogue_turns, "dialogueroll"),
                 "cottts": texts_cottts,
                 "nonverbal": texts_nonverbal, "joyo": texts_joyo, "nsw_hard": texts_nsw_hard,
                 "norm_hard": texts_norm_hard, "homograph_hard": texts_homograph_hard,
                 "norm_tail": texts_norm_tail, "nsw_units": texts_nsw_units,
                 "nsw_magnitude": texts_nsw_magnitude, "nsw_money": texts_nsw_money}
#: Families that bring their own prompt pool; the rest draw FLEURS-R prompts.
POOL_FOR = {"vbsent": yodas3_pool, "emotionx": esd_pool,
            "emotion": cv3_emotion_pool, "dialogue": meld_pool,
            "multidialog": multidialog_pool, "multidialogroll": multidialog_pool,
            "dialogueroll": meld_roll_pool, "cottts": cottts_pool,
            "nonverbal": nonverbal_pool, "stylechan": ears_speakers,
            **{f: bank_prompt_pool for f in BANK_FAMILIES if f != "stylechan"}}


def build_items(family, lang, n, seed):
    """The (uttid, target text, prompt) tuples of a family -- refcond-independent.

    Nothing here depends on the reference condition, which is the whole point:
    the refconds of a family are the same items heard through different
    channels (`xling_items` swaps the prompt, never the item).
    """
    if lang not in FAMILY_LANGS[family]:
        raise SystemExit(f"[build] family {family} has no material for lang {lang}")
    pool = POOL_FOR.get(family, prompt_pool)(lang)
    items, src = TEXT_BUILDERS[family](lang, n, seed, pool)
    for it in items:
        it["text"] = re.sub(r"\s+", " ", it["text"]).strip()
        it["prompt_text"] = re.sub(r"\s+", " ", it["prompt_text"]).strip()
    return items, src


#: The prompt-side fields an `xling` item takes from its partner-language item.
XLING_PROMPT_FIELDS = ("prompt_text", "import_source", "clean_source_wav", "spk_ref_source",
                       "speaker", "prompt_vid", "prompt_seg", "esd_index")


def xling_items(family, lang, items, seed):
    """`items` with every prompt replaced by a clean prompt in `XLING_PARTNER[lang]`.

    Item j keeps its uttid and target text and takes the prompt of the partner
    language's clean item at position perm[j] (a seeded permutation, cycled
    when this set is larger); `emotionx` permutes within each emotion, so the
    prompt still carries the item's emotion. `build_items` is pure, so the
    partner items are the ones its clean set holds whatever the build order.
    """
    partner = XLING_PARTNER[lang]
    p_items, _ = build_items(family, partner, family_n(family, partner), seed)
    rng = rng_for(family, lang, seed, "xling")
    key = (lambda it: it["emotion"]) if family == "emotionx" else (lambda it: "")
    groups = {}
    for i, it in enumerate(p_items):
        groups.setdefault(key(it), []).append(i)
    perms = {}
    for g in sorted(groups):
        perm = list(groups[g])
        rng.shuffle(perm)
        perms[g] = perm
    used = collections.Counter()
    out = []
    for it in items:
        g = key(it)
        perm = perms[g]
        src = p_items[perm[used[g] % len(perm)]]
        used[g] += 1
        new = {k: v for k, v in it.items() if k not in XLING_PROMPT_FIELDS}
        new.update({k: src[k] for k in XLING_PROMPT_FIELDS if k in src})
        if family == "vbsent":
            new["category"] = src["category"]
        new["prompt_source_uttid"] = src["uttid"]
        new["xling_prompt_lang"] = partner
        out.append(new)
    return out


# --------------------------------------------------------------------------
# Reference conditions
# --------------------------------------------------------------------------
#: refcond -> (how it is produced, the parameters that define it).
REF_CHAINS = {
    "clean": {"fn": "copy", "params": {}},
    # Codec and band only: `short`/`tel`/`gsm` are reference-side
    # conditions with no packet loss, so the prompt differs from the clean
    # one by the codec alone.
    "tel": {"fn": "utils.channels.apply_telephony",
            "params": {"loss": 0.0, "plc": "zero_fill", "sr_out": SR}},
    "gsm": {"fn": "utils.channels.apply_gsm", "params": {"sr_out": SR}},
    "short": {"fn": "scripts.prep.build_eval_sets.apply_short",
              "params": {"seconds": SHORT_SECONDS,
                         "zero_crossing_window_s": SHORT_ZC_WINDOW_S}},
    # A measured room response and noise recorded in that room (OpenSLR 28),
    # one seeded draw per item (utils/channels.py apply_room).
    "room": {"fn": "utils.channels.apply_room",
             "params": {"snr_db": [10.0, 20.0], "sr_out": SR}},
    # A clean prompt of the partner language's item, imported like the clean
    # set's own (xling_items).
    "xling": {"fn": "scripts.prep.build_eval_sets.import_prompt",
              "params": {"partner": XLING_PARTNER}},
}


def _zero_crossing_at_or_before(x, n, window):
    """Largest cut index <= `n` within `window` samples that sits on a zero
    crossing, else `n`. Cutting on a crossing stops the truncation from adding a
    step discontinuity -- a click the ASR and the speaker encoder both see."""
    lo = max(1, n - window)
    for i in range(n, lo - 1, -1):
        if x[i - 1] == 0.0 or (x[i - 1] < 0.0) != (x[i] < 0.0):
            return i
    return n


def apply_short(wav_in, wav_out, *, seconds=SHORT_SECONDS, item_id="",
                zero_crossing_window_s=SHORT_ZC_WINDOW_S):
    """First `seconds` of the prompt, cut at a zero crossing.

    A prompt already shorter than `seconds` is kept whole and the realization
    says so (`truncated: false`); padding it would make the condition "3 s of
    speech plus silence" for some speakers and "3 s of speech" for others.
    """
    x, sr = sf.read(wav_in, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    want = int(round(seconds * sr))
    truncated = x.size > want
    if truncated:
        cut = _zero_crossing_at_or_before(x, want,
                                          int(round(zero_crossing_window_s * sr)))
        y = x[:cut]
    else:
        cut = x.size
        y = x
    os.makedirs(os.path.dirname(os.path.abspath(wav_out)) or ".", exist_ok=True)
    sf.write(wav_out, y, sr, subtype="PCM_16")
    return {"chain": "short", "item_id": item_id, "requested_s": float(seconds),
            "source_s": round(x.size / sr, 6), "kept_s": round(y.size / sr, 6),
            "truncated": bool(truncated), "cut_sample": int(cut),
            "on_zero_crossing": bool(truncated and cut != want),
            "sr_out": int(sr), "sha256": sha256_file(wav_out)}


def link_or_copy(src, dst):
    """Hard-link `dst` to `src`, a copy where the filesystem refuses; True if linked."""
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
        return True
    except OSError:
        shutil.copyfile(src, dst)
        return False


def apply_clean(wav_in, wav_out, *, item_id=""):
    """The untouched prompt. Hard-linked when the filesystem allows it: a set is
    120 copies of files that already exist in the repo, and `clean` is five of
    the thirty sets."""
    os.makedirs(os.path.dirname(os.path.abspath(wav_out)) or ".", exist_ok=True)
    linked = link_or_copy(wav_in, wav_out)
    info = sf.info(wav_out)
    return {"chain": "clean", "item_id": item_id, "hardlinked": linked,
            "sr_out": int(info.samplerate), "duration_s": round(info.duration, 6),
            "sha256": sha256_file(wav_out)}


def _portable(path):
    """`~/...` for a file under the home directory, so provenance does not pin a user."""
    home = os.path.expanduser("~").rstrip(os.sep) + os.sep
    return "~/" + path[len(home):] if path.startswith(home) else path


def import_prompt(wav_in, wav_out, *, item_id=""):
    """The clean leg of a family whose prompts live outside the repo.

    A prompt already in the set format (16 kHz mono PCM_16 WAV) is copied byte for
    byte; anything else is downmixed and resampled to it. Always a real copy,
    never a link, so the set survives the other checkout moving or vanishing.
    """
    os.makedirs(os.path.dirname(os.path.abspath(wav_out)) or ".", exist_ok=True)
    info = sf.info(wav_in)
    verbatim = (info.format == "WAV" and info.samplerate == SR and info.channels == 1
                and info.subtype == "PCM_16")
    if verbatim:
        shutil.copyfile(wav_in, wav_out)
    else:
        x, sr = sf.read(wav_in, dtype="float64", always_2d=True)
        x = x.mean(axis=1)
        if sr != SR:
            g = math.gcd(SR, int(sr))
            x = resample_poly(x, SR // g, int(sr) // g)
        sf.write(wav_out, np.clip(x, -1.0, 1.0), SR, subtype="PCM_16")
    out = sf.info(wav_out)
    imported_from = (rel(wav_in) if os.path.abspath(wav_in).startswith(REPO + os.sep)
                     else _portable(wav_in))
    return {"chain": "clean", "item_id": item_id, "imported_from": imported_from,
            "copied_verbatim": verbatim, "sr_in": int(info.samplerate),
            "channels_in": int(info.channels), "sr_out": int(out.samplerate),
            "duration_s": round(out.duration, 6), "sha256": sha256_file(wav_out)}


def realize_ref(cond, src_abs, dst_abs, uttid):
    """Produce one set wav from one clean prompt; return its realization dict."""
    if cond == "clean":
        return apply_clean(src_abs, dst_abs, item_id=uttid)
    if cond == "import":
        return import_prompt(src_abs, dst_abs, item_id=uttid)
    if cond == "short":
        return apply_short(src_abs, dst_abs, item_id=uttid,
                           seconds=SHORT_SECONDS,
                           zero_crossing_window_s=SHORT_ZC_WINDOW_S)
    if cond == "tel":
        return apply_telephony(src_abs, dst_abs, item_id=uttid,
                               **REF_CHAINS["tel"]["params"])
    if cond == "gsm":
        return apply_gsm(src_abs, dst_abs, item_id=uttid,
                         **REF_CHAINS["gsm"]["params"])
    if cond == "room":
        p = REF_CHAINS["room"]["params"]
        return apply_room(src_abs, dst_abs, item_id=uttid, snr_db=tuple(p["snr_db"]),
                          sr_out=p["sr_out"])
    if cond == "xling":
        # what `clean` does for an imported-prompt family, from the partner's source
        return {**import_prompt(src_abs, dst_abs, item_id=uttid), "chain": "xling"}
    raise SystemExit(f"[build] unknown reference condition {cond!r}")


def _realize_one(job):
    cond, src, dst, uttid = job
    return uttid, realize_ref(cond, src, dst, uttid)


# --------------------------------------------------------------------------
# Set assembly
# --------------------------------------------------------------------------
def set_name(family, cond):
    return f"{family}_{cond}"


def set_dir(family, cond, lang):
    return os.path.join(DATA_OUT, set_name(family, cond), lang)


def write_dialogue(family, cond, lang, out, items):
    """The dialogue audio and its index files of one dialogue-family set.

    The clean set imports every context turn and the real target turn into
    `out/dialogue/`; the other refconds point at those same files (context audio
    is never degraded, only the voice prompt is). Every set records each file's
    sha256 and writes `dialogue.jsonl`, `dialogue_mismatch.jsonl` (the control
    contexts, items that have one) and `target_wav.scp`.
    """
    if cond == "clean":
        ddir = os.path.join(out, "dialogue")
        if os.path.isdir(ddir):
            shutil.rmtree(ddir)
        os.makedirs(ddir)
        for it in items:
            for src, dst in it["dialogue_sources"]:
                import_prompt(src, os.path.join(REPO, dst),
                              item_id=os.path.basename(dst)[:-len(".wav")])
    else:
        missing = [dst for it in items for _, dst in it["dialogue_sources"]
                   if not os.path.exists(os.path.join(REPO, dst))]
        if missing:
            raise SystemExit(f"[build] {set_name(family, cond)}/{lang}: dialogue audio "
                             f"missing (first: {missing[0]}); build "
                             f"{set_name(family, 'clean')}/{lang} first")
    for it in items:
        for c in it["context"] + (it["mismatch_context"] or []):
            path = os.path.join(REPO, c["wav"])
            c["sha256"] = sha256_file(path)
            c["duration_s"] = round(sf.info(path).duration, 6)
        it["target_sha256"] = sha256_file(os.path.join(REPO, it["target_wav"]))
    for name, key in (("dialogue.jsonl", "context"), ("dialogue_mismatch.jsonl", "mismatch_context")):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            for it in items:
                if it[key] is None:
                    continue
                f.write(json.dumps({"uttid": it["uttid"], "target_speaker": it["target_speaker"],
                                    "context": [{k: c[k] for k in ("speaker", "name", "text", "wav")}
                                                for c in it[key]]},
                                   ensure_ascii=False) + "\n")
    write_lines(os.path.join(out, "target_wav.scp"),
                [(it["uttid"], it["target_wav"]) for it in items])


def write_nonverbal(out, items):
    """The real recordings of one `nonverbal` set: each item's target clip imported
    into `out/target/`, its sha256 and duration recorded, and `target_wav.scp`."""
    tdir = os.path.join(out, "target")
    if os.path.isdir(tdir):
        shutil.rmtree(tdir)
    os.makedirs(tdir)
    for it in items:
        dst = os.path.join(REPO, it["target_wav"])
        import_prompt(it["target_source"], dst, item_id=it["uttid"] + "_target")
        it["target_sha256"] = sha256_file(dst)
        it["target_duration_s"] = round(sf.info(dst).duration, 6)
    write_lines(os.path.join(out, "target_wav.scp"),
                [(it["uttid"], it["target_wav"]) for it in items])


#: the keys of a provenance item, in the order they are written (an item holds a subset)
PROVENANCE_ITEM_KEYS = (
    "uttid", "text", "prompt_text", "source_uttid", "conversation", "clean_source_wav",
    "prompt_wav", "realization", "entity", "written", "category",
    "carrier", "domain", "arm",
    "gold_spoken", "accepted_spoken", "rejected_spoken", "gold_excluded", "nsw",
    "semiotic_class", "doc_id", "source", "boundary",
    "unit_span", "n_units", "n_chars",
    "n_sentences", "author",
    "name", "name_native", "name_type", "origin", "origin_kind",
    "source_id", "name_source", "ipa", "ipa_source",
    "homograph", "wordid", "pos", "pron_whd", "pron_ipa", "pron_arpabet",
    "gloss", "pinyin", "tone", "senses",
    "homograph_type", "whd_split", "whd_sentence_id", "span", "relabel", "excluded",
    "emotion", "level", "cv3_uttid", "cv3_source_wav",
    "source_speaker", "source_emotion", "source_group", "prompt_source_id",
    "target_speaker", "context", "mismatch_context", "target_wav",
    "target_sha256", "target_duration_s",
    "nv_tag", "nv_detector_tag", "nv_verified", "nv_position", "nv_word_index",
    "nv_source", "nv_license", "nv_key", "nv_window", "nv_start", "nv_end",
    "nv_confidence", "nv_likely", "nv_evidence", "nv_omni_p_yes",
    "speaker", "speaker_basis", "prompt_key", "prompt_spk_cos",
    "prompt_nv_checked",
    "joyo_key", "kanji", "reading", "reading_type", "n_kanji_readings",
    "gold_pron",
    "prompt_vid", "prompt_seg", "target_vid", "target_seg",
    "spk_ref_source", "spk_ref_wav", "esd_index", "class", "value", "pair_id", "pair_dissolved",
    "prompt_source_uttid", "xling_prompt_lang",
    # the subclass fields of the nsw ladders and norm_tail (scripts/prep/families/), for per-subclass curves
    "unit", "unit_kind", "unit_set", "number_form", "negative", "coherent", "pair_key",
    "scale", "zero_pattern", "comma", "n_digits",
    "currency", "form", "cents", "magnitude", "per_unit", "scale_suffix", "subclass")


def build_set(family, cond, lang, n, seed, overwrite, jobs):
    """Write `data/<family>_<cond>/<lang>/` and return its provenance dict."""
    out = set_dir(family, cond, lang)
    if os.path.isdir(out) and os.listdir(out) and not overwrite:
        raise SystemExit(f"[build] {rel(out)} exists; pass --overwrite to rebuild")
    if family in BANK_FAMILIES:
        return build_bank_set(family, cond, lang, n, seed)
    items, text_src = build_items(family, lang, n, seed)
    if cond == "xling":
        items = xling_items(family, lang, items, seed)

    wav_dir = os.path.join(out, "waveform")
    if os.path.isdir(wav_dir):
        shutil.rmtree(wav_dir)
    os.makedirs(wav_dir, exist_ok=True)

    imported = family in IMPORTED_PROMPTS
    if imported and cond in ("clean", "xling"):
        jobs_list = [("import" if cond == "clean" else "xling", it["import_source"],
                      os.path.join(wav_dir, it["uttid"] + ".wav"), it["uttid"])
                     for it in items]
    else:
        missing = [it["clean_source_wav"] for it in items
                   if not os.path.exists(os.path.join(REPO, it["clean_source_wav"]))]
        if missing:
            raise SystemExit(f"[build] {set_name(family, cond)}/{lang}: clean "
                             f"originals missing (first: {missing[0]}); build "
                             f"{set_name(family, 'clean')}/{lang} first")
        jobs_list = [(cond, os.path.join(REPO, it["clean_source_wav"]),
                      os.path.join(wav_dir, it["uttid"] + ".wav"), it["uttid"])
                     for it in items]
    # A prompt several items share (`entityx` reuses each about seven times) is
    # realized once: every chain but `room` is a function of its input alone, so
    # the other items hard-link those bytes and record the uttid they share them
    # with. `room` draws its response and noise per uttid.
    first, unique, shared = {}, [], []
    for job in jobs_list:
        if job[1] in first and cond != "room":
            shared.append((job, first[job[1]]))
        else:
            first[job[1]] = job
            unique.append(job)
    if jobs > 1 and cond != "clean":
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            realized = dict(pool.map(_realize_one, unique, chunksize=4))
    else:
        realized = dict(_realize_one(j) for j in unique)
    for (_, _, dst, uttid), (_, _, first_dst, first_uttid) in shared:
        link_or_copy(first_dst, dst)
        realized[uttid] = {**realized[first_uttid], "item_id": uttid,
                           "shared_with": first_uttid}

    for it in items:
        it["prompt_wav"] = rel(os.path.join(wav_dir, it["uttid"] + ".wav"))
        it["realization"] = realized[it["uttid"]]
    if family in DIALOGUE_FAMILIES:
        if family == "cottts":
            write_cottts_previous_turns(out, items)
        write_dialogue(family, cond, lang, out, items)
    if family == "nonverbal":
        write_nonverbal(out, items)
    if family == "vbsent":
        write_spk_ref(family, cond, lang, out, items)

    write_lines(os.path.join(out, "prompt_text"),
                [(it["uttid"], it["prompt_text"]) for it in items])
    write_lines(os.path.join(out, "prompt_wav.scp"),
                [(it["uttid"], it["prompt_wav"]) for it in items])
    write_lines(os.path.join(out, "text"),
                [(it["uttid"], it["text"]) for it in items])
    if cond in DEGRADING:
        write_lines(os.path.join(out, "ref_wav.scp"),
                    [(it["uttid"], it["clean_source_wav"]) for it in items])
    elif os.path.exists(os.path.join(out, "ref_wav.scp")):
        os.remove(os.path.join(out, "ref_wav.scp"))

    prov = {
        "set": set_name(family, cond),
        "text_family": family,
        "ref_condition": cond,
        "lang": lang,
        "n_items": len(items),
        "seed": int(seed),
        "builder": BUILDER,
        "builder_version": BUILDER_VERSION,
        "command": f"python {BUILDER} --text {family} --ref {cond} --lang {lang} "
                   f"--n {n} --seed {seed}",
        "uttid_rule": f"{family}_{lang}_<NNNN>; identical across all reference "
                      "conditions of this text family",
        **({"xling_prompt_lang": XLING_PARTNER[lang]} if cond == "xling" else {}),
        "text_source": text_src,
        "prompt_source": prompt_source(family, lang),
        "reference_chain": {"name": cond, **REF_CHAINS[cond],
                            "ffmpeg": ffmpeg_version()
                            if cond in ("tel", "gsm") else None},
        "ref_wav_scp": ((f"<uttid> <clean original {IMPORTED_PROMPT_ORIGIN[family]}, "
                         "as imported into the clean set>" if family in IMPORTED_PROMPTS else
                         "<uttid> <clean original FLEURS-R prompt>")
                        + ", so speaker similarity can also be scored against "
                        "the clean voice") if cond in DEGRADING else None,
        "items": [{k: it[k] for k in PROVENANCE_ITEM_KEYS if k in it} for it in items],
    }
    with open(os.path.join(out, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")
    return prov


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------
def _wav_problems(label, path):
    """`(problems, n_samples)` of one set wav: readable, 16 kHz, mono, not silent.
    `n_samples` is None when the file could not be read."""
    if not os.path.exists(path):
        return [f"{label} missing {rel(path)}"], None
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception as exc:                                       # noqa: BLE001
        return [f"{label}: unreadable ({exc})"], None
    bad = []
    if sr != SR:
        bad.append(f"{label}: {sr} Hz, expected {SR}")
    if x.ndim != 1:
        bad.append(f"{label}: {x.shape[1]} channels, expected mono")
    if x.size == 0 or float(np.max(np.abs(x))) < SILENCE_PEAK:
        bad.append(f"{label}: silent")
    return bad, len(x)


def _verify_dialogue(out, cond, ids):
    """Problems of a dialogue-family set's `dialogue.jsonl`, `dialogue_mismatch.jsonl`,
    `target_wav.scp` and the audio they point at."""
    jl, scp = os.path.join(out, "dialogue.jsonl"), os.path.join(out, "target_wav.scp")
    mjl = os.path.join(out, "dialogue_mismatch.jsonl")
    bad = [f"missing {os.path.basename(p)}" for p in (jl, mjl, scp) if not os.path.exists(p)]
    if bad:
        return bad
    with open(jl, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    targets = read_pairs(scp)
    if [e["uttid"] for e in entries] != ids:
        bad.append("dialogue.jsonl uttids differ from prompt_wav.scp")
    if [u for u, _ in targets] != ids:
        bad.append("target_wav.scp uttids differ from prompt_wav.scp")
    referenced = []
    for e in entries:
        uid, ctx = e["uttid"], e["context"]
        if not ctx:
            bad.append(f"{uid}: empty context")
            continue
        dense = {}
        for s in [c["speaker"] for c in ctx] + [e["target_speaker"]]:
            dense.setdefault(s, len(dense))
        if any(s != i for s, i in dense.items()):
            bad.append(f"{uid}: speaker indices not dense by first appearance")
        if e["target_speaker"] == ctx[-1]["speaker"]:
            bad.append(f"{uid}: target speaker also speaks the last context turn")
        referenced += [(f"{uid} context {k}", c["wav"]) for k, c in enumerate(ctx, 1)]
    with open(mjl, encoding="utf-8") as f:
        mismatch = [json.loads(line) for line in f if line.strip()]
    real = {e["uttid"]: e for e in entries}
    order = {u: i for i, u in enumerate(ids)}
    pos = [order.get(m["uttid"], -1) for m in mismatch]
    if -1 in pos or pos != sorted(set(pos)):
        bad.append("dialogue_mismatch.jsonl uttids are not an ordered subset of the set's")
    for m in mismatch:
        uid, e = m["uttid"], real.get(m["uttid"])
        if e is None:
            continue
        if ([c["name"] for c in m["context"]] != [c["name"] for c in e["context"]]
                or [c["speaker"] for c in m["context"]] != [c["speaker"] for c in e["context"]]
                or m["target_speaker"] != e["target_speaker"]):
            bad.append(f"{uid}: mismatched context does not keep the speakers and their order")
        referenced += [(f"{uid} mismatch {k}", c["wav"]) for k, c in enumerate(m["context"], 1)]
    referenced += [(f"{uid} target", wav) for uid, wav in targets]
    for label, wav in referenced:
        path = os.path.join(REPO, wav)
        if not os.path.abspath(path).startswith(REPO + os.sep):
            bad.append(f"{label}: {wav} is outside the repo")
            continue
        bad += _wav_problems(label, path)[0]
    if cond == "clean":
        ddir = os.path.join(out, "dialogue")
        have = set(os.listdir(ddir)) if os.path.isdir(ddir) else set()
        want = {os.path.basename(w) for _, w in referenced}
        if have != want:
            bad.append(f"dialogue/ holds {len(have - want)} unreferenced and lacks "
                       f"{len(want - have)} referenced file(s)")
    return bad


def _verify_nonverbal(out, ids, text, items):
    """Problems of a `nonverbal` set's `target_wav.scp`, its audio, and its tags:
    every text carries exactly its item's one NVMOS tag."""
    scp = os.path.join(out, "target_wav.scp")
    if not os.path.exists(scp):
        return ["missing target_wav.scp"]
    bad = []
    targets = read_pairs(scp)
    if [u for u, _ in targets] != ids:
        bad.append("target_wav.scp uttids differ from prompt_wav.scp")
    for uid, wav in targets:
        path = os.path.join(REPO, wav)
        if not os.path.abspath(path).startswith(REPO + os.sep):
            bad.append(f"{uid} target: {wav} is outside the repo")
            continue
        bad += _wav_problems(f"{uid} target", path)[0]
    tdir = os.path.join(out, "target")
    have = set(os.listdir(tdir)) if os.path.isdir(tdir) else set()
    extra = have - {os.path.basename(w) for _, w in targets}
    if extra:
        bad.append(f"target/ holds {len(extra)} unreferenced file(s)")
    tags = {it["uttid"]: it.get("nv_tag") for it in items}
    for uid, val in text:
        spans = re.findall(r"\[[^\[\]]+\]", val)
        if spans != [f"[{tags.get(uid)}]"]:
            bad.append(f"{uid}: tags {spans}, expected [{tags.get(uid)}]")
    return bad


def verify_set(family, cond, lang, expect_n=None):
    """Structural + audio checks on one built set. Returns `(ok, n, problems)`."""
    out = set_dir(family, cond, lang)
    bad = []
    needed = ["prompt_text", "prompt_wav.scp", "text", "provenance.json"]
    if cond in DEGRADING + STYLE_CONDS:
        needed.append("ref_wav.scp")
    if family == "vbsent":
        needed.append("spk_ref_wav.scp")
    for f in needed:
        if not os.path.exists(os.path.join(out, f)):
            bad.append(f"missing {f}")
    if not os.path.isdir(os.path.join(out, "waveform")):
        bad.append("missing waveform/")
    if bad:
        return False, 0, bad

    ptext = read_pairs(os.path.join(out, "prompt_text"))
    text = read_pairs(os.path.join(out, "text"))
    scp = load_scp_items(os.path.join(out, "prompt_wav.scp"))
    ids = [u for u, _ in scp]
    n = len(ids)
    if expect_n is not None and n != expect_n:
        bad.append(f"{n} items, expected {expect_n}")
    if len(set(ids)) != n:
        bad.append("duplicate uttids")
    if [u for u, _ in ptext] != ids:
        bad.append("prompt_text uttids differ from prompt_wav.scp")
    if [u for u, _ in text] != ids:
        bad.append("text uttids differ from prompt_wav.scp")
    for uid, val in text:
        if not val.strip():
            bad.append(f"{uid}: empty target text")
    for scp_name in ("ref_wav.scp", "spk_ref_wav.scp"):
        if not os.path.exists(os.path.join(out, scp_name)):
            continue
        ref = load_scp_items(os.path.join(out, scp_name))
        if [u for u, _ in ref] != ids:
            bad.append(f"{scp_name} uttids differ from prompt_wav.scp")
        for uid, path in ref:
            if not os.path.exists(path):
                bad.append(f"{uid}: {scp_name} missing {path}")

    n_wav = 0
    for uid, path in scp:
        if not os.path.exists(path):
            bad.append(f"{uid}: prompt_wav missing {path}")
            continue
        problems, n_samples = _wav_problems(uid, path)
        bad += problems
        if n_samples is None:
            continue
        n_wav += 1
        if cond == "short" and n_samples > int(round(SHORT_SECONDS * SR)):
            bad.append(f"{uid}: {n_samples / SR:.2f}s > {SHORT_SECONDS}s")
    prov_path = os.path.join(out, "provenance.json")
    if os.path.exists(prov_path):          # references beyond the prompt (`gen.voices[1:]`, duet's speaker 2)
        with open(prov_path, encoding="utf-8") as f:
            more = [(it["uttid"], v) for it in json.load(f).get("items") or []
                    for v in ((it.get("gen") or {}).get("voices") or [])[1:]]
        for uid, v in more:
            path = os.path.join(REPO, v)
            if not os.path.exists(path):
                bad.append(f"{uid}: reference missing {v}")
                continue
            problems, n_samples = _wav_problems(uid, path)
            bad += problems
            n_wav += n_samples is not None
    extra = len(os.listdir(os.path.join(out, "waveform"))) - n_wav
    if extra:
        bad.append(f"waveform/ has {extra} file(s) not in prompt_wav.scp")
    if family in DIALOGUE_FAMILIES:
        bad += _verify_dialogue(out, cond, ids)
    if family == "nonverbal":
        with open(os.path.join(out, "provenance.json"), encoding="utf-8") as f:
            items = json.load(f)["items"]
        bad += _verify_nonverbal(out, ids, text, items)
    return not bad, n, bad


def verify_cross(family, langs, conds=REF_CONDS):
    """uttids, target texts and prompt transcripts must be identical across a
    family's refconds (`xling` and `STYLE_CONDS` swap the prompt recording: their
    target text only)."""
    bad = []
    for lang in langs:
        for name in ("text", "prompt_text") + (
                ("dialogue.jsonl", "dialogue_mismatch.jsonl", "target_wav.scp")
                if family in DIALOGUE_FAMILIES else ()):
            base = None
            for cond in conds:
                if (cond == "xling" or cond in STYLE_CONDS) and name != "text":
                    continue
                p = os.path.join(set_dir(family, cond, lang), name)
                if not os.path.exists(p):
                    bad.append(f"{family}_{cond}/{lang}: no {name} file")
                    continue
                rows = read_pairs(p)
                if base is None:
                    base = (cond, rows)
                elif rows != base[1]:
                    bad.append(f"{family}_{cond}/{lang} {name} differs from "
                               f"{family}_{base[0]}/{lang}")
    return not bad, bad


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def all_targets():
    """Every set, a family's clean sets (all languages) before its other
    conditions: a degraded set reads its clean originals, and an `xling` set its
    partner language's."""
    return [(fam, cond, lang) for fam in TEXT_FAMILIES
            for cond in family_refs(fam) for lang in FAMILY_LANGS[fam]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", choices=TEXT_FAMILIES, help="text family")
    ap.add_argument("--ref", choices=REF_CONDS + STYLE_CONDS,
                    help="reference condition (whisper/shout: stylechan only)")
    ap.add_argument("--lang", help="language code")
    ap.add_argument("--n", type=int, default=None,
                    help="items per set (default: the family's, see FAMILY_N)")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--overwrite", action="store_true",
                    help="rebuild a set that already exists")
    ap.add_argument("--all", action="store_true",
                    help="build the full cross for every family's languages; "
                         "--text/--ref/--lang then narrow it")
    ap.add_argument("--verify-only", action="store_true",
                    help="verify already-built sets, build nothing")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1),
                    help="parallel workers for the codec legs")
    args = ap.parse_args()

    if args.all:
        targets = [(f, c, lg) for f, c, lg in all_targets()
                   if (args.text in (None, f)) and (args.ref in (None, c))
                   and (args.lang in (None, lg))]
    else:
        if not (args.text and args.ref and args.lang):
            ap.error("give --text, --ref and --lang, or --all")
        targets = [(args.text, args.ref, args.lang)]
        if args.ref not in family_refs(args.text):
            ap.error(f"{args.text} is built for {', '.join(family_refs(args.text))} only")

    def n_for(fam, lang):
        return args.n if args.n is not None else family_n(fam, lang)

    if not args.verify_only:
        for fam, cond, lang in targets:
            build_set(fam, cond, lang, n_for(fam, lang), args.seed, args.overwrite,
                      args.jobs)
            print(f"[build] data/{set_name(fam, cond)}/{lang}: {n_for(fam, lang)} items",
                  flush=True)

    failed, total_wav = 0, 0
    print(f"{'set':<22}{'lang':<6}{'items':>7}{'wavs':>7}  status")
    for fam, cond, lang in targets:
        ok, n, bad = verify_set(fam, cond, lang, n_for(fam, lang))
        total_wav += n
        status = "ok" if ok else "FAIL: " + "; ".join(bad[:3])
        print(f"{set_name(fam, cond):<22}{lang:<6}{n:>7}{n:>7}  {status}")
        failed += not ok
    for fam in sorted({f for f, _, _ in targets}):
        langs = sorted({lg for f, _, lg in targets if f == fam})
        conds = sorted({c for f, c, _ in targets if f == fam}, key=family_refs(fam).index)
        if len(conds) > 1:
            ok, bad = verify_cross(fam, langs, conds)
            print(f"[cross] {fam}: " + ("uttids/text identical across "
                                        f"{len(conds)} refconds" if ok
                                        else "FAIL: " + "; ".join(bad[:3])))
            failed += not ok
    print(f"[total] {len(targets)} sets, {total_wav} wavs, {failed} failure(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
