"""Per-item detail of the family sets for the explorer's drawer (explorer/serve.py
build_utterances, explorer/r2_media.py export): for every item of one system's leaf, what
it asked for, what the scorer heard, and the verdict, from the scorer's own per-item
files. One adapter per family (base.Adapter), grouped by what the families measure:

    reading.py        homograph, joyo, irregular, pseudoword, phoneseq
    normalization.py  entityx, norm, normcase, nsw
    delivery.py       longform, oration, emotion, nonverbal, repetition, lengthsweep,
                      punctprosody, stylechan

The leaf shown is draw 1 (results/<model>/<set>/<lang>); for a pass-graded family each
item also carries `draws`, its verdict in every draw on disk
(results/_draws/run<k>/<model>/<set>/<lang>), so pass@k items read as such.

The families of RESULTS_CONDITIONS.md get the report's failure rule here, per draw, as
build_conditions applies it before aggregating (utils/failures.py): an item whose
generation is missing, runs away, stops at its length cap or transcribes empty carries
`failed` (the reason) and the kind's failure value: wrong on a binary grade, WER_CLIP
100. The item-bank families' scorers apply the rule themselves.
"""
import os

from scripts.results_doc.build_conditions import COVER_METRIC, FAIL_VALUE, MAX_DRAWS, METRICS
from scripts.results_doc.build_families import FAMILIES, ITEM_FAMILIES
from utils.failures import failures

from . import delivery, normalization, reading

ADAPTERS = {**reading.ADAPTERS, **normalization.ADAPTERS, **delivery.ADAPTERS}
TITLES = {f[0]: f[1] for f in FAMILIES + ITEM_FAMILIES}
#: set -> family: the Report families run on <family>_clean, the item-bank families name
#: their sets per metric (stylechan_whisper, …)
SETS = {f"{f[0]}_clean": f[0] for f in FAMILIES}
SETS.update({m[1]: f[0] for f in ITEM_FAMILIES for m in f[3]})
SETS.setdefault("instruct_clean", "instruct")
SETS.setdefault("instruct_v2_clean", "instruct")
SETS.setdefault("punctprosody_v2_clean", "punctprosody")
SETS.setdefault("lengthsweep_hard_clean", "lengthsweep")
SETS.setdefault("duet_clean", "duet")
SETS.setdefault("pauses_clean", "pauses")
SETS.setdefault("stream_clean", "stream")
SETS.setdefault("nsw_hard_clean", "nsw")
SETS.setdefault("nsw_units_clean", "nsw")
SETS.setdefault("nsw_magnitude_clean", "nsw")
SETS.setdefault("nsw_money_clean", "nsw")
SETS.setdefault("norm_hard_clean", "norm_spoken")
SETS.setdefault("norm_tail_clean", "norm_spoken")
TITLES.setdefault("norm_spoken", "Text normalization (spoken ASR)")
SETS.setdefault("repetition_hard_clean", "repetition")
SETS.setdefault("homograph_hard_clean", "homograph")
SETS.setdefault("irregular_hard_clean", "irregular")
SETS.setdefault("entityx_clean_sub1500", "entityx")
TITLES.setdefault("instruct", "Style instructions")
TITLES.setdefault("duet", "Two-speaker dialogue")
TITLES.setdefault("pauses", "Pause control")
TITLES.setdefault("stream", "Streaming TTS")
#: item-bank set -> its families-view metric label
SET_GRADE = {m[1]: m[2] for f in ITEM_FAMILIES for m in f[3]}


def family_of(set_):
    """The family whose adapter grades `set_`, or None (a core task, an unknown set)."""
    fam = SETS.get(set_)
    return fam if fam in ADAPTERS else None


def leaves(root, model, set_, lang):
    """The draw leaves on disk, draw 1 first (absolute paths); none without draw 1."""
    first = os.path.join(root, "results", model, set_, lang)
    if not os.path.isdir(first):
        return []
    more = [os.path.join(root, "results", "_draws", f"run{k}", model, set_, lang)
            for k in range(2, MAX_DRAWS + 1)]
    return [first] + [d for d in more if os.path.isdir(d)]


def paths(root, model, set_, lang):
    """Every file `attach` reads (the server's cache signature)."""
    ad = ADAPTERS[family_of(set_)]
    data = os.path.join(root, "data", set_, lang)
    out = [os.path.join(data, "provenance.json"), os.path.join(data, "text")]
    for leaf in leaves(root, model, set_, lang):
        out += [os.path.join(leaf, f) for f in
                ad.files + ("wavs", "generation_report.json", "wav_res_ref_text.wer.raw")]
    return out


def _fail(items, failed, kind):
    """The failure rule on one draw's items, in place."""
    for uid, reason in failed.items():
        it = items.setdefault(uid, {})
        it["failed"] = reason
        if kind == "bin":
            it["ok"] = 0
            if "units" in it:
                it["units"] = [0] * len(it["units"])
        else:
            it["value"] = FAIL_VALUE[kind]


def attach(root, model, set_, lang):
    """`(descriptor, {uttid: item})` of one system's leaf of a family set."""
    fam = family_of(set_)
    ad = ADAPTERS[fam]
    # an item-bank set's grade (and its pair grade) reads as its families-view metric
    # (stylechan_whisper: "whisper followed", punctprosody: "pair accuracy")
    desc = dict(ad.describe(lang), family=fam, title=TITLES[fam], set=set_)
    if set_ in SET_GRADE:
        desc["grade"] = SET_GRADE[set_]
        if "pairs" in desc:
            desc["pairs"] = dict(desc["pairs"], grade=SET_GRADE[set_])
    data = os.path.join(root, "data", set_, lang)
    # the report families' failure kind (bin / wer / cer); None for the item-bank ones
    kind = METRICS[COVER_METRIC[fam]][2] if fam in COVER_METRIC else None
    draws = []
    for leaf in leaves(root, model, set_, lang):
        items = ad.load(leaf, data, lang)
        if kind in FAIL_VALUE:
            _fail(items, failures(data, leaf), kind)
        draws.append(items)
    items = draws[0] if draws else {}
    if desc["kind"] == "pass" and len(draws) > 1:
        for uid, it in items.items():
            it["draws"] = [d[uid].get("ok") if uid in d else None for d in draws]
    return desc, items
