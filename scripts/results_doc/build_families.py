#!/usr/bin/env python3
"""Build the families view payload (explorer `#view=families`) from the reading families.

The numbers are exactly those of RESULTS_CONDITIONS.md: a `Report`
(scripts/results_doc/build_conditions.py, locked; only imported here) renders, and
its `records` ({table, row, col, stats}) are mapped onto families by table title.
Part 2 (prompt robustness) is unscored and left out. The families after them
(ITEM_FAMILIES: irregular … stylechan) are read from their scorers' per-item files.

Coverage is computed here, per family set, language and system: `n/a` when the
system does not run it (utils/roster.py supports), `missing` with no generations,
`partial` with fewer than 98% of the items generated, `unscored` when generated but
fewer than 98% of the items are in the family's coverage score file of draw 1,
else `complete`. Cells, pairs, cases and classes are emitted only for complete
folders, so a stale score file of a regenerated folder never reaches the chart.

    python scripts/results_doc/build_families.py                  # -> _cache/families.json
    python scripts/results_doc/build_families.py --coverage-only  # list non-complete folders
"""
import argparse
import datetime
import functools
import glob
import json
import os
import sys

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.results_doc.build_conditions import (  # noqa: E402
    COVER_METRIC, MAX_DRAWS, MDE_POINTS, METRICS, Report, Trials, parse_nvmos)
from scripts.results_doc.build_gop_dashboard import read_leaf  # noqa: E402
from scripts.results_doc.rd_common import ordered_langs  # noqa: E402
from utils import roster as R  # noqa: E402
from utils.atomic import write_json_atomic  # noqa: E402
from utils.discreteness import bimodality_stats, order_violation_pair  # noqa: E402
from utils.paired_stats import paired_bootstrap  # noqa: E402

OUT = os.path.join(REPO, "scripts", "results_doc", "_cache", "families.json")
#: A folder counts as generated / scored from this share of the set's items on.
DONE_SHARE = 0.98


def _m(key, label, unit, higher=True, binary=None):
    return {"key": key, "label": label, "unit": unit, "higher": higher,
            "binary": unit == "%" and key not in ("wer", "kana_cer") if binary is None else binary}


WER = _m("wer", "WER_CLIP", "%", higher=False)
#: (key, title, question, metrics), in view order; the set is always `<key>_clean`.
FAMILIES = (
    ("entityx", "Entity match",
     "Are codes, plates and IDs read the way a person would read them?",
     [_m("pass", "pass@1", "%")]),
    ("norm", "Text normalization",
     "Are numbers, dates and units read correctly? written: graded on the WER transcript; "
     "verified: confirmed on a spoken-form transcript.",
     [_m("written", "written", "%"), _m("verified", "verified", "%")]),
    ("normcase", "Reported failure cases",
     "Four publicly reported normalization failures, right or wrong per draw.", []),
    ("homograph", "Homographs",
     "Is the intended reading of a heteronym pronounced? pair: both members of a minimal "
     "pair right.",
     [_m("pair", "pair accuracy", "%"), _m("item", "item accuracy", "%")]),
    ("joyo", "Jōyō kanji readings",
     "Japanese: is each kanji read with the expected reading?",
     [_m("exact", "exact reading", "%"), _m("kana_cer", "Kana-CER", "%", higher=False)]),
    ("nsw", "Numbers and written forms",
     "Value accuracy over 12 classes of numbers and written forms.",
     [_m("value", "value accuracy", "%"), _m("form", "form accuracy (en, verified)", "%")]),
    ("longform", "Long passages (16–25 s)",
     "WER on paragraph-length text in one request.", [WER]),
    ("oration", "Speeches (4–6 min)",
     "WER on full speeches through the sentence harness.", [WER]),
    ("emotion", "Emotion (CV3-Eval)",
     "Does the speech carry the prompt's emotion? gated: only items whose prompt emotion is "
     "recognized.",
     [_m("gated", "emotion match (gated)", "%"), _m("all", "emotion match (all items)", "%")]),
    ("nonverbal", "Non-verbal sounds",
     "Quality of tagged laughs, sighs and cries (drama3 runs), against the human recordings.",
     [_m("nvmos", "NVMOS", "0–5"), _m("mos", "SOTA-MOS", "1–5")]),
)
FAMILY_KEYS = tuple(f[0] for f in FAMILIES)

#: (family, payload metric) -> the build_conditions METRICS key whose trials give `fail %`.
FAIL_METRIC = {("nsw", "value"): "nsw", ("nsw", "form"): "nsw_form",
               ("entityx", "pass"): "entity", ("norm", "written"): "norm_w",
               ("norm", "verified"): "norm_v", ("homograph", "pair"): "gop",
               ("homograph", "item"): "gop", ("joyo", "exact"): "joyo",
               ("joyo", "kana_cer"): "joyo_cer", ("longform", "wer"): "wer",
               ("oration", "wer"): "wer",
               ("emotion", "gated"): "emotion", ("emotion", "all"): "emotion"}

# Report record titles (build_conditions.py). Part 2 writes the ROBUST table names,
# "2. Channel copying", and their "A. "-prefixed per-language appendix copies.
T_NSW_VALUE = "1. `nsw` — value accuracy"
T_NSW_FORM = "2. `nsw` en — form accuracy (verified)"
T_NSW_CLASS = "3. `nsw` — value accuracy by class, pooled over languages"
T_ENTITYX = "4. `entityx` — entity match"
T_NORM = "5. `norm` (EngConf) — span accuracy"
T_NORMCASE = "6. `normcase` — reported failures, per case"
T_HOMOGRAPH = "7. `homograph` — minimal-pair accuracy"
T_JOYO = "8. `joyo` — kanji readings"
T_RELIABILITY = "9. Reliability over draws"
T_NORMALIZER = "10. Normalizer contribution (tn − notn)"
T_WER = {"11. `longform` — WER_CLIP": "longform", "12. `oration` — WER_CLIP": "oration"}
#: `names` is not on the view: its only number is WER, which is not a pronunciation grade
#: (slurm/submit_condition_cross.sh does not score it).
T_NAMES = "13. `names` — WER_CLIP (intelligibility only — not a pronunciation grade)"
T_EMOTION = "CV3 `emotion` — emotion match (clean)"
T_NONVERBAL = "`nonverbal` — NVMOS"
PART2_TITLES = frozenset(name for name, *_ in Report.ROBUST) | {"2. Channel copying"}
#: Normalizer-table column -> family; the `nsw` columns are not drawn.
NORMALIZER_COLS = {"`entityx`": "entityx", "`norm`": "norm"}


def _r(v):
    return None if v is None else round(float(v), 3)


def _ci(ci, scale):
    return None if ci is None else [_r(scale * ci[0]), _r(scale * ci[1])]


def pass_cell(stats, system, lang, metric, binary, scale):
    """A pass-stats cell: pass@1 [CI] × `scale`, n, k, and pass@k / pass^k on a binary
    metric drawn more than once (on a continuous metric they are not defined)."""
    if not stats or stats.get("pass_at_1") is None:
        return None
    cell = {"system": system, "lang": lang, "metric": metric,
            "value": _r(scale * stats["pass_at_1"]), "ci": _ci(stats.get("pass_at_1_ci"), scale),
            "n": stats.get("n"), "k": stats.get("k")}
    if binary and (stats.get("k") or 0) > 1:
        for key in ("pass_at_k", "pass_all_k"):
            cell[key] = _r(scale * stats[key])
            cell[key + "_ci"] = _ci(stats.get(key + "_ci"), scale)
    return cell


def map_record(rec):
    """One Report record -> `[(family, kind, item)]`; kind is `cell`, `class`, `pair`
    or `cases`. Skipped tables give `[]`; a title not known here raises."""
    title, row, col, st = rec["table"], rec["row"], rec["col"], rec["stats"]

    def cells(family, *specs):
        # specs: (metric, lang, stats, binary, scale)
        out = []
        for metric, lang, stats, binary, scale in specs:
            c = pass_cell(stats, row, lang, metric, binary, scale)
            if c:
                out.append((family, "cell", c))
        return out

    if (title in (T_RELIABILITY, T_NAMES) or title.startswith("A. ")
            or title in PART2_TITLES):
        return []
    if title == T_NSW_VALUE:
        return cells("nsw", ("value", col, st, True, 100.0))
    if title == T_NSW_FORM:
        return cells("nsw", ("form", "en", st, True, 100.0)) if col == "all" else []
    if title == T_NSW_CLASS:
        if not st or st.get("pass_at_1") is None:
            return []
        return [("nsw", "class", {"system": row, "class": col, "value": _r(100 * st["pass_at_1"]),
                                  "ci": _ci(st.get("pass_at_1_ci"), 100.0), "n": st.get("n")})]
    if title == T_ENTITYX:
        return cells("entityx", ("pass", "en", st, True, 100.0))
    if title == T_NORM:
        return cells("norm", (col, "en", st, True, 100.0))
    if title == T_NORMCASE:
        return [("normcase", "cases", st)] if st else []
    if title == T_HOMOGRAPH:
        out = cells("homograph", ("pair", col, st, True, 100.0))
        acc = (st or {}).get("item_acc")
        if acc is not None:
            out.append(("homograph", "cell", {"system": row, "lang": col, "metric": "item",
                                              "value": _r(100 * acc), "ci": None,
                                              "n": None, "k": (st or {}).get("k")}))
        return out
    if title == T_JOYO:
        if col == "exact":
            return cells("joyo", ("exact", "ja", st, True, 100.0))
        if col == "kana_cer_capped":
            return cells("joyo", ("kana_cer", "ja", st, False, 100.0))
        return []
    if title == T_NORMALIZER:
        family = NORMALIZER_COLS.get(col)
        if family is None or not st or st.get("delta") is None:
            return []
        tn, notn = row.split("|", 1)
        p = (st.get("mcnemar") or {}).get("p", st.get("p"))
        return [(family, "pair", {"tn": tn, "notn": notn, "value": _r(100 * st["delta"]),
                                  "ci": [_r(100 * st["lo"]), _r(100 * st["hi"])],
                                  "p": p, "n": st.get("n")})]
    if title in T_WER:
        return cells(T_WER[title], ("wer", col, st, False, 1.0))
    if title == T_EMOTION:
        st = st or {}
        return cells("emotion", ("gated", col, st.get("gated"), True, 100.0),
                     ("all", col, st.get("all"), True, 100.0))
    if title == T_NONVERBAL:   # the reading-family view keeps the quality scores only
        return [("nonverbal", "cell", {"system": row, "lang": col, "metric": m,
                                       "value": _r(st[m]), "ci": None, "n": None, "k": None})
                for m in ("nvmos", "mos") if st.get(m) is not None]
    raise ValueError(f"unmapped table: {title}")


# --------------------------------------------------------------------------- #
# coverage
# --------------------------------------------------------------------------- #
def coverage_state(n_items, n_wavs, n_scored):
    if n_wavs == 0:
        return "missing"
    if n_wavs < DONE_SHARE * n_items:
        return "partial"
    if n_scored < DONE_SHARE * n_items:
        return "unscored"
    return "complete"


def load_nvmos_uids(leaf):
    """The uttids with a line in `nvmos.txt` (`<uttid> <score> ...`; `#`/`avg` lines skipped)."""
    with open(os.path.join(leaf, "nvmos.txt"), encoding="utf-8") as f:
        return {p[0]: 1 for p in (line.split() for line in f)
                if len(p) >= 2 and not p[0].startswith("#") and p[0] != "avg"}


def load_norm_read(leaf):
    """The uttids `score_norm.py` read: its graded `items` and its `gold_excluded` ones.
    The norm unit loader (`norm_w`) has no key for an item without a gradable region,
    so it cannot tell a finished folder from a stale one."""
    with open(os.path.join(leaf, "norm_eval.json"), encoding="utf-8") as f:
        d = json.load(f)
    return {it["uttid"]: 1 for it in d["items"] + d.get("gold_excluded", [])}


@functools.lru_cache(maxsize=None)
def homograph_intended(data, lang):
    """`{uttid: wordid}` of the built homograph set: the sense each item asks for."""
    with open(os.path.join(data, "homograph_clean", lang, "provenance.json"),
              encoding="utf-8") as f:
        return {it["uttid"]: it["wordid"] for it in json.load(f)["items"]}


def load_gop_current(leaf, intended):
    """`{uttid: row}` (build_gop_dashboard.read_leaf rows) of one homograph leaf's
    gop.txt, keeping only the rows that grade the sense the built set asks for (row
    gold == the provenance wordid). A leaf generated and scored on an earlier item
    list keeps uttids that now name other sentences: those rows are not scored items."""
    got = read_leaf(os.path.join(leaf, "gop.txt"))
    return {r["id"]: r for r in (got or {}).get("rows", []) if intended.get(r["id"]) == r["gold"]}


def coverage_loader(family, data=None):
    """`(files, loader)` that mark a leaf done and list its scored items (`data`: the
    data root, read by the homograph loader)."""
    if family == "nonverbal":
        return ("nvmos.txt",), load_nvmos_uids
    files, loader = METRICS[COVER_METRIC[family]][:2]
    if family == "homograph":
        return files, lambda leaf: load_gop_current(
            leaf, homograph_intended(data, os.path.basename(os.path.normpath(leaf))))
    return files, (load_norm_read if COVER_METRIC[family] == "norm_w" else loader)


def folder_counts(universe, leaf, loader):
    """`(n_wavs, n_scored)` of one draw-1 leaf: `*.wav` under `wavs/`, and the universe
    items whose key (`uttid` or `uttid#k`) the score loader returns (0 when it fails)."""
    n_wavs = len(glob.glob(os.path.join(leaf, "wavs", "*.wav")))
    try:
        keys = loader(leaf)
    except Exception:  # noqa: BLE001 - any unreadable score file is "not scored"
        keys = {}
    return n_wavs, len({k.split("#", 1)[0] for k in keys} & set(universe))


def folder_state(universe, leaf, loader):
    n_wavs, n_scored = folder_counts(universe, leaf, loader)
    return coverage_state(len(universe), n_wavs, n_scored), n_wavs, n_scored


def nonverbal_systems(rep):
    root = rep.results
    if not os.path.isdir(root):
        return []
    return sorted(s for s in os.listdir(root) if not s.startswith("_")
                  and os.path.isdir(os.path.join(root, s, "nonverbal_clean")))


def compute_coverage(rep):
    out = []
    for family in FAMILY_KEYS:
        set_ = f"{family}_clean"
        nonverbal = family == "nonverbal"
        systems = nonverbal_systems(rep) if nonverbal else rep.systems
        files, loader = coverage_loader(family, rep.data)
        for lang in rep.langs(set_):
            U = rep.universe(set_, lang)
            for s in systems:
                rec = {"family": family, "set": set_, "lang": lang, "system": s,
                       "state": "n/a", "n_items": len(U), "n_wavs": 0, "n_scored": 0,
                       "draws_have": 0, "draws_want": 0}
                if nonverbal or rep.supports(s, set_, lang):
                    leaf = os.path.join(rep.results, s, set_, lang)
                    rec["state"], rec["n_wavs"], rec["n_scored"] = folder_state(U, leaf, loader)
                    rec["draws_have"] = len(rep.leaves(s, set_, lang, files))
                    rec["draws_want"] = 1 if nonverbal else min(
                        R.draws(s, family, roster=rep.roster), MAX_DRAWS)
                out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# payload
# --------------------------------------------------------------------------- #
def _fail_pct(rep, family, cell):
    metric = FAIL_METRIC.get((family, cell["metric"]))
    if metric is None:
        return None
    tr = rep.trials(cell["system"], f"{family}_clean", cell["lang"], metric,
                    one=family == "emotion")
    return _r(100 * tr.nfail / tr.ntot) if tr and tr.ntot else None


#: Binary reading families that support multi-draw discreteness readouts (bimodality + order violation).
DISCRETENESS_SPECS = (
    ("entityx", "pass", "entity"),
    ("norm", "written", "norm_w"),
    ("homograph", "pair", "gop"),
    ("joyo", "exact", "joyo"),
    ("nsw", "value", "nsw"),
)
#: Known same-recipe scale pairs (weaker -> stronger) kept in fixed order for order-violation tracking.
SCALE_PAIRS = (
    ("omni_qwen3-tts-0.6b", "omni_qwen3-tts-1.7b"),
)


def _family_trials(rep, system, family, lang, metric_key):
    if family == "homograph":
        tr, _ = rep.homograph_trials(system, lang)
        return tr
    return rep.trials(system, f"{family}_clean", lang, metric_key)


def compute_discreteness(rep, state):
    """Per-family and cross-family discreteness readouts (bimodality & pairwise order violation)
    from complete binary multi-draw folders without altering locked `build_conditions.py`."""
    def complete(system, family, lang):
        return state.get((system, f"{family}_clean", lang)) == "complete"

    norm_pairs = [(notn, tn) for tn, notn in (rep.roster.get("normalizer_pairs") or [])]
    per_family = {}
    summary_bimod = []
    summary_order = []

    for family, metric_name, metric_key in DISCRETENESS_SPECS:
        langs = ordered_langs(rep.langs(f"{family}_clean"))
        bimod_rows = []
        order_rows = []
        by_lang_trials = {}   # lang -> {system: Trials}

        for lang in langs:
            tr_map = {}
            for s in rep.systems:
                if not complete(s, family, lang):
                    continue
                tr = _family_trials(rep, s, family, lang, metric_key)
                if tr is None or not tr.keys:
                    continue
                tr_map[s] = tr
                if tr.k >= 2:
                    bs = bimodality_stats(tr.T)
                    if bs is not None:
                        bimod_rows.append(dict(bs, system=s, family=family, lang=lang, metric=metric_name))
            by_lang_trials[lang] = tr_map

            # Pairwise order violations within this language (complete folders; works for k >= 1).
            sys_list = [s for s in rep.systems if s in tr_map]
            seen_pairs = set()

            def _add_pair(sa, sb, kind, keep_order):
                if sa not in tr_map or sb not in tr_map or sa == sb:
                    return
                key = (sa, sb) if keep_order else tuple(sorted((sa, sb)))
                if key in seen_pairs:
                    return
                seen_pairs.add(key)
                ta, tb = tr_map[sa], tr_map[sb]
                ov = order_violation_pair(ta.T, tb.T, ta.keys, tb.keys, keep_order=keep_order)
                if ov is None:
                    return
                a_out, b_out = (sb, sa) if ov["swapped"] else (sa, sb)
                order_rows.append(dict(ov, system_a=a_out, system_b=b_out, kind=kind,
                                       family=family, lang=lang, metric=metric_name))

            for sa, sb in SCALE_PAIRS:
                _add_pair(sa, sb, "scale", True)
            for sa, sb in norm_pairs:
                _add_pair(sa, sb, "normalizer", True)
            for i, sa in enumerate(sys_list):
                for sb in sys_list[i + 1:]:
                    _add_pair(sa, sb, "cross", False)

        # Pooled across languages (when the family has >1 language) for the cross-family summary.
        if len(langs) > 1:
            pooled_map = {}
            for s in rep.systems:
                parts = [by_lang_trials[l][s] for l in langs if s in by_lang_trials[l]]
                if not parts:
                    continue
                # Only pool when every supported language of this family for `s` is complete
                # or missing (same fairness rule as nsw classes).
                req = [l for l in langs if rep.supports(s, f"{family}_clean", l)]
                if len(parts) < len(req):
                    continue
                pooled = Trials.pool(parts)
                if pooled is None:
                    continue
                pooled_map[s] = pooled
                if pooled.k >= 2:
                    bs = bimodality_stats(pooled.T, pooled.strata)
                    if bs is not None:
                        rec = dict(bs, system=s, family=family, lang="all", metric=metric_name)
                        bimod_rows.append(rec)
                        summary_bimod.append(rec)
            # Pooled scale & cross pairs on shared languages
            seen_p = set()
            for sa, sb, kind, keep in (
                [(a, b, "scale", True) for a, b in SCALE_PAIRS]
                + [(a, b, "normalizer", True) for a, b in norm_pairs]
                + [(a, b, "cross", False) for i, a in enumerate(rep.systems)
                   for b in rep.systems[i + 1:]]
            ):
                if sa not in pooled_map or sb not in pooled_map:
                    continue
                key = (sa, sb) if keep else tuple(sorted((sa, sb)))
                if key in seen_p:
                    continue
                seen_p.add(key)
                ta, tb = pooled_map[sa], pooled_map[sb]
                ov = order_violation_pair(ta.T, tb.T, ta.keys, tb.keys,
                                          strata_a=ta.strata, keep_order=keep)
                if ov is None:
                    continue
                a_out, b_out = (sb, sa) if ov["swapped"] else (sa, sb)
                rec = dict(ov, system_a=a_out, system_b=b_out, kind=kind,
                           family=family, lang="all", metric=metric_name)
                order_rows.append(rec)
                summary_order.append(rec)
        else:
            summary_bimod.extend(bimod_rows)
            summary_order.extend(order_rows)

        per_family[family] = {"bimodality": bimod_rows, "order_violations": order_rows}

    return per_family, {"bimodality": summary_bimod, "order_violations": summary_order}


#: Families scored outside RESULTS_CONDITIONS.md by `scripts/score/score_<key>.py`, one
#: draw each. Each scorer writes `<key>.txt` into its leaf: one `<unit> <value> ...` line
#: per scored unit (an uttid; a `pair_NNN` for punctprosody), a `#N_EXPECTED: <n>` header,
#: optional `#FAIL_PCT: <x>` and an `avg` line. Binary values become % (0/1 × 100).
#: (key, title, question, [(metric, set, label, unit, higher)]), in view order.
ITEM_FAMILIES = (
    ("irregular", "Irregular words",
     "Is an irregular spelling (island, debt, loanwords) pronounced the established way "
     "rather than by the spelling rule? Forced choice between the two pronunciations on a "
     "phone recognizer.",
     [("acc", "irregular_clean", "established reading", "%", True)]),
    ("pseudoword", "Invented words",
     "Is an unseen invented word articulated as spelled? pass: phone error rate on the word "
     "≤ 0.25 against an accepted reading, no flag, and a better fit to that reading than to any "
     "clearly different reading one phone away. control: the same grade on ordinary regular words. "
     "Two sets: the first (120 two-syllable words in six carrier frames) and the rebuilt one "
     "(2026-12-13: words of three shapes, each with one agreed reading, in name-like sentences, "
     "kept only where a known-answer check shows the grader hears the word).",
     [("pass", "pseudoword_clean", "invented words (first set)", "%", True, ("pseudoword",)),
      ("control", "pseudoword_clean", "regular words (first set, control)", "%", True, ("regular",)),
      ("pass_v2", "pseudoword_v2_clean", "invented words (rebuilt set)", "%", True, ("pseudoword",)),
      ("control_v2", "pseudoword_v2_clean", "regular words (rebuilt set, control)", "%", True, ("regular",))]),
    ("phoneseq", "Consonant clusters",
     "Are mid-frequency and rare consonant clusters articulated? pass: phone error rate on "
     "the word ≤ 0.25, no flag, and a better fit to its reading than to any clearly different "
     "reading one phone away. control: the same grade on common clusters.",
     [("pass", "phoneseq_clean", "mid and rare clusters", "%", True, ("mid", "rare")),
      ("control", "phoneseq_clean", "common clusters (control)", "%", True, ("common",))]),
    ("namepron", "Foreign names",
     "Is a foreign person or place name said the way an informed American speaker says it rather "
     "than read off its spelling? Forced choice on one token of the name, between its accepted "
     "readings and the likely misreading; graded on the names with an authored reading that a "
     "known-answer check shows the grader can hear.",
     [("acc", "names_clean", "informed reading", "%", True)]),
    ("repetition", "Repetition counts",
     "Is a word or clause repeated exactly the requested number of times (2–5), without "
     "undercount, overcount or runaway?",
     [("exact", "repetition_clean", "exact count", "%", True)]),
    ("lengthsweep", "Length sweep (3–100 s)",
     "WER on a ladder of texts from 3 s to 100 s, each in one request without the sentence "
     "harness.",
     [("wer", "lengthsweep_clean", "WER_CLIP", "%", False)]),
    ("punctprosody", "Punctuation prosody",
     "Does punctuation change the prosody? One item = a pair of texts differing only in "
     "punctuation (. vs ?, !, comma, dash, ellipsis), same prompt.",
     [("pair", "punctprosody_clean", "pair accuracy", "%", True)]),
    ("stylechan", "Style and channel prompts",
     "Does a whispered or shouted prompt carry over to the speech, and does a room or "
     "telephone prompt leave the voicing intact? Graded against the same system's speech "
     "on the neutral prompt.",
     [("whisper", "stylechan_whisper", "whisper followed", "%", True),
      ("shout", "stylechan_shout", "shout followed", "%", True),
      ("room", "stylechan_room", "room prompt held", "%", True),
      ("tel", "stylechan_tel", "telephone prompt held", "%", True)]),
)
#: The span graders' ceiling (scripts/analysis/span_ceiling.py): how often their rule passes a correctly spoken
#: word of a set, per arm / tier. Shown beside the scores of `pseudoword` and `phoneseq`.
SPAN_CEILING = os.path.join(REPO, "assets", "gop", "span_ceiling_en.json")
SPAN_CEILING_LABEL = "correctly spoken words, as this grader hears them (Kokoro)"


def span_ceiling(set_, groups, path=None):
    """The grader's pass rate (%) on correct speech over `groups` of `set_` (clip-weighted), or None when the
    file has no such set or group."""
    try:
        with open(path or SPAN_CEILING, encoding="utf-8") as f:
            g = json.load(f)["sets"][set_]["groups"]
    except (OSError, ValueError, KeyError):
        return None
    rows = [g[k] for k in (groups or g) if k in g]
    if not rows or (groups and len(rows) < len(groups)):
        return None
    return _r(sum(r["pass"] * r["clips"] for r in rows) / sum(r["clips"] for r in rows))


#: An item family whose grade reads a pronunciation contract held under an item key (scripts/score/
#: score_irregular.py --contract): only the items that carry it are graded units. And the scorer line
#: of a family whose key names no scorer file.
ITEM_CONTRACT = {"namepron": "pron"}
ITEM_SCORER = {"namepron": "scripts/score/score_irregular.py --out-name namepron --contract pron"}
#: Human separation accuracy on paired EARS recordings, written by
#: `scripts/score/score_stylechan.py --validate-human`: {condition: {human_sep_acc, ...}}.
STYLECHAN_CEILING = os.path.join(REPO, "scripts", "results_doc", "_cache",
                                 "stylechan_human_ceiling.json")


def read_item_scores(path, groups=None):
    """`(n_expected, fail_pct, {unit: value})` of one `<key>.txt`; None when unreadable. With
    `groups`, only the rows whose third column (the arm of `pseudoword`, the tier of `phoneseq`)
    is one of them; `n_expected` stays the whole file's."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    n_expected, fail_pct, vals = None, None, {}
    for line in lines:
        p = line.split()
        if len(p) < 2 or p[0] == "avg":
            continue
        if p[0] == "#N_EXPECTED:":
            n_expected = int(p[1])
        elif p[0] == "#FAIL_PCT:":
            fail_pct = float(p[1])
        elif not p[0].startswith("#") and (groups is None or (len(p) > 2 and p[2] in groups)):
            vals[p[0]] = float(p[1])
    return n_expected, fail_pct, vals


def set_units(data_root, set_, lang, contract=None):
    """`(n_items, n_units)` of a built set: items (= wavs) and graded units (pairs or items; an
    item the set marks `ungraded` has a wav and no score, so it is no unit). With `contract`
    (ITEM_CONTRACT), the graded units are the items that carry that key."""
    with open(os.path.join(data_root, set_, lang, "provenance.json"), encoding="utf-8") as f:
        items = json.load(f)["items"]
    if contract:
        return len(items), sum(1 for it in items if isinstance(it.get(contract), dict))
    return len(items), len({it.get("pair_id") or it["uttid"] for it in items if not it.get("ungraded")})


def item_draws(rep, system, set_, lang, key, groups, want):
    """`[{unit: value}]` of the scored draws of an item family beyond the first, up to `want` in
    all (results/_draws/run<k>/<system>/<set>/<lang>/<key>.txt): only draws whose score file
    covers the set like draw 1 does."""
    out = []
    for k in range(2, want + 1):
        leaf = os.path.join(rep.results, "_draws", f"run{k}", system, set_, lang)
        sc = read_item_scores(os.path.join(leaf, f"{key}.txt"), groups)
        full = read_item_scores(os.path.join(leaf, f"{key}.txt"))
        if sc is None or not sc[2] or full[0] is None or len(full[2]) < DONE_SHARE * full[0]:
            break
        out.append(sc[2])
    return out


def item_folder_state(n_items, n_units, leaf, key):
    """Coverage of one leaf. A folder is scored when its score file covers ≥ 98% of the
    set's units (`#N_EXPECTED`); units the scorer could not measure stay out of the
    cell's n. `n_scored` is in items, like `n_items`."""
    n_wavs = len(glob.glob(os.path.join(leaf, "wavs", "*.wav")))
    sc = read_item_scores(os.path.join(leaf, f"{key}.txt"))
    if sc is None:
        n_scored = 0
    elif sc[0] is not None and sc[0] >= DONE_SHARE * n_units:
        n_scored = n_items
    else:
        n_scored = round(len(sc[2]) * n_items / n_units)
    return coverage_state(n_items, n_wavs, n_scored), n_wavs, n_scored, sc


def item_systems(rep, set_):
    """Roster systems, then any other results dir that has the set (e.g. a system scored
    on the new families before it joins the roster)."""
    extra = sorted(s for s in (os.listdir(rep.results) if os.path.isdir(rep.results) else [])
                   if not s.startswith("_") and s not in rep.systems
                   and os.path.isdir(os.path.join(rep.results, s, set_)))
    return [(s, True) for s in rep.systems] + [(s, False) for s in extra]


def build_item_families(rep):
    """`(families, coverage)` of ITEM_FAMILIES, shaped like the Report families: one
    cell per complete (system, set, lang) with the item mean and its 95% item-bootstrap
    interval (utils.paired_stats, seeded)."""
    try:
        with open(STYLECHAN_CEILING, encoding="utf-8") as f:
            style_ceil = json.load(f)
    except (OSError, ValueError):
        style_ceil = {}
    fams, coverage = [], []
    for key, title, question, specs in ITEM_FAMILIES:
        metrics, cells, langs = [], [], set()
        for mkey, set_, label, unit, higher, *rest in specs:
            groups = rest[0] if rest else None       # the rows of the score file this metric reads
            first_of_set = set_ not in {m_["set"] for m_ in metrics}
            m = _m(mkey, label, unit, higher=higher)
            m["set"] = set_
            acc = (style_ceil.get(mkey) or {}).get("human_sep_acc") if key == "stylechan" else None
            if acc is not None:
                m["ceiling"] = acc
            if key in ("pseudoword", "phoneseq"):
                acc = span_ceiling(set_, groups)
                if acc is not None:
                    m["ceiling"], m["ceiling_label"] = acc, SPAN_CEILING_LABEL
            metrics.append(m)
            scale = 100.0 if m["binary"] else 1.0
            for prov in sorted(glob.glob(os.path.join(rep.data, set_, "*", "provenance.json"))):
                lang = os.path.basename(os.path.dirname(prov))
                langs.add(lang)
                n_items, n_units = set_units(rep.data, set_, lang, ITEM_CONTRACT.get(key))
                for s, on_roster in item_systems(rep, set_):
                    rec = {"family": key, "set": set_, "lang": lang, "system": s, "state": "n/a",
                           "n_items": n_items, "n_wavs": 0, "n_scored": 0,
                           "draws_have": 0, "draws_want": 0}
                    if not on_roster or rep.supports(s, set_, lang):
                        leaf = os.path.join(rep.results, s, set_, lang)
                        rec["state"], rec["n_wavs"], rec["n_scored"], sc = item_folder_state(
                            n_items, n_units, leaf, key)
                        want = (min(R.draws(s, R.family_of(set_), roster=rep.roster), MAX_DRAWS)
                                if on_roster else 1)
                        vals = (read_item_scores(os.path.join(leaf, f"{key}.txt"), groups)[2]
                                if groups and sc is not None else (sc[2] if sc is not None else {}))
                        more = (item_draws(rep, s, set_, lang, key, groups, want)
                                if rec["state"] == "complete" else [])
                        rec["draws_have"], rec["draws_want"] = int(sc is not None) + len(more), want
                        if rec["state"] == "complete" and vals:
                            # a unit's value: its mean over the scored draws (pass@1 of a binary grade)
                            draws = [vals] + more
                            v = [sum(d[u] for d in draws if u in d) / sum(1 for d in draws if u in d)
                                 for u in vals]
                            bs = paired_bootstrap([0.0] * len(v), v)
                            cells.append({"system": s, "lang": lang, "metric": mkey,
                                          "value": _r(scale * bs["delta"]),
                                          "ci": [_r(scale * bs["lo"]), _r(scale * bs["hi"])],
                                          "n": len(v), "k": len(draws), "fail_pct": sc[1]})
                    if first_of_set:                 # one coverage row per folder, not per metric
                        coverage.append(rec)
        fams.append({"key": key, "title": title, "question": question, "set": specs[0][1],
                     "scorer": ITEM_SCORER.get(key, f"scripts/score/score_{key}.py"),
                     "langs": ordered_langs(langs), "metrics": metrics, "cells": cells,
                     "pairs": [], "cases": {}, "classes": [], "ceiling": {}})
    return fams, coverage



def homograph_breakdown(rep, complete):
    """`(metrics, cells)` the locked report does not make, read from the leaves' gop.txt:

    zh  `pair_segmental` / `pair_tone`: pair accuracy on the minimal pairs whose two readings differ
        in their segments / in tone only (scripts/score/score_gop.hetero_kind), pass@1 over the
        scored draws, item bootstrap over pairs. The headline `pair` pools the two kinds.
    ja  `other_reading` / `neither`: the share of graded items read in another listed reading /
        heard as none (garbled, or the span bled into its neighbours), draw 1."""
    from scripts.score.score_gop import hetero_kind

    metrics = [_m("pair_segmental", "pair accuracy, readings differ in segments (zh)", "%"),
               _m("pair_tone", "pair accuracy, readings differ in tone only (zh)", "%"),
               _m("other_reading", "read as another listed reading (ja)", "%", higher=False),
               _m("neither", "heard as neither reading (ja)", "%", higher=False)]
    cells = []
    prov = os.path.join(rep.data, "homograph_clean", "zh", "provenance.json")
    if os.path.isfile(prov):
        with open(prov, encoding="utf-8") as f:
            items = json.load(f)["items"]
        intended = {it["uttid"]: it["wordid"] for it in items}
        pairs = {}
        for it in items:
            if it.get("pair_id"):
                pairs.setdefault(it["pair_id"], []).append(it)
        kind = {pid: hetero_kind(ps[0]) for pid, ps in pairs.items() if len(ps) == 2}
        for s in rep.systems:
            if not complete(s, "homograph", "zh"):
                continue
            leaves = [os.path.join(rep.results, s, "homograph_clean", "zh")] + [
                os.path.join(rep.results, "_draws", f"run{k}", s, "homograph_clean", "zh")
                for k in range(2, MAX_DRAWS + 1)]
            draws = [load_gop_current(leaf, intended) for leaf in leaves
                     if os.path.isfile(os.path.join(leaf, "gop.txt"))]
            for mkey, want in (("pair_segmental", "segmental"), ("pair_tone", "tone_only")):
                v = []
                for pid, k in kind.items():
                    if k != want:
                        continue
                    oks = []
                    for d in draws:
                        rows = [d.get(it["uttid"]) for it in pairs[pid]]
                        if all(r is not None and r["ok"] is not None for r in rows):
                            oks.append(float(all(r["ok"] for r in rows)))
                    if oks:
                        v.append(sum(oks) / len(oks))
                if v:
                    bs = paired_bootstrap([0.0] * len(v), v)
                    cells.append({"system": s, "lang": "zh", "metric": mkey, "value": _r(100 * bs["delta"]),
                                  "ci": [_r(100 * bs["lo"]), _r(100 * bs["hi"])], "n": len(v),
                                  "k": len(draws), "fail_pct": None})
    for s in rep.systems:
        if not complete(s, "homograph", "ja"):
            continue
        got = read_leaf(os.path.join(rep.results, s, "homograph_clean", "ja", "gop.txt"))
        rows = [r for r in (got or {}).get("rows", []) if r["ok"] is not None]
        if not rows:
            continue
        nei = sum(1 for r in rows if r["pred"] == "neither")
        oth = sum(1 for r in rows if not r["ok"] and r["pred"] != "neither")
        for mkey, n in (("other_reading", oth), ("neither", nei)):
            cells.append({"system": s, "lang": "ja", "metric": mkey, "value": _r(100 * n / len(rows)),
                          "ci": None, "n": len(rows), "k": 1, "fail_pct": None})
    return metrics, cells


def build(rep):
    """The payload from a rendered `Report` (its `records` filled)."""
    coverage = compute_coverage(rep)
    state = {(c["system"], c["set"], c["lang"]): c["state"] for c in coverage}

    def complete(system, family, lang):
        return state.get((system, f"{family}_clean", lang)) == "complete"

    fams = {key: {"key": key, "title": title, "question": question, "set": f"{key}_clean",
                  "langs": ordered_langs(rep.langs(f"{key}_clean")), "metrics": metrics,
                  "cells": [], "pairs": [], "cases": {}, "classes": [], "ceiling": {}}
            for key, title, question, metrics in FAMILIES}
    for rec in rep.records:
        for family, kind, item in map_record(rec):
            f = fams[family]
            if kind == "cell" and complete(item["system"], family, item["lang"]):
                item["fail_pct"] = _fail_pct(rep, family, item)
                f["cells"].append(item)
            elif kind == "pair" and all(complete(s, family, "en")
                                        for s in (item["tn"], item["notn"])):
                f["pairs"].append(item)
            elif kind == "cases":
                f["cases"] = {s: v for s, v in item.items() if complete(s, family, "en")}
            elif kind == "class":
                # pooled over the system's languages: only when none of them is a
                # partly generated or stale folder (a missing one adds no items)
                langs = [c for c in coverage if c["set"] == "nsw_clean"
                         and c["system"] == item["system"] and c["state"] != "n/a"]
                if (any(c["state"] == "complete" for c in langs)
                        and all(c["state"] in ("complete", "missing") for c in langs)):
                    f["classes"].append(item)
    for lang in fams["nonverbal"]["langs"]:
        fams["nonverbal"]["ceiling"][lang] = parse_nvmos(
            os.path.join(rep.data, "nonverbal_clean", lang, "human_nvmos.txt"))

    extra_m, extra_c = homograph_breakdown(rep, complete)
    fams["homograph"]["metrics"] = list(fams["homograph"]["metrics"]) + extra_m
    fams["homograph"]["cells"] += extra_c

    fam_disc, disc_summary = compute_discreteness(rep, state)
    for fam_key, disc in fam_disc.items():
        fams[fam_key]["discreteness"] = disc
    item_fams, item_cov = build_item_families(rep)

    return {"generated": datetime.date.today().isoformat(), "mde_points": MDE_POINTS,
            "roster": [{k: s[k] for k in ("name", "clone", "deterministic", "langs")}
                       for s in rep.roster["systems"]],
            "families": [fams[k] for k in FAMILY_KEYS] + item_fams,
            "discreteness": disc_summary,
            "coverage": coverage + item_cov}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=OUT, help="payload path (default: %(default)s)")
    ap.add_argument("--coverage-only", action="store_true",
                    help="print the non-complete folders, write nothing")
    args = ap.parse_args()
    rep = Report()
    if args.coverage_only:
        for c in compute_coverage(rep) + build_item_families(rep)[1]:
            if c["state"] not in ("complete", "n/a"):
                print(f"{c['state']} {c['system']} {c['set']}/{c['lang']} "
                      f"wavs={c['n_wavs']}/{c['n_items']} scored={c['n_scored']}/{c['n_items']}")
        return 0
    # Part 1 (reading families) and Part 3 (emotion, nonverbal) hold every record the
    # families use; Part 2 (prompt robustness) holds none and is about half the render time
    rep.part1()
    rep.part3()
    payload = build(rep)
    write_json_atomic(args.out, payload, ensure_ascii=False)
    print(f"[build_families] {os.path.relpath(args.out, REPO)}: "
          + ", ".join(f"{f['key']} {len(f['cells'])}" for f in payload["families"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
