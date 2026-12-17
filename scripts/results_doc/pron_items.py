#!/usr/bin/env python3
"""Homograph items for the explorer's pronunciation view (`#view=pronunciation`).

One language of `homograph_clean` at a time: every item of the built set
(`data/homograph_clean/<lang>/provenance.json`) with its text split around the
homograph, the intended reading and the other readings, and per system the draw-1
verdict of `gop.txt` (read with build_gop_dashboard.read_leaf) plus the clip.

Systems are the results/ dirs that hold `homograph_clean/<lang>` (raw dir names;
`_`-prefixed dirs, the `homograph_clean__<channel>` variants and panel aliases are
not read) and the roster systems that run the set. A leaf is shown only when it is
complete by the families coverage rule (build_families.coverage_state, items counted
as scored by the families homograph loader build_families.load_gop_current: a row
counts only when it grades the sense the set asks for, so a leaf generated and scored
on an earlier item list, whose uttids now name other sentences, is `unscored`); every
other leaf goes to `not_shown` with its state and counts.

`url_for(repo-relative wav path) -> url or None` turns a clip into a link (explorer
serve.py: a local /api/audio URL; r2_media.py export: a bucket key, registering the
clip); it is called once per linked clip, and a clip mapped to None is left out.

Payload (JSON-serialisable):
    {"lang", "set", "draw": 1, "n_items",
     "systems": [model, ...],                     # shown, columns of `r`
     "clip_base": [prefix, ...],                  # per column: the clip urls' common prefix
     "not_shown": [{"system", "state", "n_items", "n_wavs", "n_scored"}],
     "senses": {wordid: [reading, label]},       # en: IPA + part of speech;
                                                  # zh: pinyin; ja: kana
     "items": [{"id", "t": [before, word, after], "w": intended wordid,
                "alt": [other wordids], "r": [[ok, inst, pred, detail, clip], ...],
                "h": [acc, lo, hi, n], "hw": [acc, lo, hi, n]}]}   # en only, when measured
`ok` is 1 / 0 / null (not scoreable); `pred` is null when it is the intended wordid;
`r[i]` is null when the leaf has no row for the item; the clip url is
`clip_base[i] + clip`, `clip` null when the clip is missing or url_for left it out.
`h` / `hw` = how well the instrument grades human speech: the held-out-speaker EXC accuracy
(0-1) of the item's intended reading / of its word over its readings, with its 95% CI and clip
count (HUMAN_BENCH, `scripts/analysis/exc_coverage.py reading-accuracy`); absent when the bench
has no number for it.
"""
import glob
import json
import os
import sys

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.results_doc.build_families import (  # noqa: E402
    coverage_state, homograph_intended, load_gop_current)
from utils import roster as R  # noqa: E402
from utils.benchmark import is_panel_alias  # noqa: E402

LANGS = ("en", "zh", "ja")
SET = "homograph_clean"
#: per-reading and per-word held-out-speaker accuracy of the English EXC instrument on human speech
HUMAN_BENCH = os.path.join(REPO, "assets", "gop", "bench_exc_loso_en_reading.json")


def human_accuracy(lang, path=HUMAN_BENCH):
    """`({wordid: [acc, lo, hi, n]}, {homograph: [acc, lo, hi, n]})` from HUMAN_BENCH; empty for a language the
    bench does not cover or when it is not built."""
    if lang != "en" or not os.path.isfile(path):
        return {}, {}
    with open(path, encoding="utf-8") as f:
        b = json.load(f)
    row = lambda v: [v["acc"], v["ci"][0], v["ci"][1], v["n"]]  # noqa: E731
    return ({g: row(v) for g, v in b["per_reading"].items()},
            {w: row(v) for w, v in b.get("per_word", {}).items()})


def load_items(lang, data=os.path.join(REPO, "data")):
    with open(os.path.join(data, SET, lang, "provenance.json"), encoding="utf-8") as f:
        return json.load(f)["items"]


def sense_table(items, lang):
    """`{wordid: [reading, label]}` over every sense the set names, and
    `{homograph: [wordid, ...]}` (en lists no senses per item: they are collected
    from the items that share the homograph)."""
    senses, by_word = {}, {}
    for it in items:
        if lang == "en":
            entries = [(it["wordid"], it.get("pron_ipa") or it.get("pron_whd") or "",
                        it.get("pos") or "")]
        else:
            entries = [(s["wordid"], s.get("pron_kana") if lang == "ja" else s.get("pron"), "")
                       for s in it.get("senses") or []]
            if it["wordid"] not in {e[0] for e in entries}:
                entries.append((it["wordid"], it.get("pinyin") or "", ""))
        for wid, reading, lab in entries:
            senses.setdefault(wid, [reading or wid.split(":")[-1], lab])
            ids = by_word.setdefault(it["homograph"], [])
            if wid not in ids:
                ids.append(wid)
    return senses, by_word


def leaf_systems(lang, results, roster):
    """Raw results/ dirs with a `homograph_clean/<lang>` leaf, then roster systems that
    run the set but have no leaf; roster order first, the rest by name."""
    have = sorted(s for s in (os.listdir(results) if os.path.isdir(results) else [])
                  if not s.startswith("_")
                  and os.path.isdir(os.path.join(results, s, SET, lang))
                  and not is_panel_alias(os.path.join(results, s), SET))
    names = [s["name"] for s in roster["systems"]]
    runs = [s for s in names if s in have or R.supports(s, SET, lang, roster=roster)]
    return runs + [s for s in have if s not in names]


def leaf_rows(leaf, intended):
    """`({uttid: gop row}, n_wavs, n_scored)`, rows graded on the intended sense only."""
    rows = load_gop_current(leaf, intended)
    return rows, len(glob.glob(os.path.join(leaf, "wavs", "*.wav"))), len(rows)


def items_payload(lang, url_for, results=os.path.join(REPO, "results"),
                  data=os.path.join(REPO, "data")):
    items = load_items(lang, data)
    intended = homograph_intended(data, lang)
    senses, by_word = sense_table(items, lang)
    h_reading, h_word = human_accuracy(lang)
    roster = R.load()
    shown, not_shown, cols = [], [], []
    for s in leaf_systems(lang, results, roster):
        leaf = os.path.join(results, s, SET, lang)
        rows, n_wavs, n_scored = (leaf_rows(leaf, intended) if os.path.isdir(leaf)
                                  else ({}, 0, 0))
        state = coverage_state(len(items), n_wavs, n_scored)
        if state != "complete":
            not_shown.append({"system": s, "state": state, "n_items": len(items),
                              "n_wavs": n_wavs, "n_scored": n_scored})
            continue
        shown.append(s)
        cols.append((os.path.relpath(leaf, REPO), rows))

    out = []
    for it in items:
        a, b = it["span"]
        uid = it["uttid"]
        verdicts = []
        for rel, rows in cols:
            r = rows.get(uid)
            if r is None:
                verdicts.append(None)
                continue
            wav = os.path.join(rel, "wavs", uid + ".wav")
            url = url_for(wav) if os.path.isfile(os.path.join(REPO, wav)) else None
            verdicts.append([None if r["ok"] is None else int(r["ok"]), r["inst"],
                             None if r["pred"] == r["gold"] else r["pred"], r["detail"], url])
        row = {"id": uid, "t": [it["text"][:a], it["text"][a:b], it["text"][b:]],
               "w": it["wordid"],
               "alt": [w for w in by_word.get(it["homograph"], []) if w != it["wordid"]],
               "r": verdicts}
        if it["wordid"] in h_reading:
            row["h"] = h_reading[it["wordid"]]
        if it["homograph"] in h_word:
            row["hw"] = h_word[it["homograph"]]
        out.append(row)
    # a column's clips share their leaf's path: send it once
    base = []
    for j in range(len(shown)):
        clips = [it["r"][j] for it in out if it["r"][j] and it["r"][j][4]]
        pre = os.path.commonprefix([v[4] for v in clips]) if len(clips) > 1 else ""
        for v in clips:
            v[4] = v[4][len(pre):]
        base.append(pre)
    return {"lang": lang, "set": SET, "draw": 1, "n_items": len(items), "systems": shown,
            "clip_base": base, "not_shown": not_shown, "senses": senses, "items": out}


if __name__ == "__main__":
    for lang in sys.argv[1:] or LANGS:
        p = items_payload(lang, lambda path: path)
        print(f"{lang}: {p['n_items']} items, shown {p['systems']}, not shown "
              + ", ".join(f"{n['system']} ({n['state']})" for n in p["not_shown"]))
