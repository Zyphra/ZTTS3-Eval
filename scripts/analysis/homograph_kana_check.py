#!/usr/bin/env python3
"""The Japanese `homograph` grade by kana transcription, and the check that decides whether it grades at all.

Japanese has no exemplar labeler that passes (docs/pronunciation_gop.md §6), so its heteronyms are graded the way the
Joyo Kanji Yomi Benchmark grades kanji readings: kana-whisper transcribes the generation into katakana, and the Joyo
toolkit aligns the transcription to a gold katakana in which the target is tagged `<...>` (scripts/score/score_joyo.py). An
item is read in its gold reading iff that span's Kana-CER is 0. The staged sentences (assets/gop/hetero_sets/ja.jsonl)
carry the target's readings but not the sentence's kana, so the gold katakana outside the target is OpenJTalk's
pronunciation kana (pyopenjtalk-plus 0.4.1.post10, as in labeler_second_opinion.py) and the target is its gold reading.

  pron     gold katakana of every staged sentence      -> assets/gop/hetero_sets/ja_pron.json  (needs pyopenjtalk)
  build    the two checks of KANA_RULE                  -> results/_gop_bench/kana_ja/{jsut,probe}/, data/homograph_probe/ja
           (needs pyopenjtalk; the probe's prompts come from data/homograph_clean/ja)
  analyze  KANA_RULE on the transcriptions              -> assets/gop/instrument_ja.json

    PYTHONPATH=/tmp/ojt_pkg .venv/bin/python scripts/analysis/homograph_kana_check.py pron
    PYTHONPATH=/tmp/ojt_pkg .venv/bin/python scripts/analysis/homograph_kana_check.py build
    sbatch slurm/homograph_kana_check_job.sh        # probe TTS, vLLM transcription of both, analyze

JSUT audio stays under results/_gop_bench/wikt/gold/ja_more/jsut/ (no redistribution); only aggregates are committed.
"""
import argparse
import collections
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.analysis.joyo_instrument_check import JA_MORE, JSUT_WAV, as_spoken, hira, long_vowels  # noqa: E402

#: `ZTTS3_HETERO_SETS` / `ZTTS3_KANA_WORK`: another folder of staged sets / of work files, to validate a rebuilt
#: set before it replaces the live one (scripts/prep/build_eval_sets.py reads the first too).
_SETS = Path(os.environ.get("ZTTS3_HETERO_SETS") or REPO / "assets" / "gop" / "hetero_sets")
STAGED = _SETS / "ja.jsonl"
PRON = _SETS / "ja_pron.json"
WORK = Path(os.environ.get("ZTTS3_KANA_WORK") or REPO / "results" / "_gop_bench" / "kana_ja")
#: `ZTTS3_DATA_OUT`: where the set under validation was built (its prompts feed the probe); `ZTTS3_KANA_OUT`:
#: where `analyze` writes its verdict, so a staged set is judged without touching the live instrument file.
CLEAN = Path(os.environ.get("ZTTS3_DATA_OUT") or REPO / "data") / "homograph_clean" / "ja"
PROBE_DATA = REPO / "data" / "homograph_probe" / "ja"
PROBE_TTS = WORK / "tts" / "homograph_probe" / "ja" / "wavs"     # scripts/gen/run_omni.sh --out-root WORK/tts
OUT = Path(os.environ.get("ZTTS3_KANA_OUT") or REPO / "assets" / "gop" / "instrument_ja.json")
BAR = 0.85
OJT = "pyopenjtalk-plus 0.4.1.post10"
#: Fixed 2026-11-05, before any number.
KANA_RULE = (
    "the Japanese homograph instrument is kana-whisper through the Joyo toolkit's span Kana-CER (score_joyo.py, vLLM "
    "backend), with the gold katakana built by OpenJTalk (pyopenjtalk-plus 0.4.1.post10 pronunciation kana) for the "
    "sentence outside the target and the target's gold reading tagged; an item is read in its gold reading iff the "
    "span's Kana-CER is 0. It grades homograph/ja iff (1) on human speech -- the JSUT basic5000 heteronym spans whose "
    "reading the uttered kana pins (as joyo_instrument_check.py selects them), with the gold built the same way rather "
    "than from the hand-annotated kana -- the share read right has a 2.5th percentile >= 0.85, and (2) on a "
    "wrong-reading probe -- Qwen3-TTS 1.7B reading every staged sentence with the target written in hiragana as each "
    "of its other readings -- the share not read as the gold has a 2.5th percentile >= 0.85. Percentiles come from a "
    "word-cluster bootstrap (10,000 draws, seed 0). The probe's control arm (the gold reading in hiragana) is "
    "reported, not decided on.")


def ojt_kana(text: str) -> str:
    import pyopenjtalk
    return as_spoken(pyopenjtalk.g2p(text, kana=True)) if text else ""


def gold_pron(text: str, start: int, end: int, reading: str) -> str:
    """OpenJTalk kana of the text around [start, end) with the reading tagged in the benchmark's spelling."""
    return f"{ojt_kana(text[:start])}<{long_vowels(reading)}>{ojt_kana(text[end:])}"


def cmd_pron(_):
    out = {}
    for line in open(STAGED, encoding="utf-8"):
        it = json.loads(line)
        s, e = it["span"]
        gold = next(r["pron"] for r in it["readings"] if r["id"] == it["gold"])
        out[it["text"]] = {"gold_pron": gold_pron(it["text"], s, e, gold),
                           "readings": {r["id"]: long_vowels(r["pron"]) for r in it["readings"]}}
    PRON.write_text(json.dumps({"g2p": OJT, "items": out}, ensure_ascii=False, indent=1) + "\n")
    print(f"[pron] {len(out)} sentences -> {PRON}")


def cmd_build(_):
    import yaml
    from scripts.analysis.labeler_gold import ja_heteronym_options, kana_key
    # (1) human: JSUT spans selected as joyo_instrument_check.py does, gold context from OpenJTalk
    options, key_to_opt = ja_heteronym_options()
    d = yaml.safe_load(open(JA_MORE / "jsut-label" / "text_kana" / "basic5000.yaml", encoding="utf-8"))
    hdir = WORK / "jsut"
    (hdir / "synthesized_audio").mkdir(parents=True, exist_ok=True)
    n = 0
    with open(hdir / "source.jsonl", "w", encoding="utf-8") as f:
        for uid, v in d.items():
            wav = JSUT_WAV / f"{uid}.wav"
            if not wav.exists():
                continue
            text, kana = v["text_level2"], as_spoken(v["kana_level2"])
            for form in options:
                if text.count(form) != 1:
                    continue
                hit = [r for o in options[form] for r in o if long_vowels(r) in kana and kana.count(long_vowels(r)) == 1]
                if len({key_to_opt[form][kana_key(r)] for r in hit}) == 1:
                    s = text.index(form)
                    f.write(json.dumps({"key": uid, "normalized_text": text, "heteronym": form, "reading": hit[0],
                                        "normalized_pron": gold_pron(text, s, s + len(form), hit[0])},
                                       ensure_ascii=False) + "\n")
                    link = hdir / "synthesized_audio" / f"{uid}.wav"
                    if not link.exists():
                        link.symlink_to(wav)
                    n += 1
                    break
    print(f"[build] human: {n} JSUT heteronym spans")
    # (2) probe: every staged sentence, the target in hiragana as the gold (control) and as each other reading (wrong)
    pron = json.loads(PRON.read_text())["items"]
    clean = {it["text"]: it for it in json.load(open(CLEAN / "provenance.json", encoding="utf-8"))["items"]}
    clean_rel = os.path.relpath(CLEAN.resolve(), REPO)
    PROBE_DATA.mkdir(parents=True, exist_ok=True)
    pdir = WORK / "probe"
    (pdir / "synthesized_audio").mkdir(parents=True, exist_ok=True)
    text, ptext, pwav, meta, src = [], [], [], [], []
    for i, line in enumerate(open(STAGED, encoding="utf-8"), 1):
        it = json.loads(line)
        s, e = it["span"]
        c = clean[it["text"]]
        for r in it["readings"]:
            arm = "control" if r["id"] == it["gold"] else f"wrong_{r['id']}"
            uid = f"homograph_probe_ja_{i:04d}_{arm}"
            text.append((uid, it["text"][:s] + hira(r["pron"]) + it["text"][e:]))
            ptext.append((uid, c["prompt_text"]))
            pwav.append((uid, f"{clean_rel}/waveform/{c['uttid']}.wav"))
            meta.append({"uttid": uid, "word": it["word"], "arm": arm.split("_")[0], "gold": it["gold"],
                         "spoken": r["id"], "text": text[-1][1]})
            src.append({"key": uid, "normalized_text": text[-1][1], "normalized_pron": pron[it["text"]]["gold_pron"]})
            link = pdir / "synthesized_audio" / f"{uid}.wav"
            if not link.is_symlink():
                link.symlink_to(PROBE_TTS / f"{uid}.wav")
    for name, rows in (("text", text), ("prompt_text", ptext), ("prompt_wav.scp", pwav)):
        with open(PROBE_DATA / name, "w", encoding="utf-8") as f:
            f.writelines(f"{u} {v}\n" for u, v in rows)
    with open(PROBE_DATA / "probe.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in meta)
    with open(pdir / "source.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in src)
    print(f"[build] probe: {len(meta)} utterances ({sum(m['arm'] == 'wrong' for m in meta)} wrong) -> {PROBE_DATA}")


def word_bootstrap(hits_by_word: dict, n=10000, seed=0):
    words = sorted(hits_by_word)
    sums = np.array([sum(hits_by_word[w]) for w in words], dtype=np.float64)
    lens = np.array([len(hits_by_word[w]) for w in words], dtype=np.float64)
    draws = np.random.default_rng(seed).integers(0, len(words), size=(n, len(words)))
    accs = sums[draws].sum(1) / lens[draws].sum(1)
    return [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)]


def toolkit_imports():
    """`cer_wo_punctuations`, `get_tagged_span`, `map_marked_span` of the Joyo toolkit. Its `utils` is a folder
    without `__init__.py`, which loses to the repo's `utils` package wherever it stands on sys.path, so the repo
    is taken off the path for the import (found 2026-12-12: `analyze` could not import `utils.cer`)."""
    saved, mods = sys.path[:], {k: sys.modules.pop(k) for k in list(sys.modules) if k == "utils" or k.startswith("utils.")}
    try:
        sys.path[:] = [str(REPO / "vendor" / "joyo_kanji_yomi" / "toolkit")] + [
            p for p in saved if Path(p or ".").resolve() != REPO]
        from utils.cer import cer_wo_punctuations
        from utils.tagged_pron import get_tagged_span, map_marked_span
    finally:
        sys.path[:] = saved
        for k in [k for k in sys.modules if k == "utils" or k.startswith("utils.")]:
            del sys.modules[k]
        sys.modules.update(mods)
    return cer_wo_punctuations, get_tagged_span, map_marked_span


def cmd_analyze(_):
    cer_wo_punctuations, get_tagged_span, map_marked_span = toolkit_imports()

    def trans(d):
        """Transcriptions exactly as score_joyo.py hands them to the toolkit (no extra normalisation)."""
        p = d / "results" / "transcription.kana.jsonl"
        return {r["key"]: r["transcription"] for r in map(json.loads, open(p, encoding="utf-8"))}

    def span_cer(ref, hyp):
        return cer_wo_punctuations(get_tagged_span(ref), map_marked_span(ref, hyp))

    def summary(by_word):
        h = [x for v in by_word.values() for x in v]
        return {"n": len(h), "n_words": len(by_word), "rate": round(sum(h) / len(h), 4) if h else None,
                "ci": word_bootstrap(by_word) if h else [None, None]}
    # (1) human
    hdir = WORK / "jsut"
    hyp = trans(hdir)
    human, misses = collections.defaultdict(list), []
    for r in map(json.loads, open(hdir / "source.jsonl", encoding="utf-8")):
        if r["key"] not in hyp:
            continue
        c = span_cer(r["normalized_pron"], hyp[r["key"]])
        human[r["heteronym"]].append(int(c == 0))
        if c > 0 and len(misses) < 40:
            misses.append({"key": r["key"], "heteronym": r["heteronym"], "reading": r["reading"],
                           "heard": map_marked_span(r["normalized_pron"], hyp[r["key"]]), "text": r["normalized_text"]})
    # (2) probe
    pdir = WORK / "probe"
    hyp = trans(pdir)
    meta = {m["uttid"]: m for m in map(json.loads, open(PROBE_DATA / "probe.jsonl", encoding="utf-8"))}
    src = {r["key"]: r for r in map(json.loads, open(pdir / "source.jsonl", encoding="utf-8"))}
    arms = {"control": collections.defaultdict(list), "wrong": collections.defaultdict(list)}
    missed = []
    for uid, h in hyp.items():
        m = meta[uid]
        exact = span_cer(src[uid]["normalized_pron"], h) == 0
        arms[m["arm"]][m["word"]].append(int(exact if m["arm"] == "control" else not exact))
        if m["arm"] == "wrong" and exact and len(missed) < 40:
            missed.append({"uttid": uid, "word": m["word"], "text": m["text"],
                           "heard": map_marked_span(src[uid]["normalized_pron"], h)})
    hum, wrong, ctl = summary(human), summary(arms["wrong"]), summary(arms["control"])
    passes = (hum["ci"][0] or 0) >= BAR and (wrong["ci"][0] or 0) >= BAR
    out = {"homograph_winner": "kana" if passes else "na", "instrument": "kana-whisper span Kana-CER == 0 "
           "(score_joyo.py, vLLM backend), gold context kana from " + OJT,
           "gold_pron": "assets/gop/hetero_sets/ja_pron.json",
           "evidence": {"bar": BAR, "human_jsut_read_right": hum, "probe_wrong_flagged": wrong,
                        "probe_control_read_right": ctl, "probe_tts": "Qwen3-TTS 1.7B (cross clone policy)",
                        "human_misses": misses, "probe_wrong_missed": missed},
           "rule": KANA_RULE, "date": datetime.date.today().isoformat()}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"human": hum, "wrong_flagged": wrong, "control": ctl, "passes": passes}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("pron", "build", "analyze"):
        sub.add_parser(c)
    a = ap.parse_args()
    {"pron": cmd_pron, "build": cmd_build, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
