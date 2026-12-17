#!/usr/bin/env python3
"""Does the Joyo Kanji Yomi scorer (kana-whisper + the toolkit's span alignment, scripts/score/score_joyo.py) hear readings
right? Two tests, both through the benchmark's toolkit unchanged:

  human    False errors on correct speech: JSUT basic5000 (one native speaker reading 5,000 sentences; the kana she
           actually uttered, hand-annotated in jsut-label `kana_level2`). Per sentence, the CER of kana-whisper's
           katakana against the uttered kana; per heteronym occurrence (yomikata's forms, the reading being the one
           option whose kana occurs in the utterance), the toolkit's Kana-CER of that span. Every error here is the
           instrument's: the speaker said what the gold says.
  probe    Sensitivity to a wrong reading: Joyo items with an on'yomi target whose kanji has a second, distinct
           on'yomi and whose spoken span is the dictionary reading (no rendaku or gemination). A TTS (Qwen3-TTS 1.7B,
           the cross's clone policy) reads each sentence twice with the kanji written in hiragana, once as the gold
           reading (control) and once as the other reading (wrong); both are scored against the unchanged gold.
           The control's Kana-CER is the floor of TTS + instrument when the reading is right; the wrong reading must
           come out with Kana-CER > 0.

    .venv/bin/python scripts/analysis/joyo_instrument_check.py build
    (slurm/joyo_instrument_job.sh: toolkit transcription of both, TTS generation of the probe)
    ~/.venvs/joyo/bin/python scripts/analysis/joyo_instrument_check.py analyze
        -> assets/gop/joyo_instrument.json (vLLM transcriptions, as score_joyo.py scores), or
           joyo_instrument_transformers.json (the toolkit's own pipeline, results_transformers/ renamed back)

JSUT audio terms allow non-commercial research inside companies and forbid redistribution: the audio stays in
results/_gop_bench/wikt/gold/ja_more/jsut/ and only aggregate numbers are committed.
"""
import argparse
import collections
import json
import os
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
TOOLKIT = REPO / "vendor" / "joyo_kanji_yomi" / "toolkit"
SOURCE = REPO / "vendor" / "joyo_kanji_yomi" / "common_kanji_source.jsonl"
JA_MORE = REPO / "results" / "_gop_bench" / "wikt" / "gold" / "ja_more"
JSUT_WAV = JA_MORE / "jsut" / "jsut_ver1.1" / "basic5000" / "wav"
WORK = REPO / "results" / "_gop_bench" / "joyo_instrument"
PROBE_DATA = REPO / "data" / "joyo_probe" / "ja"
PROBE_TTS = WORK / "tts" / "joyo_probe" / "ja" / "wavs"     # scripts/gen/run_omni.sh --out-root WORK/tts
SEED = 20261030
N_PROBE = 400


def kata(s):
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


_VOWEL = {c: v for v, cs in {"a": "アカサタナハマヤラワガザダバパャァ", "i": "イキシチニヒミリギジヂビピィ",
                             "u": "ウクスツヌフムユルグズヅブプュゥ", "e": "エケセテネヘメレゲゼデベペェ",
                             "o": "オコソトノホモヨロゴゾドボポョォ"}.items() for c in cs}


def as_spoken(s):
    """Katakana with the particle ヲ written オ, as kana-whisper and the benchmark write it. JSUT's uttered kana already
    writes long vowels as ー, like the benchmark, so nothing else changes (merging vowels here would join words)."""
    return kata(s).replace("ヲ", "オ")


def long_vowels(s):
    """A dictionary reading of ONE word in the benchmark's spelling: オウ -> オー, エイ -> エー, a repeated vowel -> ー."""
    out = []
    for c in kata(s):
        v = _VOWEL.get(out[-1]) if out else None
        if v and ((c == "ウ" and v in "ou") or (c == "イ" and v == "e")
                  or (c in "アイウエオ" and _VOWEL.get(c) == v)):
            c = "ー"
        out.append(c)
    return "".join(out).replace("ヲ", "オ")      # the particle as pronounced, as kana-whisper and the benchmark write it


def cmd_build(_):
    import yaml
    from scripts.analysis.labeler_gold import ja_heteronym_options, kana_key
    WORK.mkdir(parents=True, exist_ok=True)
    # human: JSUT basic5000, tagged at a heteronym occurrence when its reading is pinned by the uttered kana
    options, key_to_opt = ja_heteronym_options()
    d = yaml.safe_load(open(JA_MORE / "jsut-label" / "text_kana" / "basic5000.yaml", encoding="utf-8"))
    hdir = WORK / "jsut"
    audio = hdir / "synthesized_audio"
    audio.mkdir(parents=True, exist_ok=True)
    n_tag = 0
    with open(hdir / "source.jsonl", "w", encoding="utf-8") as f:
        for uid, v in d.items():
            wav = JSUT_WAV / f"{uid}.wav"
            if not wav.exists():
                continue
            kana = as_spoken(v["kana_level2"])
            row = {"key": uid, "normalized_text": v["text_level2"], "normalized_pron": kana}
            for form in options:
                if v["text_level2"].count(form) != 1:
                    continue
                hit = [r for o in options[form] for r in o if long_vowels(r) in kana and kana.count(long_vowels(r)) == 1]
                if len({key_to_opt[form][kana_key(r)] for r in hit}) == 1:
                    span = long_vowels(hit[0])
                    i = kana.index(span)
                    row.update(normalized_pron=kana[:i] + "<" + span + ">" + kana[i + len(span):], heteronym=form,
                               reading=hit[0])
                    n_tag += 1
                    break
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            link = audio / f"{uid}.wav"
            if not link.exists():
                link.symlink_to(wav)
    print(f"[build] human: {len(d)} JSUT sentences, {n_tag} with a pinned heteronym span")
    # probe: on'yomi targets with a distinct second on'yomi, spoken span = dictionary reading
    rows = [json.loads(line) for line in open(SOURCE, encoding="utf-8")]
    on = collections.defaultdict(set)
    for r in rows:
        k, rd, _ = r["key"].rsplit("_", 2)
        if re.fullmatch(r"[ァ-ヺー]+", rd):
            on[k].add(rd)
    prov = {it["joyo_key"]: it for it in json.load(open(REPO / "data" / "joyo_clean" / "ja" / "provenance.json",
                                                         encoding="utf-8"))["items"]}
    pools = collections.defaultdict(list)
    for r in rows:
        k, rd, _ = r["key"].rsplit("_", 2)
        if rd not in on[k] or len(on[k]) < 2 or r["normalized_text"].count(k) != 1:
            continue
        p = r["normalized_pron"]
        if p[p.index("<") + 1:p.index(">")] != long_vowels(rd):
            continue
        others = sorted(o for o in on[k] if not (long_vowels(o).startswith(long_vowels(rd))
                                                 or long_vowels(rd).startswith(long_vowels(o))))
        if others:
            pools[(k, rd)].append((r, others))
    rng = random.Random(SEED)
    picked = [rng.choice(pools[key]) for key in sorted(pools)]
    rng.shuffle(picked)
    picked = sorted(picked[:N_PROBE], key=lambda x: x[0]["key"])
    PROBE_DATA.mkdir(parents=True, exist_ok=True)
    pdir = WORK / "probe"
    (pdir / "synthesized_audio").mkdir(parents=True, exist_ok=True)
    text, ptext, pwav, meta, src = [], [], [], [], []
    for i, (r, others) in enumerate(picked, 1):
        k, rd, _ = r["key"].rsplit("_", 2)
        wrong = rng.choice(others)
        it = prov[r["key"]]
        for arm, reading in (("control", rd), ("wrong", wrong)):
            uid = f"joyo_probe_ja_{i:04d}_{arm}"
            text.append((uid, r["normalized_text"].replace(k, hira(reading))))
            ptext.append((uid, it["prompt_text"]))
            pwav.append((uid, f"data/joyo_clean/ja/waveform/{it['uttid']}.wav"))
            meta.append({"uttid": uid, "joyo_key": r["key"], "kanji": k, "arm": arm, "gold": rd, "spoken": reading,
                         "text": text[-1][1]})
            src.append({"key": uid, "normalized_text": text[-1][1], "normalized_pron": r["normalized_pron"]})
            link = pdir / "synthesized_audio" / f"{uid}.wav"
            if not link.is_symlink():
                link.symlink_to(PROBE_TTS / f"{uid}.wav")
    for name, rows_ in (("text", text), ("prompt_text", ptext), ("prompt_wav.scp", pwav)):
        with open(PROBE_DATA / name, "w", encoding="utf-8") as f:
            f.writelines(f"{u} {v}\n" for u, v in rows_)
    with open(PROBE_DATA / "probe.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in meta)
    with open(pdir / "source.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in src)
    print(f"[build] probe: {len(picked)} items x 2 arms from {len(pools)} (kanji, reading) pools, "
          f"{len({m['kanji'] for m in meta})} kanji -> {PROBE_DATA}")


def cmd_analyze(_):
    sys.path.insert(0, str(TOOLKIT))                 # the toolkit's utils, not ours
    import numpy as np
    from utils.cer import cer_wo_punctuations
    from utils.tagged_pron import get_tagged_span, map_marked_span

    def ci(v):
        if not v:
            return [None, None]
        a = np.asarray(v, dtype=float)
        m = a[np.random.default_rng(SEED).integers(0, len(a), (2000, len(a)))].mean(1)
        return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]

    def trans(d):
        p = d / "results" / "transcription.kana.jsonl"
        return {r["key"]: r["transcription"] for r in map(json.loads, open(p, encoding="utf-8"))}

    def span_cer(ref, hyp):
        return cer_wo_punctuations(get_tagged_span(ref), map_marked_span(ref, hyp))
    marker = WORK / "jsut" / "results" / "asr_backend.json"
    backend = json.loads(marker.read_text())["backend"] if marker.exists() else "transformers-toolkit"
    out = {"instrument": "sbintuitions/kana-whisper@88ecb3d via the Joyo toolkit (span: map_marked_span, "
                         "cer_wo_punctuations)", "asr_backend": backend}
    # human
    hdir = WORK / "jsut"
    src = [json.loads(line) for line in open(hdir / "source.jsonl", encoding="utf-8")]
    hyp = trans(hdir)
    sent, spans, rows = [], [], []
    for r in src:
        h = hyp.get(r["key"])
        if h is None:
            continue
        ref = r["normalized_pron"].replace("<", "").replace(">", "")
        sent.append(cer_wo_punctuations(ref, as_spoken(h)))
        if "<" in r["normalized_pron"]:
            c = span_cer(r["normalized_pron"], as_spoken(h))
            spans.append(c)
            rows.append({"key": r["key"], "heteronym": r["heteronym"], "reading": r["reading"], "kana_cer": c,
                         "heard": map_marked_span(r["normalized_pron"], as_spoken(h)), "text": r["normalized_text"]})
    out["human_jsut"] = {
        "n_sentences": len(sent), "sent_kana_cer": round(float(np.mean(sent)), 4), "sent_kana_cer_ci": ci(sent),
        "sentences_exact": round(float(np.mean([c == 0 for c in sent])), 4),
        "n_heteronym_spans": len(spans), "span_kana_cer": round(float(np.mean(spans)), 4) if spans else None,
        "span_kana_cer_ci": ci(spans), "span_false_error_rate": round(float(np.mean([c > 0 for c in spans])), 4)
        if spans else None, "span_false_error_ci": ci([float(c > 0) for c in spans]),
        "span_errors": [r for r in rows if r["kana_cer"] > 0][:40],
        "note": "both sides katakana as uttered (JSUT kana_level2 already writes long vowels as ー), particle ヲ as オ"}
    # probe
    pdir = WORK / "probe"
    meta = {m["uttid"]: m for m in map(json.loads, open(PROBE_DATA / "probe.jsonl", encoding="utf-8"))}
    src = {r["key"]: r for r in map(json.loads, open(pdir / "source.jsonl", encoding="utf-8"))}
    hyp = trans(pdir)
    arms = collections.defaultdict(list)
    examples = collections.defaultdict(list)
    for uid, h in hyp.items():
        m = meta[uid]
        c = span_cer(src[uid]["normalized_pron"], h)
        arms[m["arm"]].append(c)
        bad = (c > 0) if m["arm"] == "control" else (c == 0)
        if bad and len(examples[m["arm"]]) < 25:
            examples[m["arm"]].append({"key": m["joyo_key"], "spoken": m["spoken"], "gold": m["gold"],
                                       "heard": map_marked_span(src[uid]["normalized_pron"], h), "kana_cer": c})
    pairs = [(uid[:-len("_control")]) for uid in hyp if uid.endswith("_control") and uid[:-8] + "_wrong" in hyp]
    both = [(span_cer(src[p + "_control"]["normalized_pron"], hyp[p + "_control"]),
             span_cer(src[p + "_wrong"]["normalized_pron"], hyp[p + "_wrong"])) for p in pairs]
    ctl, wr = arms["control"], arms["wrong"]
    out["probe_qwen3_tts"] = {
        "n_control": len(ctl), "n_wrong": len(wr), "n_expected_per_arm": len(meta) // 2,
        "control_kana_cer": round(float(np.mean(ctl)), 4), "control_exact": round(float(np.mean([c == 0 for c in ctl])), 4),
        "control_exact_ci": ci([float(c == 0) for c in ctl]),
        "wrong_kana_cer": round(float(np.mean(wr)), 4), "wrong_flagged": round(float(np.mean([c > 0 for c in wr])), 4),
        "wrong_flagged_ci": ci([float(c > 0) for c in wr]),
        "pairs_separated": round(float(np.mean([w > c for c, w in both])), 4) if both else None,
        "n_pairs": len(both),
        "control_flagged_examples": examples["control"], "wrong_missed_examples": examples["wrong"]}
    # the backend the pipeline scores with (score_joyo.py default) is the canonical file
    dst = REPO / "assets" / "gop" / ("joyo_instrument.json" if backend.startswith("vllm")
                                     else f"joyo_instrument_{backend.split('-')[0]}.json")
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.endswith("examples") and kk != "span_errors"}
                      if isinstance(v, dict) else v for k, v in out.items()}, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"build": cmd_build, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
