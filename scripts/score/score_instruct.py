#!/usr/bin/env python3
"""Style-instruction scorer for `instruct_clean` (scripts/prep/families/instruct.py).

    .venv/bin/python scripts/score/score_instruct.py \\
        --data data/instruct_clean/en --decode results/<sys>/instruct_clean/en [--device cuda] [--overwrite]
    .venv/bin/python scripts/score/score_instruct.py --calibrate [--parts style synthetic emotion] [--cache-dir DIR] \\
        [--out-calibration assets/instruct/calibration.json] [--device cpu]

Every base passage is generated once without an instruction (`neutral`) and once per category with one, same words,
same voice prompt. Each instructed take is graded against its base's neutral take by its category's measure:

  fast / slow         `duration_ratio`: speech span (Silero VAD edge trim, utils.vad.speech_span) of the take over
                      the neutral take's; fast passes at <= FAST_MAX_RATIO, slow at >= SLOW_MIN_RATIO
  high / low pitch    `f0_shift_st`: median F0 of the active voiced frames (score_stylechan's SwiftF0 features) over
                      the neutral take's, in semitones; passes at >= HIGH_MIN_ST / <= -LOW_MIN_ST
  whisper             score_stylechan.grade_style_pair's `whisper` rule (EARS-validated), unchanged
  loud                `lufs_rise_db`: BS.1770 loudness of the take over the neutral take's >= LOUD_MIN_LUFS_RISE,
                      or vocal effort at any level: 1-4 kHz tilt and median F0 both up by stylechan's shout
                      thresholds (stylechan's own shout rule, any one of the three, passes 39% of the EARS
                      same-speaker regular-reading pairs: no use against a neutral take)
  happy / sad / angry `emotion_gain`: emotion2vec+ large (score_emotion.py's runtime, `$EMO_PY`) probability of the
                      target class on the take minus on the neutral take; passes at >= EMO_MIN_GAIN[category]

Thresholds come from `--calibrate` (written to CALIBRATION): human EARS readings of one passage in regular, fast,
slow, high-pitch, low-pitch, loud and whisper style by the same speaker; the same regular readings time-stretched
and pitch-shifted by known amounts; ESD's parallel neutral / angry / happy / sad sentences; EARS emotional readings.

Beside the grade, per item: WER of the WER pass (`wav_res_ref_text.wer.raw`), `words_ok` (no run of `MAX_RUN`
reference words missing or inserted: score_lengthsweep.edit_runs), and MECT-B2 speaker similarity to the voice
prompt (`spk_sim`) and its drop from the neutral take's (`sim_drop`), so a pass that loses the words or the voice
shows. `ok` is the category grade alone (None on neutral items and when the neutral take is missing); `strict` is
`ok` with the words intact.

Writes, next to the wavs:

  instruct.txt    <uttid> <ok|na> cat= style= <metric>=<value> wer= sim=   per scored item
                  avg <pass rate>, #N_SCORED, #N_EXPECTED, #METRIC: instruct_pass, #INSTRUCT_PCT, #STRICT_PCT,
                  #CATEGORY: <cat> pass= strict= value_med= wer= sim= sim_drop= n=
                  #PHRASING: <style> pass= strict= n=
                  #NEUTRAL: wer= sim= n=
  instruct.jsonl  one row per scored item: ok, strict, category, phrasing_style, phrasing_id, base_id, the measures

Without the WER transcript the leaf is not ready (exit 75). A leaf whose instruct.txt is newer than its transcript
is skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)


def emotion_worker(argv: list[str]) -> int:
    """`--emo-worker IN OUT --device D` under `$EMO_PY`: emotion2vec+ class scores of every wav listed in IN (JSON
    list) -> OUT (JSON {path: {label: score} | null}), with score_emotion.py's loading and classification."""
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from scripts.score import score_emotion as E
    E.ensure_runtime()
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    pipe = pipeline(task=Tasks.emotion_recognition, model=E.default_model(),
                    device="cpu" if a.device == "cpu" else "gpu")
    paths = json.loads(Path(a.inp).read_text())
    out = {}
    for p in paths:
        _, scores = E.classify(p, p, lambda y: pipe(y, granularity="utterance", extract_embedding=False))
        out[p] = dict(zip(E.LABELS, scores)) if scores else None
    Path(a.out).write_text(json.dumps(out))
    return 0


if __name__ == "__main__" and sys.argv[1:2] == ["--emo-worker"]:
    sys.exit(emotion_worker(sys.argv[2:]))

import collections  # noqa: E402
import difflib  # noqa: E402
import math  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

from scripts.score.score_lengthsweep import MAX_RUN, edit_runs  # noqa: E402
from scripts.score.score_stylechan import (SHOUT_F0_RISE_ST, _load_16k, extract_style_acoustics_batch,  # noqa: E402
                                           grade_style_pair)
from utils import vad  # noqa: E402
from utils.atomic import write_json_atomic, write_text_atomic  # noqa: E402
from utils.per_uid import parse_wer, wer_clip  # noqa: E402
from utils.scp import load_scp  # noqa: E402

OUT_NAME = "instruct.txt"
JSONL_NAME = "instruct.jsonl"
NOT_READY = 75
SR = 16000
WORKERS = min(32, os.cpu_count() or 1)
CALIBRATION = os.path.join(REPO, "assets", "instruct", "calibration.json")
EMO_PY_DEFAULT = Path.home() / ".venvs" / "emotion2vec" / "bin" / "python"
#: Thresholds (`--calibrate`, CALIBRATION: 107 EARS speakers x 3 passages). Rate: the Youden points of the fast /
#: slow readings against the same speakers' high-pitch, low-pitch and loud readings of the same passage (speech span
#: over the regular reading's: fast 0.8263, slow 1.1759). Pitch: the Youden points of the high / low-pitch readings
#: against the fast, slow and next-passage regular readings (2.764 / 0.736 st), each at least the 95% band of the
#: next-passage regular reading (-1.144 / +2.410 st): EARS speakers barely lower their pitch on request (median
#: -1.06 st), and a 0.74 st drop is within what one speaker's F0 moves between two neutral readings. Loud: the
#: Youden point of the loudness rise of the loud readings against the fast, slow and next-passage regular ones
#: (3.70 dB). Emotion: emotion2vec+ is near-saturated (ESD gains are ~0 or ~1), so its Youden points (0.0001-0.19)
#: sit anywhere in an empty gap; 0.1 keeps every false-pass rate at or under 5% (ESD: the same speaker's other
#: emotions and a second neutral sentence, over the neutral take of the same sentence).
FAST_MAX_RATIO = 0.875
SLOW_MIN_RATIO = 1.15
HIGH_MIN_ST = 1.8
LOW_MIN_ST = 1.15
LOUD_MIN_LUFS_RISE = 2.5
LOUD_EFFORT_TILT_DB = 2.5
EMO_MIN_GAIN = {"happy": 0.1, "sad": 0.1, "angry": 0.1}
#: Category -> emotion2vec+ label.
EMO_LABEL = {"happy": "happy", "sad": "sad", "angry": "angry"}
METRIC = {"fast": "duration_ratio", "slow": "duration_ratio", "high_pitch": "f0_shift_st",
          "low_pitch": "f0_shift_st", "whisper": "voicing_drop", "loud": "lufs_rise_db",
          "happy": "emotion_gain", "sad": "emotion_gain", "angry": "emotion_gain"}


# --------------------------------------------------------------------------- #
# measures
# --------------------------------------------------------------------------- #
def _speech_s(path: str) -> float | None:
    try:
        w = _load_16k(Path(path))
    except Exception:
        return None
    span = vad.speech_span(w)
    return None if span is None else round((span[1] - span[0]) / SR, 3)


def speech_seconds(paths: list[str], workers: int = WORKERS) -> list[float | None]:
    """The VAD speech span (s) of each wav, in input order (None: unreadable or no speech)."""
    if not paths:
        return []
    vad.load()                                     # once, before the pool forks
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_speech_s, paths, chunksize=4))


def emotion_scores(paths: list[str], device: str = "cuda") -> dict[str, dict | None]:
    """emotion2vec+ class scores per wav path, run under `$EMO_PY` (`--emo-worker`)."""
    if not paths:
        return {}
    emo_py = os.environ.get("EMO_PY", str(EMO_PY_DEFAULT))
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in.json"), os.path.join(d, "out.json")
        Path(inp).write_text(json.dumps(paths))
        env = {**os.environ, "_SCORE_EMOTION_REEXEC": "1"}
        subprocess.run([emo_py, os.path.abspath(__file__), "--emo-worker", inp, out, "--device", device],
                       check=True, env=env, cwd=REPO)
        return json.loads(Path(out).read_text())


def semitones(f_hz: float | None, ref_hz: float | None) -> float | None:
    return 12.0 * math.log2(f_hz / ref_hz) if f_hz and ref_hz else None


def grade_item(category: str, cur: dict | None, neut: dict | None) -> tuple[bool | None, float | None, str]:
    """`(ok, value, metric)` of an instructed take against its neutral take.

    `cur` / `neut` hold the score_stylechan features (`voiced_frac`, `voicing`, `lufs`, `f0_med_hz`, `hf_tilt_db`),
    `speech_s` and, for the emotions, `emo` ({label: score}). `cur` None (no usable audio): a failed take. `neut`
    None or lacking the measure: not graded (ok None). A take lacking the measure (no voiced frame, no speech, a
    failed classification) fails.
    """
    metric = METRIC[category]
    if neut is None:
        return None, None, metric
    if cur is None:
        return False, None, metric
    if category in ("fast", "slow"):
        if not neut.get("speech_s"):
            return None, None, metric
        if not cur.get("speech_s"):
            return False, None, metric
        r = cur["speech_s"] / neut["speech_s"]
        return (r <= FAST_MAX_RATIO if category == "fast" else r >= SLOW_MIN_RATIO), round(r, 4), metric
    if category in ("high_pitch", "low_pitch"):
        if not neut.get("f0_med_hz"):
            return None, None, metric
        st = semitones(cur.get("f0_med_hz"), neut["f0_med_hz"])
        if st is None:
            return False, None, metric
        return (st >= HIGH_MIN_ST if category == "high_pitch" else st <= -LOW_MIN_ST), round(st, 3), metric
    if category == "whisper":
        ok, value, _ = grade_style_pair("whisper", cur, neut)
        return ok, value, metric
    if category == "loud":
        dl = cur["lufs"] - neut["lufs"] if cur.get("lufs") is not None and neut.get("lufs") is not None else None
        effort = (cur["hf_tilt_db"] - neut["hf_tilt_db"] >= LOUD_EFFORT_TILT_DB
                  and (semitones(cur.get("f0_med_hz"), neut.get("f0_med_hz")) or 0.0) >= SHOUT_F0_RISE_ST)
        return bool((dl is not None and dl >= LOUD_MIN_LUFS_RISE) or effort), \
            None if dl is None else round(dl, 2), metric
    label = EMO_LABEL[category]
    if not neut.get("emo"):
        return None, None, metric
    if not cur.get("emo"):
        return False, None, metric
    gain = cur["emo"][label] - neut["emo"][label]
    return gain >= EMO_MIN_GAIN[category], round(gain, 4), metric


# --------------------------------------------------------------------------- #
# leaf
# --------------------------------------------------------------------------- #
def _mean(vals, nd=4):
    v = [x for x in vals if x is not None]
    return f"{np.mean(v):.{nd}f}" if v else "na"


def _pct(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return f"{100.0 * sum(map(bool, v)) / len(v):.2f}" if v else "na"


def render_instruct(rows: list[dict], n_expected: int) -> str:
    def fmt(x):
        return "na" if x is None else (int(x) if isinstance(x, bool) else x)
    lines = [f"{r['uttid']} {fmt(r['ok'])} cat={r['category']} style={r['phrasing_style'] or 'na'} "
             + (f"{r['metric']}={fmt(r['value'])} " if r["metric"] else "")
             + f"wer={fmt(r['wer'])} sim={fmt(r['spk_sim'])}" for r in rows]
    graded = [r for r in rows if r["ok"] is not None]
    acc = sum(r["ok"] for r in graded) / len(graded) if graded else 0.0
    lines += [f"avg {acc:.4f}", f"#N_SCORED: {len(rows)}", f"#N_EXPECTED: {n_expected}", "#METRIC: instruct_pass",
              f"#INSTRUCT_PCT: {_pct(rows, 'ok')}", f"#STRICT_PCT: {_pct(rows, 'strict')}"]
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for cat in [c for c in METRIC if c in by_cat]:
        cr = by_cat[cat]
        vals = [r["value"] for r in cr if r["value"] is not None]
        med = f"{np.median(vals):.4f}" if vals else "na"
        lines.append(f"#CATEGORY: {cat} pass={_pct(cr, 'ok')}% strict={_pct(cr, 'strict')}% value_med={med} "
                     f"wer={_mean([r['wer'] for r in cr], 2)} sim={_mean([r['spk_sim'] for r in cr])} "
                     f"sim_drop={_mean([r['sim_drop'] for r in cr])} n={len(cr)}")
    by_style = collections.defaultdict(list)
    for r in rows:
        if r["phrasing_style"]:
            by_style[r["phrasing_style"]].append(r)
    for st in sorted(by_style):
        sr = by_style[st]
        lines.append(f"#PHRASING: {st} pass={_pct(sr, 'ok')}% strict={_pct(sr, 'strict')}% n={len(sr)}")
    by_vm = collections.defaultdict(list)
    for r in rows:
        if r.get("voice_mode"):
            by_vm[r["voice_mode"]].append(r)
    if len(by_vm) > 1:
        for vm in sorted(by_vm):
            vr = by_vm[vm]
            lines.append(f"#VOICE_MODE: {vm} pass={_pct(vr, 'ok')}% strict={_pct(vr, 'strict')}% "
                         f"sim={_mean([r['spk_sim'] for r in vr])} n={len(vr)}")
    neu = by_cat.get("neutral", [])
    lines.append(f"#NEUTRAL: wer={_mean([r['wer'] for r in neu], 2)} sim={_mean([r['spk_sim'] for r in neu])} "
                 f"n={len(neu)}")
    return "\n".join(lines) + "\n"


def _cos(a, b) -> float:
    return float((a @ b) / (a.norm() * b.norm()))


def score_leaf(data_dir: Path, decode_dir: Path, *, load_embedder, emo_fn, workers: int = WORKERS):
    """`(rows, n_expected)`: one row per item whose wav exists, in item order. `load_embedder()` returns the MECT-B2
    embed function (called after the measure pools have forked; None: no speaker similarity), `emo_fn(paths)` the
    emotion2vec+ scores."""
    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items = prov["items"]
    lang = prov.get("lang", "en")
    wer_raw = decode_dir / "wav_res_ref_text.wer.raw"
    wer_map = parse_wer(str(wer_raw if wer_raw.is_file() else decode_dir / "wav_res_ref_text.wer"))
    prompts = load_scp(str(data_dir / "prompt_wav.scp"))
    wavs = {it["uttid"]: decode_dir / "wavs" / f"{it['uttid']}.wav" for it in items}
    present = [it for it in items if wavs[it["uttid"]].is_file()]
    paths = [str(wavs[it["uttid"]]) for it in present]

    feats = extract_style_acoustics_batch([Path(p) for p in paths])
    speech = speech_seconds(paths, workers)
    measures = {}
    for it, f, s in zip(present, feats, speech):
        measures[it["uttid"]] = None if f is None else {**f, "speech_s": s}
    neutral_of = {it["base_id"]: it["uttid"] for it in items if it["category"] == "neutral"}
    emo_uids = {it["uttid"] for it in present if it["category"] in EMO_LABEL}
    emo_uids |= {neutral_of[it["base_id"]] for it in present if it["category"] in EMO_LABEL}
    emo_uids &= {it["uttid"] for it in present}
    emo = emo_fn(sorted(str(wavs[u]) for u in emo_uids)) if emo_uids else {}
    for u in emo_uids:
        if measures.get(u) is not None:
            measures[u]["emo"] = emo.get(str(wavs[u]))

    sims, ref_emb = {}, {}
    if load_embedder is not None:
        embed_fn = load_embedder()
        from utils.mect_embedder import load_wav
        for it in present:
            if (it.get("gen") or {}).get("no_voice"):
                sims[it["uttid"]] = None
                continue
            base = it["base_id"]
            if base not in ref_emb:
                ref_emb[base] = embed_fn(load_wav(prompts[it["uttid"]]))
            try:
                sims[it["uttid"]] = round(_cos(embed_fn(load_wav(str(wavs[it["uttid"]]))), ref_emb[base]), 4)
            except Exception:
                sims[it["uttid"]] = None

    rows = []
    for it in present:
        uid, cat = it["uttid"], it["category"]
        neut_uid = neutral_of[it["base_id"]]
        wd = wer_map.get(uid) or {}
        wer = None if wd.get("wer") is None else round(wer_clip(float(wd["wer"])), 2)
        runs = edit_runs(wd.get("ref_text") or it["text"], wd.get("hyp_text") or "", lang) if wd else None
        words_ok = None if runs is None else max(runs) < MAX_RUN
        if cat == "neutral":
            ok, value, metric = None, None, None
        else:
            ok, value, metric = grade_item(cat, measures.get(uid), measures.get(neut_uid)
                                           if wavs[neut_uid].is_file() else None)
        sim, sim_n = sims.get(uid), sims.get(neut_uid)
        m = measures.get(uid) or {}
        rows.append({
            "uttid": uid, "base_id": it["base_id"], "category": cat, "phrasing_style": it.get("phrasing_style"),
            "phrasing_id": it.get("phrasing_id"), "voice_mode": it.get("voice_mode"), "ok": ok,
            "strict": None if ok is None else bool(ok and words_ok),
            "metric": metric, "value": value, "wer": wer, "words_ok": words_ok,
            "miss_run": None if runs is None else runs[0], "ins_run": None if runs is None else runs[1],
            "spk_sim": sim, "sim_drop": None if cat == "neutral" or sim is None or sim_n is None
            else round(sim_n - sim, 4),
            "speech_s": m.get("speech_s"), "f0_med_hz": m.get("f0_med_hz"), "lufs": m.get("lufs"),
            "voiced_frac": m.get("voiced_frac"), "voicing": m.get("voicing"), "hf_tilt_db": m.get("hf_tilt_db"),
            "emo_target": (m.get("emo") or {}).get(EMO_LABEL[cat]) if cat in EMO_LABEL else None,
            "emo_top": max(m["emo"], key=m["emo"].get) if m.get("emo") else None,
        })
    return rows, len(items)


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
EARS_ROOT = os.environ.get("EARS_ROOT", "")
EARS_STYLES = ("regular", "fast", "slow", "highpitch", "lowpitch", "loud", "whisper")
CALIB_PASSAGES = ("01", "02", "03")
STRETCH = (0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.5, 1.75)
SHIFT_ST = (-6, -4, -3, -2, -1, 1, 2, 3, 4, 6)
SYNTH_SPEAKERS = 40
ESD_META = os.environ.get("ESD_META", "")
ESD_AUDIO = os.environ.get("ESD_AUDIO", "")
ESD_EMOS = {"NEUTRAL": "neutral", "ANGRY": "angry", "HAPPY": "happy", "SAD": "sad"}
ESD_PER_SPEAKER = 30
EARS_EMOS = {"anger": "angry", "sadness": "sad", "amusement": "happy", "extasy": "happy"}
GAIN_GRID = (0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def _youden(pos, neg) -> float:
    """The smallest t maximising P(pos >= t) - P(neg >= t)."""
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    ts = np.unique(np.concatenate([p, n]))
    return float(ts[int(np.argmax([(p >= t).mean() - (n >= t).mean() for t in ts]))])


def _rate(flags) -> float | None:
    flags = list(flags)
    return round(100.0 * float(np.mean(flags)), 2) if flags else None


def _q(vals, nd=4) -> dict:
    v = np.asarray([x for x in vals if x is not None], float)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "p10": round(float(np.percentile(v, 10)), nd),
            "median": round(float(np.median(v)), nd), "p90": round(float(np.percentile(v, 90)), nd)}


def _ears_measures(paths: list[str], workers: int, cache: str | None = None) -> dict[str, dict | None]:
    """score_leaf's measures of each wav; `cache`: a JSON file of them, reused when it holds every path."""
    if cache and os.path.isfile(cache):
        got = json.loads(Path(cache).read_text())
        if not set(paths) - set(got):
            return got
    feats = extract_style_acoustics_batch([Path(p) for p in paths])
    speech = speech_seconds(paths, workers)
    out = {p: None if f is None else {**f, "speech_s": s} for p, f, s in zip(paths, feats, speech)}
    if cache:
        write_json_atomic(cache, out)
    return out


def calibrate_style(workers: int, cache_dir: str | None = None) -> dict:
    """EARS: each style reading against the same speaker's regular reading of the same passage; `regular_x`, the
    regular reading of the next passage against it (another text: a null for F0, not for duration)."""
    spks = [d for d in sorted(os.listdir(EARS_ROOT)) if d.startswith("p") and all(
        os.path.isfile(os.path.join(EARS_ROOT, d, f"rainbow_{p}_{s}.wav"))
        for p in CALIB_PASSAGES for s in EARS_STYLES)]
    path = {(k, p, s): os.path.join(EARS_ROOT, k, f"rainbow_{p}_{s}.wav")
            for k in spks for p in CALIB_PASSAGES for s in EARS_STYLES}
    meas = _ears_measures(sorted(path.values()), workers,
                          cache_dir and os.path.join(cache_dir, "ears_measures.json"))
    pairs = collections.defaultdict(list)          # style -> [(take, regular)]
    for (k, p, s), wav in sorted(path.items()):
        reg = meas[path[(k, p, "regular")]]
        if s != "regular" and meas[wav] is not None and reg is not None:
            pairs[s].append((meas[wav], reg))
        nxt = CALIB_PASSAGES.index(p) + 1
        if s == "regular" and nxt < len(CALIB_PASSAGES) and reg is not None \
                and meas[path[(k, CALIB_PASSAGES[nxt], s)]] is not None:
            pairs["regular_x"].append((meas[path[(k, CALIB_PASSAGES[nxt], s)]], reg))
    styles = (*EARS_STYLES[1:], "regular_x")

    def ratios(styles_):
        return [c["speech_s"] / n["speech_s"] for s in styles_ for c, n in pairs[s] if c["speech_s"] and n["speech_s"]]

    def shifts(styles_):
        return [x for s in styles_ for c, n in pairs[s] if (x := semitones(c["f0_med_hz"], n["f0_med_hz"])) is not None]

    def lufs(styles_):
        return [c["lufs"] - n["lufs"] for s in styles_ for c, n in pairs[s] if c["lufs"] is not None
                and n["lufs"] is not None]
    non_rate, non_pitch = ("highpitch", "lowpitch", "loud"), ("fast", "slow", "regular_x")
    youden = {"fast_max_ratio": round(-_youden([-r for r in ratios(("fast",))], [-r for r in ratios(non_rate)]), 4),
              "slow_min_ratio": round(_youden(ratios(("slow",)), ratios(non_rate)), 4),
              "high_min_st": round(_youden(shifts(("highpitch",)), shifts(non_pitch)), 3),
              "low_min_st": round(_youden([-x for x in shifts(("lowpitch",))], [-x for x in shifts(non_pitch)]), 3),
              "loud_min_lufs_rise": round(_youden(lufs(("loud",)), lufs(("fast", "slow", "regular_x"))), 2)}
    null = shifts(("regular_x",))
    out = {"speakers": len(spks), "passages": list(CALIB_PASSAGES), "youden": youden,
           "null_f0_shift_st_p5_p95": [round(float(np.percentile(null, 5)), 3),
                                       round(float(np.percentile(null, 95)), 3)],
           "duration_ratio": {s: _q(ratios((s,))) for s in EARS_STYLES[1:]},
           "f0_shift_st": {s: _q(shifts((s,)), 3) for s in styles},
           "lufs_delta": {s: _q(lufs((s,)), 2) for s in styles}}
    out["pass_pct"] = {cat: {s: _rate(grade_item(cat, c, n)[0] for c, n in pairs[s]) for s in styles
                             if not (cat in ("fast", "slow") and s == "regular_x")}   # another text: no rate null
                       for cat in ("fast", "slow", "high_pitch", "low_pitch", "loud", "whisper")}
    out["stylechan_shout_pass_pct"] = {s: _rate(grade_style_pair("shout", c, n)[0] for c, n in pairs[s])
                                       for s in styles}
    out["speakers_list"] = spks
    return out


def ears_sim_drop(spks, embed_fn) -> dict:
    """Human voice change per style: cos(style reading of passage 01, regular reading of passage 02) minus
    cos(regular 01, regular 02), MECT-B2, per speaker."""
    from utils.mect_embedder import load_wav
    drops = collections.defaultdict(list)
    sims = collections.defaultdict(list)
    for k in spks:
        ref = embed_fn(load_wav(os.path.join(EARS_ROOT, k, "rainbow_02_regular.wav")))
        s = {st: _cos(embed_fn(load_wav(os.path.join(EARS_ROOT, k, f"rainbow_01_{st}.wav"))), ref)
             for st in EARS_STYLES}
        for st in EARS_STYLES:
            sims[st].append(s[st])
            if st != "regular":
                drops[st].append(s["regular"] - s[st])
    return {"sim": {st: _q(v) for st, v in sims.items()}, "drop": {st: _q(v) for st, v in drops.items()}}


def calibrate_synthetic(workers: int, cache_dir: str | None = None) -> dict:
    """Regular EARS readings time-stretched and pitch-shifted by known amounts (librosa phase vocoder): the measured
    duration ratio and F0 shift against the applied ones, and the pass rate of the thresholds at each amount."""
    spks = [d for d in sorted(os.listdir(EARS_ROOT)) if d.startswith("p")
            and os.path.isfile(os.path.join(EARS_ROOT, d, "rainbow_01_regular.wav"))][:SYNTH_SPEAKERS]
    jobs = [("orig", 0, k) for k in spks] + [("stretch", d, k) for k in spks for d in STRETCH] \
        + [("shift", n, k) for k in spks for n in SHIFT_ST]
    cache = cache_dir and os.path.join(cache_dir, "synthetic_measures.json")
    meas = json.loads(Path(cache).read_text()) if cache and os.path.isfile(cache) else {}
    if {f"{kind}:{a}:{k}" for kind, a, k in jobs} - set(meas):
        import librosa
        import soundfile as sf
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for k in spks:
                y = _load_16k(Path(EARS_ROOT, k, "rainbow_01_regular.wav"))
                for kind, a, kk in jobs:
                    if kk != k:
                        continue
                    z = (y if kind == "orig" else librosa.effects.time_stretch(y, rate=1.0 / a) if kind == "stretch"
                         else librosa.effects.pitch_shift(y, sr=SR, n_steps=a))
                    paths[f"{kind}:{a}:{k}"] = os.path.join(tmp, f"{kind}_{a}_{k}.wav")
                    sf.write(paths[f"{kind}:{a}:{k}"], z, SR)
            got = _ears_measures(list(paths.values()), workers)
            meas = {key: got[p] for key, p in paths.items()}
        if cache:
            write_json_atomic(cache, meas)
    out = {"speakers": len(spks), "stretch": {}, "shift": {}}
    for kind, amounts, cats, measure in (("stretch", STRETCH, ("fast", "slow"), "duration_ratio"),
                                         ("shift", SHIFT_ST, ("high_pitch", "low_pitch"), "f0_shift_st")):
        for a in amounts:
            got = [(meas[f"{kind}:{a}:{k}"], meas[f"orig:0:{k}"]) for k in spks]
            vals = [grade_item(cats[0], c, n)[1] for c, n in got]
            out[kind][str(a)] = {measure: _q(vals, 4 if kind == "stretch" else 3),
                                 **{f"{c}_pass_pct": _rate(grade_item(c, x, n)[0] for x, n in got) for c in cats}}
    return out


def esd_pairs():
    """ESD English: `{(speaker, sentence): {emotion: wav}}` over the first ESD_PER_SPEAKER parallel sentences of
    each speaker (ESD numbers each speaker's block of 5 x 350 parallel takes consecutively)."""
    rows = [json.loads(line) for line in open(ESD_META, encoding="utf-8")]
    rows = [r for r in rows if r["language"] == "en" and r["emotion"] in ESD_EMOS]
    start = min(int(r["index"].rsplit("_", 1)[1]) for r in rows)
    out, texts = collections.defaultdict(dict), {}
    for r in rows:
        off = int(r["index"].rsplit("_", 1)[1]) - start
        key = (off // 1750, off % 350)
        if key[1] >= ESD_PER_SPEAKER:
            continue
        wav = os.path.join(ESD_AUDIO, r["index"].split("_")[1], r["index"] + ".wav")
        if not os.path.isfile(wav):
            continue
        if difflib.SequenceMatcher(None, texts.setdefault(key, r["text"].strip()).lower(),
                                   r["text"].strip().lower()).ratio() < 0.8:
            raise ValueError(f"ESD pairing broken at {r['index']}: {r['text']!r} != {texts[key]!r}")
        out[key][ESD_EMOS[r["emotion"]]] = wav
    return {k: v for k, v in out.items() if len(v) == len(ESD_EMOS)}


def calibrate_emotion(device: str, cache: str | None = None) -> dict:
    """ESD: each emotional take against the neutral take of the same sentence by the same speaker (positives: the
    target emotion; negatives: the other two emotions and the neutral take of the next sentence). EARS: each
    speaker's emotional reading against their neutral reading. Pass rates at the Youden point and over GAIN_GRID
    (emotion2vec+ is near-saturated, so the Youden point sits anywhere in the empty gap above zero). `cache`: a JSON
    file of the class scores, reused when present."""
    esd = esd_pairs()
    spks = [d for d in sorted(os.listdir(EARS_ROOT)) if d.startswith("p") and all(
        os.path.isfile(os.path.join(EARS_ROOT, d, f"emo_{e}_sentences.wav")) for e in (*EARS_EMOS, "neutral"))]
    ears = {k: {e: os.path.join(EARS_ROOT, k, f"emo_{e}_sentences.wav") for e in (*EARS_EMOS, "neutral")}
            for k in spks}
    paths = sorted({p for v in esd.values() for p in v.values()} | {p for v in ears.values() for p in v.values()})
    sc = json.loads(Path(cache).read_text()) if cache and os.path.isfile(cache) else {}
    if set(paths) - set(sc):
        sc = emotion_scores(paths, device)
        if cache:
            write_json_atomic(cache, sc)

    def gain(take, neut, label):
        return sc[take][label] - sc[neut][label] if sc.get(take) and sc.get(neut) else None

    def curve(vals):
        return {str(t): _rate(x >= t for x in vals) for t in GAIN_GRID}
    out = {"esd_pairs": len(esd), "esd": {}, "ears_speakers": len(spks), "ears": {}, "youden": {}}
    keys = sorted(esd)
    for cat, label in EMO_LABEL.items():
        pos = [gain(v[label], v["neutral"], label) for v in esd.values()]
        neg = [gain(v[o], v["neutral"], label) for v in esd.values() for o in EMO_LABEL.values() if o != label]
        neg += [gain(esd[b]["neutral"], esd[a]["neutral"], label) for a, b in zip(keys, keys[1:]) if a[0] == b[0]]
        pos, neg = [x for x in pos if x is not None], [x for x in neg if x is not None]
        t = round(_youden(pos, neg), 4)
        out["youden"][cat] = t
        out["esd"][cat] = {"gain": _q(pos), "null_gain": _q(neg), "youden_pass_pct": _rate(x >= t for x in pos),
                           "youden_false_pass_pct": _rate(x >= t for x in neg),
                           "pass_pct": curve(pos), "false_pass_pct": curve(neg),
                           "argmax_pct": _rate(max(sc[v[label]], key=sc[v[label]].get) == label
                                               for v in esd.values() if sc.get(v[label]))}
    for e, label in EARS_EMOS.items():
        g = [gain(v[e], v["neutral"], label) for v in ears.values()]
        g = [x for x in g if x is not None]
        out["ears"][e] = {"as": label, "gain": _q(g), "pass_pct": curve(g),
                          "argmax_pct": _rate(max(sc[v[e]], key=sc[v[e]].get) == label
                                              for v in ears.values() if sc.get(v[e]))}
    return out


def calibrate(args) -> dict:
    out = {}
    if "style" in args.parts:
        out["ears_style"] = calibrate_style(args.workers, args.cache_dir)
        if not args.no_mect:
            import torch
            from utils import mect_embedder
            torch.set_num_threads(args.workers)    # utils.vad.load pinned this process to one thread
            out["ears_style"]["mect_sim_drop"] = ears_sim_drop(
                out["ears_style"]["speakers_list"], mect_embedder.load(mect_embedder.PRIMARY, device=args.device))
        del out["ears_style"]["speakers_list"]
    if "synthetic" in args.parts:
        out["synthetic"] = calibrate_synthetic(args.workers, args.cache_dir)
    if "emotion" in args.parts:
        out["emotion"] = calibrate_emotion(args.device,
                                           args.cache_dir and os.path.join(args.cache_dir, "emo_scores.json"))
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="data/instruct_clean/en")
    ap.add_argument("--decode", help="results/<sys>/instruct_clean/en")
    ap.add_argument("--device", default="cuda", help="MECT-B2 and emotion2vec+ device")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    ap.add_argument("--calibrate", action="store_true", help="measure the thresholds on known audio")
    ap.add_argument("--parts", nargs="+", default=["style", "synthetic", "emotion"],
                    choices=["style", "synthetic", "emotion"])
    ap.add_argument("--no-mect", action="store_true", help="--calibrate without the MECT-B2 voice drops")
    ap.add_argument("--out-calibration", default=CALIBRATION)
    ap.add_argument("--cache-dir", help="--calibrate: where to cache the measures and emotion2vec+ scores")
    args = ap.parse_args()

    if args.calibrate:
        prev = json.loads(Path(args.out_calibration).read_text()) if os.path.isfile(args.out_calibration) else {}
        res = {**prev, **calibrate(args)}
        write_json_atomic(args.out_calibration, res)
        print(json.dumps(res, indent=1))
        return 0
    if not args.data or not args.decode:
        ap.error("--data and --decode are required unless --calibrate is set")

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    src = [p for p in (decode_dir / "wav_res_ref_text.wer.raw", decode_dir / "wav_res_ref_text.wer") if p.is_file()]
    if not src:
        print(f"[score_instruct] {decode_dir}: no WER transcript yet (run the core WER pass first)", file=sys.stderr)
        return NOT_READY
    txt = decode_dir / OUT_NAME
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= src[0].stat().st_mtime):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0

    from utils import mect_embedder
    rows, n_exp = score_leaf(data_dir, decode_dir, workers=args.workers,
                             load_embedder=lambda: mect_embedder.load(mect_embedder.PRIMARY, device=args.device),
                             emo_fn=lambda paths: emotion_scores(paths, args.device))
    write_text_atomic(str(decode_dir / JSONL_NAME), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_text_atomic(str(txt), render_instruct(rows, n_exp))
    print(f"[score_instruct] {decode_dir}: pass={_pct(rows, 'ok')}% strict={_pct(rows, 'strict')}% "
          f"({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
