#!/usr/bin/env python3
"""Streaming-TTS scorer for `stream_clean` (scripts/prep/families/stream.py: one passage read whole and streamed in
word / few-word / sentence chunks, each chunk voiced and finished before the next).

    .venv/bin/python scripts/score/score_stream.py \\
        --data data/stream_clean/en --decode results/<sys>/stream_clean/en [--device cuda] [--no-drift] [--overwrite]

Per item:
  - `ok` = intact, the lengthsweep rule (scripts/score/score_lengthsweep.py): not failed (empty, WER > 50%, runaway or
    truncated by generation_report.json, or `hit_max_tokens` in gen/<uid>.json) and no run of `MAX_RUN` reference
    words missing or inserted (`edit_runs`);
  - `spk_drift`: `voice_drift` (MECT-B2, first vs last 30 s; None under 60 s), `voice_held` at <= `VOICE_DRIFT_MAX`;
  - the silence at every chunk join: join j sits at `sum(chunk_frames[:j]) / 15` s of the wav (gen/<uid>.json); its
    silence is the run of silent `HOP_S` frames (RMS under the clip's `silence_threshold`, blips of <= `BLIP_FRAMES`
    bridged) that covers the join or comes nearest within `JOIN_TOL_S`, 0 without one. On TIMIT sentences with
    silence spliced in at hand-labelled word boundaries it reads the labelled silence plus the inserted one with a
    16 ms mean absolute error (p90 55 ms; calibration in tests/test_stream.py's docstring). Several joins can fall in
    one silent run (a model that stalls over a stretch of word chunks), so the run is counted once: `join_runs_s` are
    the distinct runs at joins, `join_sil_s` (evidence only) each join's run;
  - `join_sil_per_join_s`: seconds of distinct join-run silence per join; `join_run_mean_s`: mean distinct run;
    `long_joins` / `long_joins_pm`: distinct runs >= `LONG_JOIN_S` at joins, per minute of audio;
    `pauses_pm` / `long_pauses_pm`: inner silences >= `PAUSE_S` / >= `LONG_JOIN_S` per minute of audio, wherever
    they fall, the reference for the `whole` read;
  - `voiced_chunk_frac`: share of the chunks with >= `VOICED_MIN_FRAMES` frames (a chunk the model ends at once leaves
    its words unvoiced);
  - against the `whole` twin (same passage, same voice prompt), when both are intact: `dur_ratio` = speech span over
    the twin's, `join_cost_s` = the span added per join.

Reads the WER pass's transcript (`wav_res_ref_text.wer.raw`, else `.wer`; without either the leaf is not ready:
exit 75). Writes, next to the wavs:

  stream.txt    <uttid> <wer_clip> form= intact= joins= join_sil= long= long_pm= voiced= pauses_pm= ratio= drift=
                per scored item; avg <mean WER_CLIP>, #N_SCORED, #N_EXPECTED, #METRIC: stream_wer, #INTACT_PCT,
                #STREAM_INTACT_PCT, #LONG_JOINS_PM and #VOICED_CHUNK_PCT (stream forms), #VOICE_HELD_PCT,
                #FORM: <form> intact= wer= voiced= join_sil= join_run= long_joins_pm= pauses_pm= long_pauses_pm=
                dur_ratio= join_cost= drift= voice= n=
  stream.jsonl  per-item evidence (`ok`, `form`, `passage_id`, `n_chunks`, the join silences)

A leaf whose stream.txt is newer than its transcript is skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from scripts.score.score_lengthsweep import MAX_RUN, VOICE_DRIFT_MAX, edit_runs, voice_drift  # noqa: E402
from utils.atomic import write_text_atomic  # noqa: E402
from utils.per_uid import parse_wer, wer_clip  # noqa: E402

OUT_NAME = "stream.txt"
JSONL_NAME = "stream.jsonl"
NOT_READY = 75
FPS = 15.0
#: Energy frames (s): RMS over non-overlapping `HOP_S` frames.
HOP_S = 0.01
#: A frame is silent under max(speech level - `BELOW_LEVEL_DB`, noise floor + `ABOVE_FLOOR_DB`), capped at
#: speech level - `MIN_DEPTH_DB`; speech level = the clip's 95th percentile frame dB, floor = its 10th.
BELOW_LEVEL_DB = 40.0
ABOVE_FLOOR_DB = 6.0
MIN_DEPTH_DB = 15.0
DB_FLOOR = -100.0
#: Non-silent blips of at most this many frames between silent ones are bridged (clicks, codec ticks).
BLIP_FRAMES = 2
#: A join's silence is the silent run covering the join or nearest to it within this (s).
JOIN_TOL_S = 0.05
#: Pause sizes (s): the training's pause floor (PAUSE_EDGES[0]) and a long join.
PAUSE_S = 0.35
LONG_JOIN_S = 0.5
#: A gen record's chunk frames must account for the wav within this (s), else its joins are not read.
FRAMES_TOL_S = 0.1
#: A stream chunk with fewer frames than this was ended at once: its words were not voiced.
VOICED_MIN_FRAMES = 2
ITEM_FIELDS = ("form", "passage_id", "n_chunks", "expected_s")


def frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    """RMS level (dB, floored at `DB_FLOOR`) of each `HOP_S` frame of mono `x`."""
    hop = max(1, int(round(sr * HOP_S)))
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    fr = np.asarray(x[:n * hop], dtype=np.float64).reshape(n, hop)
    return np.maximum(10.0 * np.log10(np.mean(fr * fr, axis=1) + 1e-20), DB_FLOOR)


def silence_threshold(db: np.ndarray) -> float:
    """The clip's silence threshold (dB); the noise floor is read over the frames above digital silence, so spliced or
    padded zeros do not pull it under the clip's own pauses."""
    level = float(np.percentile(db, 95))
    live = db[db > DB_FLOOR + 10.0]
    floor = float(np.percentile(live if len(live) >= 0.1 * len(db) else db, 10))
    return min(max(level - BELOW_LEVEL_DB, floor + ABOVE_FLOOR_DB), level - MIN_DEPTH_DB)


def silence_mask(db: np.ndarray) -> np.ndarray:
    """Silent frames of `db` (all of them when even its loud frames are digital silence), non-silent blips of <=
    `BLIP_FRAMES` between silent frames bridged."""
    if not len(db):
        return np.zeros(0, dtype=bool)
    if np.percentile(db, 95) <= DB_FLOOR + 10.0:
        return np.ones(len(db), dtype=bool)
    sil = db < silence_threshold(db)
    for a, b in runs(~sil):
        if b - a <= BLIP_FRAMES and a > 0 and b < len(sil):
            sil[a:b] = True
    return sil


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """`[(start, end)]` frame spans of the True runs of `mask`."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def run_s(a: int, b: int) -> float:
    """Seconds of the silent frame run [a, b) between speech: its frames plus one, for the two edge frames that
    are partly silent (on silences spliced into speech at random offsets this removes a one-frame shortfall)."""
    return (b - a + 1) * HOP_S


def join_run(sil_runs: list[tuple[int, int]], t: float) -> tuple[int, int] | None:
    """The silent run covering time `t`, else the longest of the nearest within `JOIN_TOL_S`, else None."""
    f = t / HOP_S
    best, dist = None, JOIN_TOL_S / HOP_S + 1e-9
    for a, b in sil_runs:
        d = max(a - f, f - b, 0.0)
        if d <= dist and (d < dist or best is None or b - a > best[1] - best[0]):
            best, dist = (a, b), d
    return best


def measure(x: np.ndarray, sr: int, join_times: list[float] | None) -> dict:
    """Speech span, inner pauses per minute of audio, and the silence at the join times of mono `x`: per join
    (`join_sil_s`, a run shared by several joins given to each) and per distinct silent run at a join (`join_runs_s`,
    in time order, each run once)."""
    audio_s = len(x) / sr
    db = frame_db(x, sr)
    sil = silence_mask(db)
    speech = np.flatnonzero(~sil)
    if not len(speech):
        nj = None if join_times is None else len(join_times)
        return {"audio_s": round(audio_s, 3), "speech_s": 0.0, "pauses_pm": None, "long_pauses_pm": None,
                "join_sil_s": None if nj is None else [round(audio_s, 3)] * nj,
                "join_runs_s": None if nj is None else ([round(audio_s, 3)] if nj else [])}
    first, last = int(speech[0]), int(speech[-1]) + 1
    sil_runs = runs(sil)
    inner = [run_s(a, b) for a, b in sil_runs if a > first and b < last]
    per_min = 60.0 / audio_s
    out = {"audio_s": round(audio_s, 3), "speech_s": round((last - first) * HOP_S, 3),
           "pauses_pm": round(sum(s >= PAUSE_S for s in inner) * per_min, 3),
           "long_pauses_pm": round(sum(s >= LONG_JOIN_S for s in inner) * per_min, 3),
           "join_sil_s": None, "join_runs_s": None}
    if join_times is not None:
        at = [join_run(sil_runs, t) for t in join_times]
        out["join_sil_s"] = [0.0 if r is None else round(run_s(*r), 3) for r in at]
        out["join_runs_s"] = [round(run_s(*r), 3) for r in sorted({r for r in at if r is not None})]
    return out


def join_times(gen: dict, audio_s: float) -> list[float] | None:
    """The chunk join times (s) of a stream gen record, None when its `chunk_frames` do not account for the wav."""
    cf = gen.get("chunk_frames")
    if not cf or abs(sum(cf) / FPS - audio_s) > FRAMES_TOL_S:
        return None
    return (np.cumsum(cf[:-1]) / FPS).tolist()


def voiced_chunk_frac(gen: dict) -> float | None:
    """Share of a stream record's chunks with >= `VOICED_MIN_FRAMES` frames; a chunk the model ended at once leaves
    its words unvoiced."""
    cf = gen.get("chunk_frames")
    return round(sum(f >= VOICED_MIN_FRAMES for f in cf) / len(cf), 4) if cf else None


def read_mono(path: Path) -> tuple[np.ndarray, int] | None:
    import soundfile as sf
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        return None
    return np.ascontiguousarray(data.mean(axis=1)), sr


def _mean(vals, nd=3):
    vals = [v for v in vals if v is not None]
    return round(float(np.mean(vals)), nd) if vals else None


def _pct(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(100.0 * sum(map(bool, vals)) / len(vals), 2) if vals else None


def _na(v, fmt="{}"):
    return "na" if v is None else fmt.format(v)


def pair_twins(rows: list[dict]) -> None:
    """Fill `dur_ratio` and `join_cost_s` of every row against its passage's intact `whole` row, both intact."""
    whole = {r["passage_id"]: r for r in rows if r.get("form") == "whole"}
    for r in rows:
        w = whole.get(r.get("passage_id"))
        r["dur_ratio"] = r["join_cost_s"] = None
        if not w or not (r["ok"] and w["ok"]) or not w["speech_s"] or not r["speech_s"]:
            continue
        r["dur_ratio"] = round(r["speech_s"] / w["speech_s"], 4)
        if r.get("n_joins"):
            r["join_cost_s"] = round((r["speech_s"] - w["speech_s"]) / r["n_joins"], 4)


def score_item(it: dict, wd: dict, gen: dict, rep: dict, wav: Path, embed_fn) -> dict:
    ref = wd.get("ref_text") or it["text"]
    hyp = wd.get("hyp_text") or ""
    w_val = float(wd["wer"])
    empty = (not hyp.strip()) or hyp.startswith("<UNSCOREABLE:")
    runaway = bool(rep.get("runaway") or rep.get("truncated_at_cap") or gen.get("hit_max_tokens"))
    fail = bool(empty or w_val > 0.5 or runaway)
    runs_ = edit_runs(ref, hyp, "en")
    audio = read_mono(wav)
    stream = (it.get("gen") or {}).get("mode") == "stream"
    if audio is None:
        m = {"audio_s": None, "speech_s": None, "pauses_pm": None, "long_pauses_pm": None, "join_sil_s": None,
             "join_runs_s": None}
    else:
        x, sr = audio
        m = measure(x, sr, join_times(gen, len(x) / sr) if stream else None)
    js, jr = m.pop("join_sil_s"), m.pop("join_runs_s")
    drift = voice_drift(wav, embed_fn)
    n_long = None if jr is None else sum(s >= LONG_JOIN_S for s in jr)
    return {
        "uttid": it["uttid"],
        **{k: it[k] for k in ITEM_FIELDS if k in it},
        "wer_clip": round(wer_clip(w_val), 3),
        "wer": round(100.0 * w_val, 3),
        "fail": fail,
        "runaway": runaway,
        "miss_run": runs_[0],
        "ins_run": runs_[1],
        "ok": bool(not fail and max(runs_) < MAX_RUN),
        "spk_drift": drift,
        "voice_held": None if drift is None else drift <= VOICE_DRIFT_MAX,
        **m,
        "voiced_chunk_frac": voiced_chunk_frac(gen) if stream else None,
        "n_joins": None if js is None else len(js),
        "n_join_runs": None if jr is None else len(jr),
        "join_sil_per_join_s": None if not js else round(sum(jr) / len(js), 4),
        "join_run_mean_s": None if not jr else round(float(np.mean(jr)), 4),
        "join_run_max_s": None if not jr else max(jr),
        "long_joins": n_long,
        "long_joins_pm": None if n_long is None or not m["audio_s"] else round(n_long * 60.0 / m["audio_s"], 3),
        "join_runs_s": jr,
        "join_sil_s": js,
    }


def score_leaf(data_dir: Path, decode_dir: Path, *, embed_fn=None) -> tuple[list[dict], int]:
    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items = prov["items"]
    wer_raw = decode_dir / "wav_res_ref_text.wer.raw"
    wer_map = parse_wer(str(wer_raw if wer_raw.is_file() else decode_dir / "wav_res_ref_text.wer"))
    report = {}
    gp = decode_dir / "generation_report.json"
    if gp.is_file():
        report = (json.loads(gp.read_text(encoding="utf-8")) or {}).get("items") or {}
    rows = []
    for it in items:
        uid = it["uttid"]
        wd = wer_map.get(uid)
        if not wd or wd.get("wer") is None:
            continue
        gpath = decode_dir / "gen" / f"{uid}.json"
        gen = json.loads(gpath.read_text(encoding="utf-8")) if gpath.is_file() else {}
        rows.append(score_item(it, wd, gen, report.get(uid) or {}, decode_dir / "wavs" / f"{uid}.wav", embed_fn))
    pair_twins(rows)
    return rows, len(items)


def render(rows: list[dict], n_expected: int) -> str:
    lines = [f"{r['uttid']} {r['wer_clip']:.2f} form={r.get('form')} intact={int(r['ok'])} "
             f"joins={_na(r['n_joins'])} join_sil={_na(r['join_sil_per_join_s'])} long={_na(r['long_joins'])} "
             f"long_pm={_na(r['long_joins_pm'])} voiced={_na(r['voiced_chunk_frac'])} "
             f"pauses_pm={_na(r['pauses_pm'])} ratio={_na(r['dur_ratio'])} drift={_na(r['spk_drift'])}"
             for r in rows]
    stream = [r for r in rows if r.get("form") != "whole"]
    voiced = _mean([r["voiced_chunk_frac"] for r in stream], 4)
    n = len(rows)
    lines += [
        f"avg {(sum(r['wer_clip'] for r in rows) / n if n else 100.0):.4f}",
        f"#N_SCORED: {n}",
        f"#N_EXPECTED: {n_expected}",
        "#METRIC: stream_wer",
        f"#INTACT_PCT: {_na(_pct(rows, 'ok'), '{:.2f}')}",
        f"#STREAM_INTACT_PCT: {_na(_pct(stream, 'ok'), '{:.2f}')}",
        f"#LONG_JOINS_PM: {_na(_mean([r['long_joins_pm'] for r in stream]))}",
        f"#VOICED_CHUNK_PCT: {_na(None if voiced is None else 100.0 * voiced, '{:.2f}')}",
        f"#VOICE_HELD_PCT: {_na(_pct(rows, 'voice_held'), '{:.2f}')}",
    ]
    by_f = collections.defaultdict(list)
    for r in rows:
        by_f[r.get("form")].append(r)
    for form in sorted(by_f, key=str):
        fr = by_f[form]
        fv = _mean([r["voiced_chunk_frac"] for r in fr], 4)
        lines.append(
            f"#FORM: {form} intact={_na(_pct(fr, 'ok'), '{:.2f}%')} "
            f"wer={sum(r['wer_clip'] for r in fr) / len(fr):.2f} "
            f"voiced={_na(None if fv is None else round(100.0 * fv, 2), '{}%')} "
            f"join_sil={_na(_mean([r['join_sil_per_join_s'] for r in fr], 4), '{}s')} "
            f"join_run={_na(_mean([r['join_run_mean_s'] for r in fr]), '{}s')} "
            f"long_joins_pm={_na(_mean([r['long_joins_pm'] for r in fr]))} "
            f"pauses_pm={_na(_mean([r['pauses_pm'] for r in fr]))} "
            f"long_pauses_pm={_na(_mean([r['long_pauses_pm'] for r in fr]))} "
            f"dur_ratio={_na(_mean([r['dur_ratio'] for r in fr], 4))} "
            f"join_cost={_na(_mean([r['join_cost_s'] for r in fr], 4), '{}s')} "
            f"drift={_na(_mean([r['spk_drift'] for r in fr], 4))} "
            f"voice={_na(_pct(fr, 'voice_held'), '{:.2f}%')} n={len(fr)}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/stream_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/stream_clean/en")
    ap.add_argument("--no-drift", action="store_true", help="skip the MECT-B2 voice drift")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    args = ap.parse_args()

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    src = [p for p in (decode_dir / "wav_res_ref_text.wer.raw", decode_dir / "wav_res_ref_text.wer") if p.is_file()]
    if not src:
        print(f"[score_stream] {decode_dir}: no WER transcript yet (run the core WER pass first)", file=sys.stderr)
        return NOT_READY
    txt = decode_dir / OUT_NAME
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= src[0].stat().st_mtime):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0

    embed_fn = None
    if not args.no_drift:
        from utils import mect_embedder
        embed_fn = mect_embedder.load(mect_embedder.PRIMARY, device=args.device)

    rows, n_exp = score_leaf(data_dir, decode_dir, embed_fn=embed_fn)
    write_text_atomic(str(decode_dir / JSONL_NAME), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_text_atomic(str(txt), render(rows, n_exp))
    stream = [r for r in rows if r.get("form") != "whole"]
    print(f"[score_stream] {decode_dir}: intact={_pct(rows, 'ok')}% stream_intact={_pct(stream, 'ok')}% "
          f"long_joins_pm={_mean([r['long_joins_pm'] for r in stream])} ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
