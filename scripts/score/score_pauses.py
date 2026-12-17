#!/usr/bin/env python3
"""Pause-control scorer for `pauses_clean` (scripts/prep/families/pauses.py).

    .venv/bin/python scripts/score/score_pauses.py \\
        --data data/pauses_clean/en --decode results/<sys>/pauses_clean/en [--device cuda] [--overwrite]

Every item is generated under ⟨pauses⟩; a `marked` item asks for one or two pauses ("[pause:<lo>]" = a gap in the
bucket [lo, hi)), a `control` item for none (the trained meaning of ⟨pauses⟩ without a mark: every word gap under
`MIN_PAUSE` = 0.35 s). Measurement (z-speech-alignment, in its own venv):

  * quiet runs: the aligner's Otsu energy mask (`energy.speech_mask`, 10 ms frames, a cut through this recording's
    own dynamic range; holes and blips under 30 ms closed) inverted, clipped to [first word start, last word end];
  * word positions: MMS-1B-all forced alignment of the item's plain text (`load_mms().align_words`);
  * the quiet run of junction j (after word j): the longest run overlapping [end of word j - `ATTACH_S`, start of
    word j+1 + `ATTACH_S`]; a mark claims its junction's run, and every unclaimed run is an unmarked gap.

The aligner's own word gaps are not used as lengths: around a long silence MMS often stretches a short word over it
(silences spliced into read speech: 19 of 200 TIMIT and 38 of 200 FLEURS-R gaps come back > 0.3 s off), while it
still puts the words on the right sides of it. The quiet run is what `TOL_S` was calibrated on.
Per item:

  * intact: the WER pass's transcript neither misses nor inserts `MAX_RUN` consecutive words
    (`score_lengthsweep.edit_runs`), i.e. the alignment has the words it is placed on;
  * a mark hits when its run is in [lo - `TOL_S`, hi + `TOL_S`) (the uncapped last bucket: >= lo - `TOL_S`);
  * a false gap: an unclaimed run >= `MIN_PAUSE` + `TOL_S`;
  * `ok` = intact, every mark hits and no false gap.

Reads the WER pass's transcript (`wav_res_ref_text.wer.raw`, else `.wer`; without either the leaf is not ready:
exit 75). Writes, next to the wavs:

  pauses.txt     <uttid> <100|0> form= intact= marks=<lo>:<gap>:<hit>,... max_unmarked=   per scored item
                 avg <pass %>, #N_SCORED, #N_EXPECTED, #METRIC: pauses_pass, #PASS_PCT, #MARKED_PASS_PCT,
                 #CONTROL_PASS_PCT, #MARK_HIT_PCT, #INTACT_PCT, #RANK_CORR (Spearman of measured gap vs requested
                 bucket over the marks of intact items), #TOL_S,
                 #BUCKET: <lo> hi= hit= median_gap= median_added= n=   (added = gap - the control's gap there)
                 #AT: comma|phrase hit= n=
                 #CONTROL: pass= false_gap= max_gap_median= n=
  pauses.jsonl   one row per scored item (`ok`, `form`, `at`, `buckets`, per-mark evidence)

A leaf whose pauses.txt is newer than its transcript is skipped unless --overwrite.

`--align-worker JOBS OUT` is the aligner side, run by this script under z-speech-alignment's own venv: it aligns
every `{key, wav, text}` of the JSON list JOBS with one loaded model and writes one JSON line per job to OUT.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])

OUT_NAME = "pauses.txt"
JSONL_NAME = "pauses.jsonl"
NOT_READY = 75
#: chat_format.PAUSE_EDGES[0]: within a ⟨pauses⟩ draw every gap at or above it carries a mark.
MIN_PAUSE = 0.35
#: Gap tolerance (s), both directions; also widens the 0.35 s no-pause bar. Calibration (2026-12-14): silence of
#: 0.5-5 s (room-tone noise) spliced in at word junctions of real read speech, eight buckets x 25. TIMIT test, 200
#: SI/SX sentences, truth = hand-labelled gap + silence: measured minus true median -11 ms, p95 |error| 96 ms, max
#: 198 ms (word-final stop closures next to the pause read as quiet), 99.0% of the pauses inside their bucket widened
#: by 0.1 s; FLEURS-R (100 clips, two splices each, truth = the unspliced clip's own run + silence): median -19 ms,
#: p95 51 ms, 100% inside. Unspliced, none of the 195 TIMIT sentences without a labelled pause of 0.35 s has a quiet
#: run >= 0.45 s (largest 0.36 s).
TOL_S = 0.1
#: A quiet run belongs to junction j when it overlaps [end_j - ATTACH_S, start_{j+1} + ATTACH_S] of the alignment.
#: Reaching out to the neighbouring words' spans instead picks up their natural pauses (2 of 200 FLEURS-R splices).
ATTACH_S = 0.1


# ---------------------------------------------------------------- aligner side (z-speech-alignment venv)

def align_worker(jobs_path: str, out_path: str, device: str) -> int:
    """Align every job of `jobs_path` with one MMS-1B-all aligner; one JSON line per job in `out_path`:
    `{key, words: [[word, start, end, confidence]], quiet: [[start, end]], duration}` or `{key, error}`."""
    sys.path.insert(0, os.getcwd())
    from z_speech_alignment.energy import SPEECH_HOP, quiet_runs, speech_mask
    from z_speech_alignment.mms import load_mms

    aligner = load_mms(device=device)
    with open(jobs_path, encoding="utf-8") as f:
        jobs = json.load(f)
    with open(out_path, "w", encoding="utf-8") as out:
        for job in jobs:
            try:
                wav, dur = aligner._load_audio(job["wav"])
                words = aligner.align_words(job["wav"], job["text"])
                quiet = quiet_runs(speech_mask(wav, aligner.SAMPLE_RATE), SPEECH_HOP)
                rec = {"key": job["key"], "duration": round(float(dur), 4),
                       "words": [[w.word, round(float(w.start), 4), round(float(w.end), 4),
                                  round(float(w.confidence), 4)] for w in words],
                       "quiet": [[round(float(a), 3), round(float(b), 3)] for a, b in quiet]}
            except Exception as e:  # one bad wav must not lose the leaf
                rec = {"key": job["key"], "error": repr(e)[:300]}
            out.write(json.dumps(rec) + "\n")
            out.flush()
    return 0


def align_many(jobs: list[dict], device: str) -> dict[str, dict]:
    """`{key: worker record}` for `jobs` (`{key, wav, text}`), aligned in one z-speech-alignment process."""
    sys.path.insert(0, REPO)
    from utils.alignment import ALIGNER_REPO
    if not jobs:
        return {}
    py = ALIGNER_REPO / ".venv" / "bin" / "python"
    if not py.exists():
        raise FileNotFoundError(f"no z-speech-alignment venv at {py} (set $Z_SPEECH_ALIGNMENT)")
    with tempfile.TemporaryDirectory(prefix="score_pauses_") as tmp:
        jp, op = os.path.join(tmp, "jobs.json"), os.path.join(tmp, "out.jsonl")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(jobs, f)
        # the model comes from the local HF cache; outside offline mode a node without a route out fails the lookup
        env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", **os.environ, "PYTHONPATH": str(ALIGNER_REPO)}
        r = subprocess.run([str(py), os.path.abspath(__file__), "--align-worker", jp, op, "--device", device],
                           cwd=str(ALIGNER_REPO), env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"aligner worker failed ({r.returncode}): {r.stderr.strip()[-1500:]}")
        with open(op, encoding="utf-8") as f:
            return {rec["key"]: rec for rec in map(json.loads, f) if rec}


# ---------------------------------------------------------------- grading

def interior_runs(quiet: list, words: list) -> list[tuple[float, float]]:
    """The quiet runs clipped to [first word start, last word end] (leading / trailing silence is no gap)."""
    s0, s1 = float(words[0][1]), float(words[-1][2])
    out = []
    for a, b in quiet:
        a, b = max(float(a), s0), min(float(b), s1)
        if b > a:
            out.append((a, b))
    return out


def junction_runs(runs: list, words: list, j: int, attach: float = ATTACH_S) -> list[int]:
    """Indices of the runs overlapping junction j's window (after word j)."""
    lo, hi = float(words[j][2]) - attach, float(words[j + 1][1]) + attach
    return [i for i, (a, b) in enumerate(runs) if b > lo and a < hi]


def junction_gaps(runs: list, words: list) -> list[float]:
    """Per junction, its longest run (0 without one); a run between two close junctions counts for both."""
    return [round(max((runs[i][1] - runs[i][0] for i in junction_runs(runs, words, j)), default=0.0), 4)
            for j in range(len(words) - 1)]


def mark_hit(gap: float, lo: float, hi: float | None, tol: float = TOL_S) -> bool:
    eff = max(tol, 0.2 * lo)
    return gap >= lo - eff and (hi is None or gap < hi + eff)


def grade_item(item: dict, words: list | None, quiet: list | None, intact: bool, tol: float = TOL_S) -> dict:
    """The verdict of one item from its alignment `words` (`[[word, start, end, ...]]`) and quiet runs (None: the
    alignment failed, or it does not have the item's words)."""
    marks = item.get("marks") or []
    aligned = bool(words) and quiet is not None and len(words) == len(item["text"].split())
    runs = interior_runs(quiet, words) if aligned else []
    claimed, out_marks = set(), []
    for m in marks:
        gap = None
        if aligned:
            cand = [i for i in junction_runs(runs, words, m["after_word"]) if i not in claimed]
            best = max(cand, key=lambda i: runs[i][1] - runs[i][0], default=None)
            gap = 0.0 if best is None else round(runs[best][1] - runs[best][0], 4)
            claimed.add(best)
        out_marks.append({**m, "gap": gap,
                          "hit": bool(intact and gap is not None and mark_hit(gap, m["lo"], m["hi"], tol))})
    unmarked = [round(b - a, 4) for i, (a, b) in enumerate(runs) if i not in claimed]
    max_unmarked = max(unmarked, default=0.0) if aligned else None
    false_gap = None if max_unmarked is None else max_unmarked >= MIN_PAUSE + tol
    ok = bool(intact and aligned and not false_gap and all(m["hit"] for m in out_marks))
    return {"aligned": aligned, "marks": out_marks, "max_unmarked_gap": max_unmarked,
            "n_false_gaps": sum(g >= MIN_PAUSE + tol for g in unmarked), "false_gap": false_gap, "ok": ok,
            "gaps": junction_gaps(runs, words) if aligned else None}


def rank_corr(xs: list[float], ys: list[float]) -> float | None:
    """Spearman's rho (average ranks); None under 3 points or a constant side."""
    import numpy as np
    from scipy.stats import rankdata

    if len(xs) < 3:
        return None
    rx, ry = rankdata(xs), rankdata(ys)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def _pct(vals) -> str:
    vals = [bool(v) for v in vals if v is not None]
    return f"{100.0 * sum(vals) / len(vals):.2f}" if vals else "na"


def _num(v) -> str:
    return "na" if v is None else f"{v:.3f}"


def _median(vals) -> str:
    import numpy as np

    vals = [v for v in vals if v is not None]
    return f"{float(np.median(vals)):.3f}" if vals else "na"


def summarize(rows: list[dict]) -> dict:
    """The leaf's headline numbers from its rows."""
    marks = [m for r in rows for m in r["marks"]]
    good = [m for r in rows if r["intact"] and r["aligned"] for m in r["marks"]]
    return {
        "pass": _pct(r["ok"] for r in rows),
        "marked_pass": _pct(r["ok"] for r in rows if r["form"] == "marked"),
        "control_pass": _pct(r["ok"] for r in rows if r["form"] == "control"),
        "mark_hit": _pct(m["hit"] for m in marks),
        "intact": _pct(r["intact"] for r in rows),
        "rank_corr": rank_corr([m["bucket"] for m in good], [m["gap"] for m in good]),
    }


def render(rows: list[dict], n_expected: int, tol: float = TOL_S) -> str:
    lines = []
    for r in rows:
        mk = ",".join(f"{m['lo']:g}:{_num(m['gap'])}:{int(m['hit'])}" for m in r["marks"]) or "-"
        mu = _num(r["max_unmarked_gap"])
        lines.append(f"{r['uttid']} {100.0 * r['ok']:.2f} form={r['form']} intact={int(r['intact'])} "
                     f"marks={mk} max_unmarked={mu}")
    s = summarize(rows)
    lines += [
        f"avg {s['pass']}",
        f"#N_SCORED: {len(rows)}",
        f"#N_EXPECTED: {n_expected}",
        "#METRIC: pauses_pass",
        f"#PASS_PCT: {s['pass']}",
        f"#MARKED_PASS_PCT: {s['marked_pass']}",
        f"#CONTROL_PASS_PCT: {s['control_pass']}",
        f"#MARK_HIT_PCT: {s['mark_hit']}",
        f"#INTACT_PCT: {s['intact']}",
        f"#RANK_CORR: {'na' if s['rank_corr'] is None else s['rank_corr']}",
        f"#TOL_S: {tol:g}",
    ]
    by_b = collections.defaultdict(list)
    for r in rows:
        for m in r["marks"]:
            by_b[m["lo"]].append((m, r["intact"]))
    for lo in sorted(by_b):
        ms = by_b[lo]
        hi = ms[0][0]["hi"]
        lines.append(f"#BUCKET: {lo:g} hi={'inf' if hi is None else f'{hi:g}'} hit={_pct(m['hit'] for m, _ in ms)}% "
                     f"median_gap={_median(m['gap'] for m, ok in ms if ok)} "
                     f"median_added={_median(m['added'] for m, ok in ms if ok)} n={len(ms)}")
    by_at = collections.defaultdict(list)
    for r in rows:
        for m in r["marks"]:
            by_at[m["at"]].append(m["hit"])
    for at in sorted(by_at):
        lines.append(f"#AT: {at} hit={_pct(by_at[at])}% n={len(by_at[at])}")
    ctl = [r for r in rows if r["form"] == "control"]
    if ctl:
        lines.append(f"#CONTROL: pass={_pct(r['ok'] for r in ctl)}% "
                     f"false_gap={_pct(r['false_gap'] for r in ctl if r['intact'])}% "
                     f"max_gap_median={_median(r['max_unmarked_gap'] for r in ctl if r['intact'])} n={len(ctl)}")
    return "\n".join(lines) + "\n"


def score_leaf(data_dir: Path, decode_dir: Path, *, device: str = "cuda", align_fn=None) -> tuple[list[dict], int]:
    """Rows of every item with a wav and a transcript; `align_fn(jobs) -> {key: record}` (default `align_many`)."""
    sys.path.insert(0, REPO)
    from scripts.score.score_lengthsweep import MAX_RUN, edit_runs
    from utils.per_uid import parse_wer

    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items = prov["items"]
    lang = prov.get("lang", "en")
    wer_raw = decode_dir / "wav_res_ref_text.wer.raw"
    wer_map = parse_wer(str(wer_raw if wer_raw.is_file() else decode_dir / "wav_res_ref_text.wer"))

    todo = []
    for it in items:
        wav = decode_dir / "wavs" / f"{it['uttid']}.wav"
        wd = wer_map.get(it["uttid"])
        if wav.is_file() and wd and wd.get("wer") is not None:
            todo.append((it, wd, wav))
    aligned = (align_fn or (lambda jobs: align_many(jobs, device)))(
        [{"key": it["uttid"], "wav": str(wav.resolve()), "text": it["text"]} for it, _, wav in todo])

    rows = []
    for it, wd, wav in todo:
        runs = edit_runs(wd.get("ref_text") or it["text"], wd.get("hyp_text") or "", lang)
        intact = runs is not None and max(runs) < MAX_RUN
        rec = aligned.get(it["uttid"]) or {}
        g = grade_item(it, rec.get("words"), rec.get("quiet"), intact)
        marks = it.get("marks") or []
        rows.append({
            "uttid": it["uttid"], "sentence_id": it.get("sentence_id"), "form": it.get("form"),
            "at": "+".join(m["at"] for m in marks) or None, "buckets": [m["bucket"] for m in marks],
            "n_marks": len(marks), "ok": g["ok"], "intact": intact,
            "miss_run": None if runs is None else runs[0], "ins_run": None if runs is None else runs[1],
            "wer": round(100.0 * float(wd["wer"]), 3), "aligned": g["aligned"],
            "align_error": rec.get("error"), "marks": g["marks"], "max_unmarked_gap": g["max_unmarked_gap"],
            "n_false_gaps": g["n_false_gaps"], "false_gap": g["false_gap"],
            "mark_hits": sum(m["hit"] for m in g["marks"]), "gaps": g["gaps"],
        })
    # the same gap in the sentence's control take (one voice prompt for both): what the mark added
    ctl_gaps = {r["sentence_id"]: r["gaps"] for r in rows if r["form"] == "control" and r["intact"] and r["aligned"]}
    for r in rows:
        cg = ctl_gaps.get(r["sentence_id"])
        for m in r["marks"]:
            m["control_gap"] = cg[m["after_word"]] if cg else None
            m["added"] = (round(m["gap"] - m["control_gap"], 4)
                          if m["gap"] is not None and m["control_gap"] is not None else None)
    return rows, len(items)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--align-worker":
        ap = argparse.ArgumentParser()
        ap.add_argument("--align-worker", nargs=2, metavar=("JOBS", "OUT"), required=True)
        ap.add_argument("--device", default="cpu")
        a = ap.parse_args()
        return align_worker(a.align_worker[0], a.align_worker[1], a.device)

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/pauses_clean/en")
    ap.add_argument("--decode", required=True, help="results/<sys>/pauses_clean/en")
    ap.add_argument("--device", default="cuda", help="the aligner's device")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    args = ap.parse_args()

    sys.path.insert(0, REPO)
    from utils.atomic import write_text_atomic

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    src = [p for p in (decode_dir / "wav_res_ref_text.wer.raw", decode_dir / "wav_res_ref_text.wer") if p.is_file()]
    if not src:
        print(f"[score_pauses] {decode_dir}: no WER transcript yet (run the core WER pass first)", file=sys.stderr)
        return NOT_READY
    txt = decode_dir / OUT_NAME
    if (not args.overwrite and txt.is_file() and (decode_dir / JSONL_NAME).is_file()
            and txt.stat().st_mtime >= src[0].stat().st_mtime):
        print(f"[skip] {txt} already scored (--overwrite to redo)")
        return 0

    rows, n_exp = score_leaf(data_dir, decode_dir, device=args.device)
    write_text_atomic(str(decode_dir / JSONL_NAME), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_text_atomic(str(txt), render(rows, n_exp))
    s = summarize(rows)
    print(f"[score_pauses] {decode_dir}: pass={s['pass']}% mark_hit={s['mark_hit']}% "
          f"control={s['control_pass']}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
