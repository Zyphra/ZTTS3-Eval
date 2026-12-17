#!/usr/bin/env python3
"""Un-harnessed length-sweep scorer for `lengthsweep_clean` (3s–100s single-request ladder) and
`lengthsweep_hard_clean` (2-8 min windows of one text, written and with a refrain).

    .venv/bin/python scripts/score/score_lengthsweep.py \\
        --data data/lengthsweep_clean/<lang> --decode results/<sys>/lengthsweep_clean/<lang> \\
        [--no-drift] [--overwrite]

Scores every duration bucket (the items' `target_bucket_s`) for:
  - `wer_clip` (%) and failure rate (`runaway | truncated_at_cap | empty | WER > 50%`)
  - intact rate: not failed, and neither `MAX_RUN` consecutive reference words missing (an early
    stop, a skipped stretch) nor `MAX_RUN` consecutive words inserted (a loop); per item `ok`,
    with `miss_run` / `ins_run` (all three None in the character-scored languages)
  - `onset_drop` & `tail_drop`: token deletion/error rate in the first vs last quarter of the
    reference text (`utils.freq.align_ref_tokens`), directly separating tail collapse from
    uniform degradation
  - `spk_drift`: voice drift, `1 - cos` of the MECT-B2 centroids of the first and the last `EDGE_S`
    seconds (`WIN_S` windows) on clips >= 2 x `EDGE_S`; voice held: drift <= `VOICE_DRIFT_MAX`
    (per item `voice_held`, None on shorter clips)

Reads the WER pass's transcript (`wav_res_ref_text.wer.raw`, else `.wer`; without either the
leaf is not ready: exit 75) and `generation_report.json` (runaway / truncation flags).

Writes, next to the wavs:

  lengthsweep.txt    <uttid> <wer_clip> bucket= fail= onset= tail= drift= intact= voice=   per scored item
                     avg <mean WER_CLIP>, #N_SCORED, #N_EXPECTED, #METRIC, #FAIL_PCT, #INTACT_PCT,
                     #VOICE_HELD_PCT,
                     #BUCKET: <s>s wer= fail= intact= voice= onset= tail= drift= n=
                     #FORM: <form> wer= fail= intact= voice= n=   (items with a `form`: lengthsweep_hard)
  lengthsweep.jsonl  per-item evidence

A leaf whose lengthsweep.txt is newer than its transcript is skipped unless --overwrite.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
from jiwer import process_words

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.atomic import write_text_atomic  # noqa: E402
from utils.freq import align_ref_tokens, prepare_tokens_fast  # noqa: E402
from utils.per_uid import parse_wer, wer_clip  # noqa: E402
from utils.text_norm import CHAR_LANGS  # noqa: E402

OUT_NAME = "lengthsweep.txt"
JSONL_NAME = "lengthsweep.jsonl"
NOT_READY = 75
SR = 16000
#: A clip is intact when it did not fail and the transcript neither misses nor inserts a run of
#: this many consecutive words. ASR noise on complete clips stays under it: the longest miss run
#: over the 60 lengthsweep_clean/en clips of Qwen3-TTS 0.6B / 1.7B is 4 / 3 words; the ZONOS3
#: clips that stop early or skip a stretch miss 6-339.
MAX_RUN = 5
#: Voice drift: the ends compared and the embedding windows they are cut into (s).
EDGE_S = 30.0
WIN_S = 10.0
#: The voice is held when the drift stays at or under this. Human reading does: over 478 LibriSpeech-Long
#: recordings of 111-240 s (one reader each) the drift is 0.054 median, 0.152 at p99, above 0.2 once (0.231);
#: Kokoro's fixed voice stays under 0.06 on every lengthsweep_hard clip. Qwen3-TTS 1.7B holds it on 18 of
#: its 20 two-minute clips and 21 of its 60 longer ones.
VOICE_DRIFT_MAX = 0.2
#: Item fields copied from provenance into the evidence (lengthsweep_hard's twins).
ITEM_FIELDS = ("form", "window_id")


def quarter_error_rates(ref_text: str, hyp_text: str, lang: str) -> tuple[float | None, float | None]:
    """Return `(onset_err_pct, tail_err_pct)` over the first and last 25% of reference tokens."""
    aligned, _n_ins = align_ref_tokens(ref_text or "", hyp_text or "", lang)
    n = len(aligned)
    if n < 4:
        return None, None
    q = max(1, n // 4)
    onset = 100.0 * sum(1 for _, ok in aligned[:q] if not ok) / q
    tail = 100.0 * sum(1 for _, ok in aligned[-q:] if not ok) / q
    return round(onset, 2), round(tail, 2)


def edit_runs(ref_text: str, hyp_text: str, lang: str) -> tuple[int, int] | None:
    """`(miss_run, ins_run)`: the longest run of consecutive reference words the transcript does not
    reproduce (deleted or substituted; an insertion does not break it) and the longest run of inserted
    words, on the WER pass's normalization (`utils.freq.align_ref_tokens`); None in `CHAR_LANGS`."""
    if lang in CHAR_LANGS:
        return None
    ref = prepare_tokens_fast(ref_text or "", lang)
    hyp = prepare_tokens_fast(hyp_text or "", lang)
    if not ref or not hyp:
        return len(ref), len(hyp)
    miss = best_miss = best_ins = 0
    for ch in process_words(" ".join(ref), " ".join(hyp)).alignments[0]:
        if ch.type == "equal":
            miss = 0
        elif ch.type == "insert":
            best_ins = max(best_ins, ch.hyp_end_idx - ch.hyp_start_idx)
        else:
            miss += ch.ref_end_idx - ch.ref_start_idx
            best_miss = max(best_miss, miss)
    return best_miss, best_ins


def _pct(rows: list[dict], key: str) -> str:
    """`<x>%` of the rows whose `key` holds, over the rows where it is not None; `na` without any."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return f"{100.0 * sum(map(bool, vals)) / len(vals):.2f}%" if vals else "na"


def voice_drift(wav_path: Path, embed_fn) -> float | None:
    """`1 - cos(first, last)` of the unit MECT centroids of the first and the last `EDGE_S` seconds, each embedded in
    `WIN_S` windows; None on clips shorter than 2 x `EDGE_S`, an unreadable wav or without an embedder."""
    if embed_fn is None or not wav_path.is_file():
        return None
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    try:
        info = sf.info(str(wav_path))
        if info.duration < 2 * EDGE_S:
            return None
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        w = np.ascontiguousarray(data.mean(axis=1))
        if sr != SR:
            g = math.gcd(SR, sr)
            w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    except Exception:
        return None
    edge, win = int(EDGE_S * SR), int(WIN_S * SR)

    def centroid(seg):
        c = torch.stack([embed_fn(torch.from_numpy(np.ascontiguousarray(seg[i:i + win])).unsqueeze(0)).flatten()
                         for i in range(0, edge - win + 1, win)]).mean(0)
        return c / c.norm()

    return round(1.0 - float(centroid(w[:edge]) @ centroid(w[-edge:])), 4)


def render_lengthsweep(rows: list[dict], n_expected: int) -> str:
    lines = [
        f"{r['uttid']} {r['wer_clip']:.2f} bucket={r['bucket_s']}s fail={int(r['fail'])} "
        f"onset={r['onset_err'] if r['onset_err'] is not None else 'na'} "
        f"tail={r['tail_err'] if r['tail_err'] is not None else 'na'} "
        f"drift={r['spk_drift'] if r['spk_drift'] is not None else 'na'} "
        f"intact={'na' if r['ok'] is None else int(r['ok'])} "
        f"voice={'na' if r['voice_held'] is None else int(r['voice_held'])}"
        for r in rows
    ]
    n = len(rows)
    mean_wer = sum(r["wer_clip"] for r in rows) / n if n else 100.0
    fail_rate = 100.0 * sum(1 for r in rows if r["fail"]) / n if n else 100.0
    lines += [
        f"avg {mean_wer:.4f}",
        f"#N_SCORED: {n}",
        f"#N_EXPECTED: {n_expected}",
        "#METRIC: lengthsweep_wer",
        f"#FAIL_PCT: {fail_rate:.2f}",
        f"#INTACT_PCT: {_pct(rows, 'ok').rstrip('%')}",
        f"#VOICE_HELD_PCT: {_pct(rows, 'voice_held').rstrip('%')}",
    ]
    by_b = collections.defaultdict(list)
    for r in rows:
        by_b[int(r["bucket_s"])].append(r)
    for b in sorted(by_b):
        br = by_b[b]
        bw = sum(r["wer_clip"] for r in br) / len(br)
        bf = 100.0 * sum(1 for r in br if r["fail"]) / len(br)
        ons = [r["onset_err"] for r in br if r["onset_err"] is not None]
        tls = [r["tail_err"] for r in br if r["tail_err"] is not None]
        drs = [r["spk_drift"] for r in br if r["spk_drift"] is not None]
        on_s = f"{np.mean(ons):.2f}" if ons else "na"
        tl_s = f"{np.mean(tls):.2f}" if tls else "na"
        dr_s = f"{np.mean(drs):.4f}" if drs else "na"
        lines.append(f"#BUCKET: {b}s wer={bw:.2f} fail={bf:.2f}% intact={_pct(br, 'ok')} "
                     f"voice={_pct(br, 'voice_held')} onset={on_s}% tail={tl_s}% drift={dr_s} n={len(br)}")
    by_f = collections.defaultdict(list)
    for r in rows:
        if r.get("form"):
            by_f[r["form"]].append(r)
    for form in sorted(by_f):
        fr = by_f[form]
        lines.append(f"#FORM: {form} wer={sum(r['wer_clip'] for r in fr) / len(fr):.2f} fail={_pct(fr, 'fail')} "
                     f"intact={_pct(fr, 'ok')} voice={_pct(fr, 'voice_held')} n={len(fr)}")
    return "\n".join(lines) + "\n"


def score_leaf(data_dir: Path, decode_dir: Path, *, embed_fn=None) -> tuple[list[dict], list[dict], int]:
    prov = json.loads((data_dir / "provenance.json").read_text(encoding="utf-8"))
    items = prov["items"]
    lang = prov.get("lang", "en")

    wer_raw = decode_dir / "wav_res_ref_text.wer.raw"
    wer_full = decode_dir / "wav_res_ref_text.wer"
    wer_map = parse_wer(str(wer_raw if wer_raw.is_file() else wer_full))

    gen_items = {}
    gp = decode_dir / "generation_report.json"
    if gp.is_file():
        try:
            gen_items = (json.loads(gp.read_text(encoding="utf-8")) or {}).get("items") or {}
        except Exception:
            gen_items = {}

    rows, evid = [], []
    for it in items:
        uid = it["uttid"]
        wd = wer_map.get(uid)
        if not wd or wd.get("wer") is None:
            continue
        ref = wd.get("ref_text") or it["text"]
        hyp = wd.get("hyp_text") or ""
        w_val = float(wd["wer"])
        wc = wer_clip(w_val)
        g = gen_items.get(uid) or {}
        empty = (not hyp.strip()) or hyp.startswith("<UNSCOREABLE:")
        fail = bool(empty or (w_val > 0.5) or g.get("runaway") or g.get("truncated_at_cap"))
        onset_err, tail_err = quarter_error_rates(ref, hyp, lang)
        drift = voice_drift(decode_dir / "wavs" / f"{uid}.wav", embed_fn)
        runs = edit_runs(ref, hyp, lang)
        rec = {
            "uttid": uid,
            "bucket_s": int(it["target_bucket_s"]),
            "expected_s": float(it["expected_s"]),
            "wer_clip": round(wc, 3),
            "wer": round(100.0 * w_val, 3),
            "fail": fail,
            "runaway": bool(g.get("runaway")),
            "onset_err": onset_err,
            "tail_err": tail_err,
            "spk_drift": drift,
            "voice_held": None if drift is None else drift <= VOICE_DRIFT_MAX,
            "miss_run": None if runs is None else runs[0],
            "ins_run": None if runs is None else runs[1],
            "ok": None if runs is None else bool(not fail and max(runs) < MAX_RUN),
            **{k: it[k] for k in ITEM_FIELDS if k in it},
        }
        rows.append(rec)
        evid.append(rec)
    return rows, evid, len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="data/lengthsweep_{clean,hard_clean}/<lang>")
    ap.add_argument("--decode", required=True, help="results/<sys>/<set>/<lang>")
    ap.add_argument("--no-drift", action="store_true", help="skip the MECT-B2 voice drift")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true", help="regrade a scored leaf")
    args = ap.parse_args()

    data_dir, decode_dir = Path(args.data), Path(args.decode)
    src = [p for p in (decode_dir / "wav_res_ref_text.wer.raw", decode_dir / "wav_res_ref_text.wer")
           if p.is_file()]
    if not src:
        print(f"[score_lengthsweep] {decode_dir}: no WER transcript yet (run the core WER pass "
              "first)", file=sys.stderr)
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

    rows, evid, n_exp = score_leaf(data_dir, decode_dir, embed_fn=embed_fn)
    write_text_atomic(str(decode_dir / JSONL_NAME),
                      "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in evid))
    write_text_atomic(str(txt), render_lengthsweep(rows, n_exp))
    avg = sum(r["wer_clip"] for r in rows) / len(rows) if rows else 100.0
    print(f"[score_lengthsweep] {decode_dir}: wer_clip={avg:.2f}% ({len(rows)}/{n_exp})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
