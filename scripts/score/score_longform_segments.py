#!/usr/bin/env python3
"""Speaker similarity and SOTA-MOS for multi-minute items, scored per segment.

The utterance-level scorers (scripts/score/eval_speaker_similarity.py, utils/
score_sota_mos.py) are built for clips of seconds. Fed a 5-minute oration whole,
the previous speaker embedder asked for 16-22 GB per file and the MOS model sees far longer input than it
was trained on, and neither
number would mean what it means on a sentence. So a long item is cut at the
SAME boundaries the chunked WER scorer used (scripts/score/score_longform_wer.py writes
them to wav_res_ref_text.segments.jsonl: 15-28 s pieces cut at silences), each
segment goes through the unchanged scorers, and the item's score is the mean of
its segments. The outputs are the standard files every reader already uses:

    spk_simi_scores.txt            vs the prompt the model heard   (as-heard)
    spk_simi_scores.cleanref.txt   vs the clean original           (degraded refs)
    sota_mos_scores.txt / sota_mos_mean.txt / sota_mos_ci.txt

plus the per-segment rows beside them (`*.segments.txt`), which keep the
within-item trajectory (does the voice drift across five minutes?). Segment
audio is written to a scratch dir and removed afterwards.

    python scripts/score/score_longform_segments.py --data data/oration_clean/en \\
        --decode results/zonos2_accurate/oration_clean/en
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.mect_embedder import read_embedder_id  # noqa: E402
from utils.benchmark import BENCHMARK_VERSION, SOTA_MOS_STAMP  # noqa: E402
from utils.per_uid import CI_BOOT as BOOT, CI_SEED as SEED  # noqa: E402


def read_scp(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            k, _, v = line.strip().partition(" ")
            if k:
                out[k] = v.strip()
    return out


def load_segments(decode):
    path = os.path.join(decode, "wav_res_ref_text.segments.jsonl")
    if not os.path.isfile(path):
        sys.exit(f"[seg] {path} missing: run scripts/score/score_longform_wer.py on this leaf first "
                 "(its silence cuts are the segments scored here)")
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def cut(items, decode, seg_dir):
    """Write every segment of every item; return [(seg_id, uttid, path)]."""
    os.makedirs(seg_dir, exist_ok=True)
    out = []
    for it in items:
        wav = it["wav"] if os.path.isabs(it["wav"]) else os.path.join(REPO, it["wav"])
        if not os.path.isfile(wav):
            continue
        x, sr = sf.read(wav, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        for seg in it.get("segments", []):
            a, b = int(round(seg["start_s"] * sr)), int(round(seg["end_s"] * sr))
            if b - a < int(0.5 * sr):          # nothing an embedder can use
                continue
            sid = f"{it['uttid']}__s{int(seg['k']):03d}"
            p = os.path.join(seg_dir, sid + ".wav")
            sf.write(p, x[a:b], sr, subtype="PCM_16")
            out.append((sid, it["uttid"], p))
    return out


def write_scp(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(f"{k} {v}\n" for k, v in rows)


def run(cmd, device):
    env = dict(os.environ)
    print("[seg] " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO, env=env).returncode


def per_segment(path, col):
    """{seg_id: value} from a scorer's per-row lines (footers skipped)."""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith(("#", "avg", "N_", "CI95")):
                continue
            p = line.split()
            try:
                out[p[0]] = float(p[col])
            except (IndexError, ValueError):
                continue
    return out


def by_item(seg_vals, segs):
    item = {}
    for sid, uttid, _ in segs:
        if sid in seg_vals:
            item.setdefault(uttid, []).append(seg_vals[sid])
    return {u: float(np.mean(v)) for u, v in item.items()}


def write_spk(path, item_vals, expected, seg_src):
    order = sorted(item_vals)
    with open(path, "w", encoding="utf-8") as f:
        for u in order:
            f.write(f"{u} 0.00 {item_vals[u]:.2f}\n")
        mean = float(np.mean([item_vals[u] for u in order])) if order else 0.0
        f.write(f"avg 0.00 {mean:.2f}\n")
        f.write(f"#N_SCORED: {len(order)}\n#N_EXPECTED: {expected}\n")
        f.write("#AGGREGATION: mean over segments (score_longform_segments.py)\n")
        f.write(f"#BENCHMARK_VERSION: {BENCHMARK_VERSION}\n")
        emb = read_embedder_id(seg_src)   # the segment scorer's provenance tag
        if emb:
            f.write(f"#EMBEDDER: {emb}\n")
    shutil.copyfile(seg_src, path.replace(".txt", ".segments.txt"))
    return mean


def write_mos(decode, item_vals, item_wav, expected, seg_src):
    order = sorted(item_vals)
    v = np.array([item_vals[u] for u in order])
    with open(os.path.join(decode, "sota_mos_scores.txt"), "w", encoding="utf-8") as f:
        for u in order:
            f.write(f"{u}\t{item_wav[u]}\t{item_vals[u]:.4f}\n")
    with open(os.path.join(decode, "sota_mos_mean.txt"), "w") as f:
        f.write(f"{v.mean():.4f}\n")
    rng = np.random.default_rng(SEED)
    boots = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    with open(os.path.join(decode, "sota_mos_ci.txt"), "w") as f:
        f.write(f"CI95 {lo:.4f} {hi:.4f} n {len(v)} boot {BOOT} seed {SEED}\n")
        f.write(f"N_SCORED: {len(v)}\nN_EXPECTED: {expected}\n")
        f.write(f"BENCHMARK_VERSION: {BENCHMARK_VERSION}\nSOTA_MOS: {SOTA_MOS_STAMP}\n")
    shutil.copyfile(seg_src, os.path.join(decode, "sota_mos_scores.segments.txt"))
    return float(v.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="data/<set>/<lang>")
    ap.add_argument("--decode", required=True, help="results/<sys>/<set>/<lang>")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep-segments", action="store_true", help="keep the cut segment wavs")
    a = ap.parse_args()
    py = sys.executable
    items = load_segments(a.decode)
    expected = len(items)
    seg_dir = os.path.join(a.decode, "_seg")
    segs = cut(items, a.decode, seg_dir)
    if not segs:
        sys.exit("[seg] no segments to score")
    item_wav = {it["uttid"]: it["wav"] for it in items}
    print(f"[seg] {len(segs)} segments from {expected} items", flush=True)

    prompts = read_scp(os.path.join(a.data, "prompt_wav.scp"))
    write_scp(os.path.join(seg_dir, "wav.scp"), [(s, p) for s, _, p in segs])
    write_scp(os.path.join(seg_dir, "prompt_wav.scp"), [(s, prompts[u]) for s, u, _ in segs])
    rc = 0

    # As-heard similarity: each segment against the prompt the model was given.
    log = os.path.join(seg_dir, "spk_simi_scores.txt")
    rc |= run([py, "scripts/score/eval_speaker_similarity.py", "--prompt-wavs",
               os.path.join(seg_dir, "prompt_wav.scp"), "--hyp-wavs",
               os.path.join(seg_dir, "wav.scp"), "--log-file", log, "--device", a.device], a.device)
    vals = by_item(per_segment(log, 2), segs)
    m = write_spk(os.path.join(a.decode, "spk_simi_scores.txt"), vals, expected, log)
    print(f"[seg] speaker similarity (as-heard): {m:.2f} over {len(vals)}/{expected} items", flush=True)

    # Against the clean original, for degraded-prompt sets.
    ref_scp = os.path.join(a.data, "ref_wav.scp")
    if os.path.isfile(ref_scp):
        refs = read_scp(ref_scp)
        write_scp(os.path.join(seg_dir, "ref_wav.scp"), [(s, refs[u]) for s, u, _ in segs])
        log = os.path.join(seg_dir, "spk_simi_scores.cleanref.txt")
        rc |= run([py, "scripts/score/eval_speaker_similarity.py", "--prompt-wavs",
                   os.path.join(seg_dir, "ref_wav.scp"), "--hyp-wavs",
                   os.path.join(seg_dir, "wav.scp"), "--log-file", log, "--device", a.device], a.device)
        vals = by_item(per_segment(log, 2), segs)
        m = write_spk(os.path.join(a.decode, "spk_simi_scores.cleanref.txt"), vals, expected, log)
        print(f"[seg] speaker similarity (clean-ref): {m:.2f} over {len(vals)}/{expected} items", flush=True)

    # SOTA-MOS per segment, mean per item.
    out = os.path.join(seg_dir, "sota_mos_scores.txt")
    rc |= run([py, "scripts/score/score_sota_mos.py", "--wav-scp", os.path.join(seg_dir, "wav.scp"),
               "--out", out, "--mean-out", os.path.join(seg_dir, "sota_mos_mean.txt"),
               "--device", a.device], a.device)
    vals = by_item(per_segment(out, 2), segs)
    if vals:
        m = write_mos(a.decode, vals, item_wav, expected, out)
        print(f"[seg] SOTA-MOS: {m:.4f} over {len(vals)}/{expected} items", flush=True)
    else:
        print("[seg] SOTA-MOS scored no segments", flush=True)
        rc |= 1

    if not a.keep_segments:
        for _, _, p in segs:
            os.remove(p)
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
