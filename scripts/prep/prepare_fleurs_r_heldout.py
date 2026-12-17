"""data/clean_heldout/<lang>: the clean set's held-out human baseline (every FLEURS-R dev+test recording).

The clean-set GT clips are the prompts, sampled from train+test, and some recognisers have
seen FLEURS train recordings (cohere2_memorisation_split.py). This writes, per language, every
dev/test recording that passes the same filters as a clean prompt (prepare_fleurs_r.parse_tsv,
3-20 s), resampled the same way (prepare_fleurs_r.load_wav):

    data/clean_heldout/<lang>/waveform/<split>_<id>.wav   16 kHz mono PCM16 (git-ignored)
    data/clean_heldout/<lang>/target_wav.scp              <uid> <wav>
    data/clean_heldout/<lang>/text                        <uid> <raw transcription>
    data/clean_heldout/<lang>/split                       <uid> <split> <FLEURS file name>

Why: the published clean GT is the prompt clips, sampled from train+test, and some
recognisers have memorised FLEURS train recordings (fluid en; Cohere de/el/ja, measured
2026-12-13 by scripts/analysis/cohere2_memorisation_split.py). The clean-set WER baseline
(results/gt_clean_heldout, scored by `run_gt.sh --task clean_heldout`) uses these instead;
results/gt_clean (the prompts) stays the baseline of every other metric.

Needs the Hub (login node).

    .venv/bin/python scripts/prep/prepare_fleurs_r_heldout.py [--langs en nl]
"""
import argparse
import importlib.util
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("pf", REPO / "scripts/prep/prepare_fleurs_r.py")
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(REPO / "data/clean_heldout"))
ap.add_argument("--langs", nargs="*")
ap.add_argument("--min-dur", type=float, default=3.0)
ap.add_argument("--max-dur", type=float, default=20.0)
ap.add_argument("--jobs", type=int, default=6)
args = ap.parse_args()
langs = args.langs or sorted(d.name for d in (REPO / "data/clean").iterdir() if d.is_dir())


def build(lang):
    d = Path(args.out) / lang
    if (d / "text").is_file():
        return f"{lang}: exists"
    wd = d / "waveform"
    wd.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("dev", "test"):
        recs, audio_dir, tmp = pf.fetch_split(pf.FLEURS_R_CONFIG[lang], split, None, need_audio=True)
        try:
            for r in recs:
                if not args.min_dur <= r["num_samples"] / pf.SR <= args.max_dur:
                    continue
                src = os.path.join(audio_dir, r["file_name"])
                if not os.path.exists(src):
                    continue
                uid = f"{split}_{Path(r['file_name']).stem}"
                sf.write(wd / f"{uid}.wav", pf.load_wav(src), pf.SR, subtype="PCM_16")
                rows.append((uid, split, r["file_name"], r["text"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    rel = os.path.relpath(wd, REPO)
    with open(d / "target_wav.scp", "w", encoding="utf-8") as f:
        f.writelines(f"{uid} {rel}/{uid}.wav\n" for uid, _, _, _ in rows)
    with open(d / "split", "w", encoding="utf-8") as f:
        f.writelines(f"{uid} {split} {fn}\n" for uid, split, fn, _ in rows)
    with open(d / ".text.tmp", "w", encoding="utf-8") as f:  # written last: marks the language done
        f.writelines(f"{uid} {text}\n" for uid, _, _, text in rows)
    os.replace(d / ".text.tmp", d / "text")
    return f"{lang}: {len(rows)} clips"


with ThreadPoolExecutor(args.jobs) as ex:
    for msg in ex.map(build, langs):
        print(msg, flush=True)
