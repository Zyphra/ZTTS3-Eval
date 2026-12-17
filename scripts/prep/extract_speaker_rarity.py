#!/usr/bin/env python3
"""Extract prompt-speaker rarity & acoustic extremity for `data/in-the-wild/` prompts.

Computes three complementary rarity axes per `(lang, uttid)` in `data/in-the-wild/`:
  1. `train_rarity`: `1 - mean(top-50 cosine)` against a stratified sample of the training
     MECT-B2 embedding store (`--train-mect-dir`, default `TRAIN_MECT_DIR`; optional,
     skipped when absent).
  2. `knn_rarity`: `1 - mean(top-10 cosine)` against other prompts in the same language
     (excluding self and near-duplicate same-speaker clips with cosine > 0.90).
  3. `acoustic_ext`: robust within-language Euclidean z-score extremity of prompt
     `(log2(F0_median), F0_IQR_st, speaking_rate_char_s)`, F0 from the SwiftF0 tracks of
     `utils/pitch_track.py` (process pool, `--pitch-workers`).

Host path (env var, else the documented default):
  - `TRAIN_MECT_DIR` (`$ZTTS3_TRAIN_MECT_DIR`): MECT-B2 embeddings of the corpus_10pct training
    subsample (`part-*/shard_*.npy`), in-house; without it only `knn_q` and `ac_q` exist.

Writes a gzipped TSV to `scripts/results_doc/_cache/speaker_rarity.tsv.gz` (gitignored) plus
a `.meta.json` sidecar with corpus summary statistics; `scripts/results_doc/build_voice_rarity.py`
turns it into the explorer payload. Needs GPUs for the embeddings (`--gpus`; `cpu,cpu,…` embeds
on CPU, one process per entry). `--refresh-pitch` needs no embeddings: it recomputes only the
pitch columns of the existing TSV and the acoustic extremity built on them.

Usage:
    .venv/bin/python scripts/prep/extract_speaker_rarity.py --gpus 0,1,4,5
    .venv/bin/python scripts/prep/extract_speaker_rarity.py --refresh-pitch
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import gzip
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.atomic import write_json_atomic  # noqa: E402
from utils.benchmark import ITW_LANGS  # noqa: E402
from utils.per_uid import parse_scp, parse_text  # noqa: E402
from utils.pitch_track import tracks  # noqa: E402
from utils.runaway import text_units  # noqa: E402

DEFAULT_OUT = os.path.join(REPO, "scripts", "results_doc", "_cache", "speaker_rarity.tsv.gz")
TRAIN_MECT_DIR = (os.environ.get("ZTTS3_TRAIN_MECT_DIR")
                  or "")
SR = 16000


def _decode_audio(item: tuple[str, str, str]):
    """Thread-safe 16 kHz mono audio loader + duration/char_rate."""
    uid, wav_path, ptxt = item
    import soundfile as sf
    from scipy.signal import resample_poly

    full = wav_path if os.path.isabs(wav_path) else os.path.join(REPO, wav_path)
    try:
        data, sr = sf.read(full, dtype="float32", always_2d=True)
        w = np.ascontiguousarray(data.mean(axis=1))
        if sr != SR:
            g = math.gcd(SR, sr)
            w = resample_poly(w, SR // g, sr // g).astype(np.float32)
    except Exception:
        return uid, None, math.nan, math.nan

    dur_s = float(len(w)) / float(SR)
    nu = text_units(ptxt)
    char_rate = (nu / dur_s) if (dur_s > 0.3 and nu > 0) else math.nan
    return uid, w, dur_s, char_rate


def _pitch_stats(trk) -> tuple[float, float, float]:
    """F0 median (Hz), F0 IQR (semitones) and voiced fraction of one prompt's SwiftF0 track.

    NaN where the prompt is unreadable or has less than 0.5 s of speech after the VAD edge
    trim; the voiced fraction alone survives fewer than 5 voiced frames.
    """
    if trk is None:
        return math.nan, math.nan, math.nan
    voiced = trk.f0[np.isfinite(trk.f0)].astype(np.float64)
    vfrac = float(voiced.size) / float(trk.f0.size)
    if voiced.size < 5:
        return math.nan, math.nan, vfrac
    med = float(np.median(voiced))
    st = 12.0 * np.log2(voiced / med)
    return med, float(np.percentile(st, 75) - np.percentile(st, 25)), vfrac


def _gpu_worker(args: tuple[str, list[str], str, str]):
    gpu_id, langs, data_root, checkpoint = args
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    import torchaudio.compliance.kaldi as kaldi
    from huggingface_hub import hf_hub_download
    from utils import mect_embedder

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = "cuda" if (gpu_id != "cpu" and torch.cuda.is_available()) else "cpu"
    home = mect_embedder.antspeaker_home()
    if str(home) not in sys.path:
        sys.path.insert(0, str(home))
    import antspeaker.models  # noqa: F401
    from antspeaker.utils.registry import create_model

    ckpt_path = hf_hub_download(mect_embedder.HF_REPO, checkpoint,
                                revision=mect_embedder.HF_REVISION, local_files_only=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    feat = ckpt["config"]["feature"]
    n_mels = int(feat["num_mel_bins"])
    flen = float(feat["frame_length"])
    fshift = float(feat["frame_shift"])
    model = create_model(ckpt["config"]["model"])
    model.load_state_dict(ckpt["model"], strict=False)
    model.to(device).eval()
    del ckpt

    def _decode_fbank(item):
        uid, wav, dur_s, rate = _decode_audio(item)
        if wav is None or wav.size < 1600:
            return uid, None, dur_s, rate
        fb = kaldi.fbank(
            torch.from_numpy(wav).unsqueeze(0).float() * (1 << 15),
            num_mel_bins=n_mels, frame_length=flen, frame_shift=fshift,
            dither=0.0, energy_floor=0.0, window_type="hamming", sample_frequency=SR,
        ).T.contiguous()
        return uid, fb, dur_s, rate

    results = {}
    batch_size = 32 if device == "cuda" else 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for lang in langs:
            ldir = os.path.join(data_root, lang)
            scp = parse_scp(os.path.join(ldir, "prompt_wav.scp"))
            ptxt = parse_text(os.path.join(ldir, "prompt_text"))
            if not scp:
                continue
            items = [(u, scp[u], ptxt.get(u, "")) for u in sorted(scp)]
            uids, fbs, durs, rates = [], [], [], []
            for uid, fb, dur_s, rate in pool.map(_decode_fbank, items, chunksize=8):
                if fb is None or fb.shape[1] < 10:
                    continue
                uids.append(uid)
                fbs.append(fb)
                durs.append(dur_s)
                rates.append(rate)
            if not uids:
                continue
            # Sort by frame length so padding waste is tiny, then run batched inference
            order = sorted(range(len(fbs)), key=lambda i: fbs[i].shape[1])
            embs = [None] * len(fbs)
            with torch.no_grad():
                for s in range(0, len(order), batch_size):
                    idxs = order[s:s + batch_size]
                    ml = max(fbs[i].shape[1] for i in idxs)
                    batch = torch.zeros((len(idxs), n_mels, ml), dtype=torch.float32)
                    for j, i in enumerate(idxs):
                        batch[j, :, :fbs[i].shape[1]] = fbs[i]
                    out = model(batch.to(device)).float().cpu().numpy()
                    for j, i in enumerate(idxs):
                        embs[i] = out[j].reshape(-1)
            results[lang] = (
                uids,
                np.stack(embs, axis=0).astype(np.float32),
                np.asarray(durs, dtype=np.float32),
                np.asarray(rates, dtype=np.float32),
            )
            print(f"[rarity gpu={gpu_id}] {lang}: {len(uids)} prompts", flush=True)
    return results


def _sample_train_bank(train_dir: str, max_vectors: int) -> tuple[np.ndarray | None, dict]:
    shards = sorted(glob.glob(os.path.join(train_dir, "part-*", "shard_*.npy")))
    if not shards:
        return None, {"available": False}
    per_shard = max(1, max_vectors // len(shards))
    parts = []
    total_avail = 0
    for sp in shards:
        arr = np.load(sp, mmap_mode="r")
        n = arr.shape[0]
        total_avail += n
        if n <= per_shard:
            sub = np.array(arr, dtype=np.float32)
        else:
            idx = np.linspace(0, n - 1, per_shard, dtype=np.int64)
            sub = np.array(arr[idx], dtype=np.float32)
        norms = np.linalg.norm(sub, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-6
        sub = sub[valid] / norms[valid]
        parts.append(sub)
    bank = np.concatenate(parts, axis=0)
    return bank, {
        "available": True,
        "dir": train_dir,
        "n_shards": len(shards),
        "total_segments_in_store": int(total_avail),
        "n_sampled": int(bank.shape[0]),
        "dim": int(bank.shape[1]),
    }


def _train_rarity_gpu(embs: np.ndarray, bank: np.ndarray, k: int = 50, gpu_id: str = "0") -> np.ndarray:
    """Compute `1 - mean(top-k cosine)` for every row of L2-normed `embs` against `bank`."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    import torch

    device = "cuda" if (gpu_id != "cpu" and torch.cuda.is_available()) else "cpu"
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)  # the pitch pool's VAD load pinned it to one
    q_all = torch.from_numpy(embs).to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
    n_q = q_all.shape[0]
    out = np.empty(n_q, dtype=np.float32)

    # Chunk over queries and stream bank in large blocks so peak VRAM stays < 2 GB.
    q_chunk = 4096
    b_chunk = 100_000
    bank_chunks = [
        torch.from_numpy(bank[s:s + b_chunk]).to(device=device, dtype=q_all.dtype).T.contiguous()
        for s in range(0, bank.shape[0], b_chunk)
    ]
    with torch.no_grad():
        for qs in range(0, n_q, q_chunk):
            q = q_all[qs:qs + q_chunk]
            top_vals = None
            for bt in bank_chunks:
                sims = q @ bt  # (m, b_chunk)
                tk = torch.topk(sims, k=min(k, sims.shape[1]), dim=1).values
                if top_vals is None:
                    top_vals = tk
                else:
                    merged = torch.cat([top_vals, tk], dim=1)
                    top_vals = torch.topk(merged, k=k, dim=1).values
            out[qs:qs + q.shape[0]] = (1.0 - top_vals.float().mean(dim=1)).cpu().numpy()
    return out


def _within_lang_knn_rarity(embs: np.ndarray, k: int = 10, dup_cos: float = 0.90) -> np.ndarray:
    """`1 - mean(top-k cosine)` within one language, masking self and same-speaker dupes (>0.90)."""
    n = embs.shape[0]
    if n <= 1:
        return np.full(n, np.nan, dtype=np.float32)
    sim = embs @ embs.T  # (n, n)
    np.fill_diagonal(sim, -2.0)
    sim[sim > dup_cos] = -2.0
    kk = min(k, n - 1)
    part = np.partition(sim, n - kk, axis=1)[:, n - kk:]
    valid = part > -1.5
    cnt = np.maximum(valid.sum(axis=1), 1)
    mean_top = np.where(valid, part, 0.0).sum(axis=1) / cnt
    out = 1.0 - mean_top
    out[valid.sum(axis=1) == 0] = np.nan
    return out.astype(np.float32)


def _robust_z(x: np.ndarray) -> np.ndarray:
    valid = np.isfinite(x)
    out = np.full_like(x, np.nan, dtype=np.float64)
    if valid.sum() < 10:
        return out
    med = float(np.median(x[valid]))
    mad = float(np.median(np.abs(x[valid] - med)))
    scale = max(1.4826 * mad, float(np.std(x[valid])) * 0.25, 1e-6)
    out[valid] = (x[valid] - med) / scale
    return out


def _acoustic_extremity(feats: np.ndarray) -> np.ndarray:
    """Within-language robust z-score norm of (log2(f0_med), f0_iqr_st, char_rate)."""
    f0 = feats[:, 0].astype(np.float64)
    iqr = feats[:, 1].astype(np.float64)
    rate = feats[:, 4].astype(np.float64)
    z_f0 = _robust_z(np.where((f0 > 0) & np.isfinite(f0), np.log2(np.where(f0 > 0, f0, 1.0)), np.nan))
    z_iqr = _robust_z(iqr)
    z_rate = _robust_z(rate)
    Z = np.stack([z_f0, z_iqr, z_rate], axis=1)
    cnt = np.isfinite(Z).sum(axis=1)
    sq = np.where(np.isfinite(Z), Z * Z, 0.0).sum(axis=1)
    # RMS z-score across available features so missing F0 doesn't shrink extremity
    out = np.where(cnt >= 1, np.sqrt(sq / np.maximum(cnt, 1)), np.nan)
    return out.astype(np.float32)


def _quintiles(vals: np.ndarray) -> np.ndarray:
    """Assign 1..5 quintile labels (1 = lowest / most common, 5 = highest / rarest); 0 = NaN."""
    q = np.zeros(vals.shape[0], dtype=np.int32)
    valid = np.isfinite(vals)
    if valid.sum() < 10:
        return q
    v = vals[valid]
    edges = np.percentile(v, [20, 40, 60, 80])
    # searchsorted right -> 0..4, add 1 -> 1..5
    q[valid] = np.clip(np.searchsorted(edges, v, side="right") + 1, 1, 5)
    return q


def _fmt(v: float, nd: int = 5) -> str:
    return "" if not math.isfinite(float(v)) else f"{float(v):.{nd}f}"


def _prompt_pitch(data_root: Path, langs: list[str], workers: int) -> dict[str, tuple[float, float, float]]:
    """{"<lang>|<uid>": (F0 median, F0 IQR st, voiced fraction)} for every prompt of `langs`."""
    jobs = [(f"{l}|{u}", p if os.path.isabs(p) else os.path.join(REPO, p))
            for l in langs
            for u, p in sorted(parse_scp(os.path.join(data_root, l, "prompt_wav.scp")).items())]
    print(f"[rarity] extracting SwiftF0 pitch for {len(jobs):,} prompts ({workers} processes)...",
          flush=True)
    return {key: _pitch_stats(trk) for (key, _), trk in zip(jobs, tracks([p for _, p in jobs], workers))}


def _refresh_pitch(out_path: Path, data_root: Path, workers: int) -> dict:
    """Rewrite `f0_med_hz`, `f0_iqr_st`, `voiced_frac`, `acoustic_ext` and `ac_q` of the TSV at
    `out_path` from fresh pitch tracks; every other column keeps its written text."""
    with gzip.open(out_path, "rt", encoding="utf-8") as fh:
        header = fh.readline()
        rows = [line.rstrip("\n").split("\t") for line in fh]
    ix = {c: i for i, c in enumerate(header.rstrip("\n").split("\t"))}
    by_lang: dict[str, list[list[str]]] = {}
    for r in rows:
        by_lang.setdefault(r[ix["lang"]], []).append(r)
    t0 = time.time()
    pitch_map = _prompt_pitch(data_root, list(by_lang), workers)
    t_pitch = time.time() - t0

    def num(s: str) -> float:
        return float(s) if s else math.nan
    for l, rs in by_lang.items():
        feats = np.array([(*pitch_map[f"{l}|{r[ix['uid']]}"], num(r[ix["dur_s"]]), num(r[ix["char_rate"]]))
                          for r in rs], dtype=np.float32)
        ac = _acoustic_extremity(feats)
        aq = _quintiles(ac)
        for r, f, a, q in zip(rs, feats, ac, aq):
            r[ix["f0_med_hz"]], r[ix["f0_iqr_st"]], r[ix["voiced_frac"]] = (
                _fmt(f[0], 2), _fmt(f[1], 2), _fmt(f[2], 3))
            r[ix["acoustic_ext"]], r[ix["ac_q"]] = _fmt(a, 4), str(int(q))
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
        fh.write(header)
        fh.writelines("\t".join(r) + "\n" for r in rows)
    os.replace(tmp_path, out_path)
    return {"n_prompts": len(rows), "pitch_elapsed_s": round(t_pitch, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", default=os.path.join(REPO, "data", "in-the-wild"))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--train-mect-dir", default=TRAIN_MECT_DIR,
                    help="training MECT-B2 embedding store ($ZTTS3_TRAIN_MECT_DIR, default %(default)s)")
    ap.add_argument("--train-sample", type=int, default=500_000,
                    help="stratified training MECT-B2 vectors sampled across shards")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices, or 'cpu'")
    ap.add_argument("--langs", default="", help="optional space-separated subset of langs")
    ap.add_argument("--checkpoint", default="mect_b2_vb2.pt")
    ap.add_argument("--pitch-workers", type=int, default=min(64, os.cpu_count() or 1),
                    help="pitch-track worker processes (default %(default)s)")
    ap.add_argument("--refresh-pitch", action="store_true",
                    help="recompute only the pitch columns of the existing --out TSV (f0_med_hz, "
                         "f0_iqr_st, voiced_frac) and acoustic_ext / ac_q; no embeddings")
    args = ap.parse_args()

    t0 = time.time()
    data_root = Path(args.data_root)
    if args.refresh_pitch:
        out_path = Path(args.out)
        stats = _refresh_pitch(out_path, data_root, args.pitch_workers)
        meta_path = str(out_path) + ".meta.json"
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        meta["pitch_elapsed_s"] = stats["pitch_elapsed_s"]
        write_json_atomic(meta_path, meta)
        print(f"[rarity] refreshed the pitch columns of {stats['n_prompts']:,} prompts in {out_path} "
              f"({time.time() - t0:.1f}s; pitch {stats['pitch_elapsed_s']:.1f}s)")
        return 0
    if args.langs:
        langs = args.langs.split()
    else:
        avail = {p.parent.name for p in data_root.glob("*/prompt_wav.scp")}
        langs = [l for l in ITW_LANGS if l in avail] + sorted(avail - set(ITW_LANGS))

    # Pitch of every prompt first, while this process has not run torch: the pool forks
    pitch_map = _prompt_pitch(data_root, langs, args.pitch_workers)
    t_pitch = time.time() - t0
    print(f"[rarity] pitch done in {t_pitch:.1f}s", flush=True)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    buckets = [langs[i::len(gpus)] for i in range(len(gpus))]
    worker_args = [(g, b, str(data_root), args.checkpoint) for g, b in zip(gpus, buckets) if b]

    te0 = time.time()
    print(f"[rarity] extracting MECT-B2 embeddings for {len(langs)} langs on gpus={gpus}", flush=True)
    merged: dict[str, tuple[list[str], np.ndarray, np.ndarray, np.ndarray]] = {}
    if len(worker_args) == 1:
        merged.update(_gpu_worker(worker_args[0]))
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(worker_args), mp_context=ctx) as ex:
            for part in ex.map(_gpu_worker, worker_args):
                merged.update(part)

    t1 = time.time()
    ordered = [l for l in langs if l in merged]
    all_embs = []
    lang_slices = {}
    off = 0
    for l in ordered:
        uids, emb, _durs, _rates = merged[l]
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb_n = emb / np.maximum(norms, 1e-8)
        all_embs.append(emb_n)
        lang_slices[l] = (off, off + len(uids))
        off += len(uids)
    E_all = np.concatenate(all_embs, axis=0)
    print(f"[rarity] embedded {E_all.shape[0]:,} prompts across {len(ordered)} langs in {t1 - te0:.1f}s", flush=True)

    bank, bank_meta = _sample_train_bank(args.train_mect_dir, args.train_sample)
    if bank is not None:
        print(f"[rarity] scoring training rarity vs {bank.shape[0]:,} corpus_10pct MECT-B2 vectors...", flush=True)
        train_r_all = _train_rarity_gpu(E_all, bank, k=50, gpu_id=gpus[0])
    else:
        print("[rarity] no training MECT-B2 store found — train_rarity will be empty", flush=True)
        train_r_all = np.full(E_all.shape[0], np.nan, dtype=np.float32)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    header = (
        "lang\tuid\ttrain_rarity\tknn_rarity\tacoustic_ext\t"
        "f0_med_hz\tf0_iqr_st\tvoiced_frac\tdur_s\tchar_rate\t"
        "train_q\tknn_q\tac_q\n"
    )
    n_rows = 0
    per_lang_stats = {}

    with gzip.open(tmp_path, "wt", encoding="utf-8") as fh:
        fh.write(header)
        for l in ordered:
            uids, _emb, durs, rates = merged[l]
            feats = np.empty((len(uids), 5), dtype=np.float32)
            for i, u in enumerate(uids):
                f0_med, f0_iqr, vfrac = pitch_map[f"{l}|{u}"]
                feats[i] = (f0_med, f0_iqr, vfrac, durs[i], rates[i])
            s, e = lang_slices[l]
            e_lang = E_all[s:e]
            tr = train_r_all[s:e]
            kr = _within_lang_knn_rarity(e_lang, k=10, dup_cos=0.90)
            ac = _acoustic_extremity(feats)
            tq = _quintiles(tr)
            kq = _quintiles(kr)
            aq = _quintiles(ac)
            for i, uid in enumerate(uids):
                fh.write(
                    f"{l}\t{uid}\t{_fmt(tr[i])}\t{_fmt(kr[i])}\t{_fmt(ac[i], 4)}\t"
                    f"{_fmt(feats[i, 0], 2)}\t{_fmt(feats[i, 1], 2)}\t{_fmt(feats[i, 2], 3)}\t"
                    f"{_fmt(feats[i, 3], 3)}\t{_fmt(feats[i, 4], 2)}\t"
                    f"{int(tq[i])}\t{int(kq[i])}\t{int(aq[i])}\n"
                )
                n_rows += 1
            per_lang_stats[l] = {
                "n": len(uids),
                "train_rarity_med": round(float(np.nanmedian(tr)), 4) if np.isfinite(tr).any() else None,
                "knn_rarity_med": round(float(np.nanmedian(kr)), 4) if np.isfinite(kr).any() else None,
            }
    os.replace(tmp_path, out_path)

    meta = {
        "n_langs": len(ordered),
        "n_prompts": n_rows,
        "checkpoint": args.checkpoint,
        "train_bank": bank_meta,
        "pitch_elapsed_s": round(t_pitch, 1),
        "elapsed_s": round(time.time() - t0, 1),
        "langs": per_lang_stats,
    }
    write_json_atomic(str(out_path) + ".meta.json", meta)
    print(f"[rarity] wrote {out_path} ({n_rows:,} rows, {out_path.stat().st_size / 1024:.0f} KB) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
