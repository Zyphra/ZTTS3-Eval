#!/usr/bin/env python3
"""Native-speech calibration of GOP-SF-PC: phone prior + per-phone score quantiles.

    .venv/bin/python scripts/prep/build_gop_calibration.py --lang en \\
        --out assets/gop/calibration_en.json --devices cuda:0,cuda:0,cuda:1

Corpus: FLEURS-R prompts (`data/clean/<lang>/prompt_wav.scp` + `prompt_text`).
Odd `uttid_N` calibrates; even N is held out. For every (lambda, norm, vocabulary)
configuration it stores, per canonical phone token, 101 quantiles of the raw
GOP-SF-SD score, a pooled set for rare tokens, the held-out false-flag rate at
p1, and `word_flag_k`: the smallest number of flagged tokens k such that at most
5% of held-out human words with n tokens reach k.
"""
import argparse
import collections
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
G = {}                       # per-worker state


def _init(dev_q, cache_dir, lang):
    dev = dev_q.get()
    from utils.pron import PronScorer
    G["scorer"] = PronScorer(None, dev, lang=lang)
    G["dev"] = dev
    G["cache"] = Path(cache_dir)


def _phase1(task):
    from utils.pron import load_audio_16k
    import numpy as _np
    uttid, wav, text = task
    s = G["scorer"]
    w = load_audio_16k(REPO / wav)
    z, lp = s.posteriors(w)
    _np.save(G["cache"] / f"{uttid}.npy", z.float().cpu().numpy())
    canon = s.canonical(text)
    p = lp.exp()[:, 4:].sum(0).cpu().numpy()          # sum_t y_t(k), k >= 4
    return {"uttid": uttid, "T": int(lp.shape[0]), "psum": p, "labels": canon.labels,
            "wild": canon.wild, "word_ranges": canon.word_ranges}


def _phase2(task):
    import torch
    from utils.ctc_gop import emissions, gop_sf_sd
    uttid, labels, wild, inv_ids, prior_vec = task
    s = G["scorer"]
    z = torch.from_numpy(np.load(G["cache"] / f"{uttid}.npy")).to(G["dev"]).double()
    lp = torch.log_softmax(z, dim=-1)
    out = {}
    for lam in LAMBDAS:
        E = emissions(lp, prior_vec if lam else None, lam)
        for restricted in (True, False):
            r = gop_sf_sd(E, labels, wild, competitors=inv_ids if restricted else None)
            ok = bool(np.isfinite(r.logp))
            for norm in (0, 1):
                key = f"lam{lam:.2f}_norm{norm}" + ("" if restricted else "_fullv")
                out[key] = (r.gop_sd_norm if norm else r.gop_sd).tolist() if ok else None
    return uttid, out


def _cdf(q, raw):
    return float(np.interp(raw, q, np.linspace(0.0, 1.0, 101)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--devices", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from utils import pron
    data = Path(args.data) if args.data else REPO / "data" / "clean" / args.lang
    scp = dict(l.rstrip("\n").split(None, 1) for l in open(data / "prompt_wav.scp", encoding="utf-8"))
    text = dict(l.rstrip("\n").split(None, 1) for l in open(data / "prompt_text", encoding="utf-8"))
    uttids = sorted(scp, key=lambda u: int(u.split("_")[-1]))
    if args.limit:
        uttids = uttids[:args.limit]
    calib_ids = [u for u in uttids if int(u.split("_")[-1]) % 2 == 1]
    held_ids = [u for u in uttids if int(u.split("_")[-1]) % 2 == 0]
    print(f"{len(calib_ids)} calibration / {len(held_ids)} held-out utterances", flush=True)

    cache = tempfile.mkdtemp(prefix="gopcal_", dir=str(REPO / "results" / "_gop_bench"))
    ctx = mp.get_context("spawn")
    devs = args.devices.split(",")
    q = ctx.Queue()
    for d in devs:
        q.put(d)
    with ctx.Pool(len(devs), _init, (q, cache, args.lang)) as pool:
        tasks = [(u, scp[u], text[u]) for u in uttids]
        p1 = {}
        for i, r in enumerate(pool.imap_unordered(_phase1, tasks, chunksize=4)):
            p1[r["uttid"]] = r
            if i % 200 == 0:
                print(f"  phase1 {i}/{len(tasks)}", flush=True)
        tok = pron.IpaTokenizer(pron.load_vocab())
        psum = np.zeros(len(tok.inv) - pron.N_SPECIAL)
        n_frames = 0
        for u in calib_ids:
            psum += p1[u]["psum"]
            n_frames += p1[u]["T"]
        pi = psum / psum.sum()
        prior_vec = np.zeros(len(tok.inv))
        prior_vec[pron.N_SPECIAL:] = pi
        prior = {tok.inv[k]: float(prior_vec[k]) for k in range(pron.N_SPECIAL, len(tok.inv))}
        inv_ids = sorted({k for k in range(pron.N_SPECIAL, len(tok.inv)) if prior_vec[k] >= pron.PRIOR_FLOOR})
        print(f"inventory: {len(inv_ids)} phones with prior >= {pron.PRIOR_FLOOR}", flush=True)

        tasks2 = []
        for u in uttids:
            r = p1[u]
            labels = r["labels"]
            if not labels or r["T"] < len(labels):
                continue
            ids = sorted(set(inv_ids) | set(labels))
            tasks2.append((u, labels, r["wild"], inv_ids, prior_vec))
        raw = {}
        for i, (u, out) in enumerate(pool.imap_unordered(_phase2, tasks2, chunksize=2)):
            raw[u] = out
            if i % 100 == 0:
                print(f"  phase2 {i}/{len(tasks2)}", flush=True)

    keys = [f"lam{l:.2f}_norm{n}{v}" for l in LAMBDAS for n in (0, 1) for v in ("", "_fullv")]
    grid = np.linspace(0, 100, 101)
    configs = {}
    for key in keys:
        by_tok = collections.defaultdict(list)
        for u in calib_ids:
            if u not in raw or raw[u][key] is None:
                continue
            for lab, v in zip(p1[u]["labels"], raw[u][key]):
                by_tok[tok.inv[lab]].append(v)
        allv = np.concatenate([np.asarray(v) for v in by_tok.values()])
        pooled = np.percentile(allv, grid).tolist()
        per_token = {t: {"n": len(v), "q": np.percentile(np.asarray(v), grid).tolist()}
                     for t, v in by_tok.items()}
        n_tok = n_flag = 0
        word_counts = collections.defaultdict(list)     # n tokens -> flagged counts
        for u in held_ids:
            if u not in raw or raw[u][key] is None:
                continue
            labs = p1[u]["labels"]
            flags = []
            for lab, v in zip(labs, raw[u][key]):
                t = tok.inv[lab]
                ent = per_token.get(t)
                qq = ent["q"] if ent and ent["n"] >= 50 else pooled
                flags.append(_cdf(qq, v) < 0.01)
            n_tok += len(flags)
            n_flag += sum(flags)
            for a, b in p1[u]["word_ranges"]:
                if b > a:
                    n = b - a
                    word_counts["12+" if n >= 12 else n].append(int(sum(flags[a:b])))
        wk = {}
        ns = [str(i) for i in range(1, 12)] + ["12+"]
        for n in ns:
            key_n = int(n) if n != "12+" else "12+"
            xs = word_counts.get(key_n, [])
            if len(xs) < 30:                              # borrow every longer bucket
                xs = [c for kk, v in word_counts.items()
                      for c in v if (kk == "12+" or kk >= (int(n) if n != "12+" else 12))]
            k = 1
            while xs and np.mean(np.asarray(xs) >= k) > 0.05:
                k += 1
            wk[n] = k
        configs[key] = {"per_token": per_token, "pooled": pooled,
                        "heldout_flag_rate": n_flag / max(n_tok, 1), "word_flag_k": wk}
        print(f"{key:22s} heldout_flag_rate={n_flag / max(n_tok, 1):.4f}  word_flag_k={wk}", flush=True)

    g2p = f"charsiu_g2p/{pron.G2P_CODE[args.lang]}"
    out = {"lang": args.lang, "recognizer": pron.RECOGNIZER_ID, "g2p": g2p,
           "corpus": f"data/clean/{args.lang} prompt_wav.scp (FLEURS-R)",
           "calib_uttids": calib_ids, "heldout_uttids": held_ids, "n_frames": n_frames,
           "prior": prior, "configs": configs,
           "created": datetime.datetime.now().strftime("%Y-%m-%d")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out) + "\n", encoding="utf-8")
    import shutil
    shutil.rmtree(cache, ignore_errors=True)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, "
          f"sha256 {hashlib.sha256(Path(args.out).read_bytes()).hexdigest()[:12]})")


if __name__ == "__main__":
    main()
