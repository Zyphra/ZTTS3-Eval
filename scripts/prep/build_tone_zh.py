#!/usr/bin/env python3
"""Build and validate the Mandarin tone instrument of `homograph` zh (utils/tone_zh.py).

The instrument reads the tone of an aligned syllable from pitch alone. It is trained on syllables
whose tone the text settles without a model: characters with a single dictionary reading, in human
speech, where no tone sandhi applies. A heteronym never enters its training.

    T=results/_gop_bench/tone_zh
    ~/.venvs/kokoro/bin/python scripts/prep/build_tone_zh.py labels          # CPU (pypinyin)
    ~/.venvs/kokoro/bin/python scripts/prep/build_tone_zh.py context         # CPU -> assets/gop/tone_context_zh.json
    .venv/bin/python scripts/prep/build_tone_zh.py align --shard 0/2         # one GPU per shard
    .venv/bin/python scripts/prep/build_tone_zh.py feats --workers 16        # CPU (SwiftF0)
    .venv/bin/python scripts/prep/build_tone_zh.py train                     # minutes -> assets/gop/tone_zh.npz
    .venv/bin/python scripts/prep/build_tone_zh.py validate                  # CPU -> assets/gop/bench_tone_zh.json
    .venv/bin/python scripts/prep/build_tone_zh.py control                   # one GPU -> bench_tone_control_zh.json

TONE_RULE below was written before `validate` or `control` produced a number (2026-12-12).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT = REPO / "results" / "_gop_bench" / "tone_zh"
SCAN = REPO / "results" / "_gop_bench" / "exc_zh" / "scan_merged.jsonl"
SELECTED = REPO / "results" / "_gop_bench" / "exc_zh" / "selected.jsonl"
SET = REPO / "data" / "homograph_clean" / "zh"
CONTROL = REPO / "results" / "_gop_bench" / "hom_control" / "zh" / "manifest.jsonl"
CONTROL_EXC = REPO / "results" / "_gop_bench" / "exc_ctx" / "zh" / "preds.json"
#: Control voices that do not speak Standard Mandarin tones (found on the control, 2026-12-12; the pooled
#: control numbers still include them, `tone_standard_voices` leaves them out).
DIALECT_VOICES = {
    "zf_xiaoni": "Xi'an (Shaanxi) tone values: a forced tone 1 comes out low (heard as 3), tone 3 high falling "
                 "(heard as 4), tone 4 high level (heard as 1), tone 2 rising (heard as 2); see "
                 "`heard_tone_by_voice`"}
ASSETS = REPO / "assets" / "gop"
MODEL = ASSETS / "tone_zh.npz"
CONTEXT = ASSETS / "tone_context_zh.json"

NEUTRAL_CHARS = "的了们么着呢吗"
N_SPLIT = {"train": 20000, "dev": 3000, "test": 5000}
MIN_PEAK = 0.5            # a syllable is used when each of its phones peaks at this posterior or more
TONE_RULE = {
    "written": "2026-12-12, before any validation number",
    "task": "forced choice between a syllable's true tone and a foil tone, per tone pair, half of the "
            "syllables of each tone, at most 2 per speaker; pooled with the pair mix of the set's "
            "tone-only pairs",
    "read_speech": "FLEURS-R zh prompts (data/clean/zh): 2.5th percentile of the pooled accuracy, "
                   "bootstrap over utterances, >= 0.85",
    "in_the_wild": "held-out Emilia batches and VoxBlink2: 2.5th percentile, bootstrap over speakers, >= 0.80",
    "structural_na": "share of labelled FLEURS-R syllables with no pitch window <= 0.03",
    "per_pair": "a tone pair is graded only if its own FLEURS-R 2.5th percentile is >= 0.80",
    "control": "reported, nothing tuned on it: on the control's test characters (sorted, odd index) the "
               "catch rate of a forced wrong tone minus live EXC's, paired bootstrap over characters, "
               "2.5th percentile > 0",
    "read_bar": 0.85, "wild_bar": 0.80, "na_bar": 0.03, "pair_bar": 0.80,
}
N_BOOT = 2000


def _han(c: str) -> bool:
    return "㐀" <= c <= "鿿"


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


# ----------------------------------------------------------------------------- labels (Kokoro venv)
def _tones(text):
    """Per character of `text`: (lexical tone, tone after pypinyin's sandhi) or (None, None)."""
    from pypinyin import Style, lazy_pinyin

    kw = dict(style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: list(s))
    lex = lazy_pinyin(text, **kw)
    sur = lazy_pinyin(text, tone_sandhi=True, **kw)
    if len(lex) != len(text) or len(sur) != len(text):
        return None
    d = lambda p, c: int(p[-1]) if _han(c) and p[-1:].isdigit() else None
    return [(d(a, c), d(b, c)) for a, b, c in zip(lex, sur, text)]


_MONO = {}


def _monophonic(c: str) -> bool:
    if c not in _MONO:
        from pypinyin import Style, pinyin

        _MONO[c] = len(set(pinyin(c, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True)[0])) == 1
    return _MONO[c]


def syllable_labels(text, avoid=()):
    """`[[char index, tone]]` of the syllables whose tone the text settles: a character with one
    dictionary reading, tone 1-4, no sandhi on it (lexical tone == pypinyin's surface tone), not 一 or
    不; or one of NEUTRAL_CHARS read with the neutral tone (5). `avoid`: character indices left out."""
    tones = _tones(text)
    if tones is None:
        return []
    out = []
    for i, (c, (lex, sur)) in enumerate(zip(text, tones)):
        if lex is None or i in avoid:
            continue
        if c in NEUTRAL_CHARS:
            if lex == 5:
                out.append([i, 5])
        elif lex in (1, 2, 3, 4) and lex == sur and c not in "一不" and _monophonic(c):
            out.append([i, lex])
    return out


def cmd_labels(args):
    OUT.mkdir(parents=True, exist_ok=True)
    ex_speakers = {r["speaker"] for r in _jsonl(SELECTED)}
    seen, pools = set(), collections.defaultdict(dict)
    for r in _jsonl(SCAN):
        if r["key"] in seen or r["speaker"] in ex_speakers:
            continue
        seen.add(r["key"])
        if r["corpus"] == "emilia":
            split = {0: "test", 1: "dev"}.get(int(r["key"].split("_")[1][1:]) % 5, "train")
        else:
            split = "test"
        cur = pools[split].get(r["speaker"])
        if cur is None or _h(r["key"]) < _h(cur["key"]):          # one utterance per speaker
            pools[split][r["speaker"]] = r
    rows = []
    for split, by_spk in pools.items():
        picked = sorted(by_spk.values(), key=lambda r: _h(r["key"]))[:N_SPLIT[split]]
        for r in picked:
            a, b = r.get("span") or (0, 0)
            labels = syllable_labels(r["text"], avoid=set(range(a - 1, b + 1)))
            if labels:
                rows.append({"key": r["key"], "corpus": r["corpus"], "speaker": r["speaker"], "split": split,
                             "text": r["text"], "start": r.get("start"), "end": r.get("end"),
                             "audio": r["audio"], "labels": labels})
    scp = dict(ln.rstrip("\n").split(None, 1) for ln in open(REPO / "data/clean/zh/prompt_wav.scp", encoding="utf-8"))
    txt = dict(ln.rstrip("\n").split(None, 1) for ln in open(REPO / "data/clean/zh/prompt_text", encoding="utf-8")
               if len(ln.split(None, 1)) == 2)
    for uid in sorted(scp):
        if uid in txt and (labels := syllable_labels(txt[uid])):
            p = scp[uid] if os.path.isabs(scp[uid]) else str(REPO / scp[uid])
            rows.append({"key": f"fleurs:{uid}", "corpus": "fleurs", "speaker": f"fleurs:{uid}", "split": "read",
                         "text": txt[uid], "audio": {"path": p}, "labels": labels})
    with open(OUT / "labels.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    by = collections.Counter(r["split"] for r in rows)
    tone = collections.Counter(t for r in rows for _, t in r["labels"])
    print(f"[labels] {len(rows)} utterances {dict(by)}; {sum(tone.values())} syllables by tone "
          f"{dict(sorted(tone.items()))} -> {OUT / 'labels.jsonl'}")


# ----------------------------------------------------------------------------- context (Kokoro venv)
def cmd_context(args):
    """The admissible surface tones of each candidate reading of every item of the set: its tone, or
    [2, 3] for a third tone directly before a third-tone syllable (sandhi may or may not apply)."""
    import datetime

    items = json.loads((SET / "provenance.json").read_text(encoding="utf-8"))["items"]
    out = {}
    for it in items:
        tones = _tones(it["text"])
        e = it["span"][1]
        nxt = tones[e][0] if tones and e < len(it["text"]) and _han(it["text"][e]) else None
        out[it["uttid"]] = {
            "text_sha": _h(it["text"])[:12], "next_tone": nxt,
            "surfaces": {s["wordid"]: ([2, 3] if s["tone"] == 3 and nxt == 3 else [s["tone"]])
                         for s in it["senses"]}}
    from utils.atomic import write_json_atomic

    write_json_atomic(str(CONTEXT), {
        "date": datetime.date.today().isoformat(), "builder": "scripts/prep/build_tone_zh.py context",
        "set": "data/homograph_clean/zh", "rule": "a reading's surface tones: its lexical tone; [2, 3] for a "
        "third tone directly before a third-tone syllable (the next character's context reading by pypinyin)",
        "items": out}, ensure_ascii=False)
    n34 = sum(1 for d in out.values() if any(len(t) > 1 for t in d["surfaces"].values()))
    print(f"[context] {len(out)} items, {n34} with a third tone before a third tone -> {CONTEXT}")


# ----------------------------------------------------------------------------- align (.venv, GPU)
def _load_audio(r):
    from scripts.prep.mine_pron_exemplars import load_exemplar_audio
    from utils.pron import load_audio_16k

    if r["corpus"] == "fleurs" or r["corpus"] == "control":
        return load_audio_16k(r["audio"]["path"])
    return load_exemplar_audio(r)


def align_clip(scorer, wav, text, span=None, span_ipa=None):
    """(sylls, peaks, canon): `utils.tone_zh.syllable_spans` of the clip, each word's lowest phone
    peak posterior (None without labels), and the canonical; (None, None, canon) when infeasible."""
    import numpy as np

    from utils.ctc_gop import ctc_viterbi_spans
    from utils.tone_zh import syllable_spans

    _z, lp = scorer.posteriors(wav)
    canon = scorer.canonical(text, span, span_ipa)
    if not canon.labels:
        return None, None, canon
    spans = ctc_viterbi_spans(lp, canon.labels, canon.wild)
    if spans[0][0] < 0:
        return None, None, canon
    T, dur = lp.shape[0], len(wav) / 16000.0
    p = np.exp(lp.detach().cpu().numpy())
    peaks = []
    for a, b in canon.word_ranges:
        peaks.append(None if b <= a else round(float(min(p[spans[k][0]:spans[k][1] + 1, canon.labels[k]].max()
                                                          for k in range(a, b))), 3))
    return syllable_spans(spans, canon, T, dur), peaks, canon


def cmd_align(args):
    from utils.pron import PronScorer

    k, n = (int(x) for x in args.shard.split("/"))
    rows = [r for i, r in enumerate(_jsonl(OUT / "labels.jsonl")) if i % n == k]
    out = OUT / f"align.{k}of{n}.jsonl"
    done = {r["key"] for r in _jsonl(out)} if out.exists() else set()
    scorer = PronScorer(config_path=str(ASSETS / "config_zh.json"), device=args.device, lang="zh")
    with open(out, "a", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            if r["key"] in done:
                continue
            try:
                wav = _load_audio(r)
                sylls, peaks, canon = align_clip(scorer, wav, r["text"])
            except Exception as e:                       # an unreadable clip is recorded, not hidden
                fh.write(json.dumps({"key": r["key"], "error": repr(e)[:200]}) + "\n")
                continue
            if sylls is None:
                fh.write(json.dumps({"key": r["key"], "error": "infeasible"}) + "\n")
                continue
            fh.write(json.dumps({"key": r["key"], "dur": round(len(wav) / 16000.0, 3),
                                 "starts": [w[1] for w in canon.words],
                                 "sylls": [None if s is None else [round(s[0], 3), round(s[1], 3)] for s in sylls],
                                 "peaks": peaks}) + "\n")
            if i % 500 == 0:
                fh.flush()
                print(f"[align] shard {k}/{n}: {i}/{len(rows)}", flush=True)
    print(f"[align] shard {k}/{n} done -> {out}", flush=True)


# ----------------------------------------------------------------------------- feats (.venv, CPU)
def _feats_one(job):
    import numpy as np

    from utils.pitch_track import track
    from utils.tone_zh import features, semitones

    r, al = job
    out, why = [], collections.Counter()
    try:
        wav = _load_audio(r)
        wav = wav.numpy() if hasattr(wav, "numpy") else np.asarray(wav)
        tr = track(wav.astype(np.float32), trim=False)
    except Exception:
        tr = None
    sm = semitones(tr) if tr is not None else None
    if sm is None:
        why["no_pitch"] += len(r["labels"])
        return r["key"], out, why
    tri = (sm[0], np.asarray(tr.conf, dtype=np.float64), np.asarray(tr.db, dtype=np.float64))
    word_of = {s: i for i, s in enumerate(al["starts"])}
    sylls = [None if s is None else tuple(s) for s in al["sylls"]]
    rng = np.random.default_rng(int(_h(r["key"])[:8], 16))
    for ci, tone in r["labels"]:
        wi = word_of.get(ci)
        if wi is None or sylls[wi] is None:
            why["no_span"] += 1
            continue
        # training and model selection use well-recognised syllables only; the test splits keep every
        # syllable, as grading does (the grader has no such filter), and record which were low
        low = (al["peaks"][wi] or 0.0) < MIN_PEAK
        if low and r["split"] in ("train", "dev"):
            why["low_posterior"] += 1
            continue
        x, s = features(tri, sm[1], sylls, wi)
        if x is None:
            why[s] += 1
            continue
        final = wi + 1 >= len(sylls) or sylls[wi + 1] is None or sylls[wi + 1][0] - sylls[wi][1] > 0.15
        out.append((x, s, tone, 0, int(final), int(low)))
        if r["split"] == "train":                       # one copy with the edges moved by up to 50 ms
            xj, sj = features(tri, sm[1], sylls, wi, shift=tuple(rng.uniform(-0.05, 0.05, size=2)))
            if xj is not None:
                out.append((xj, sj, tone, 1, int(final), int(low)))
    return r["key"], out, why


def cmd_feats(args):
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    align = {}
    for p in sorted(OUT.glob("align.*.jsonl")):
        for a in _jsonl(p):
            if "error" not in a:
                align[a["key"]] = a
    rows = [r for r in _jsonl(OUT / "labels.jsonl") if r["key"] in align]
    print(f"[feats] {len(rows)} aligned utterances", flush=True)
    X, S, Y, meta, why = [], [], [], [], collections.Counter()
    utt = {r["key"]: i for i, r in enumerate(rows)}
    with ProcessPoolExecutor(args.workers) as ex:
        for n, (key, out, w) in enumerate(ex.map(_feats_one, ((r, align[r["key"]]) for r in rows), chunksize=16)):
            split = rows[utt[key]]["split"]
            for k, v in w.items():
                why[(split, k)] += v
            for x, s, tone, jit, final, low in out:
                X.append(x), S.append(s), Y.append(tone)
                meta.append((utt[key], jit, final, low))
            if n % 2000 == 0:
                print(f"[feats] {n}/{len(rows)} utterances, {len(Y)} windows", flush=True)
    meta = np.array(meta, dtype=np.int32)
    np.savez(OUT / "feats.npz", X=np.stack(X).astype(np.float16), S=np.stack(S).astype(np.float32),
             y=np.array(Y, dtype=np.int8), utt=meta[:, 0], jitter=meta[:, 1].astype(np.int8),
             final=meta[:, 2].astype(np.int8), low=meta[:, 3].astype(np.int8))
    (OUT / "feats_utts.json").write_text(json.dumps(
        {"utts": [{"key": r["key"], "split": r["split"], "speaker": r["speaker"], "corpus": r["corpus"]} for r in rows],
         "dropped": {f"{a}:{b}": n for (a, b), n in sorted(why.items())}}, ensure_ascii=False), encoding="utf-8")
    print(f"[feats] {len(Y)} windows; dropped {dict(why)}", flush=True)


# ----------------------------------------------------------------------------- train (.venv)
def _pair_mix():
    """`{(a, b): share}` of the set's tone-only pairs by their two tones (a < b)."""
    items = json.loads((SET / "provenance.json").read_text(encoding="utf-8"))["items"]
    c = collections.Counter()
    for it in items:
        if len({s["pron_ipa"] for s in it["senses"]}) == 1:
            c[tuple(sorted({s["tone"] for s in it["senses"]}))] += 1
    c = {k: v for k, v in c.items() if len(k) == 2}
    tot = sum(c.values())
    return {k: v / tot for k, v in sorted(c.items())}


def _load_feats():
    import numpy as np

    z = np.load(OUT / "feats.npz")
    utts = json.loads((OUT / "feats_utts.json").read_text(encoding="utf-8"))
    split = np.array([u["split"] for u in utts["utts"]])[z["utt"]]
    cluster = np.array([u["speaker"] for u in utts["utts"]])[z["utt"]]
    corpus = np.array([u["corpus"] for u in utts["utts"]])[z["utt"]]
    return z, utts, split, cluster, corpus


def forced_choice(lp, y, cluster, mix, rng=None, per_pair_cap=2000, per_cluster=2):
    """(pooled accuracy, {pair: (accuracy, n)}, per-sample table) of the forced choice between the true
    tone and a foil, per pair of `mix`: for a syllable of tone a in pair (a, b) the answer is right
    when lp[a] > lp[b]. Per pair: at most `per_cluster` syllables of each tone per cluster and
    `per_pair_cap` in all, the same number of each tone. Pooled with the pair weights of `mix`."""
    import numpy as np

    from utils.tone_zh import TONES

    col = {t: i for i, t in enumerate(TONES)}
    order = np.argsort([_h(f"{c}:{i}") for i, c in enumerate(cluster)], kind="stable")
    table, per = [], {}
    for (a, b), w in mix.items():
        sel = {}
        for t, foil in ((a, b), (b, a)):
            seen, idx = collections.Counter(), []
            for i in order:
                if y[i] == t and seen[cluster[i]] < per_cluster:
                    seen[cluster[i]] += 1
                    idx.append(i)
            sel[t] = (idx, foil)
        n = min(len(sel[a][0]), len(sel[b][0]), per_pair_cap // 2)
        if n == 0:
            per[(a, b)] = (None, 0)
            continue
        ok = []
        for t in (a, b):
            idx, foil = sel[t]
            for i in idx[:n]:
                right = bool(lp[i, col[t]] > lp[i, col[foil]])
                ok.append(right)
                table.append((cluster[i], (a, b), right))
        per[(a, b)] = (float(np.mean(ok)), len(ok))
    live = {k: w for k, w in mix.items() if per[k][0] is not None}
    pooled = sum(w * per[k][0] for k, w in live.items()) / sum(live.values()) if live else None
    return pooled, per, table


def _boot_pooled(table, mix, n_boot=N_BOOT):
    """Percentiles (2.5, 97.5) of the pooled accuracy under a bootstrap over the clusters of `table`
    (rows: cluster, pair, right), and per pair."""
    import numpy as np

    clusters = sorted({c for c, _, _ in table})
    ci = {c: i for i, c in enumerate(clusters)}
    pairs = sorted({p for _, p, _ in table})
    pi = {p: i for i, p in enumerate(pairs)}
    hit = np.zeros((len(clusters), len(pairs)))
    tot = np.zeros((len(clusters), len(pairs)))
    for c, p, r in table:
        hit[ci[c], pi[p]] += r
        tot[ci[c], pi[p]] += 1
    w = np.array([mix[p] for p in pairs])
    rng = np.random.default_rng(0)
    pooled, per = [], []
    for _ in range(n_boot):
        d = rng.integers(len(clusters), size=len(clusters))
        h, t = hit[d].sum(0), tot[d].sum(0)
        acc = np.where(t > 0, h / np.maximum(t, 1), np.nan)
        ok = np.isfinite(acc)
        pooled.append(float((w[ok] * acc[ok]).sum() / w[ok].sum()))
        per.append(acc)
    per = np.array(per)
    return ([round(float(np.percentile(pooled, q)), 4) for q in (2.5, 97.5)],
            {p: [round(float(np.nanpercentile(per[:, i], q)), 4) for q in (2.5, 97.5)] for p, i in pi.items()})


def cmd_train(args):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from utils.tone_zh import L, N_CH, N_SCALAR, P_NBR, P_TGT, TONES, ToneModel

    z, _utts, split, cluster, _corpus = _load_feats()
    X, S, y = z["X"].astype(np.float32), z["S"], z["y"].astype(np.int64)
    mix = _pair_mix()
    x_scale = np.array([0.25, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    tr, dv = split == "train", (split == "dev") & (z["jitter"] == 0)
    ycol = np.array([TONES.index(t) for t in y])
    dev = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"

    class Net(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.c1, self.c2 = nn.Conv1d(N_CH, ch, 5, padding=2), nn.Conv1d(ch, ch, 5, padding=2)
            self.f1, self.f2 = nn.Linear(2 * ch + N_SCALAR, 64), nn.Linear(64, len(TONES))

        def forward(self, x, s):
            h = F.relu(self.c2(F.relu(self.c1(x))))
            return self.f2(F.relu(self.f1(torch.cat([h.mean(2), h.amax(2), s], 1))))

    def mask_neighbours(x, s):
        x, s = x.clone(), s.clone()
        x[:, :, :P_NBR] = 0
        x[:, :, P_NBR + P_TGT:] = 0
        s[:, 3:] = 0
        return x, s

    def fit(name, ch, neighbours):
        torch.manual_seed(0)
        net = Net(ch).to(dev)
        Xt, St = torch.tensor(X[tr] * x_scale[None, :, None]), torch.tensor(S[tr])
        yt = torch.tensor(ycol[tr])
        cw = torch.tensor(len(yt) / (len(TONES) * np.bincount(ycol[tr], minlength=len(TONES)).clip(1)),
                          dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=args.epochs * (len(yt) // 1024 + 1))
        g = torch.Generator().manual_seed(0)
        for ep in range(args.epochs):
            net.train()
            for idx in torch.randperm(len(yt), generator=g).split(1024):
                xb, sb, yb = Xt[idx].to(dev), St[idx].to(dev), yt[idx].to(dev)
                n = len(idx)
                # voices with a flat or an exaggerated pitch range, and a register the clip median missed
                scale = torch.empty(n, 1, device=dev).uniform_(0.6, 1.6)
                shift = torch.empty(n, 1, device=dev).uniform_(-1.0, 1.0) * x_scale[0]
                xb = xb.clone()
                xb[:, 0] = (xb[:, 0] * scale + shift) * xb[:, 1]
                if neighbours:
                    for lo, sc in ((0, 3), (P_NBR + P_TGT, 6)):          # a neighbour dropped now and then
                        drop = torch.rand(n, device=dev) < 0.15
                        xb[drop, :, lo:lo + P_NBR] = 0
                        sb = sb.clone()
                        sb[drop, sc:sc + 3] = 0
                else:
                    xb, sb = mask_neighbours(xb, sb)
                loss = F.cross_entropy(net(xb, sb), yb, weight=cw)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.no_grad():
            xd, sd = torch.tensor(X[dv] * x_scale[None, :, None]).to(dev), torch.tensor(S[dv]).to(dev)
            if not neighbours:
                xd, sd = mask_neighbours(xd, sd)
            lp = F.log_softmax(net(xd, sd), 1).cpu().numpy()
        pooled, per, _ = forced_choice(lp, y[dv], cluster[dv], mix)
        acc5 = float((lp.argmax(1) == ycol[dv]).mean())
        print(f"[train] {name}: dev pooled forced choice {pooled:.4f}, 5-way accuracy {acc5:.4f}", flush=True)
        return net, pooled, {f"{a}-{b}": per[(a, b)] for a, b in per}, acc5

    grid = [("cnn32", 32, True), ("cnn32_no_neighbours", 32, False), ("cnn16", 16, True)]
    fits = {name: fit(name, ch, nb) for name, ch, nb in grid}
    best = max(fits, key=lambda k: fits[k][1])
    net, neighbours = fits[best][0], dict((n, nb) for n, _, nb in grid)[best]
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    meta = {"date": __import__("datetime").date.today().isoformat(), "variant": best, "neighbours": neighbours,
            "dev_grid": {k: {"pooled": round(v[1], 4), "acc5": round(v[3], 4)} for k, v in fits.items()},
            "n_train_windows": int(tr.sum()), "tones": list(TONES), "pair_mix": {f"{a}-{b}": round(w, 4)
                                                                                 for (a, b), w in mix.items()}}
    np.savez(MODEL, c1w=sd["c1.weight"], c1b=sd["c1.bias"], c2w=sd["c2.weight"], c2b=sd["c2.bias"],
             f1w=sd["f1.weight"], f1b=sd["f1.bias"], f2w=sd["f2.weight"], f2b=sd["f2.bias"],
             x_scale=x_scale, meta=json.dumps(meta))
    # the numpy forward pass of utils.tone_zh must reproduce the trained network
    m = ToneModel(MODEL)
    xs, ss = X[dv][:512], S[dv][:512]
    if not neighbours:
        xs, ss = (t.numpy() for t in mask_neighbours(torch.tensor(xs), torch.tensor(ss)))
    # reference on CPU: cuDNN convolutions run in TF32 on the GPU, which alone moves log-probabilities
    # by ~3e-3 (measured 2026-12-12), more than the tolerance below
    net = net.cpu()
    with torch.no_grad():
        ref = F.log_softmax(net(torch.tensor(xs * x_scale[None, :, None]), torch.tensor(ss)), 1)
    err = float(np.abs(m.log_probs(xs, ss) - ref.numpy()).max())
    print(f"[train] kept {best}; numpy forward differs from torch by {err:.2e} -> {MODEL} ({m.sha256[:12]})")
    if err > 1e-3:
        raise SystemExit("the numpy forward pass does not reproduce the trained network")
    # the number the rule is read on comes from the numpy model, so print it beside the torch one
    pooled_np, _, _ = forced_choice(_model_lp(m, X[dv], S[dv]), y[dv], cluster[dv], mix)
    print(f"[train] numpy model on dev: pooled forced choice {pooled_np:.4f} (torch {fits[best][1]:.4f})")


# ----------------------------------------------------------------------------- validate (.venv, CPU)
def _model_lp(model, X, S):
    import numpy as np

    from utils.tone_zh import P_NBR, P_TGT

    X, S = np.array(X, dtype=np.float32), np.array(S, dtype=np.float32)
    if not model.meta.get("neighbours", True):
        X[:, :, :P_NBR] = 0
        X[:, :, P_NBR + P_TGT:] = 0
        S[:, 3:] = 0
    return np.concatenate([model.log_probs(X[i:i + 4096], S[i:i + 4096]) for i in range(0, len(X), 4096)])


def cmd_validate(args):
    import datetime

    import numpy as np

    from utils.atomic import write_json_atomic
    from utils.tone_zh import TONES, ToneModel

    z, utts, split, cluster, corpus = _load_feats()
    model, mix = ToneModel(MODEL), _pair_mix()
    y = z["y"].astype(np.int64)
    res = {"date": datetime.date.today().isoformat(), "rule": TONE_RULE, "model_sha256": model.sha256,
           "model": model.meta, "pair_mix": {f"{a}-{b}": round(w, 4) for (a, b), w in mix.items()}}
    for name, sel in (("read", split == "read"), ("wild", split == "test")):
        sel = sel & (z["jitter"] == 0)
        lp = _model_lp(model, z["X"][sel], z["S"][sel])
        pooled, per, table = forced_choice(lp, y[sel], cluster[sel], mix)
        ci, per_ci = _boot_pooled(table, mix)
        ycol = np.array([TONES.index(t) for t in y[sel]])
        res[name] = {"pooled": [round(pooled, 4), *ci], "n_syllables": int(sel.sum()), "n_clusters": len(set(cluster[sel])),
                     "acc5": round(float((lp.argmax(1) == ycol).mean()), 4),
                     "by_pair": {f"{a}-{b}": {"acc": None if per[(a, b)][0] is None else round(per[(a, b)][0], 4),
                                              "n": per[(a, b)][1], "ci": per_ci.get((a, b))} for a, b in per},
                     "by_position": {k: round(float((lp[z["final"][sel] == v].argmax(1) == ycol[z["final"][sel] == v]).mean()), 4)
                                     for k, v in (("phrase_final", 1), ("medial", 0))},
                     "by_corpus": {c: round(float((lp[corpus[sel] == c].argmax(1) == ycol[corpus[sel] == c]).mean()), 4)
                                   for c in sorted(set(corpus[sel]))},
                     "by_recognition": {k: {"n": int((z["low"][sel] == v).sum()),
                                            "acc5": round(float((lp[z["low"][sel] == v].argmax(1)
                                                                 == ycol[z["low"][sel] == v]).mean()), 4)}
                                        for k, v in (("phones_peak_at_0.5_or_more", 0), ("a_phone_peaks_lower", 1))}}
    dropped = utts["dropped"]
    n_read_drop = sum(n for k, n in dropped.items() if k.startswith("read:"))
    n_read = int(((split == "read") & (z["jitter"] == 0)).sum())
    res["structural_na_read"] = round(n_read_drop / max(1, n_read + n_read_drop), 4)
    res["dropped"] = dropped
    res["graded_pairs"] = sorted(k for k, d in res["read"]["by_pair"].items()
                                 if d["ci"] and d["ci"][0] >= TONE_RULE["pair_bar"])
    res["passed"] = bool(res["read"]["pooled"][1] >= TONE_RULE["read_bar"]
                         and res["wild"]["pooled"][1] >= TONE_RULE["wild_bar"]
                         and res["structural_na_read"] <= TONE_RULE["na_bar"])
    write_json_atomic(str(ASSETS / "bench_tone_zh.json"), res, indent=1, ensure_ascii=False)
    print(f"[validate] read {res['read']['pooled']} (bar {TONE_RULE['read_bar']}), wild {res['wild']['pooled']} "
          f"(bar {TONE_RULE['wild_bar']}), NA {res['structural_na_read']} -> "
          f"{'PASSED' if res['passed'] else 'FAILED'}; graded pairs {res['graded_pairs']}")


# ----------------------------------------------------------------------------- control (.venv, GPU)
def cmd_control(args):
    """The forced-reading Kokoro control: does the instrument answer the tone that was spoken?"""
    import datetime

    import numpy as np

    from utils.atomic import write_json_atomic
    from utils.pron import PronScorer, load_audio_16k
    from utils.tone_zh import ToneModel, decidable, decide_from_tone, tone_evidence

    model = ToneModel(MODEL)
    items = {it["uttid"]: it for it in json.loads((SET / "provenance.json").read_text(encoding="utf-8"))["items"]}
    ctx = json.loads(CONTEXT.read_text(encoding="utf-8"))["items"]
    reuse = args.reuse and (OUT / "control.jsonl").is_file()       # the analysis alone, from the stored rows
    scorer = None if reuse else PronScorer(config_path=str(ASSETS / "config_zh.json"), device=args.device, lang="zh")
    rows = list(_jsonl(OUT / "control.jsonl")) if reuse else []
    for n, r in enumerate(() if reuse else _jsonl(CONTROL)):
        it = items[r["uttid"]]
        if len({s["pron_ipa"] for s in it["senses"]}) != 1:
            continue                                    # tone-only characters only
        surf = {w: t for w, t in ctx[r["uttid"]]["surfaces"].items() if w in (r["gold"], r["spoken"])
                or len(ctx[r["uttid"]]["surfaces"]) == 2}
        row = {"id": r["id"], "homograph": r["homograph"], "gold": r["gold"], "spoken": r["spoken"],
               "voice": r["voice"], "own": r.get("kokoro_own_pinyin")}
        if not decidable(surf):
            rows.append({**row, "why": "same_surface"})
            continue
        wav = load_audio_16k(REPO / r["wav"])
        sylls, _peaks, canon = align_clip(scorer, wav, it["text"], tuple(it["span"]), it["senses"][0]["pron_ipa"])
        if sylls is None or not canon.span_idx:
            rows.append({**row, "why": "infeasible"})
            continue
        ev = tone_evidence(wav.numpy(), sylls, canon.word_of[canon.span_idx[0]], model)
        if "why" in ev:
            rows.append({**row, **ev})
            continue
        pred, scores = decide_from_tone(np.array(ev["lp"]), surf)
        rows.append({**row, "pred": pred, "lp": ev["lp"], "t0": ev["t0"], "t1": ev["t1"]})
        if n % 500 == 0:
            print(f"[control] {n}", flush=True)
    if not reuse:
        with open(OUT / "control.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    exc = {}
    if CONTROL_EXC.is_file():
        for e in json.loads(CONTROL_EXC.read_text(encoding="utf-8")).values():
            if e.get("embedding") == "whisper_large_v3:28":
                exc = {c["id"]: c["wccn"] for c in e["control"]}
    chars = sorted({r["homograph"] for r in rows})
    test = set(chars[1::2])

    def rates(sel, key):
        graded = [r for r in sel if key(r) is not None]
        hear = [key(r) == r["spoken"] for r in graded if r["spoken"] == r["gold"]]
        catch = [key(r) == r["spoken"] for r in graded if r["spoken"] != r["gold"]]
        m = lambda v: round(float(np.mean(v)), 4) if v else None
        return {"n": len(graded), "hears_right_tone": m(hear), "catches_wrong_tone": m(catch),
                "answers_spoken": m(hear + catch)}

    tone = lambda r: r.get("pred")
    live = lambda r: exc.get(r["id"])
    tsel = [r for r in rows if r["homograph"] in test]
    rng = np.random.default_rng(0)
    tchars = sorted(test)
    diffs = []
    for _ in range(N_BOOT):
        d = [tchars[i] for i in rng.integers(len(tchars), size=len(tchars))]
        cnt = collections.Counter(d)
        num = den = num2 = den2 = 0
        for r in tsel:
            if r["spoken"] == r["gold"] or tone(r) is None or live(r) is None:
                continue
            w = cnt[r["homograph"]]
            num += w * (tone(r) == r["spoken"])
            num2 += w * (live(r) == r["spoken"])
            den += w
        if den:
            diffs.append((num - num2) / den)
    res = {"date": datetime.date.today().isoformat(), "model_sha256": model.sha256,
           "n_clips": len(rows), "na": dict(collections.Counter(r["why"] for r in rows if "why" in r)),
           "test_characters": len(test),
           "tone_test": rates(tsel, tone), "exc_test": rates(tsel, live),
           "tone_all": rates(rows, tone), "exc_all": rates(rows, live),
           "catch_minus_exc_test": [round(float(np.mean(diffs)), 4), round(float(np.percentile(diffs, 2.5)), 4),
                                    round(float(np.percentile(diffs, 97.5)), 4)] if diffs else None,
           "forced_equals_kokoro_own": rates([r for r in rows if r["own"] and r["spoken"].endswith(r["own"])], tone),
           "forced_differs_from_kokoro_own": rates([r for r in rows if r["own"]
                                                    and not r["spoken"].endswith(r["own"])], tone),
           "by_voice": {v: rates([r for r in rows if r["voice"] == v], tone) for v in sorted({r["voice"] for r in rows})},
           "by_pair": {}}
    for r in rows:
        r["pair"] = "-".join(sorted({r["gold"][-1], r["spoken"][-1]})) if r["gold"] != r["spoken"] else None
    for p in sorted({r["pair"] for r in rows if r["pair"]}):
        res["by_pair"][p] = rates([r for r in rows if r["pair"] == p], tone)["catches_wrong_tone"]
    res["beats_exc"] = bool(res["catch_minus_exc_test"] and res["catch_minus_exc_test"][1] > 0)
    # which tone the model hears (argmax of five) against the tone Kokoro was told to say, per voice: a voice
    # that speaks another tone system shows up as a permutation, not as noise
    heard = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for r in rows:
        if "lp" in r and r["spoken"][-1].isdigit():
            heard[r["voice"]][r["spoken"][-1]][str(int(np.argmax(r["lp"])) + 1)] += 1
    res["heard_tone_by_voice"] = {v: {t: dict(sorted(c.items())) for t, c in sorted(d.items())}
                                  for v, d in sorted(heard.items())}
    std = [r for r in rows if r["voice"] not in DIALECT_VOICES]
    res["dialect_voices"] = DIALECT_VOICES
    res["tone_standard_voices"] = rates(std, tone)
    res["exc_standard_voices"] = rates(std, live)
    write_json_atomic(str(ASSETS / "bench_tone_control_zh.json"), res, indent=1, ensure_ascii=False)
    print(f"[control] test characters: tone {res['tone_test']}; EXC {res['exc_test']}; "
          f"catch difference {res['catch_minus_exc_test']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("labels", "context", "align", "feats", "train", "validate", "control"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--reuse", action="store_true", help="control: analyse the stored control.jsonl, no GPU")
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
