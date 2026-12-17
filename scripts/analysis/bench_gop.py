#!/usr/bin/env python3
"""Head-to-head validation of GOP-SF-PC and EXC against published training-free GOP scores.

Subcommands (see docs/pronunciation_gop.md §4 for the full command list):

  inject             Kokoro injected-mispronunciation benchmark; selects the GOP-SF-PC config on dev
  so762              speechocean762 phone level (AUC, Kaldi PCC, global PCC)
  kokoro-homograph   known-answer heteronym test on the Kokoro homograph_clean generations
  exc-select         choose the EXC encoder/layer on WHD-probe dev homographs
  exc-whd            EXC vs CTC sense accuracy on the WHD probe test homographs
  exc-words          word level: EXC typicality vs CTC word scores (so762, inject)
  instrument         apply the pre-registered winner rule -> assets/gop/instrument_en.json
  report             merge every bench JSON into assets/gop/bench_en.{json,md}

Every score is oriented "higher = better pronounced"; AUCs negate the score and the
mispronounced class is positive. Bootstrap: 2000 resamples, rng 20261026, resampling
clusters (utterances, (sent_id, voice) or items) and reusing the same resamples for
every paired comparison.
"""
import argparse
import collections
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ASSETS = REPO / "assets" / "gop"
BENCH = REPO / "results" / "_gop_bench"
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_BOOT = 2000
SEED = 20261026
BASELINES = ["gop_sa", "gop_nn", "maxlogit", "pn_maxlogit", "gop_sf_sd", "gop_sf_sd_norm",
             "pp_af", "per_align"]
OURS = "gop_sf_pc"
ABLATIONS = ["gop_sf_pc_nocal", "gop_sf_pc_noprior", "gop_sf_pc_fullv"]
METHODS = BASELINES + [OURS] + ABLATIONS
NEG = float("-inf")


# ------------------------------------------------------------------ statistics

def auc(bad, y) -> float:
    """P(bad score of a positive > bad score of a negative); ties count 1/2."""
    from scipy.stats import rankdata
    bad = np.asarray(bad, dtype=float)
    y = np.asarray(y, dtype=bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(bad)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


class ClusterBoot:
    """Cluster bootstrap with shared resamples so paired deltas are paired."""

    def __init__(self, cluster_ids, n=N_BOOT, seed=SEED):
        ids = list(cluster_ids)
        groups = collections.defaultdict(list)
        for i, c in enumerate(ids):
            groups[c].append(i)
        self.groups = [np.asarray(v) for v in groups.values()]
        self.rng = np.random.default_rng(seed)
        k = len(self.groups)
        self.draws = [self.rng.integers(0, k, k) for _ in range(n)] if k else []

    def idx(self, draw):
        return np.concatenate([self.groups[g] for g in draw])

    def stats(self, fn):
        out = np.empty(len(self.draws))
        for j, d in enumerate(self.draws):
            out[j] = fn(self.idx(d))
        return out


def ci(reps, point=None):
    r = np.asarray(reps, float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return [None, None]
    return [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]


def fmt(x, nd=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def dump_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {p}", flush=True)


# ------------------------------------------------------------- parallel GOP job

W = {}


def _worker_init(devq, calib_path):
    from utils.pron import Calibration, PronScorer, N_SPECIAL
    dev = devq.get()
    W["scorer"] = PronScorer(None, dev)
    W["dev"] = dev
    cal = Calibration(calib_path)
    tok = W["scorer"].tok
    W["prior_vec"] = np.array([cal.prior.get(tok.inv[k], 0.0) for k in range(len(tok.inv))])
    inv = cal.inventory(1e-4)
    W["inv_ids"] = [k for k in range(N_SPECIAL, len(tok.inv)) if tok.inv[k] in inv]


def _job(task):
    """Raw per-label GOP of one utterance under every requested (lambda, vocabulary) run."""
    from utils.ctc_gop import (align_matches, ctc_viterbi_spans, emissions, frame_baselines,
                               gop_sf_sd, greedy_decode)
    from utils.pron import load_audio_16k
    key, src, labels, wild, run_spec = task
    s = W["scorer"]
    try:
        wav = load_audio_16k(src)
        z, lp = s.posteriors(wav)
        spans = ctc_viterbi_spans(lp, labels, wild)
        fb = frame_baselines(lp, z, spans, labels, W["prior_vec"])
        match = align_matches(labels, greedy_decode(lp))
        runs = {}
        for lam, restricted in run_spec:
            E = emissions(lp, W["prior_vec"] if lam else None, lam)
            r = gop_sf_sd(E, labels, wild, competitors=W["inv_ids"] if restricted else None)
            runs[(lam, restricted)] = (r.gop_sd, r.occ, r.pp_af, r.logp)
        return key, {"T": int(lp.shape[0]), "dur": float(wav.shape[0] / 16000), "spans": spans,
                     "frame": fb, "match": match, "runs": runs}
    except Exception as e:  # noqa: BLE001
        return key, {"error": repr(e)}


def run_jobs(tasks, calib_path, devices, desc):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    devs = devices.split(",")
    for d in devs:
        q.put(d)
    out = {}
    with ctx.Pool(len(devs), _worker_init, (q, calib_path)) as pool:
        for i, (k, r) in enumerate(pool.imap_unordered(_job, tasks, chunksize=2)):
            out[k] = r
            if i % 100 == 0:
                print(f"  {desc} {i}/{len(tasks)}", flush=True)
    bad = [k for k, v in out.items() if "error" in v]
    if bad:
        print(f"  {len(bad)} failures, e.g. {bad[0]}: {out[bad[0]]['error']}", flush=True)
    return out


# ---------------------------------------------------------- per-unit method scores

def unit_method_scores(res, labels, unit_labels, cal, tokinv, cfg, prior_vec):
    """{method: np.array(n_units)} higher = better; NaN for units without tokens."""
    lam_s, norm_s = cfg["lambda"], bool(cfg["norm"])
    toks = [tokinv[k] for k in labels]
    from utils.pron import calib_key

    def raw(lam, restricted, norm):
        gop_sd, occ, pp, _ = res["runs"][(lam, restricted)]
        return (gop_sd / occ) if norm else gop_sd

    def pct(lam, restricted, norm):
        key = calib_key(lam, norm, restricted)
        r = raw(lam, restricted, norm)
        return np.array([cal.percentile(key, t, v) for t, v in zip(toks, r)])

    per_label = {}
    per_label.update({k: v for k, v in res["frame"].items()})
    per_label["gop_sf_sd"] = raw(0.0, False, False)
    per_label["gop_sf_sd_norm"] = raw(0.0, False, True)
    per_label["pp_af"] = res["runs"][(0.0, False)][2]
    per_label["per_align"] = np.asarray(res["match"], float)
    per_label[OURS] = pct(lam_s, True, norm_s)
    per_label["gop_sf_pc_nocal"] = raw(lam_s, True, norm_s)
    per_label["gop_sf_pc_noprior"] = pct(0.0, True, norm_s)
    if (lam_s, False) in res["runs"]:
        per_label["gop_sf_pc_fullv"] = pct(lam_s, False, norm_s)
    out = {}
    for m, v in per_label.items():
        v = np.asarray(v, float)
        out[m] = np.array([np.min(v[ix]) if ix else np.nan for ix in unit_labels])
    return out


def clean_scores(x):
    """Replace -inf by the smallest finite value minus 1 (keeps rank order, avoids NaN in regression)."""
    x = np.asarray(x, float)
    fin = x[np.isfinite(x)]
    lo = (fin.min() - 1.0) if len(fin) else -1.0
    return np.where(np.isneginf(x), lo, x)


# --------------------------------------------------------------------- inject

def cmd_inject(a):
    from utils.pron import Calibration, IpaTokenizer, load_vocab, misaki_to_ipa
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    tok = IpaTokenizer(load_vocab())
    cal = Calibration(a.calibration)
    cache = BENCH / "cache_inject.pkl"
    run_spec = [(lam, r) for lam in LAMBDAS for r in (True, False)]
    canon = {}
    for r in rows:
        if r["sent_id"] in canon:
            continue
        labels, ul = [], []
        for u in r["units"]:
            ids = tok(misaki_to_ipa(u))
            ul.append(list(range(len(labels), len(labels) + len(ids))))
            labels += ids
        canon[r["sent_id"]] = (labels, ul)
    if cache.exists() and not a.recompute:
        raw = pickle.load(open(cache, "rb"))
    else:
        tasks = [(r["uttid"], str(REPO / r["wav"]), canon[r["sent_id"]][0],
                  [False] * (len(canon[r["sent_id"]][0]) + 1), run_spec) for r in rows
                 if canon[r["sent_id"]][0]]
        raw = run_jobs(tasks, a.calibration, a.devices, "inject")
        pickle.dump(raw, open(cache, "wb"))
    ok_rows = [r for r in rows if r["uttid"] in raw and "error" not in raw[r["uttid"]]]
    print(f"{len(ok_rows)}/{len(rows)} wavs scored")

    # ---- config selection on dev (restricted vocabulary, calibrated score) -------------
    dev = [r for r in ok_rows if r["split"] == "dev"]
    grid = {}

    def phone_auc_cfg(rs, lam, norm):
        bad, y = [], []
        for r in rs:
            labels, ul = canon[r["sent_id"]]
            res = raw[r["uttid"]]
            from utils.pron import calib_key
            key = calib_key(lam, norm, True)
            g, occ, _, _ = res["runs"][(lam, True)]
            rawv = g / occ if norm else g
            pc = np.array([cal.percentile(key, tok.inv[k], v) for k, v in zip(labels, rawv)])
            us = np.array([np.min(pc[ix]) if ix else np.nan for ix in ul])
            if r["kind"] == "c":
                v = us[np.isfinite(us)]
                bad += list(-v)
                y += [0] * len(v)
            elif r["target_unit"] is not None and np.isfinite(us[r["target_unit"]]):
                bad.append(-us[r["target_unit"]])
                y.append(1)
        return auc(bad, y)

    for lam in LAMBDAS:
        for norm in (0, 1):
            grid[f"lam{lam:.2f}_norm{norm}"] = phone_auc_cfg(dev, lam, bool(norm))
            print(f"  dev phone AUC {f'lam{lam:.2f}_norm{norm}'}: {grid[f'lam{lam:.2f}_norm{norm}']:.4f}")
    order = sorted(((round(v, 6), -float(k.split("_")[0][3:]), -int(k[-1]), k) for k, v in grid.items()),
                   reverse=True)
    best = order[0][3]
    lam_s, norm_s = float(best.split("_")[0][3:]), int(best[-1])
    cfg = {"lang": "en", "method": "gop_sf_pc", "lambda": lam_s, "norm": norm_s,
           "inventory_min_prior": 1e-4, "flag_percentile": 0.01,
           "calibration": str(Path(a.calibration).relative_to(REPO)) if Path(a.calibration).is_absolute()
           else a.calibration,
           "calibration_sha256": cal.sha256,
           "selected_on": "kokoro_inject_en dev phone AUC", "dev_grid": {k: fmt(v) for k, v in grid.items()},
           "date": __import__("datetime").date.today().isoformat()}
    dump_json(a.config_out, cfg)
    print(f"selected {best}")

    # ---- test -----------------------------------------------------------------------------
    test = [r for r in ok_rows if r["split"] == "test"]
    per = {}
    for r in ok_rows:
        labels, ul = canon[r["sent_id"]]
        per[r["uttid"]] = unit_method_scores(raw[r["uttid"]], labels, ul, cal, tok.inv, cfg, None)
    wer = load_inject_wer(Path(a.wer_dir)) if a.wer_dir else {}

    bad = {m: [] for m in METHODS}
    y, kind, cl = [], [], []
    for r in test:
        for m in METHODS:
            if m not in per[r["uttid"]]:
                continue
        us = per[r["uttid"]]
        if r["kind"] == "c":
            n_ok = [i for i in range(len(canon[r["sent_id"]][1])) if np.isfinite(us[OURS][i])]
            for i in n_ok:
                for m in METHODS:
                    bad[m].append(-us[m][i])
                y.append(0)
                kind.append("c")
                cl.append((r["sent_id"], r["voice"]))
        elif r["target_unit"] is not None and np.isfinite(us[OURS][r["target_unit"]]):
            for m in METHODS:
                bad[m].append(-us[m][r["target_unit"]])
            y.append(1)
            kind.append(r["kind"])
            cl.append((r["sent_id"], r["voice"]))
    y = np.array(y, bool)
    kind = np.array(kind)
    bad = {m: clean_scores(-np.array(v)) * -1 if False else np.array(v, float) for m, v in bad.items()}
    for m in bad:
        b = bad[m]
        fin = b[np.isfinite(b)]
        bad[m] = np.where(np.isposinf(b), (fin.max() + 1) if len(fin) else 1.0, b)
    boot = ClusterBoot(cl)
    phone = {}
    reps = {}
    for m in METHODS:
        if not len(bad[m]):
            continue
        point = auc(bad[m], y)
        reps[m] = boot.stats(lambda ix, m=m: auc(bad[m][ix], y[ix]))
        by_kind = {}
        for k in "vkd":
            sel = (kind == k) | (kind == "c")
            by_kind[k] = fmt(auc(bad[m][sel], y[sel]))
        phone[m] = {"auc": fmt(point), "ci": ci(reps[m]), "by_kind": by_kind}
    best_base = max((m for m in BASELINES if m in phone), key=lambda m: phone[m]["auc"])
    delta = reps[OURS] - reps[best_base]
    phone_delta = {"vs": best_base, "delta": fmt(phone[OURS]["auc"] - phone[best_base]["auc"]),
                   "ci": ci(delta), "beats": bool(np.percentile(delta, 2.5) > 0)}

    # ---- utterance level ---------------------------------------------------------------------
    ub = {m: [] for m in METHODS + ["wer"]}
    uy, ucl = [], []
    for r in test:
        us = per[r["uttid"]]
        if r["kind"] != "c" and r["target_unit"] is None:
            continue
        for m in METHODS:
            v = us[m]
            v = v[np.isfinite(v)]
            if m == "per_align":
                ub[m].append(1.0 - (v.mean() if len(v) else 1.0))
            else:
                ub[m].append(-(v.min()) if len(v) else 0.0)
        ub["wer"].append(wer.get(r["uttid"], np.nan))
        uy.append(r["kind"] != "c")
        ucl.append((r["sent_id"], r["voice"]))
    uy = np.array(uy, bool)
    uboot = ClusterBoot(ucl)
    utt = {}
    ureps = {}
    for m in METHODS + (["wer"] if wer else []):
        b = np.array(ub[m], float)
        fin = b[np.isfinite(b)]
        b = np.where(np.isposinf(b), (fin.max() + 1) if len(fin) else 1.0, b)
        b = np.where(np.isneginf(b), (fin.min() - 1) if len(fin) else -1.0, b)
        ub[m] = b
        ureps[m] = uboot.stats(lambda ix, b=b: auc(b[ix], uy[ix]))
        utt[m] = {"auc": fmt(auc(b, uy)), "ci": ci(ureps[m])}
    ub_best = max((m for m in BASELINES + (["wer"] if wer else []) if m in utt), key=lambda m: utt[m]["auc"])
    udelta = ureps[OURS] - ureps[ub_best]
    utt_delta = {"vs": ub_best, "delta": fmt(utt[OURS]["auc"] - utt[ub_best]["auc"]), "ci": ci(udelta),
                 "beats": bool(np.percentile(udelta, 2.5) > 0)}
    out = {"bench": "kokoro_inject_en", "config": {k: cfg[k] for k in ("lambda", "norm")},
           "n_phone_pos": int(y.sum()), "n_phone_neg": int((~y).sum()), "n_utt": int(len(uy)),
           "phone": phone, "phone_vs_best_baseline": phone_delta,
           "utterance": utt, "utterance_vs_best_baseline": utt_delta,
           "dev_grid": cfg["dev_grid"], "selected": best, "recognizer": __import__("utils.pron", fromlist=["x"]).RECOGNIZER_ID,
           "note": "synthetic (Kokoro) audio; positives are single-phone edits inside one word"}
    dump_json(a.json, out)
    for m in METHODS:
        if m in phone:
            print(f"  {m:20s} phone AUC {phone[m]['auc']} {phone[m]['ci']}   utt {utt.get(m, {}).get('auc')}")
    if wer:
        print(f"  {'wer':20s} utt AUC {utt['wer']['auc']}")
    print("phone vs best baseline:", phone_delta)
    print("utt   vs best baseline:", utt_delta)


def load_inject_wer(d: Path) -> dict:
    """uttid -> per-utterance WER from wav_res_ref_text.wer.raw (or {} when absent)."""
    from utils.per_uid import parse_wer
    f = d / "wav_res_ref_text.wer.raw"
    return {u: v["wer"] for u, v in parse_wer(str(f)).items()} if f.exists() else {}


# ------------------------------------------------------------------ speechocean762

SO_DIR = REPO / "vendor" / "speechocean762" / "data"


def round_score(x):
    """Phone accuracy {0..2} -> nearest integer (half up)."""
    return int(np.floor(x + 0.5))


def so762_items(with_audio=True):
    """[(key, split, text, words)] ; words = [{text, phones, pacc, accuracy}]."""
    import pyarrow.parquet as pq
    from utils.pron import arpa_word_to_ipa  # noqa: F401
    items = []
    for split in ("train", "test"):
        pf = pq.ParquetFile(SO_DIR / f"{split}-00000-of-00001.parquet")
        cols = ["text", "words"] + (["audio"] if with_audio else [])
        i = 0
        for b in pf.iter_batches(batch_size=64, columns=cols):
            for r in b.to_pylist():
                words = [{"text": w["text"], "phones": w["phones"], "pacc": w["phones-accuracy"],
                          "accuracy": w["accuracy"]} for w in r["words"]]
                items.append({"key": f"{split}:{i}", "split": split, "text": r["text"],
                              "words": words, "audio": r["audio"]["bytes"] if with_audio else None})
                i += 1
    return items


def so762_canon(item, tok):
    """(labels, unit_labels, unit_meta) ; one unit per ARPA phone, IPA through the ARPA map."""
    from utils.pron import arpa_word_to_ipa
    labels, ul, meta = [], [], []
    for wi, w in enumerate(item["words"]):
        ipas = arpa_word_to_ipa(w["phones"])
        for pi, (arpa, ipa) in enumerate(zip(w["phones"], ipas)):
            ids = tok(ipa)
            ul.append(list(range(len(labels), len(labels) + len(ids))))
            labels += ids
            meta.append({"word": wi, "arpa": arpa.split("_")[0].rstrip("0123456789"),
                         "y": w["pacc"][pi]})
    return labels, ul, meta


def cmd_so762(a):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures
    from utils.pron import RECOGNIZER_ID, Calibration, IpaTokenizer, load_vocab
    cfg = load_json(a.config)
    cal = Calibration(REPO / cfg["calibration"])
    tok = IpaTokenizer(load_vocab())
    cache = BENCH / "cache_so762.pkl"
    items = so762_items(True)
    lam = cfg["lambda"]
    run_spec = sorted({(0.0, False), (lam, True), (0.0, True), (lam, False)})
    canon = {it["key"]: so762_canon(it, tok) for it in items}
    if cache.exists() and not a.recompute:
        raw = pickle.load(open(cache, "rb"))
    else:
        tasks = [(it["key"], it["audio"], canon[it["key"]][0],
                  [False] * (len(canon[it["key"]][0]) + 1), run_spec)
                 for it in items if canon[it["key"]][0]]
        if a.limit:
            tasks = tasks[:a.limit]
        raw = run_jobs(tasks, a.calibration if a.calibration else str(REPO / cfg["calibration"]),
                       a.devices, "so762")
        pickle.dump(raw, open(cache, "wb"))
    cols = {m: [] for m in METHODS}
    phone, y, utt, split, ykey = [], [], [], [], []
    for it in items:
        k = it["key"]
        if k not in raw or "error" in raw[k] or not canon[k][0]:
            continue
        labels, ul, meta = canon[k]
        us = unit_method_scores(raw[k], labels, ul, cal, tok.inv, cfg, None)
        for ui, mt in enumerate(meta):
            if not np.isfinite(us[OURS][ui]):
                continue
            for m in METHODS:
                cols[m].append(us[m][ui] if m in us else np.nan)
            phone.append(mt["arpa"])
            y.append(mt["y"])
            utt.append(k)
            split.append(it["split"])
    cols = {m: clean_scores(np.array(v)) for m, v in cols.items()}
    y = np.array(y)
    yr = np.array([round_score(v) for v in y])
    phone = np.array(phone)
    split = np.array(split)
    utt = np.array(utt)
    tr, te = split == "train", split == "test"
    print(f"train phones {tr.sum()}  test phones {te.sum()}  (mispronounced test phones: {(yr[te] == 0).sum()})")
    rng0 = np.random.default_rng(0)
    boot = ClusterBoot(utt[te])
    pos = (yr[te] == 0)
    out = {}
    reps = {"auc": {}, "kaldi": {}, "glob": {}}
    for m in METHODS:
        x = cols[m]
        # AUC on test: mispronounced = positive, score negated
        bad = -x[te]
        # global deg-2 polynomial regression
        pf = PolynomialFeatures(2)
        lr = LinearRegression().fit(pf.fit_transform(x[tr][:, None]), y[tr])
        pg = np.clip(lr.predict(pf.transform(x[te][:, None])), 0, 2)
        # Kaldi: per-phone deg-2 poly regression on the rounded label, oversampled to the majority class
        pk = np.zeros(te.sum())
        for ph in np.unique(phone):
            mt, me = tr & (phone == ph), te & (phone == ph)
            if not me.any():
                continue
            xs, ys = x[mt], yr[mt]
            if len(np.unique(xs)) < 3 or len(xs) < 5:
                pred = np.full(me.sum(), ys.mean() if len(ys) else 2.0)
            else:
                cnt = collections.Counter(ys.tolist())
                top = max(cnt.values())
                idx = []
                for c, n in cnt.items():
                    ii = np.flatnonzero(ys == c)
                    idx += list(ii) + list(rng0.choice(ii, top - n, replace=True)) if n < top else list(ii)
                idx = np.array(idx)
                p2 = PolynomialFeatures(2)
                reg = LinearRegression().fit(p2.fit_transform(xs[idx][:, None]), ys[idx])
                pred = reg.predict(p2.transform(x[me][:, None]))
            pk[(phone[te] == ph)] = np.clip(pred, 0, 2)
        pk = np.clip(np.rint(pk), 0, 2)
        reps["auc"][m] = boot.stats(lambda ix, bad=bad: auc(bad[ix], pos[ix]))
        reps["kaldi"][m] = boot.stats(lambda ix, pk=pk: pearson(pk[ix], yr[te][ix]))
        reps["glob"][m] = boot.stats(lambda ix, pg=pg: pearson(pg[ix], y[te][ix]))
        out[m] = {"auc": fmt(auc(bad, pos)), "auc_ci": ci(reps["auc"][m]),
                  "kaldi_pcc": fmt(pearson(pk, yr[te])), "kaldi_ci": ci(reps["kaldi"][m]),
                  "global_pcc": fmt(pearson(pg, y[te])), "global_ci": ci(reps["glob"][m])}
        print(f"  {m:20s} AUC {out[m]['auc']} {out[m]['auc_ci']}  kaldi {out[m]['kaldi_pcc']} "
              f"global {out[m]['global_pcc']}", flush=True)
    vs = {}
    for metric, key in (("auc", "auc"), ("kaldi", "kaldi_pcc"), ("glob", "global_pcc")):
        bm = max((m for m in BASELINES), key=lambda m: out[m][key] if out[m][key] is not None else -9)
        d = reps[metric][OURS] - reps[metric][bm]
        vs[key] = {"vs": bm, "delta": fmt((out[OURS][key] or 0) - (out[bm][key] or 0)),
                   "ci": ci(d), "beats": bool(np.percentile(d[np.isfinite(d)], 2.5) > 0)}
    res = {"bench": "speechocean762_phone", "recognizer": RECOGNIZER_ID,
           "config": {"lambda": cfg["lambda"], "norm": cfg["norm"]},
           "n_train_phones": int(tr.sum()), "n_test_phones": int(te.sum()),
           "n_test_mispronounced": int(pos.sum()), "methods": out, "vs_best_baseline": vs,
           "note": "L2 English (Mandarin speakers), human audio; GOP scores are training-free, "
                   "only the 1-D calibration map is fit on train."}
    dump_json(a.json, res)
    print("vs best baseline:", json.dumps(vs))
    if out["gop_sf_sd"]["kaldi_pcc"] is not None and out["gop_sf_sd"]["kaldi_pcc"] < 0.25:
        print("WARNING gop_sf_sd Kaldi PCC < 0.25; canonical vs greedy pairs:")
        from utils.ctc_gop import greedy_decode  # noqa: F401
        for it in items[:5]:
            print(" ", it["text"], [w["phones"] for w in it["words"]][:3])


# ------------------------------------------------------------ Kokoro heteronym test

def homograph_items():
    """120 homograph_clean items with gold wordid, span and the stress-only flag."""
    from scripts.score import score_whd_forced_choice as W
    prov = load_json(REPO / "data" / "homograph_clean" / "en" / "provenance.json")
    inv = W.load_inventory()
    so = W.stress_only_set(inv)
    out = []
    for it in prov["items"]:
        out.append({"uttid": it["uttid"], "text": it["text"], "span": tuple(it["span"]),
                    "homograph": it["homograph"], "gold": it["wordid"],
                    "cands": inv[it["homograph"]], "stress_only": it["homograph"] in so})
    return out


def shipped_gate() -> bool:
    """The `neither` gate setting of the English instrument as shipped (instrument_en.json `neither_gate`)."""
    p = ASSETS / "instrument_en.json"
    return bool(load_json(p).get("neither_gate", True)) if p.exists() else True


def gate_arg(a) -> bool:
    """--neither-gate on|off, or the shipped setting when not given."""
    return shipped_gate() if a.neither_gate is None else a.neither_gate == "on"


def _kokoro_homograph_runs(items, res, senses, runs):
    out = {}
    for name in res:
        defined = [it for it in items if res[name][it["uttid"]]["pred"] is not None]
        det = [it for it in defined if senses[it["uttid"]]["sense"] and not it["stress_only"]]
        agree = np.array([res[name][it["uttid"]]["pred"] == senses[it["uttid"]]["sense"] for it in det])
        non_so = [it for it in defined if not it["stress_only"]]
        acc = np.array([res[name][it["uttid"]]["pred"] == it["gold"] for it in non_so])
        neither = sum(res[name][it["uttid"]]["pred"] == "neither" for it in items)
        b1 = ClusterBoot(range(len(agree)))
        b2 = ClusterBoot(range(len(acc)))
        out[name] = {
            "lambda": runs.get(name),
            "agreement_misaki": fmt(agree.mean()), "agreement_ci": ci(b1.stats(lambda ix: agree[ix].mean())),
            "n_agreement": int(len(agree)),
            "acc_gold": fmt(acc.mean()), "acc_gold_ci": ci(b2.stats(lambda ix: acc[ix].mean())),
            "n_acc_gold": int(len(acc)), "neither": int(neither), "n_defined": len(defined)}
        print(name, out[name])
    return out


def _kokoro_homograph_redecide(a, gate):
    """The stored run decided again under `gate`, from its own per-item evidence (CPU, no audio).

    The stored items are the 120-item build of the set the run was scored on; their gold readings are read from
    a leaf of that build (`--gold-from`, a gop.txt). The stored run statistics must come out of the stored
    decisions first, or nothing is written."""
    from scripts.score import score_whd_forced_choice as W
    from utils.exc import decide_from_typ
    old = load_json(a.from_json)
    senses = load_json(a.senses)
    so = W.stress_only_set(W.load_inventory())
    gold = {}
    for l in open(a.gold_from, encoding="utf-8"):
        if l.strip() and not l.startswith(("#", "avg ")):
            f = l.split(None, 5)
            gold[f[0]] = f[4]
    res = old["per_item"]
    uttids = list(next(iter(res.values())))
    if set(uttids) - set(gold) or set(uttids) - set(senses):
        raise SystemExit(f"error: {a.gold_from} / {a.senses} do not cover the stored items")
    if any(gold[u].split("_")[0] != senses[u]["homograph"] for u in uttids):
        raise SystemExit(f"error: {a.gold_from} is not a leaf of the build the stored run was scored on")
    items = [{"uttid": u, "gold": gold[u], "stress_only": senses[u]["homograph"] in so} for u in uttids]
    runs = {k: v["lambda"] for k, v in old["runs"].items()}
    print("stored decisions:")
    if _kokoro_homograph_runs(items, res, senses, runs) != old["runs"]:
        raise SystemExit("error: the stored run statistics do not come out of the stored decisions; nothing written")
    new = {}
    for name, per in res.items():
        new[name] = {}
        for u, d in per.items():
            d = dict(d)
            if name == "exc":
                if d.get("typ"):
                    d["pred"] = decide_from_typ(d["typ"], gate)
            elif d["pred"] == "neither" and not gate:
                raise SystemExit(f"error: {name} called {u} `neither`; its scores are not stored, score the audio")
            new[name][u] = d
    print(f"neither gate {'on' if gate else 'off'}:")
    out = {"bench": old["bench"], "n_items": old["n_items"], "runs": _kokoro_homograph_runs(items, new, senses, runs),
           "per_item": new, "labels": old["labels"], "neither_gate": gate,
           "redecided_from": Path(a.from_json).name, "with_gate": {k: v for k, v in old["runs"].items()}}
    dump_json(a.json, out)


def cmd_kokoro_homograph(a):
    from utils.pron import PronScorer, load_audio_16k
    gate = gate_arg(a)
    if a.from_json:
        return _kokoro_homograph_redecide(a, gate)
    items = homograph_items()
    senses = load_json(a.senses)
    wav_dir = Path(a.decode) / "wavs"
    cfg = load_json(a.config)
    scorer = PronScorer(a.config, a.device)
    exc = None
    if Path(a.exc_config).exists() and Path(a.bank).exists():
        from utils.awe import ExemplarBank
        from utils.exc import ExcScorer
        xc = load_json(a.exc_config)
        exc = ExcScorer(scorer, ExemplarBank(a.bank), xc["encoder"], xc["layer"], a.device)
    runs = {"lambda0": 0.0, "config": scorer.lam}
    res = {k: {} for k in runs}
    decision = shipped_decision()
    if decision == "wccn" and gate:
        raise SystemExit("the whitened-centroid decision is not defined with the typicality neither gate on")
    if exc is not None:
        res["exc"] = {}
    for i, it in enumerate(items):
        w = load_audio_16k(wav_dir / f"{it['uttid']}.wav")
        z, lp = scorer.posteriors(w)
        for name, lam in runs.items():
            scorer.lam = lam
            d = scorer.decide_sense(lp, it["text"], it["span"], it["cands"], gold=it["gold"], gate=gate)
            res[name][it["uttid"]] = {"pred": d["pred"], "pmr": d["span_pmr"], "margin": d["margin"]}
        scorer.lam = cfg["lambda"]
        if exc is not None:
            d = exc.sense(w, lp, it["text"], it["span"], it["cands"], gate=gate, decision=decision)
            res["exc"][it["uttid"]] = {"pred": d["pred"] if d else None,
                                       "typ": d["typ"] if d else None, **({"w": d["w"]} if d and d.get("w") else {})}
        if i % 20 == 0:
            print(f"  {i}/{len(items)}", flush=True)
    out = {"bench": "kokoro_homograph_known_answer", "n_items": len(items),
           "runs": _kokoro_homograph_runs(items, res, senses, runs)}
    out["per_item"] = res
    out["labels"] = "misaki G2P sense (known answer by construction); gold = llm-authored WHD sense"
    out["neither_gate"] = gate
    if exc is not None:
        out["exc"] = {"encoder": xc["encoder"], "layer": xc["layer"], "exc_decision": decision}
    dump_json(a.json, out)


# ------------------------------------------------------------------------------- EXC

EXC_DIR = Path(os.environ.get("GOP_EXC_DIR", str(BENCH / "exc")))
EXC_CONFIGS = ["hubert_large:12", "hubert_large:18", "hubert_large:24",
               "whisper_large_v3:16", "whisper_large_v3:24", "whisper_large_v3:32"]


def probe_split(readable):
    """Readable homographs sorted alphabetically: 1st, 3rd, ... are dev; 2nd, 4th, ... are test."""
    hs = sorted(readable)
    return {h: ("dev" if i % 2 == 0 else "test") for i, h in enumerate(hs)}


class LosoBank:
    """Class centroids and calibration tables, optionally leaving one speaker out."""

    def __init__(self, enc, layer, group="hn"):
        from utils.awe import load_group
        self.idx, self.X = load_group(EXC_DIR, group, enc, layer)
        self.rows = collections.defaultdict(list)
        for i, r in enumerate(self.idx):
            if r["qc"] == "ok":
                self.rows[r["cls"]].append(i)
        self.cache = {}

    def get(self, cls, drop_speaker=None):
        from utils.awe import build_bank
        rows = self.rows.get(cls)
        if not rows:
            return None
        if drop_speaker is not None:
            kept = [i for i in rows if self.idx[i]["speaker"] != drop_speaker]
            if len(kept) == len(rows):
                drop_speaker = None
            rows = kept
        key = (cls, drop_speaker)
        if key not in self.cache:
            self.cache[key] = (build_bank(self.X[rows], [cls] * len(rows),
                                          [self.idx[i]["speaker"] for i in rows])[cls]
                               if rows else None)
        return self.cache[key]


def shipped_decision() -> str:
    """The English instrument's `exc_decision` as shipped (typicality unless the file says otherwise)."""
    p = ASSETS / "instrument_en.json"
    return load_json(p).get("exc_decision", "typicality") if p.exists() else "typicality"


class LosoWccn:
    """The whitened-centroid decision (`utils.awe.wccn_directions`) for a WHD probe clip, its reader held out: the
    whitening is fitted on the non-LibriTTS exemplars, so no probe reader shapes it, and a class's mean direction
    leaves out the clip's own LibriTTS speaker. A reading is defined as in `LosoBank`: its class must still be
    usable (exemplar and speaker minimums) without that speaker."""

    def __init__(self, enc, layer, alpha, group="hn"):
        from utils.awe import load_group, wccn_transform
        idx, X = load_group(EXC_DIR, group, enc, layer)
        ok = [i for i, r in enumerate(idx) if r["qc"] == "ok"]
        cls = np.array([idx[i]["cls"] for i in ok])
        spk = np.array([idx[i]["speaker"] for i in ok])
        nl = np.array([idx[i]["corpus"] != "libritts" for i in ok])
        X = X[ok].astype(np.float64)
        self.alpha, self.T = alpha, wccn_transform(X[nl], cls[nl], alpha)
        Z = X @ self.T
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        self.sum, self.n, self.speakers, self.own = {}, {}, {}, {}
        for c in dict.fromkeys(cls.tolist()):
            m = cls == c
            self.sum[c], self.n[c] = Z[m].sum(0), int(m.sum())
            self.speakers[c] = collections.Counter(spk[m].tolist())
        for i in np.flatnonzero(~nl):
            v, k = self.own.get((cls[i], spk[i]), (0.0, 0))
            self.own[(cls[i], spk[i])] = (v + Z[i], k + 1)

    def sense(self, row, x, senses):
        from utils.awe import MIN_EXEMPLARS, MIN_SPEAKERS
        from utils.exc import decide_from_w
        s = f"libritts:{row['speaker']}"
        z = np.asarray(x, np.float64) @ self.T
        z /= np.linalg.norm(z)
        w = {}
        for sense in senses:
            c = f"hom:{sense}"
            if c not in self.sum:
                return None
            v, k = self.own.get((c, s), (0.0, 0))
            if self.n[c] - k < MIN_EXEMPLARS or len(self.speakers[c]) - (k > 0) < MIN_SPEAKERS:
                return None
            m = self.sum[c] - v
            w[sense] = float(z @ (m / np.linalg.norm(m)))
        return {"pred": decide_from_w(w), "w": w}


def load_probe(enc, layer):
    idx = [json.loads(l) for l in open(EXC_DIR / "probe_index.jsonl", encoding="utf-8")]
    X = np.load(EXC_DIR / f"probe_awe_{enc}_L{layer}.npz")["x"].astype(np.float32)
    return idx, X


def exc_sense_probe(bank: LosoBank, row, x, senses, gate: bool = True):
    """EXC decision for one probe utterance with the LibriTTS speaker left out; None if undefined.
    `gate=False`: without the typicality `neither` gate (instrument file `neither_gate: false`)."""
    from utils.awe import typicality
    from utils.exc import decide_from_typ
    typ = {}
    for w in senses:
        b = bank.get(f"hom:{w}", f"libritts:{row['speaker']}")
        if b is None or not b["usable"]:
            return None
        typ[w] = typicality(b["D"], b["gm"], x)
    return {"pred": decide_from_typ(typ, gate), "typ": typ}


def _select_one(cfg):
    from scripts.score import score_whd_forced_choice as W
    enc, layer = cfg.split(":")
    layer = int(layer)
    inv = W.load_inventory()
    rows, readable = W.probe_rows(W.DEFAULT_LABELS)
    split = probe_split(readable)
    idx, X = load_probe(enc, layer)
    bank = LosoBank(enc, layer)
    hit = n = undefined = 0
    for r, x in zip(idx, X):
        if split.get(r["homograph"]) != "dev":
            continue
        if r["qc"] != "ok":
            undefined += 1
            continue
        d = exc_sense_probe(bank, r, x, [c["wordid"] for c in inv[r["homograph"]]])
        if d is None:
            undefined += 1
            continue
        n += 1
        hit += int(d["pred"] == r["gold"])
    return cfg, {"acc": hit / max(n, 1), "n": n, "undefined": undefined}


def cmd_exc_select(a):
    import multiprocessing as mp
    cfgs = a.configs.split(",")
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(len(cfgs), a.workers)) as pool:
        res = dict(pool.map(_select_one, cfgs))
    for c in cfgs:
        print(f"  {c:22s} dev acc {res[c]['acc']:.4f} (n={res[c]['n']}, undefined {res[c]['undefined']})")
    best = max(cfgs, key=lambda c: (round(res[c]["acc"], 6), -cfgs.index(c)))
    enc, layer = best.split(":")
    dump_json(a.out, {"encoder": enc, "layer": int(layer), "K": 4,
                      "dev_grid": {c: {"acc": fmt(res[c]["acc"]), "n": res[c]["n"],
                                       "undefined": res[c]["undefined"]} for c in cfgs},
                      "selected_on": "WHD probe dev homographs, EXC sense accuracy"})
    print("selected", best)


def cmd_exc_whd(a):
    from scripts.score import score_whd_forced_choice as W
    xc = load_json(a.exc_config)
    enc, layer = xc["encoder"], xc["layer"]
    inv = W.load_inventory()
    rows, readable = W.probe_rows(W.DEFAULT_LABELS)
    split = probe_split(readable)
    so = W.stress_only_set(inv)
    ctc = {o["utt_id"]: o["pred"] for o in load_json(a.ctc_json)["per_utt"]}
    idx, X = load_probe(enc, layer)
    from utils.exc import decide_from_typ
    gate = gate_arg(a)
    decision = a.exc_decision or shipped_decision()
    if decision == "wccn" and gate:
        raise SystemExit("the whitened-centroid decision is not defined with the typicality neither gate on")
    bank = LosoWccn(enc, layer, a.wccn_alpha) if decision == "wccn" else LosoBank(enc, layer)
    rec = []
    for r, x in zip(idx, X):
        h = r["homograph"]
        if split[h] != "test" and h not in so:      # only test and stress-only rows are reported below
            continue
        d = None
        if r["qc"] == "ok":
            senses = [c["wordid"] for c in inv[h]]
            d = bank.sense(r, x, senses) if decision == "wccn" else exc_sense_probe(bank, r, x, senses, gate=gate)
        rec.append({"utt": r["utt_id"], "homograph": h, "split": split[h], "stress_only": h in so,
                    "gold": r["gold"], "exc": d["pred"] if d else None, "ctc": ctc.get(r["utt_id"]),
                    "exc_gated": decide_from_typ(d["typ"]) if d and decision != "wccn" else None,
                    "speaker": r["speaker"]})
    test = [r for r in rec if r["split"] == "test" and not r["stress_only"]]
    cov = [r for r in test if r["exc"] is not None and r["ctc"] is not None]
    e = np.array([r["exc"] == r["gold"] for r in cov], float)
    c = np.array([r["ctc"] == r["gold"] for r in cov], float)
    boot = ClusterBoot(range(len(cov)))
    re_, rc_ = boot.stats(lambda ix: e[ix].mean()), boot.stats(lambda ix: c[ix].mean())
    delta = re_ - rc_
    so_rows = [r for r in rec if r["stress_only"] and r["exc"] is not None]
    so_hit = np.array([r["exc"] == r["gold"] for r in so_rows], float)
    sb = ClusterBoot(range(len(so_rows)))
    out = {"bench": "whd_probe_exc_vs_ctc", "encoder": enc, "layer": layer,
           "n_test_utts": len(test), "n_covered": len(cov), "coverage": fmt(len(cov) / max(len(test), 1)),
           "acc_exc": fmt(e.mean()), "acc_exc_ci": ci(re_),
           "acc_ctc": fmt(c.mean()), "acc_ctc_ci": ci(rc_),
           "delta": fmt(e.mean() - c.mean()), "delta_ci": ci(delta),
           "exc_beats_ctc": bool(np.percentile(delta, 2.5) > 0),
           "stress_only": {"n": len(so_rows), "acc": fmt(so_hit.mean()) if len(so_rows) else None,
                           "ci": ci(sb.stats(lambda ix: so_hit[ix].mean())) if len(so_rows) else [None, None],
                           "n_total": sum(r["stress_only"] for r in rec),
                           "homographs": sorted({r["homograph"] for r in so_rows})},
           "labels": "llm-authored (WHD probe, frozen 2026-09)"}
    if decision == "wccn":
        out["neither_gate"] = False
        out["exc_decision"] = "wccn"
        out["wccn"] = {"alpha": a.wccn_alpha, "held_out": "whitening fitted on the non-LibriTTS exemplars; the clip's "
                                                          "own LibriTTS speaker left out of the class directions"}
    elif not gate:
        out["neither_gate"] = False
        g = np.array([r["exc_gated"] == r["gold"] for r in cov], float)      # same typicalities, gate on
        out["with_gate"] = {"acc_exc": fmt(g.mean()), "n_neither": int(sum(r["exc_gated"] == "neither" for r in cov)),
                            "neither_gold_would_have_won": int(sum(r["exc_gated"] == "neither" and r["exc"] == r["gold"]
                                                                   for r in cov))}
        out["minus_gated"] = {"delta": fmt(e.mean() - g.mean()),
                              "ci": ci(boot.stats(lambda ix: e[ix].mean() - g[ix].mean()))}
    dump_json(a.json, out)
    print(json.dumps({k: v for k, v in out.items() if k != "stress_only"}))
    print("stress-only:", out["stress_only"])


# ---------------------------------------------------------------- word-level (EXC vs CTC)

def _norm_word(w):
    from scripts.prep.mine_pron_exemplars import TOKEN_RE, norm
    t = TOKEN_RE.findall(norm(w))
    return t[0] if len(t) == 1 else None


def _word_awes(wavs, spans_by_key, word_ranges_by_key, wanted, enc, layer, device):
    """{(key, word_idx): awe} for the words in `wanted[key]` (set of word indices)."""
    from utils.awe import AweEncoder, awe
    from utils.pron import word_span_seconds
    e = AweEncoder(enc, [layer], device)
    out = {}
    for n, (key, wav) in enumerate(wavs):
        ws = wanted.get(key)
        if not ws:
            continue
        res = spans_by_key[key]
        dur = wav.shape[0] / 16000
        frames = None
        for wi in ws:
            a, b = word_ranges_by_key[key][wi]
            if b <= a:
                continue
            ts = word_span_seconds(res["spans"], None, list(range(a, b)), dur, res["T"])
            if ts is None or (ts[1] - ts[0]) < 0.06:
                continue
            if frames is None:
                frames, off = e.frames(wav, (ts[0] + ts[1]) / 2)
            out[(key, wi)] = awe(frames[layer], ts[0], ts[1], 4, off)
        if n % 500 == 0:
            print(f"  word awes {n}", flush=True)
    return out


def _word_scores(us, unit_ids):
    """CTC word score per method from the unit scores of one word."""
    out = {}
    for m, v in us.items():
        x = v[unit_ids]
        x = x[np.isfinite(x)] if m != OURS else x[np.isfinite(x)]
        out[m] = (x.min() if m == OURS else x.mean()) if len(x) else np.nan
    return out


def _fit_poly(x_tr, y_tr, x_te):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import PolynomialFeatures
    pf = PolynomialFeatures(2)
    lr = LinearRegression().fit(pf.fit_transform(x_tr[:, None]), y_tr)
    return lr.predict(pf.transform(x_te[:, None]))


def _exc_words_so762(a):
    from utils.awe import ExemplarBank
    from utils.pron import Calibration, IpaTokenizer, load_audio_16k, load_vocab
    cfg = load_json(a.config)
    xc = load_json(a.exc_config)
    cal = Calibration(REPO / cfg["calibration"])
    tok = IpaTokenizer(load_vocab())
    bank = ExemplarBank(a.word_bank)
    raw = pickle.load(open(BENCH / "cache_so762.pkl", "rb"))
    items = so762_items(True)
    canon = {it["key"]: so762_canon(it, tok) for it in items}
    # word -> unit ids and label ranges, covered words only
    wanted, units_of, ranges = collections.defaultdict(set), {}, {}
    for it in items:
        k = it["key"]
        if k not in raw or "error" in raw[k]:
            continue
        labels, ul, meta = canon[k]
        by_w = collections.defaultdict(list)
        for ui, mt in enumerate(meta):
            by_w[mt["word"]].append(ui)
        rng = []
        for wi, w in enumerate(it["words"]):
            uis = by_w.get(wi, [])
            ls = [l for ui in uis for l in ul[ui]]
            rng.append((min(ls), max(ls) + 1) if ls else (0, 0))
            nw = _norm_word(w["text"])
            if nw and bank.usable(f"word:{nw}") and uis:
                wanted[k].add(wi)
        ranges[k] = rng
        units_of[k] = by_w
    pk = BENCH / "so762_word_awe.pkl"
    if pk.exists() and not a.recompute:
        awes = pickle.load(open(pk, "rb"))
    else:
        wavs = ((it["key"], load_audio_16k(it["audio"])) for it in items if it["key"] in wanted)
        awes = _word_awes(wavs, raw, ranges, wanted, xc["encoder"], xc["layer"], a.device)
        pickle.dump(awes, open(pk, "wb"))
    rows = []
    for it in items:
        k = it["key"]
        if k not in raw or "error" in raw[k]:
            continue
        labels, ul, meta = canon[k]
        us = unit_method_scores(raw[k], labels, ul, cal, tok.inv, cfg, None)
        for wi, w in enumerate(it["words"]):
            x = awes.get((k, wi))
            nw = _norm_word(w["text"])
            if x is None or not nw:
                continue
            ws = _word_scores(us, units_of[k][wi])
            ws["exc"] = bank.typ(f"word:{nw}", x)
            rows.append({"key": k, "split": it["split"], "y": w["accuracy"], "scores": ws})
    return rows


def _word_metrics(rows, names, y_key="y", pos_fn=None, title=""):
    """Test PCC (global deg-2 fit on covered train words) and AUC for each score name."""
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    yte = np.array([r[y_key] for r in te], float)
    pos = np.array([pos_fn(r) for r in te], bool)
    boot = ClusterBoot([r["key"] for r in te])
    out, reps = {}, {}
    for m in names:
        xtr = np.array([r["scores"][m] for r in tr], float)
        xte = np.array([r["scores"][m] for r in te], float)
        ok = np.isfinite(xtr)
        pred = _fit_poly(xtr[ok], np.array([r[y_key] for r in tr], float)[ok], np.nan_to_num(xte, nan=np.nanmin(xtr)))
        bad = -np.nan_to_num(xte, nan=np.nanmin(xtr))
        reps[m] = {"pcc": boot.stats(lambda ix, pred=pred: pearson(pred[ix], yte[ix])),
                   "auc": boot.stats(lambda ix, bad=bad: auc(bad[ix], pos[ix]))}
        out[m] = {"pcc": fmt(pearson(pred, yte)), "pcc_ci": ci(reps[m]["pcc"]),
                  "auc": fmt(auc(bad, pos)), "auc_ci": ci(reps[m]["auc"])}
    return out, reps, {"n_train": len(tr), "n_test": len(te), "n_test_pos": int(pos.sum())}


def cmd_exc_words(a):
    if a.bench == "so762":
        rows = _exc_words_so762(a)
        names = BASELINES + [OURS, "exc"]
        out, reps, n = _word_metrics(rows, names, "y", lambda r: r["y"] <= 5)
        best = {k: max(BASELINES, key=lambda m: out[m][k] if out[m][k] is not None else -9)
                for k in ("pcc", "auc")}
        vs = {}
        for k in ("pcc", "auc"):
            d = reps["exc"][k] - reps[best[k]][k]
            vs[f"exc_vs_best_ctc_baseline_{k}"] = {"vs": best[k], "delta": fmt(out["exc"][k] - out[best[k]][k]),
                                                   "ci": ci(d), "beats": bool(np.nanpercentile(d, 2.5) > 0)}
            d2 = reps["exc"][k] - reps[OURS][k]
            vs[f"exc_vs_gop_sf_pc_{k}"] = {"delta": fmt(out["exc"][k] - out[OURS][k]), "ci": ci(d2),
                                           "beats": bool(np.nanpercentile(d2, 2.5) > 0)}
        # coverage: share of so762 test words that have a usable word class
        res = {"bench": "speechocean762_word_exc", "covered": n, "methods": out, **vs,
               "n_covered_words": len(rows), "labels": "human word accuracy 0-10; positive = accuracy <= 5",
               "note": "L2 English human audio; covered = words with a usable in-the-wild exemplar class; "
                       "all methods scored on the same covered words"}
        dump_json(a.json, res)
        for m in names:
            print(f"  {m:18s} PCC {out[m]['pcc']} {out[m]['pcc_ci']}  AUC {out[m]['auc']} {out[m]['auc_ci']}")
        print(json.dumps(vs))
    else:
        _exc_words_inject(a)


def _inject_word_rows(a):
    """Per-rendition word scores (every CTC method plus EXC) of the edited word in `v`/`k`/`d` renditions and the same
    word in the faithful `c` renditions, test sentences, words with a usable human class."""
    from utils.awe import ExemplarBank
    from utils.pron import Calibration, IpaTokenizer, load_audio_16k, load_vocab, misaki_to_ipa
    cfg = load_json(a.config)
    xc = load_json(a.exc_config)
    cal = Calibration(REPO / cfg["calibration"])
    tok = IpaTokenizer(load_vocab())
    bank = ExemplarBank(a.word_bank)
    raw = pickle.load(open(BENCH / "cache_inject.pkl", "rb"))
    man = [json.loads(l) for l in open(ASSETS / "kokoro_inject_en.jsonl", encoding="utf-8")]
    man = [r for r in man if r["split"] == "test" and r["uttid"] in raw and "error" not in raw[r["uttid"]]]
    canon, wanted, ranges = {}, collections.defaultdict(set), {}
    tw = {}
    for r in man:
        sid = r["sent_id"]
        if sid not in canon:
            labels, ul = [], []
            for u in r["units"]:
                ids = tok(misaki_to_ipa(u))
                ul.append(list(range(len(labels), len(labels) + len(ids))))
                labels += ids
            canon[sid] = (labels, ul)
        if r["kind"] == "c":
            continue
    # the edited word of a sentence, from any edited rendition
    edited = {}
    for r in man:
        if r["kind"] != "c" and r["target_unit"] is not None:
            edited[r["sent_id"]] = r["unit_word"][r["target_unit"]]
    sel = []
    for r in man:
        sid = r["sent_id"]
        if sid not in edited:
            continue
        nw = _norm_word(r["words"][edited[sid]])
        if not nw or not bank.usable(f"word:{nw}"):
            continue
        uis = [i for i, w in enumerate(r["unit_word"]) if w == edited[sid]]
        labels, ul = canon[sid]
        ls = [l for ui in uis for l in ul[ui]]
        if not ls:
            continue
        ranges[r["uttid"]] = {0: (min(ls), max(ls) + 1)}
        wanted[r["uttid"]].add(0)
        sel.append((r, nw, uis))
    pk = BENCH / "inject_word_awe.pkl"
    if pk.exists() and not a.recompute:
        awes = pickle.load(open(pk, "rb"))
    else:
        wavs = ((r["uttid"], load_audio_16k(REPO / r["wav"])) for r, _, _ in sel)
        awes = _word_awes(wavs, raw, ranges, wanted, xc["encoder"], xc["layer"], a.device)
        pickle.dump(awes, open(pk, "wb"))
    rows = []
    for r, nw, uis in sel:
        x = awes.get((r["uttid"], 0))
        if x is None:
            continue
        labels, ul = canon[r["sent_id"]]
        us = unit_method_scores(raw[r["uttid"]], labels, ul, cal, tok.inv, cfg, None)
        ws = _word_scores(us, uis)
        ws["exc"] = bank.typ(f"word:{nw}", x)
        rows.append({"cluster": (r["sent_id"], r["voice"]), "pos": r["kind"] != "c", "kind": r["kind"],
                     "scores": ws})
    return rows


def _exc_words_inject(a):
    rows = _inject_word_rows(a)
    names = BASELINES + [OURS, "exc"]
    y = np.array([r["pos"] for r in rows], bool)
    boot = ClusterBoot([r["cluster"] for r in rows])
    out, reps = {}, {}
    for m in names:
        x = np.array([r["scores"][m] for r in rows], float)
        fill = np.nanmin(x) if np.isfinite(x).any() else 0.0
        bad = -np.nan_to_num(x, nan=fill)
        reps[m] = boot.stats(lambda ix, bad=bad: auc(bad[ix], y[ix]))
        out[m] = {"auc": fmt(auc(bad, y)), "ci": ci(reps[m])}
    best = max(BASELINES, key=lambda m: out[m]["auc"] if out[m]["auc"] is not None else -9)
    d = reps["exc"] - reps[best]
    d2 = reps["exc"] - reps[OURS]
    res = {"bench": "kokoro_inject_word_exc", "n_pos": int(y.sum()), "n_neg": int((~y).sum()), "methods": out,
           "exc_vs_best_ctc_baseline": {"vs": best, "delta": fmt(out["exc"]["auc"] - out[best]["auc"]),
                                        "ci": ci(d), "beats": bool(np.percentile(d, 2.5) > 0)},
           "exc_vs_gop_sf_pc": {"delta": fmt(out["exc"]["auc"] - out[OURS]["auc"]), "ci": ci(d2),
                                "beats": bool(np.percentile(d2, 2.5) > 0)},
           "note": "synthetic (Kokoro) audio; test sentences; words with a usable human exemplar class only"}
    dump_json(a.json, res)
    for m in names:
        print(f"  {m:18s} word AUC {out[m]['auc']} {out[m]['ci']}")
    print(json.dumps({k: res[k] for k in ("exc_vs_best_ctc_baseline", "exc_vs_gop_sf_pc")}))


def cmd_instrument(a):
    from utils.awe import ExemplarBank
    whd = load_json(a.exc_whd)
    so = whd["stress_only"]
    lo = whd["delta_ci"][0]
    xc = load_json(a.exc_config)
    bank = ExemplarBank(a.bank)
    hom = [c for c in bank.classes if c.startswith("hom:")]
    usable = [c for c in hom if bank.usable(c)]
    nc = sum(1 for c in usable if bank.info(c).get("nc"))
    out = {"homograph_winner": "exc" if (lo is not None and lo > 0) else "ctc",
           "stress_only_exc": bool(so["ci"][0] is not None and so["ci"][0] > 0.5),
           "exc_config": str(Path(a.exc_config).relative_to(REPO)) if Path(a.exc_config).is_absolute() else a.exc_config,
           "exc_bank": str(Path(a.bank).relative_to(REPO)) if Path(a.bank).is_absolute() else a.bank,
           "exc_bank_sha256": bank.sha256,
           "evidence": {"exc_minus_ctc_delta": whd["delta"], "delta_ci": whd["delta_ci"],
                        "stress_only_acc": so["acc"], "stress_only_ci": so["ci"], "stress_only_n": so["n"],
                        "n_sense_classes": len(hom), "n_sense_classes_usable": len(usable), "n_sense_classes_nc": nc,
                        "encoder": xc["encoder"], "layer": xc["layer"],
                        **({"neither_gate": False} if whd.get("neither_gate") is False else {})},
           "rule": "homograph_winner=exc iff 2.5th pct of (acc_EXC - acc_CTC) on WHD test > 0; "
                   "stress_only_exc iff the stress-only accuracy CI lower bound > 0.5",
           "date": __import__("datetime").date.today().isoformat()}
    # the `neither` gate switch is a later decision recorded in the same file: a rerun keeps it
    if Path(a.out).exists():
        out.update({k: v for k, v in load_json(a.out).items()
                    if k.startswith(("neither_gate", "evidence_with_gate"))})
    dump_json(a.out, out)
    print(json.dumps(out["evidence"]), out["homograph_winner"], out["stress_only_exc"])


# ------------------------------------------------------------------------------ report

def _cell(d, key="auc", ci_key="ci", nd=3):
    if not d or d.get(key) is None:
        return "-"
    c = d.get(ci_key) or [None, None]
    return f"{d[key]:.{nd}f} [{c[0]:.{nd}f}, {c[1]:.{nd}f}]" if c[0] is not None else f"{d[key]:.{nd}f}"


def _delta(d, nd=3):
    if not d:
        return "-"
    c = d["ci"]
    flag = "**beats**" if d.get("beats") else "does not beat"
    vs = f" vs `{d['vs']}`" if d.get("vs") else ""
    return f"{d['delta']:+.{nd}f} [{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]{vs} ({flag})"


def _whd_acc(path, split_filter):
    """(acc, ci, n) of a WHD run json restricted to gateable homographs and a split."""
    from scripts.score import score_whd_forced_choice as W
    j = load_json(path)
    inv = W.load_inventory()
    _, readable = W.probe_rows(W.DEFAULT_LABELS)
    split = probe_split(readable)
    so = W.stress_only_set(inv)
    rows = [o for o in j["per_utt"] if o["homograph"] not in so and split_filter(split[o["homograph"]])]
    hit = np.array([o["pred"] == o["gold"] for o in rows], float)
    b = ClusterBoot(range(len(hit)))
    return fmt(hit.mean()), ci(b.stats(lambda ix: hit[ix].mean())), len(hit), j.get("neither_rate"), j


def cmd_report(a):
    g = lambda n: load_json(ASSETS / n) if (ASSETS / n).exists() else None  # noqa: E731
    inj, so, xw_so, xw_inj = g("bench_inject_en.json"), g("bench_so762_en.json"), \
        g("bench_exc_so762_en.json"), g("bench_exc_inject_en.json")
    xwhd, kh = g("bench_exc_whd_en.json"), g("bench_kokoro_homograph_en.json")
    merged = {n: g(n) for n in ("bench_inject_en.json", "bench_so762_en.json", "bench_exc_so762_en.json",
                                "bench_exc_inject_en.json", "bench_exc_whd_en.json",
                                "bench_kokoro_homograph_en.json", "whd_legacy_en.json", "whd_gop_en.json",
                                "instrument_en.json", "config_en.json", "exc_config_en.json")}
    # the runs with the `neither` gate, kept beside the instrument as shipped once the gate was dropped
    xwhd_g, kh_g = g("bench_exc_whd_en_gated.json"), g("bench_kokoro_homograph_en_gated.json")
    merged.update({n: v for n, v in (
        ("bench_exc_whd_en_gated.json", xwhd_g),
        ("bench_kokoro_homograph_en_gated.json", {k: v for k, v in (kh_g or {}).items() if k != "per_item"})) if v})
    for k in list(merged):
        if k.startswith("whd_") and merged[k]:
            merged[k] = {kk: vv for kk, vv in merged[k].items() if kk != "per_utt"}
    dump_json(ASSETS / "bench_en.json", merged)
    L = ["# GOP / EXC benchmark tables (en)", "",
         "Every cell is a point estimate with a 95% cluster-bootstrap CI (2000 resamples, rng 20261026). "
         "Higher is better. `labels: llm-authored` applies to every WHD-probe number.", ""]
    L += ["## Table A. Phone level", "",
          "| method | so762 AUC | so762 Kaldi PCC | so762 global PCC | inject phone AUC | inject utterance AUC |",
          "|---|---|---|---|---|---|"]
    for m in METHODS + ["wer"]:
        r = [f"`{m}`" + (" (ours)" if m == OURS else "")]
        sm = so["methods"].get(m) if so else None
        r += [_cell(sm, "auc", "auc_ci"), _cell(sm, "kaldi_pcc", "kaldi_ci"), _cell(sm, "global_pcc", "global_ci")]
        r += [_cell(inj["phone"].get(m) if inj else None), _cell(inj["utterance"].get(m) if inj else None)]
        L.append("| " + " | ".join(r) + " |")
    if so and inj:
        v = so["vs_best_baseline"]
        L.append("| **ours - best baseline** | " + " | ".join([
            _delta(v["auc"]), _delta(v["kaldi_pcc"]), _delta(v["global_pcc"]),
            _delta(inj["phone_vs_best_baseline"]), _delta(inj["utterance_vs_best_baseline"])]) + " |")
    L += ["", "Notes: so762 = speechocean762 (L2 English, human audio; the only fitted part is a 1-D polynomial "
          "map fitted on its train split). inject = Kokoro single-phone edits (synthetic audio). "
          "`wer` is the utterance-level WER of the Qwen3-ASR transcript.", ""]
    L += ["## Table B. Word level (words with a usable human exemplar class)", "",
          "| method | so762 word PCC | so762 word AUC | inject word AUC |", "|---|---|---|---|"]
    for m in ["exc"] + BASELINES + [OURS]:
        r = [f"`{m}`" + (" (ours, EXC)" if m == "exc" else " (ours)" if m == OURS else "")]
        r += [_cell(xw_so["methods"].get(m) if xw_so else None, "pcc", "pcc_ci"),
              _cell(xw_so["methods"].get(m) if xw_so else None, "auc", "auc_ci"),
              _cell(xw_inj["methods"].get(m) if xw_inj else None)]
        L.append("| " + " | ".join(r) + " |")
    if xw_so and xw_inj:
        L.append("| **EXC - best CTC baseline** | " + " | ".join([
            _delta(xw_so.get("exc_vs_best_ctc_baseline_pcc")), _delta(xw_so.get("exc_vs_best_ctc_baseline_auc")),
            _delta(xw_inj.get("exc_vs_best_ctc_baseline"))]) + " |")
        L.append("| **EXC - GOP-SF-PC** | " + " | ".join([
            _delta(xw_so.get("exc_vs_gop_sf_pc_pcc")), _delta(xw_so.get("exc_vs_gop_sf_pc_auc")),
            _delta(xw_inj.get("exc_vs_gop_sf_pc"))]) + " |")
        L.append(f"\nCoverage: so762 {xw_so['covered']['n_test']} test words / {xw_so['covered']['n_train']} train words "
                 f"with a usable class; inject {xw_inj['n_pos']} edited + {xw_inj['n_neg']} faithful renditions.")
    L += ["", "## Table C. Heteronym sense decision", "",
          "| instrument | WHD probe acc, test homographs | WHD probe acc, all gateable | Kokoro agreement (misaki) | Kokoro acc vs gold | neither rate | stress-only acc |",
          "|---|---|---|---|---|---|---|"]
    runs = []
    for label, f in (("legacy CTC NLL (2026-09)", "whd_legacy_en.json"), ("GOP-SF-PC forced choice + neither gate", "whd_gop_en.json")):
        if (ASSETS / f).exists():
            runs.append((label, f))
    khr = kh["runs"] if kh else {}
    for label, f in runs:
        t = _whd_acc(ASSETS / f, lambda s: s == "test")
        al = _whd_acc(ASSETS / f, lambda s: True)
        kk = khr.get("config") if "GOP" in label else None
        L.append(f"| {label} | {t[0]:.3f} [{t[1][0]:.3f}, {t[1][1]:.3f}] (n={t[2]}) | "
                 f"{al[0]:.3f} [{al[1][0]:.3f}, {al[1][1]:.3f}] (n={al[2]}) | "
                 f"{_cell(kk, 'agreement_misaki', 'agreement_ci') if kk else '-'} | "
                 f"{_cell(kk, 'acc_gold', 'acc_gold_ci') if kk else '-'} | {al[3]} | not scoreable |")
    def exc_row(label, xw, kruns):
        ke = (kruns or {}).get("exc")
        so_ = xw["stress_only"]
        L.append(f"| {label} | {_cell({'a': xw['acc_exc'], 'c': xw['acc_exc_ci']}, 'a', 'c')} "
                 f"(n={xw['n_covered']}, coverage {xw['coverage']}) | - | "
                 f"{_cell(ke, 'agreement_misaki', 'agreement_ci') if ke else '-'} | "
                 f"{_cell(ke, 'acc_gold', 'acc_gold_ci') if ke else '-'} | - | "
                 f"{_cell({'a': so_['acc'], 'c': so_['ci']}, 'a', 'c')} (n={so_['n']}) |")
    if xwhd:
        no_gate = xwhd.get("neither_gate") is False
        exc_row("EXC (exemplar centroid)" + (", no `neither` gate (as shipped)" if no_gate else ""), xwhd, khr)
        if no_gate and xwhd_g:
            exc_row("EXC with the `neither` gate (as shipped until "
                    f"{((merged['instrument_en.json'] or {}).get('neither_gate_change') or {}).get('date', '?')})",
                    xwhd_g, kh_g["runs"] if kh_g else None)
        L.append(f"\nEXC - CTC on the same covered test utterances: {xwhd['delta']:+.3f} "
                 f"[{xwhd['delta_ci'][0]:+.3f}, {xwhd['delta_ci'][1]:+.3f}] "
                 f"(CTC {xwhd['acc_ctc']:.3f}, EXC {xwhd['acc_exc']:.3f}).")
        if no_gate and xwhd.get("with_gate"):
            wg, mg = xwhd["with_gate"], xwhd["minus_gated"]
            L.append(f"\nEXC without - with the `neither` gate, same utterances and typicalities: {mg['delta']:+.4f} "
                     f"[{mg['ci'][0]:+.4f}, {mg['ci'][1]:+.4f}]; the gate called {wg['n_neither']} of them `neither`, "
                     f"{wg['neither_gold_would_have_won']} with the gold reading ahead.")
            if (ASSETS / "whd_gop_en.json").exists():
                from scripts.score import score_whd_forced_choice as W
                jw = load_json(ASSETS / "whd_gop_en.json")
                sp, so_set = probe_split(W.probe_rows(W.DEFAULT_LABELS)[1]), W.stress_only_set(W.load_inventory())
                ne = [o for o in jw["per_utt"] if o["pred"] == "neither" and o["homograph"] not in so_set]
                L[-1] += (f" The CTC rows were run with the forced choice's own gate, which fired on {len(ne)} of its "
                          f"{jw['n_gateable']} gateable utterances, {sum(sp[o['homograph']] == 'test' for o in ne)} "
                          "of them on a test homograph.")
    (ASSETS / "bench_en.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {ASSETS / 'bench_en.md'}")


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inject")
    p.add_argument("--manifest", default=str(ASSETS / "kokoro_inject_en.jsonl"))
    p.add_argument("--calibration", default=str(ASSETS / "calibration_en.json"))
    p.add_argument("--config-out", default=str(ASSETS / "config_en.json"))
    p.add_argument("--json", default=str(ASSETS / "bench_inject_en.json"))
    p.add_argument("--wer-dir", default=str(BENCH / "kokoro_inject" / "en"))
    p.add_argument("--devices", default="cuda:0")
    p.add_argument("--recompute", action="store_true")
    p = sub.add_parser("so762")
    p.add_argument("--config", default=str(ASSETS / "config_en.json"))
    p.add_argument("--calibration", default=None)
    p.add_argument("--json", default=str(ASSETS / "bench_so762_en.json"))
    p.add_argument("--devices", default="cuda:0")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--recompute", action="store_true")
    p = sub.add_parser("kokoro-homograph")
    p.add_argument("--config", default=str(ASSETS / "config_en.json"))
    p.add_argument("--senses", default=str(ASSETS / "kokoro_homograph_senses_en.json"))
    p.add_argument("--exc-config", default=str(ASSETS / "exc_config_en.json"))
    p.add_argument("--bank", default=str(ASSETS / "exc_bank_en.npz"))
    p.add_argument("--decode", default=str(REPO / "results" / "kokoro" / "homograph_clean" / "en"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default=None, help="default: bench_kokoro_homograph_en.json under the shipped gate "
                                                "setting, bench_kokoro_homograph_en_gated.json / _nogate.json otherwise")
    p.add_argument("--neither-gate", choices=["on", "off"], default=None,
                   help="the `neither` gate (default: as shipped, instrument_en.json)")
    p.add_argument("--from-json", default=None,
                   help="decide a stored run again from its per-item evidence instead of scoring audio")
    p.add_argument("--gold-from", default=None,
                   help="--from-json: gop.txt of a leaf of the build the stored run was scored on (gold readings)")
    p = sub.add_parser("exc-select")
    p.add_argument("--configs", default=",".join(EXC_CONFIGS))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=str(ASSETS / "exc_config_en.json"))
    p = sub.add_parser("exc-whd")
    p.add_argument("--exc-config", default=str(ASSETS / "exc_config_en.json"))
    p.add_argument("--ctc-json", default=str(ASSETS / "whd_gop_en.json"))
    p.add_argument("--json", default=None, help="default: bench_exc_whd_en.json under the shipped gate setting, "
                                                "bench_exc_whd_en_gated.json / _nogate.json otherwise")
    p.add_argument("--neither-gate", choices=["on", "off"], default=None,
                   help="the typicality `neither` gate (default: as shipped, instrument_en.json)")
    p.add_argument("--exc-decision", choices=["typicality", "wccn"], default=None,
                   help="how EXC picks the reading (default: as shipped, instrument_en.json `exc_decision`)")
    p.add_argument("--wccn-alpha", type=float, default=0.5)
    p = sub.add_parser("exc-words")
    p.add_argument("--bench", choices=["so762", "inject"], required=True)
    p.add_argument("--config", default=str(ASSETS / "config_en.json"))
    p.add_argument("--exc-config", default=str(ASSETS / "exc_config_en.json"))
    p.add_argument("--word-bank", default=str(EXC_DIR / "word_bank_en.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--json", default=None)
    p = sub.add_parser("instrument")
    p.add_argument("--exc-whd", default=str(ASSETS / "bench_exc_whd_en.json"))
    p.add_argument("--exc-config", default=str(ASSETS / "exc_config_en.json"))
    p.add_argument("--bank", default=str(ASSETS / "exc_bank_en.npz"))
    p.add_argument("--out", default=str(ASSETS / "instrument_en.json"))
    p = sub.add_parser("report")
    p.add_argument("--out", default=str(ASSETS / "bench_en.md"))
    a = ap.parse_args()
    if a.cmd in ("exc-whd", "kokoro-homograph") and a.json is None:
        stem = {"exc-whd": "bench_exc_whd_en", "kokoro-homograph": "bench_kokoro_homograph_en"}[a.cmd]
        g = gate_arg(a)
        a.json = str(ASSETS / (f"{stem}.json" if g == shipped_gate() else f"{stem}_{'gated' if g else 'nogate'}.json"))
    if a.cmd == "exc-words" and a.json is None:
        a.json = str(ASSETS / f"bench_exc_{a.bench}_en.json")
    {"inject": cmd_inject, "so762": cmd_so762, "kokoro-homograph": cmd_kokoro_homograph,
     "exc-select": cmd_exc_select, "exc-whd": cmd_exc_whd, "exc-words": cmd_exc_words,
     "instrument": cmd_instrument, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
