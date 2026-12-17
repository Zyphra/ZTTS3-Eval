#!/usr/bin/env python3
"""Acquisition curves of the quanta probes along a training-step arm -> scripts/results_doc/_cache/quanta.json.

Reads `results/<system>/likelihood_quanta_en/likelihood_pairs.jsonl` (`scripts/score/score_likelihood.py --mode
minimal_pairs` on `data/quanta_probes/en/pairs.jsonl`) for every point of the arm (`assets/scaling_arms.json`,
x = `step`), the probe set's provenance (quantum titles, skills, families) and, when present, the training-data
frequencies `scripts/results_doc/_cache/quanta_freq_en.json` (`scripts/prep/extract_quanta_freq.py`, internal).

Per quantum and checkpoint: `acc` = share of pairs whose first-codebook NLL window margin (`delta_cb0_win`, foil -
correct, summed over the same number of frames on both sides from the target's start: most quanta contrast
readings of different length, which the plain span margin turns into a length preference) is positive, with a
pair-bootstrap 95% CI, and the mean margin. Only pairs scored at every checkpoint count, so a curve never mixes
item sets.

Acquisition fit: acc against log10(step), a 4-parameter logistic lo + (hi - lo) / (1 + exp(-(x - x50) / s))
(least squares; 0 <= lo <= hi <= 1, s in [0.02, 2] decades): `t50` = 10**x50, `width` = the 10-90% rise in decades
(2 s ln 9), and a pair-bootstrap CI of t50. Status:
  acquired_before  acc >= 0.8 at the first checkpoint;
  acquired         rose (last-two minus first-two mean acc > 3 bootstrap SE) and acc >= 0.8 at the last;
  acquiring        rose, last acc < 0.8;
  not_acquired     no rise and last acc < 0.5;
  flat             no rise, last acc 0.5-0.8.
t50 is reported for `acquired` / `acquiring` only.

Per pair: the stable flip step (first checkpoint from which its margin stays positive); per quantum `coherence` =
IQR of log10(flip step) over its pairs that flip inside the window (small: one skill learned at once; large: a set
whose pairs are learned at different times).

Order test (the quanta hypothesis: more frequent skills are learned first): Spearman rho (average ranks for ties)
between a frequency and the acquisition time, with a quantum-bootstrap 95% CI, by frequency source (`rate`: the
run's transcripts; `text_mix`: its text-only mix) and set: `timed` = t50 of the `acquired` / `acquiring` quanta;
`censored` = those plus `acquired_before` quanta tied before the window and `not_acquired` ones tied after it
(`flat` left out). Also the mean acc over quanta per checkpoint (the aggregate curve).

Generated sets by subclass (`generation`): the same curve, status and fit for the pass rate of the items of one
subclass of a generation set (`GEN_SETS`: the scorer's per-item file, the subclass from its rows or the set's
provenance), over the checkpoints that scored the set, with an item bootstrap. No frequency test.

    .venv/bin/python scripts/results_doc/build_quanta.py [--arm zonos3_final_train_steps]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.atomic import write_json_atomic  # noqa: E402

CACHE = REPO / "scripts" / "results_doc" / "_cache"
OUT = CACHE / "quanta.json"
PAIRS = REPO / "data" / "quanta_probes" / "en"
LIK_DIR = "likelihood_quanta_en"
MARGIN = "delta_cb0_win"
ACQ = 0.8           # acquired: acc at or above this
LOW = 0.5           # not acquired: last acc below this
RISE_SE = 3.0       # a rise must exceed this many bootstrap SEs
N_BOOT = 1000
N_BOOT_FIT = 200
MIN_ORDER_N = 5     # an order test over fewer quanta is not reported
MIN_SUBCLASS_N = 20 # generation subclasses with fewer items are left out
MIN_GEN_POINTS = 3  # generation sets scored on fewer checkpoints are left out

#: Generation sets drawn per subclass: set -> (per-item file of its scorer, groupings: each a tuple of subclass
#: fields giving one row per value combination). A subclass field the rows lack is read from
#: `data/<set>/en/provenance.json` (by uttid); a row's verdict is its `ok`, and for the norm-graded sets
#: (`norm_eval.spoken.json`) an item passes when all its graded units are correct.
GEN_SETS = {
    "nsw_clean": ("nsw_eval.items.jsonl", (("class",),)),
    "nsw_hard_clean": ("nsw_eval.items.jsonl", (("class",),)),
    "nsw_units_clean": ("nsw_eval.items.jsonl", (("unit_kind",), ("number_form",), ("coherent",))),
    "nsw_magnitude_clean": ("nsw_eval.items.jsonl", (("scale",), ("zero_pattern",), ("comma",))),
    "nsw_money_clean": ("nsw_eval.items.jsonl", (("currency",), ("magnitude",), ("form",), ("cents",))),
    "entityx_clean_sub1500": ("entity_match.items.jsonl", (("category",),)),
    "repetition_hard_clean": ("repetition.jsonl", (("subtype", "target_count"),)),
    "lengthsweep_hard_clean": ("lengthsweep.jsonl", (("bucket_s",), ("form",), ("form", "bucket_s"))),
    "punctprosody_clean": ("punctprosody.jsonl", (("contrast",),)),
    "norm_tail_clean": ("norm_eval.spoken.json", (("semiotic_class",),)),
    "stream_clean": ("stream.jsonl", (("form",),)),
    "duet_clean": ("duet.jsonl", (("form",), ("gender_class",))),
    "instruct_clean": ("instruct.jsonl", (("category",), ("phrasing_style",))),
    "pauses_clean": ("pauses.jsonl", (("form",),)),
}
GEN_LABEL = {"nsw_clean": "NSW", "nsw_hard_clean": "NSW hard", "nsw_units_clean": "NSW units",
             "nsw_magnitude_clean": "NSW magnitude", "nsw_money_clean": "NSW money",
             "entityx_clean_sub1500": "Entities", "repetition_hard_clean": "Repetition hard",
             "lengthsweep_hard_clean": "Length sweep hard",
             "punctprosody_clean": "Punctuation prosody", "norm_tail_clean": "Norm tail",
             "stream_clean": "Streaming", "duet_clean": "Two-speaker dialogue", "instruct_clean": "Style instructions",
             "pauses_clean": "Pause control"}


def logistic(x, lo, hi, x50, s):
    return lo + (hi - lo) / (1.0 + np.exp(-(x - x50) / s))


def fit_logistic(x: np.ndarray, y: np.ndarray, start: dict | None = None) -> dict | None:
    """Least-squares 4-parameter logistic of y on x (log10 step); None when the fit fails. The upper asymptote is
    hi = lo + (1 - lo) u, u in [0, 1], so 0 <= lo <= hi <= 1 holds by construction (a curve still rising at the
    last checkpoint pushes hi towards 1 and x50 past the window, instead of out of the box). Without `start` the
    best of a grid of starting points; with one (a fit of the same skill, e.g. for a bootstrap replicate), that
    start alone."""
    from scipy.optimize import least_squares

    def unpack(p):
        lo, u, x50, s = p
        return lo, lo + (1.0 - lo) * u, x50, s

    def resid(p):
        return logistic(x, *unpack(p)) - y

    lb, ub = [0.0, 0.0, x.min() - 1.0, 0.02], [1.0, 1.0, x.max() + 1.0, 2.0]
    if start:
        u = (start["hi"] - start["lo"]) / (1.0 - start["lo"]) if start["lo"] < 1.0 else 0.0
        starts = [[start["lo"], min(max(u, 0.0), 1.0), start["x50"], start["s"]]]
    else:
        lo0 = min(max(float(y.min()), 0.0), 0.99)
        u0 = min(max((float(y.max()) - lo0) / (1.0 - lo0), 0.0), 1.0)
        starts = [[lo0, u0, x50, s] for x50 in np.linspace(x.min(), x.max(), 7) for s in (0.05, 0.2, 0.6)]
    best = None
    for p0 in starts:
        r = least_squares(resid, np.clip(p0, lb, ub), bounds=(lb, ub))
        if r.success and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        return None
    lo, hi, x50, s = unpack(best.x)
    return {"lo": round(float(lo), 4), "hi": round(float(hi), 4), "x50": float(x50), "s": float(s),
            "t50": float(10 ** x50), "width_decades": round(float(2 * s * math.log(9)), 3),
            "rmse": round(float(np.sqrt(np.mean(best.fun ** 2))), 4)}


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman rho with average ranks for ties; None below 3 points or when a side is constant."""
    from scipy.stats import rankdata

    if len(a) < 3:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):    # a constant side (a bootstrap of ties) gives nan
        c = np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    return None if np.isnan(c) else float(c)


def order_test(freq: np.ndarray, when: np.ndarray, rng: np.random.Generator) -> dict:
    """Spearman rho between frequency and acquisition time, with a bootstrap 95% CI over quanta (none below
    MIN_ORDER_N quanta)."""
    out = {"n": int(len(freq)), "spearman": spearman(freq, when) if len(freq) >= MIN_ORDER_N else None, "ci": None}
    if out["spearman"] is not None:
        bs = [spearman(freq[i], when[i]) for i in rng.integers(0, len(freq), size=(N_BOOT, len(freq)))]
        bs = [b for b in bs if b is not None]
        if bs:
            out["ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


def stable_flip(margins: list[float], steps: list[int]):
    """First step from which every margin is positive: an int step, "before" (positive throughout) or None."""
    k = len(margins)
    while k > 0 and margins[k - 1] > 0:
        k -= 1
    if k == len(margins):
        return None
    return "before" if k == 0 else steps[k]


def skill_curve(W: np.ndarray, steps: list[int], rng: np.random.Generator, M: np.ndarray | None = None) -> dict:
    """Status, fit, curve and flips of one skill from its pass matrix `W` [T checkpoints, P items] (1 = right),
    with an item bootstrap; `M` (same shape), the margins, adds each checkpoint's mean margin."""
    x = np.log10(np.asarray(steps, dtype=float))
    P = W.shape[1]
    acc = W.mean(axis=1)
    idx = rng.integers(0, P, size=(N_BOOT, P))
    boot = W[:, idx].mean(axis=2).T                                             # [B, T]
    status = status_of(acc, boot)
    fit = fit_logistic(x, acc) if status in ("acquired", "acquiring") else None
    if fit:
        t50s = [fb["x50"] for b in idx[:N_BOOT_FIT] if (fb := fit_logistic(x, W[:, b].mean(axis=1), start=fit))]
        if t50s:
            fit["t50_ci"] = [float(10 ** np.percentile(t50s, 2.5)), float(10 ** np.percentile(t50s, 97.5))]
    flips = [stable_flip(list(W[:, j] - 0.5), steps) for j in range(P)]
    inside = [f for f in flips if isinstance(f, int)]
    coh = float(np.subtract(*np.percentile(np.log10(inside), [75, 25]))) if len(inside) >= 5 else None
    curve = [{"step": s, "acc": round(float(a), 4),
              "acc_ci": [round(float(np.percentile(boot[:, t], 2.5)), 4),
                         round(float(np.percentile(boot[:, t], 97.5)), 4)]}
             for t, (s, a) in enumerate(zip(steps, acc))]
    if M is not None:
        for t, c in enumerate(curve):
            c["margin"] = round(float(M[t].mean()), 4)
    return {"status": status, "fit": fit, "curve": curve,
            "flips": {"before": flips.count("before"), "inside": len(inside), "never": flips.count(None)},
            "coherence_decades": None if coh is None else round(coh, 3)}


def _gen_verdicts(path: Path) -> dict[str, tuple[bool, dict]] | None:
    """`{uttid: (pass, row)}` of one scored leaf, None when the scorer's file is missing."""
    if not path.is_file():
        return None
    if path.name == "norm_eval.spoken.json":
        from utils import norm_eval
        out = {}
        for it in json.loads(path.read_text(encoding="utf-8"))["items"]:
            units = [u for u in norm_eval._units(it["spans"]) if u["verdict"] != "asr_artifact"]
            if units:
                out[it["uttid"]] = (all(u["verdict"] == "correct" for u in units), it)
        return out
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return {r.get("uttid", r.get("pair_id")): (bool(r["ok"]), r) for r in rows if r.get("ok") is not None}


def generation_rows(points: list[tuple[int, str]], results: Path, rng: np.random.Generator) -> list[dict]:
    """One row per (generation set, subclass) with at least MIN_SUBCLASS_N items scored at every checkpoint
    that scored the set (at least MIN_GEN_POINTS of them)."""
    out = []
    for set_, (fname, groupings) in GEN_SETS.items():
        per = [(s, v) for s, sys_ in points if (v := _gen_verdicts(results / sys_ / set_ / "en" / fname))]
        if len(per) < MIN_GEN_POINTS:
            continue
        prov_path = REPO / "data" / set_ / "en" / "provenance.json"
        prov = ({it["uttid"]: it for it in json.loads(prov_path.read_text(encoding="utf-8"))["items"]}
                if prov_path.is_file() else {})
        uids = sorted(set.intersection(*(set(v) for _s, v in per)))
        steps = [s for s, _v in per]
        for fields in groupings:
            groups: dict[str, list[str]] = {}
            for u in uids:
                row = per[-1][1][u][1]
                vals = [row.get(f, prov.get(u, {}).get(f)) for f in fields]
                if all(v is not None for v in vals):
                    # a flag reads as field=value ("coherent=False"), a category as its value
                    sub = ":".join(f"{f}={v}" if isinstance(v, bool) else str(v) for f, v in zip(fields, vals))
                    groups.setdefault(sub, []).append(u)
            for sub, us in groups.items():
                if len(us) < MIN_SUBCLASS_N:
                    continue
                W = np.array([[float(v[u][0]) for u in us] for _s, v in per])
                out.append({"id": f"{set_}:{'+'.join(fields)}:{sub}", "family": set_, "subclass": sub,
                            "title": f"{GEN_LABEL.get(set_, set_)} · {sub}", "n_items": len(us),
                            **skill_curve(W, steps, rng)})
    return out


def status_of(acc: np.ndarray, boot: np.ndarray) -> str:
    """`acc` [T] per checkpoint, `boot` [B, T] bootstrap replicates."""
    if acc[0] >= ACQ:
        return "acquired_before"
    rise = acc[-2:].mean() - acc[:2].mean()
    se = (boot[:, -2:].mean(axis=1) - boot[:, :2].mean(axis=1)).std()
    rose = rise > RISE_SE * max(se, 1e-9)
    if rose:
        return "acquired" if acc[-1] >= ACQ else "acquiring"
    return "not_acquired" if acc[-1] < LOW else "flat"


def load_arm(arm_id: str) -> list[dict]:
    arms = json.loads((REPO / "assets" / "scaling_arms.json").read_text(encoding="utf-8"))
    arm = next(a for a in arms["arms"] if a["id"] == arm_id)
    return sorted(arm["points"], key=lambda p: p["step"])


def build(arm_id: str, results: Path = REPO / "results", pairs_dir: Path = PAIRS,
          freq_path: Path = CACHE / "quanta_freq_en.json", seed: int = 20261211) -> dict | None:
    prov = json.loads((pairs_dir / "provenance.json").read_text(encoding="utf-8"))
    meta = {q["id"]: q for q in prov["quanta"] if q["id"] not in prov.get("thin", [])}
    points = []
    for p in load_arm(arm_id):
        f = results / p["system"] / LIK_DIR / "likelihood_pairs.jsonl"
        if not f.is_file():
            continue
        rows = [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        points.append((p["step"], p["system"], {r["pair_id"]: r.get(MARGIN) for r in rows}))
    if len(points) < 2:
        return None
    steps = [s for s, _sys, _m in points]
    freq = json.loads(freq_path.read_text(encoding="utf-8"))["quanta"] if freq_path.is_file() else {}
    rng = np.random.default_rng(seed)

    by_q: dict[str, list[str]] = {}
    for pid in points[0][2]:
        q = pid.split("__", 1)[0]
        if q in meta and all(m.get(pid) is not None for _s, _y, m in points):
            by_q.setdefault(q, []).append(pid)

    quanta, accs = [], []
    for qid, pids in sorted(by_q.items(), key=lambda kv: list(meta).index(kv[0])):
        M = np.array([[m[pid] for pid in pids] for _s, _y, m in points])       # [T, P] margins
        sk = skill_curve((M > 0).astype(float), steps, rng, M)
        fq = freq.get(qid, {})
        accs.append(np.array([c["acc"] for c in sk["curve"]]))
        quanta.append({
            "id": qid, "family": meta[qid]["family"], "title": meta[qid]["title"], "skill": meta[qid]["skill"],
            "n_pairs": len(pids), **sk, "freq": {"rate": fq.get("rate"), "text_mix": fq.get("text_mix")},
        })

    # rank 1 = most frequent in the transcripts; the rank, unlike the rate, is shown outside the internal cache
    ranked = sorted((q for q in quanta if q["freq"]["rate"] is not None), key=lambda q: -q["freq"]["rate"])
    for i, q in enumerate(ranked, 1):
        q["freq_rank"] = i

    steps_lo, steps_hi = min(steps) / 10, max(steps) * 10
    when = {"acquired_before": lambda q: steps_lo, "acquired": lambda q: q["fit"]["t50"],
            "acquiring": lambda q: q["fit"]["t50"], "not_acquired": lambda q: steps_hi}
    tests = {}
    for src in ("rate", "text_mix"):
        for name, statuses in (("timed", ("acquired", "acquiring")), ("censored", tuple(when))):
            sel = [q for q in quanta if q["status"] in statuses and q["freq"][src] is not None
                   and (q["fit"] or q["status"] not in ("acquired", "acquiring"))]
            tests[f"{src}_{name}"] = order_test(np.array([q["freq"][src] for q in sel]),
                                                np.array([when[q["status"]](q) for q in sel]), rng)
    agg = np.mean(accs, axis=0) if accs else []
    return {
        "generated": datetime.date.today().isoformat(), "arm": arm_id,
        "points": [{"step": s, "system": y} for s, y, _m in points],
        "rules": {"acquired_at": ACQ, "not_acquired_below": LOW, "rise_se": RISE_SE, "margin": MARGIN},
        "quanta": quanta,
        "generation": generation_rows([(s, y) for s, y, _m in points], results, rng),
        "aggregate": [{"step": s, "mean_acc": round(float(a), 4),
                       "acquired_n": int(sum(c[t] >= ACQ for c in accs))} for t, (s, a) in enumerate(zip(steps, agg))],
        "order_test": tests,
        "freq_source": "scripts/results_doc/_cache/quanta_freq_en.json" if freq else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", default="zonos3_final_train_steps")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if not (PAIRS / "provenance.json").is_file():
        print(f"[quanta] no probe set at {PAIRS}: nothing to build")
        return 0
    payload = build(args.arm)
    if payload is None:
        print(f"[quanta] fewer than 2 scored checkpoints on {args.arm}: nothing to build")
        return 0
    write_json_atomic(args.out, payload, indent=1)
    st = {}
    for q in payload["quanta"]:
        st[q["status"]] = st.get(q["status"], 0) + 1
    print(f"[quanta] wrote {args.out}: {len(payload['quanta'])} quanta over {len(payload['points'])} checkpoints "
          f"{st}; order test {payload['order_test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
