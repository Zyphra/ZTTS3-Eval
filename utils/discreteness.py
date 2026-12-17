"""Discreteness readouts from multi-draw binary evaluation trials: bimodality & order violation.

Operates on the per-item `(n_items, k_draws)` binary trial matrices already loaded by
`scripts/results_doc/build_conditions.py` (`Report.trials`), without modifying any locked file.

Bimodality readouts (for `k >= 2` draws per item):
  - `hist`: exact `[P(h=0), P(h=1), ..., P(h=k)]` in percent over items.
  - `bimodal_mass`: `P(h=0) + P(h=k)` in percent (= 100 - `% sometimes`).
  - `null_bimodal`: expected all-or-nothing mass under an i.i.d. homogeneous Binomial(k, p_bar)
    null with the same mean pass rate `p_bar`: `((1 - p_bar)^k + p_bar^k) * 100`.
  - `excess_bimodal`: `bimodal_mass - null_bimodal` (percentage points above homogeneous noise).
  - `icc` (intraclass correlation / Beta-Binomial rho):
        rho = (Var(h / k) - p_bar*(1 - p_bar)/k) / (p_bar*(1 - p_bar)*(1 - 1/k))
    which equals 0 under homogeneous sampling noise and 1 under purely discrete all-or-nothing
    knowledge (every item strictly 0/k or k/k).
  - `sarle_bc`: Sarle's bimodality coefficient `(g1^2 + 1) / (g2 + 3*(n-1)^2 / ((n-2)*(n-3)))`
    computed over per-item pass rates `h_i / k` (classic uniform-reference threshold: 5/9 ≈ 0.556).

Order-violation readouts (for an ordered pair of systems `(weaker, stronger)` on shared items):
  - `delta_pass`: `pass@1(stronger) - pass@1(weaker)` in points with paired item-bootstrap 95% CI.
  - `hard_regression`: `P(h_A == k_A and h_B == 0)` in percent (weaker always right, stronger always wrong).
  - `soft_regression`: `E[max(0, p_iA - p_iB)]` in points (expected per-item regression mass).
  - `guttman_violation`: `P(p_iA > p_iB) / (P(p_iA > p_iB) + P(p_iB > p_iA))` in percent
    (0% = strict Guttman nesting where the stronger system dominates every item; 50% = equal).
"""
from __future__ import annotations

import math

import numpy as np

N_BOOT = 4000
SEED = 20260717
ALPHA = 0.05


def _r(v: float | None, nd: int = 3) -> float | None:
    if v is None or not math.isfinite(v):
        return None
    return round(float(v), nd)


def _sarle_bc(x: np.ndarray) -> float | None:
    n = x.size
    if n < 4:
        return None
    mu = float(x.mean())
    d = x - mu
    m2 = float((d * d).mean())
    if m2 <= 1e-12:
        return None
    m3 = float((d ** 3).mean())
    m4 = float((d ** 4).mean())
    g1 = m3 / (m2 ** 1.5)
    g2 = m4 / (m2 * m2) - 3.0  # excess kurtosis
    denom = g2 + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))
    if denom <= 1e-12:
        return None
    return float((g1 * g1 + 1.0) / denom)


def _icc_from_hits(hits: np.ndarray, k: int) -> float | None:
    """Intraclass correlation (Beta-Binomial discreteness index rho) from per-item hit counts."""
    if hits.size < 2 or k < 2:
        return None
    r = hits.astype(np.float64) / float(k)
    p = float(r.mean())
    pq = p * (1.0 - p)
    if pq <= 1e-12:
        return None
    var_r = float(r.var(ddof=0))
    return float((var_r - pq / k) / (pq * (1.0 - 1.0 / k)))


def _groups(n: int, strata):
    if strata is None:
        return [np.arange(n)]
    lab = np.asarray(strata, dtype=object)
    return [np.flatnonzero(lab == s) for s in sorted(set(strata))]


def bimodality_stats(T, strata=None, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict | None:
    """Compute discreteness / bimodality metrics and 95% item-bootstrap CIs for binary matrix `T`."""
    arr = np.asarray(T, dtype=np.float64)
    if arr.ndim != 2:
        return None
    n, k = arr.shape
    if n < 2 or k < 2:
        return None
    hits = (arr > 0.5).sum(axis=1).astype(np.int64)
    counts = np.bincount(hits, minlength=k + 1)
    probs = counts / float(n)
    p_bar = float(hits.mean() / k)
    bm = float(probs[0] + probs[k])
    null_bm = float((1.0 - p_bar) ** k + p_bar ** k)
    ex_bm = bm - null_bm
    icc = _icc_from_hits(hits, k)
    bc = _sarle_bc(hits / float(k))

    # Multinomial item-bootstrap over the (k+1) hit-count categories (exact & O(k), matches
    # build_conditions._boot_category_means).
    rng = np.random.default_rng(seed)
    boot_counts = np.zeros((n_boot, k + 1), dtype=np.float64)
    for g in _groups(n, strata):
        freq = np.bincount(hits[g], minlength=k + 1) / float(len(g))
        boot_counts += rng.multinomial(len(g), freq, size=n_boot)
    bp = boot_counts / float(n)
    h_vals = np.arange(k + 1, dtype=np.float64) / float(k)
    bp_bar = bp @ h_vals
    bbm = bp[:, 0] + bp[:, k]
    bnull = (1.0 - bp_bar) ** k + bp_bar ** k
    bex = bbm - bnull
    # Vectorized ICC per bootstrap draw: Var(h/k) = E[(h/k)^2] - p_bar^2.
    bpq = bp_bar * (1.0 - bp_bar)
    bvar = (bp @ (h_vals * h_vals)) - bp_bar * bp_bar
    valid_icc = bpq > 1e-12
    bicc = np.where(valid_icc, (bvar - bpq / k) / np.where(valid_icc, bpq * (1.0 - 1.0 / k), 1.0), np.nan)

    def _ci(v, scale=1.0, nd=2):
        v = v[np.isfinite(v)]
        if v.size == 0:
            return None
        return [_r(scale * float(np.percentile(v, 100 * ALPHA / 2)), nd),
                _r(scale * float(np.percentile(v, 100 * (1 - ALPHA / 2))), nd)]

    return {
        "n": int(n),
        "k": int(k),
        "pass_at_1": _r(100.0 * p_bar, 2),
        "hist": [round(float(100.0 * c), 2) for c in probs],
        "counts": [int(c) for c in counts],
        "sometimes_pct": _r(100.0 * (1.0 - bm), 2),
        "bimodal_mass": _r(100.0 * bm, 2),
        "bimodal_mass_ci": _ci(bbm, 100.0, 2),
        "null_bimodal": _r(100.0 * null_bm, 2),
        "excess_bimodal": _r(100.0 * ex_bm, 2),
        "excess_bimodal_ci": _ci(bex, 100.0, 2),
        "icc": _r(icc, 3),
        "icc_ci": _ci(bicc, 1.0, 3),
        "sarle_bc": _r(bc, 3),
    }


def order_violation_pair(
    T_a, T_b, keys_a, keys_b, *,
    strata_a=None,
    keep_order: bool = False,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict | None:
    """Paired cross-system order violation on shared items `(keys_a ∩ keys_b)`.

    When `keep_order` is False, automatically orients `(A, B)` so `pass@1(B) >= pass@1(A)`
    (reporting `swapped: True` if flipped). When `keep_order` is True (e.g. a known size
    scaling pair `0.6B -> 1.7B`), keeps `A -> B` as passed.
    """
    arr_a = np.asarray(T_a, dtype=np.float64)
    arr_b = np.asarray(T_b, dtype=np.float64)
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        return None
    idx_b = {k: i for i, k in enumerate(keys_b)}
    ia, ib, strat = [], [], []
    for i, k in enumerate(keys_a):
        j = idx_b.get(k)
        if j is not None:
            ia.append(i)
            ib.append(j)
            if strata_a is not None:
                strat.append(strata_a[i])
    n = len(ia)
    if n < 2:
        return None

    ka, kb = arr_a.shape[1], arr_b.shape[1]
    ha = (arr_a[ia] > 0.5).sum(axis=1)
    hb = (arr_b[ib] > 0.5).sum(axis=1)
    pa = ha / float(ka)
    pb = hb / float(kb)

    swapped = False
    if not keep_order and float(pb.mean()) < float(pa.mean()):
        pa, pb = pb, pa
        ha, hb = hb, ha
        ka, kb = kb, ka
        swapped = True

    delta = pb - pa
    hard_reg = ((ha == ka) & (hb == 0)).astype(np.float64)
    hard_gain = ((ha == 0) & (hb == kb)).astype(np.float64)
    soft_reg = np.maximum(0.0, pa - pb)
    a_beats_b = (pa > pb).astype(np.float64)
    b_beats_a = (pb > pa).astype(np.float64)

    n_a_gt_b = float(a_beats_b.sum())
    n_b_gt_a = float(b_beats_a.sum())
    disc = n_a_gt_b + n_b_gt_a
    guttman = (100.0 * n_a_gt_b / disc) if disc > 0 else 0.0

    # Exact paired item bootstrap via multinomial resampling over the (ka+1)*(kb+1) joint
    # (ha, hb) categories (<= 16 states for 3-draw runs; identical distribution, O(C) time).
    rng = np.random.default_rng(seed)
    n_states = (ka + 1) * (kb + 1)
    ha_int = ha.astype(np.int64)
    hb_int = hb.astype(np.int64)
    state = ha_int * (kb + 1) + hb_int
    a_grid = np.repeat(np.arange(ka + 1, dtype=np.float64), kb + 1)
    b_grid = np.tile(np.arange(kb + 1, dtype=np.float64), ka + 1)
    pa_g = a_grid / float(ka)
    pb_g = b_grid / float(kb)
    cat_vals = np.stack([
        pb_g - pa_g,
        ((a_grid == ka) & (b_grid == 0)).astype(np.float64),
        np.maximum(0.0, pa_g - pb_g),
        (pa_g > pb_g).astype(np.float64),
        (pb_g > pa_g).astype(np.float64),
    ], axis=1)
    boot_counts = np.zeros((n_boot, n_states), dtype=np.float64)
    grps = _groups(n, strat if (strata_a is not None and len(set(strat)) > 1) else None)
    for g in grps:
        freq = np.bincount(state[g], minlength=n_states) / float(len(g))
        boot_counts += rng.multinomial(len(g), freq, size=n_boot)
    sums = boot_counts @ cat_vals
    bmeans = sums / float(n)
    bdisc = sums[:, 3] + sums[:, 4]
    bgutt = np.where(bdisc > 0, 100.0 * sums[:, 3] / np.where(bdisc > 0, bdisc, 1.0), 0.0)

    def _ci(v, scale=1.0, nd=2):
        return [_r(scale * float(np.percentile(v, 100 * ALPHA / 2)), nd),
                _r(scale * float(np.percentile(v, 100 * (1 - ALPHA / 2))), nd)]

    return {
        "n": int(n),
        "k_a": int(ka),
        "k_b": int(kb),
        "swapped": swapped,
        "pass_a": _r(100.0 * float(pa.mean()), 2),
        "pass_b": _r(100.0 * float(pb.mean()), 2),
        "delta_pass": _r(100.0 * float(delta.mean()), 2),
        "delta_ci": _ci(bmeans[:, 0], 100.0, 2),
        "hard_regression": _r(100.0 * float(hard_reg.mean()), 2),
        "hard_regression_ci": _ci(bmeans[:, 1], 100.0, 2),
        "hard_gain": _r(100.0 * float(hard_gain.mean()), 2),
        "soft_regression": _r(100.0 * float(soft_reg.mean()), 2),
        "soft_regression_ci": _ci(bmeans[:, 2], 100.0, 2),
        "guttman_violation": _r(guttman, 2),
        "guttman_ci": _ci(bgutt, 1.0, 2),
        "n_a_beats_b": int(n_a_gt_b),
        "n_b_beats_a": int(n_b_gt_a),
    }
