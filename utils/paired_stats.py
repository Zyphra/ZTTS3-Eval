"""Paired contrasts between two arms graded on the same items.

Every condition effect in the report is a per-item paired contrast: the same
uttid (or the same speaker) under clean and under the condition.

    mcnemar(a, b)            exact two-sided McNemar on 0/1 outcomes
    paired_bootstrap(a, b)   mean per-item difference b - a with a percentile CI
    holm(pvalues)            Holm step-down adjustment

All are deterministic: the bootstrap is seeded.
"""
from math import comb

import numpy as np

N_BOOT = 10000
SEED = 20260717


def _check(a, b):
    if len(a) != len(b):
        raise ValueError(f"ragged pair: {len(a)} vs {len(b)} items")


def mcnemar(a, b):
    """Exact McNemar test of arm b against arm a on aligned 0/1 outcomes.

    Returns {n, only_a, only_b, delta_pts, p}: `only_a` items only arm a got
    right, `only_b` only arm b; `delta_pts` = 100 (sum b - sum a) / n; `p` the
    exact two-sided binomial over the m discordant items,
    min(1, 2 sum_{i <= min} C(m, i) / 2^m) (1 when m = 0).
    """
    _check(a, b)
    n = len(a)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    m = only_a + only_b
    if m == 0:
        p = 1.0
    else:
        tail = sum(comb(m, i) for i in range(min(only_a, only_b) + 1))
        p = min(1.0, 2 * tail / 2 ** m)   # int / int: exact for any m, no float overflow
    delta = 100.0 * (sum(map(bool, b)) - sum(map(bool, a))) / n if n else 0.0
    return {"n": n, "only_a": only_a, "only_b": only_b, "delta_pts": delta, "p": p}


def paired_bootstrap(a, b, strata=None, n_boot=N_BOOT, seed=SEED):
    """Mean per-item difference b - a, its 95% percentile interval and a p-value.

    Items are resampled with replacement, within each stratum when `strata`
    (one label per item) is given, so every stratum keeps its size. `p` =
    min(1, 2 min(P*(delta <= 0), P*(delta >= 0))) over the bootstrap deltas.
    Returns {delta, lo, hi, p, n}.
    """
    _check(a, b)
    if strata is not None and len(strata) != len(a):
        raise ValueError(f"strata label {len(strata)} items, the pair has {len(a)}")
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    n = len(d)
    if n == 0:
        return {"delta": None, "lo": None, "hi": None, "p": None, "n": 0}
    groups = ([np.arange(n)] if strata is None else
              [np.flatnonzero(np.asarray(strata, dtype=object) == s) for s in sorted(set(strata))])
    rng = np.random.default_rng(seed)
    sums = np.zeros(n_boot)
    chunk = max(1, 2_000_000 // n)
    for g in groups:
        dg = d[g]
        for start in range(0, n_boot, chunk):
            k = min(chunk, n_boot - start)
            idx = rng.integers(0, len(dg), size=(k, len(dg)))
            sums[start:start + k] += dg[idx].sum(axis=1)
    boots = sums / n
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0))))
    return {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": p, "n": n}


def holm(pvalues):
    """Holm step-down adjusted p-values, in the input order (None stays None)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    order = sorted(idx, key=lambda i: pvalues[i])
    m = len(order)
    out = list(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        out[i] = running
    return out
