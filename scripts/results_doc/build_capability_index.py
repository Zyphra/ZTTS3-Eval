#!/usr/bin/env python3
"""Build the ZTTS3 capability and prosody indices: one score per system, Epoch-Capabilities-Index style.

Method (ECI, https://epoch.ai/data/eci-documentation/methodology): item response
theory with a logistic link,

    performance(s, i) = sigmoid(alpha_i * (C_s - D_i)),

one capability C_s per system and one (difficulty D_i, slope alpha_i) pair per item,
fit by ridge-penalised non-linear least squares over every observed (system, item)
score. One slope is pinned to fix the scale; the ridge term fixes the translation.

An item is one metric on one test set in one language (`wer|in-the-wild|de`), or one
reading family's headline grade in one language (`nsw_value|families|de`, from the
families payload, build_families.py). A system scored on only some languages is still
placed on the common scale, because the items it does have carry their own fitted
difficulty — the comparison a macro-average over different language sets cannot make.
A system needs at least MIN_ITEMS items (Epoch's minimum) to enter the fit.

Every metric is mapped to a performance in [0, 1], higher = better (METRICS and
FAMILY_METRICS below). Residuals are weighted so each quality dimension
(intelligibility, voice, quality, prosody, reading) carries equal total weight, whatever
its item count. The reading families join as the reading dimension (entityx, norm,
homograph, joyo, nsw); longform and oration WER join intelligibility, emotion match
joins prosody. A system scored on the families alone (kokoro, …) is placed by those
items through the systems that have both kinds — `families_only` in the payload.

Languages: a system is scored only on the benchmark languages its developers declare it
supports (assets/system_languages.json: model card / README / paper, cited per system;
for in-house models, the languages of their training data). A language it was never
built for is out of distribution, and its score there would measure breadth, not how
well it does what it is for. The rule holds for all three indices. Breadth stays
visible twice: each system carries `declared` (its declared share of each set's
basket), and the payload's `all_languages` member is the same capability fit over every
scored language, out-of-distribution ones included. Real speech covers every language.
A system with no entry stops the build.

The prosody index is the same fit over prosody items only (PROSODY_METRICS) — ECI's
domain-specific index — with more of them than the capability index's prosody
dimension: the char/s pace factor (speaking_rate.json) and the paired In-The-Wild
duration / pause / pitch-range distances join MPM, rhythm and pitch range. Weights make
each prosody aspect (pace, pauses, pitch, contour) count equally, so a quantity
measured two ways is not counted twice. Same anchors, so both indices share one scale.

The reading index follows ECI's domain-specific method
(https://epoch.ai/data/eci-documentation/domain-specific-eci): the reading items keep
their difficulty and slope from the capability fit and only each system's capability is
refit, on its reading scores alone (domain_capabilities), so it lands on the capability
index's scale. Neither anchor has reading scores, so the capability fit's anchor map is
used as is. A system needs ≥ 2 reading families scored between 5% and 95%.

Scale: capabilities are mapped affinely so two anchor systems sit at fixed values
(ANCHORS). Confidence intervals: ECI's bootstrap — the system set is held fixed, each
system's observed items are resampled with replacement (keeping its item count), the
whole model is refit and re-anchored; 90% percentile interval. The reading index's
interval refits each draw's systems on a resample of their reading scores, with that
draw's item parameters.

Breakdown (breakdown()): per system, each dimension, metric and test set gets the level
its scores alone would place the system at and its share of the information the fit has
about it; weight × level summed over the dimensions (or over the sets) gives the index.

Reads the results snapshot (build_results.py), the speaking-rate payload
(build_speaking_rate.py) and the families payload (build_families.py), and writes

    _cache/capability_index.json  ->  published to explorer/snapshot/ (publish_snapshot.py)

    python scripts/results_doc/build_capability_index.py [--bootstrap N]
"""
import argparse
import json
import os
import sys
import time

# The fit is many tiny vector ops: a BLAS thread pool in each bootstrap worker only
# oversubscribes the machine (minutes instead of seconds on a many-core node).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.optimize import minimize, minimize_scalar

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "_cache", "capability_index.json")
SPEAKING_RATE = os.path.join(SCRIPT_DIR, "_cache", "speaking_rate.json")
FAMILIES = os.path.join(SCRIPT_DIR, "_cache", "families.json")

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.results_doc.rd_common import (  # noqa: E402
    PARAMS, RELEASES, SNAPSHOT_PATH, is_reference, load_snapshot, rec_value)
from utils.atomic import write_json_atomic  # noqa: E402
from utils.benchmark import langs_for  # noqa: E402

LANGUAGES = os.path.join(REPO, "assets", "system_languages.json")

TASKS = ("clean", "in-the-wild")
FAMILY_SET = "families"          # the set field of a reading-family item
SETS = TASKS + (FAMILY_SET,)
REAL = "real speech"   # the gt_<task> baselines, merged into one system

# metric -> (dimension, performance in [0, 1] (higher = better), what that is, task
# restriction or None). Speaker similarity on In-The-Wild is the held-out score (against
# a different real recording of the speaker), which copying the prompt's channel cannot
# inflate. The ×ceil prosody factors are 1 at the real-speech split-half ceiling.
METRICS = {
    "wer":           ("intelligibility", lambda v: 1 - min(v, 100) / 100, "1 − WER_CLIP/100", None),
    "tail50":        ("intelligibility", lambda v: 1 - v / 100, "1 − Tail>50%/100", None),
    "spk":           ("voice", lambda v: v / 100, "SPK prompt / 100", "clean"),
    "spk_xutt":      ("voice", lambda v: v / 100, "SPK held-out / 100", "in-the-wild"),
    "sota_mos":     ("quality", lambda v: (v - 1) / 4, "(SOTA-MOS − 1) / 4", None),
    "mpm_span":      ("prosody", lambda v: 1 - min(max(v, 0), 1), "1 − MPM span, clipped to [0, 1]", None),
    "rhythm_rate_x": ("prosody", lambda v: min(1, 1 / v), "min(1, 1 / rhythm pace ×ceil)", None),
    "rhythm_x":      ("prosody", lambda v: min(1, 1 / v), "min(1, 1 / rhythm pause ×ceil)", None),
    "pitch_range_x": ("prosody", lambda v: min(1, 1 / v), "min(1, 1 / pitch range ×ceil)", None),
}
DIMENSIONS = ("intelligibility", "voice", "quality", "prosody", "reading")
READING = "reading"

# The reading families' headline grades (families.json cells, in %), one item per
# family × language. Each family's second metric (norm written, homograph item accuracy,
# joyo Kana-CER, nsw form accuracy, emotion over all items) measures the same thing again
# and is left out; so are normcase (4 cases), nonverbal (drama3 runs only) and names
# (not scored).
_PCT = lambda v: v / 100
_LOSS = lambda v: 1 - min(v, 100) / 100
FAMILY_METRICS = {
    "entityx_pass":   (READING, _PCT, "entityx pass@1 / 100", None),
    "norm_verified":  (READING, _PCT, "norm verified span accuracy / 100", None),
    "homograph_pair": (READING, _PCT, "homograph pair accuracy / 100", None),
    "joyo_exact":     (READING, _PCT, "joyo exact reading / 100", None),
    "nsw_value":      (READING, _PCT, "nsw value accuracy / 100", None),
    "longform_wer":   ("intelligibility", _LOSS, "1 − longform WER_CLIP/100", None),
    "oration_wer":    ("intelligibility", _LOSS, "1 − oration WER_CLIP/100", None),
    "emotion_gated":  ("prosody", _PCT, "emotion match (gated) / 100", None),
}
MIN_ITEMS = 4                    # Epoch: a model needs ≥ 4 benchmarks for the general index
DOMAIN_MIN_FAMILIES = 2          # Epoch: ≥ 2 domain benchmarks scored within …
DOMAIN_SCORE_RANGE = (0.05, 0.95)  # … 5% and 95%
DOMAIN_RIDGE = 0.01              # Epoch's domain refit: 0.01 / (M + 2B − 1) · Σ C²

# The prosody index's items, by aspect. `charsec_x` comes from speaking_rate.json (d_ref
# over the split-half ceiling); the paired In-The-Wild distances are 0 when the
# generation matches the real recording, so they enter as 1 / (1 + distance), which the
# logistic fit reads as -log(distance), free of the metric's unit.
_X = lambda v: min(1, 1 / v)
PROSODY_METRICS = {
    "rhythm_rate_x": ("pace", _X, "min(1, 1 / rhythm pace ×ceil)", None),
    "charsec_x":     ("pace", _X, "min(1, 1 / char/s ×ceil)", None),
    "paired_dur":    ("pace", lambda v: 1 / (1 + v), "1 / (1 + paired Dur |log2|)", "in-the-wild"),
    "rhythm_x":      ("pauses", _X, "min(1, 1 / rhythm pause ×ceil)", None),
    "paired_pause":  ("pauses", lambda v: 1 / (1 + v), "1 / (1 + paired Pause Δ)", "in-the-wild"),
    "pitch_range_x": ("pitch", _X, "min(1, 1 / pitch range ×ceil)", None),
    "paired_range":  ("pitch", lambda v: 1 / (1 + v), "1 / (1 + paired Range |log2|)", "in-the-wild"),
    "mpm_span":      ("contour", lambda v: 1 - min(max(v, 0), 1), "1 − MPM span, clipped to [0, 1]", None),
}
ASPECTS = ("pace", "pauses", "pitch", "contour")

# How a metric reads in its own unit, for the "interpreting the index" panels: label,
# unit, the inverse of its performance map (kind, see explorer/capability.js CI_NATIVE)
# and whether lower is better. The kinds invert METRICS / PROSODY_METRICS above.
NATIVE = {
    "wer":           ("WER_CLIP", "%", "loss_pct", True),
    "tail50":        ("Tail>50%", "%", "loss_pct", True),
    "spk":           ("SPK prompt", "×100", "pct", False),
    "spk_xutt":      ("SPK held-out", "×100", "pct", False),
    "sota_mos":      ("SOTA-MOS", "1–5", "mos", False),
    "mpm_span":      ("MPM span", "", "one_minus", True),
    "rhythm_rate_x": ("rhythm pace", "×ceil", "inv", True),
    "rhythm_x":      ("rhythm pause", "×ceil", "inv", True),
    "pitch_range_x": ("pitch range", "×ceil", "inv", True),
    "charsec_x":     ("char/s", "×ceil", "inv", True),
    "paired_dur":    ("paired Dur |log2|", "", "inv_minus_one", True),
    "paired_pause":  ("paired Pause Δ", "", "inv_minus_one", True),
    "paired_range":  ("paired Range |log2|", "", "inv_minus_one", True),
    "entityx_pass":  ("entityx pass@1", "%", "pct", False),
    "norm_verified": ("norm verified", "%", "pct", False),
    "homograph_pair": ("homograph pair accuracy", "%", "pct", False),
    "joyo_exact":    ("joyo exact reading", "%", "pct", False),
    "nsw_value":     ("nsw value accuracy", "%", "pct", False),
    "longform_wer":  ("longform WER_CLIP", "%", "loss_pct", True),
    "oration_wer":   ("oration WER_CLIP", "%", "loss_pct", True),
    "emotion_gated": ("emotion match (gated)", "%", "pct", False),
}

ANCHORS = ((REAL, 100.0), ("zonos2_accurate", 50.0))
RIDGE = 0.1
CLIP_EPS = 1e-3
CI_LEVEL = 0.90


def observations(rows, metrics=METRICS):
    """(system, item, dimension, performance, raw value) for every scored full-set leaf;
    `metrics` keys that the snapshot does not carry (charsec_x) are skipped here."""
    obs = []
    for r in rows:
        model, task = r["model"], r["task"]
        if model.startswith("gt_"):
            # the full-set baseline carries task "" in the snapshot; its rows restricted to
            # a coreset panel (task clean_mini, in-the-wild_delta, …) are the same
            # recordings again and would count real speech two more times per item
            if task:
                continue
            task, model = model[3:], REAL
        elif is_reference(model):
            continue   # codec floors / ASR diagnostics are references, never indexed
        if task not in TASKS or r["set"] == "ALL":
            continue
        for key, (dim, tf, _, only) in metrics.items():
            v = rec_value(r, key)
            if v is None or (only and only != task) or (key.endswith("_x") and v <= 0):
                continue
            obs.append((model, f"{key}|{task}|{r['set']}", dim, float(tf(v)), float(v)))
    return obs


def scored_leaves(rows):
    """(system, set, language) of every full-set system leaf in the snapshot, i.e. the
    leaves that passed build_results' generation-coverage gate."""
    return {(r["model"], r["task"], r["set"]) for r in rows
            if r["task"] in TASKS and r["set"] != "ALL"
            and not is_reference(r["model"])}


def charsec_observations(sr, leaves):
    """char/s pace items from the speaking-rate payload: one per (set, language, system).
    A system's item counts only where `leaves` (scored_leaves) has it: the speaking-rate
    payload takes any leaf with enough utterances, so it also carries partial generations
    that build_results drops for coverage, which would credit a system with languages
    it was never fully scored on. Real speech is the reference voice's split-half twin
    (`gt_*` with a split), the ceiling itself; a `gt_*` series without a split would be
    the reference scored against itself, so it is skipped."""
    dim, tf, _, _ = PROSODY_METRICS["charsec_x"]
    obs = []
    for p in sr["panels"]:
        if p["set"] not in TASKS:
            continue
        for s in p["series"]:
            v = s.get("x_ceiling")
            if v is None or v <= 0:
                continue
            if s["name"].startswith("gt_"):
                if not s.get("split"):
                    continue
                name = REAL
            elif (s["name"], p["set"], p["lang"]) in leaves:
                name = s["name"]
            else:
                continue
            obs.append((name, f"charsec_x|{p['set']}|{p['lang']}", dim, float(tf(v)), float(v)))
    return obs


def family_observations(fam, metrics=FAMILY_METRICS):
    """Reading-family items from the families payload (build_families.py): one per
    (family headline grade, language, system) of a complete folder, cell values in %."""
    obs = []
    for f in fam["families"]:
        for c in f["cells"]:
            key = f"{f['key']}_{c['metric']}"
            if key not in metrics or c.get("value") is None:
                continue
            dim, tf, _, _ = metrics[key]
            v = float(c["value"])
            obs.append((c["system"], f"{key}|{FAMILY_SET}|{c['lang']}", dim, float(tf(v)), v))
    return obs


def with_enough_items(obs, minimum=MIN_ITEMS):
    """`obs` without the systems scored on fewer than `minimum` items (Epoch's rule for
    the general index), and those systems' names."""
    n = {}
    for o in obs:
        n[o[0]] = n.get(o[0], 0) + 1
    few = sorted(s for s, k in n.items() if k < minimum)
    return [o for o in obs if n[o[0]] >= minimum], few


def load_declared(path=LANGUAGES):
    """{system name, or a `prefix*` covering a family of runs: frozenset of the benchmark
    languages it is declared to support}, from assets/system_languages.json."""
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)["systems"]
    undeclared = sorted(k for k, v in spec.items() if v.get("langs") is None)
    if undeclared:
        raise SystemExit(f"error: {path}: no declared languages for {', '.join(undeclared)}")
    return {k: frozenset(v["langs"]) for k, v in spec.items()}


def declared_for(system, declared):
    """The languages `system` is declared to support (None = every language: real
    speech). An exact entry wins over the longest matching `prefix*` entry."""
    if system == REAL:
        return None
    if system in declared:
        return declared[system]
    prefixes = [k for k in declared if k.endswith("*") and system.startswith(k[:-1])]
    if not prefixes:
        raise KeyError(system)
    return declared[max(prefixes, key=len)]


def in_distribution(obs, declared):
    """`obs` restricted to each system's declared languages (the item key's last field),
    and {system: scores dropped}. Every system must have an entry: a new system enters
    the index only once its declared languages are recorded."""
    missing = set()
    for o in obs:
        try:
            declared_for(o[0], declared)
        except KeyError:
            missing.add(o[0])
    if missing:
        raise SystemExit(f"error: no declared languages for {', '.join(sorted(missing))} -- "
                         f"add them to assets/system_languages.json (cited source)")
    kept, dropped = [], {}
    for o in obs:
        langs = declared_for(o[0], declared)
        if langs is None or o[1].rsplit("|", 1)[1] in langs:
            kept.append(o)
        else:
            dropped[o[0]] = dropped.get(o[0], 0) + 1
    return kept, dropped


class Problem:
    """The design of one fit: index arrays + per-observation weights. Weights make each
    dimension's observations sum to the same total, whatever its item count."""

    def __init__(self, obs):
        self.systems = sorted({o[0] for o in obs})
        self.items = sorted({o[1] for o in obs})
        s_ix = {s: i for i, s in enumerate(self.systems)}
        i_ix = {it: i for i, it in enumerate(self.items)}
        self.si = np.array([s_ix[o[0]] for o in obs])
        self.ii = np.array([i_ix[o[1]] for o in obs])
        self.y = np.clip(np.array([o[3] for o in obs]), CLIP_EPS, 1 - CLIP_EPS)
        dims = np.array([o[2] for o in obs])
        present = sorted(set(dims))
        count = {d: int((dims == d).sum()) for d in present}
        self.w = np.array([len(obs) / (len(present) * count[d]) for d in dims])
        self.nS, self.nI = len(self.systems), len(self.items)
        self.anchor_item = 0                      # its slope is pinned to 1
        self.nP = self.nS + self.nI + (self.nI - 1)

    def unpack(self, p):
        C = p[:self.nS]
        D = p[self.nS:self.nS + self.nI]
        A = np.insert(p[self.nS + self.nI:], self.anchor_item, 1.0)
        return C, D, A

    def fit(self, si, ii, y, w, x0):
        """Minimise ECI's objective, ½·Σ w·(σ(α(C−D)) − y)² + ½·ridge·‖p‖²/n_params,
        with its analytic gradient (bounds: |C|, |D| ≤ 10, 0.1 ≤ α ≤ 10)."""
        nS, nI, nP, ai = self.nS, self.nI, self.nP, self.anchor_item

        def f(p):
            C, D, A = self.unpack(p)
            gap = C[si] - D[ii]
            s = 1 / (1 + np.exp(-np.clip(A[ii] * gap, -500, 500)))
            r = s - y
            e = w * r * s * (1 - s)              # d(½w·r²)/d(logit)
            gA = np.bincount(ii, e * gap, nI)
            g = np.concatenate([np.bincount(si, e * A[ii], nS),
                                -np.bincount(ii, e * A[ii], nI),
                                np.delete(gA, ai)])
            return (0.5 * np.sum(w * r * r) + 0.5 * RIDGE * np.sum(p * p) / nP,
                    g + RIDGE * p / nP)

        bounds = [(-10.0, 10.0)] * (nS + nI) + [(0.1, 10.0)] * (nI - 1)
        sol = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 50000, "maxfun": 100000, "ftol": 1e-13, "gtol": 1e-9})
        if not sol.success:
            raise RuntimeError(f"index fit did not converge: {sol.message}")
        return sol.x

    def x0(self):
        return np.concatenate([np.zeros(self.nS + self.nI), np.ones(self.nI - 1)])


def anchor_map(systems, C, anchors=ANCHORS):
    """(a, b) of index = a + b * C sending the two anchor systems to their values."""
    (hi_s, hi_v), (lo_s, lo_v) = anchors
    try:
        c_hi, c_lo = C[systems.index(hi_s)], C[systems.index(lo_s)]
    except ValueError as e:
        raise SystemExit(f"error: anchor system missing from the results: {e}")
    if not c_hi - c_lo > 1e-9:
        raise SystemExit(f"error: anchors do not define a scale ({hi_s} fitted at or below {lo_s})")
    b = (hi_v - lo_v) / (c_hi - c_lo)
    return lo_v - b * c_lo, b


def breakdown(P, x_hat, a, b, obs, metrics, dims):
    """Per system, how much each dimension, each of its metrics and each test set
    decides its index, and where each would put the system on its own.

    The fit places C_s where the gradient of the system's own weighted residuals
    vanishes (up to the tiny ridge term). Linearise each group g of those
    observations at C_s, Gauss-Newton style: H_g = Σ w·(σ'α)² is the information the
    group carries about C_s, g_g = Σ w·(σ − y)·σ'α its pull. Alone, the group would
    move C_s to C_s − g_g / H_g (its `level`), and since Σ_g g_g ≈ 0,

        C_s ≈ Σ_g (H_g / Σ H) · (C_s − g_g / H_g).

    Mapped to the index scale, `weight` = H_g / Σ H times `level` gives the group's
    `points`, which sum to the index. Items near the system's level and with steep
    slopes carry the most information, so equal residual weights per dimension do not
    make equal weights here. A group whose items are all saturated carries no
    information: weight 0, level None.
    """
    C, D, A = P.unpack(x_hat)
    dim = np.array([o[2] for o in obs])
    metric = np.array([o[1].split("|")[0] for o in obs])
    task = np.array([o[1].split("|")[1] for o in obs])
    z = A[P.ii] * (C[P.si] - D[P.ii])
    s = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    J = s * (1 - s) * A[P.ii]
    G, H = P.w * (s - P.y) * J, P.w * J * J

    def part(rows, key):
        h, g = float(H[rows].sum()), float(G[rows].sum())
        level = a + b * (C[P.si[rows][0]] - g / h) if h > 0 else None
        return {"key": key, "h": h, "level": level, "n": int(rows.size)}

    def finish(p, total):
        w = p.pop("h") / total
        p["points"] = round(w * p["level"], 1) if p["level"] is not None else 0.0
        p["weight"] = round(w, 3)
        p["level"] = None if p["level"] is None else round(p["level"], 1)
        return p

    out = []
    for i in range(P.nS):
        own = P.si == i
        total = float(H[own].sum())
        groups = []
        for d in dims:
            rows = np.flatnonzero(own & (dim == d))
            if not rows.size:
                continue
            g = finish(part(rows, d), total)
            g["metrics"] = [finish(part(np.flatnonzero(own & (metric == m)), m), total)
                            for m in metrics if (own & (metric == m)).any() and metrics[m][0] == d]
            groups.append(g)
        sets = [finish(part(np.flatnonzero(own & (task == t)), t), total)
                for t in SETS if (own & (task == t)).any()]
        out.append({"dimensions": groups, "sets": sets})
    return out


def domain_eligible(P, obs, dim, n_families=DOMAIN_MIN_FAMILIES, score=DOMAIN_SCORE_RANGE):
    """Systems (indices into P.systems) that get the `dim` domain index: scored within
    `score` on items of at least `n_families` different metrics (families) of the domain —
    Epoch's "between 5% and 95% on at least 2 benchmarks within a domain"."""
    fams = {}
    for o, s in zip(obs, P.si):
        if o[2] == dim and score[0] <= o[3] <= score[1]:
            fams.setdefault(int(s), set()).add(o[1].split("|")[0])
    return sorted(s for s, f in fams.items() if len(f) >= n_families)


def domain_capabilities(si, ii, y, D, A, systems, n_items):
    """ECI's domain-specific refit: item difficulty D and slope A stay fixed (from the
    general fit) and each system's capability is refit on its own domain scores alone,

        min_C  Σ (σ(α(C − D)) − y)²  +  0.01 / (M + 2B − 1) · C²,

    M systems, B domain items. `si`/`ii`/`y` are the domain observations. {system: C}."""
    lam = DOMAIN_RIDGE / (len(systems) + 2 * n_items - 1)
    out = {}
    for s in systems:
        r = si == s
        if not r.any():
            continue
        d, al, yy = D[ii[r]], A[ii[r]], y[r]
        f = lambda c: float(np.sum((1 / (1 + np.exp(-np.clip(al * (c - d), -500, 500))) - yy) ** 2)
                            + lam * c * c)
        out[s] = minimize_scalar(f, bounds=(-10.0, 10.0), method="bounded",
                                 options={"xatol": 1e-7}).x
    return out


# --- bootstrap (worker processes) -------------------------------------------
_P = _DOM = None


def _init_worker(problem, domain):
    global _P, _DOM
    _P, _DOM = problem, domain


def _draw(args):
    """One ECI bootstrap refit: hold the systems fixed, resample each system's own
    observations with replacement, refit, re-anchor. Returns that draw's index values
    and, with a domain, its domain index values (NaN for systems without one): each
    eligible system refit on a resample of its domain scores with this draw's item
    parameters (Epoch's domain interval). An item the draw never saw has no parameters
    of the draw's own, so its scores sit out of that draw's domain refit."""
    seed, k, x_hat = args
    P = _P
    rng = np.random.default_rng([seed, k])
    idx = np.concatenate([rng.choice(rows, rows.size) for rows in
                          (np.flatnonzero(P.si == s) for s in range(P.nS))])
    C, D, A = P.unpack(P.fit(P.si[idx], P.ii[idx], P.y[idx], P.w[idx], x_hat))
    a, b = anchor_map(P.systems, C)
    dom = np.full(P.nS, np.nan)
    if _DOM is not None:
        rows, eligible, n_items = _DOM
        seen = np.zeros(P.nI, bool)
        seen[P.ii[idx]] = True
        parts = []
        for s in eligible:
            r = rows[(P.si[rows] == s) & seen[P.ii[rows]]]
            if r.size:
                parts.append(rng.choice(r, r.size))
        if parts:
            di = np.concatenate(parts)
            for s, c in domain_capabilities(P.si[di], P.ii[di], P.y[di], D, A,
                                            eligible, n_items).items():
                dom[s] = a + b * c
    return a + b * C, dom


def build_index(obs, metrics, dims, args, domain=None, declared=None, excluded=None):
    """Fit, anchor and bootstrap one index; its payload (method + ranked systems). With
    `domain` (a dimension), the payload's `domain` member is that dimension's
    domain-specific index (domain_capabilities), same shape. With `declared`
    (load_declared) the observations are already restricted to each system's declared
    languages (in_distribution, `excluded` = its {system: scores dropped}); each system
    then carries its declared share of every set's basket, against which "partial" is read."""
    P = Problem(obs)
    x_hat = P.fit(P.si, P.ii, P.y, P.w, P.x0())
    C, D, A = P.unpack(x_hat)
    a, b = anchor_map(P.systems, C)
    index = a + b * C

    dom_rows = np.flatnonzero(np.array([o[2] for o in obs]) == domain) if domain else None
    dom_sys = domain_eligible(P, obs, domain) if domain else []
    dom_items = len(set(P.ii[dom_rows])) if domain else 0
    dom_index = {}
    if dom_sys:
        dom_index = {s: a + b * c for s, c in domain_capabilities(
            P.si[dom_rows], P.ii[dom_rows], P.y[dom_rows], D, A, dom_sys, dom_items).items()}

    ci, dom_ci = [None] * P.nS, {}
    if args.bootstrap > 0:
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(args.seed, k, x_hat) for k in range(args.bootstrap)]
        dom = (dom_rows, dom_sys, dom_items) if dom_sys else None
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(P, dom)) as ex:
            res = list(ex.map(_draw, jobs, chunksize=4))
        draws = np.array([r[0] for r in res])
        q = (1 - CI_LEVEL) / 2
        lo, hi = np.quantile(draws, [q, 1 - q], axis=0)
        anchors = {name for name, _ in ANCHORS}     # fixed by definition, not estimated
        ci = [None if s in anchors else [round(float(lo[i]), 1), round(float(hi[i]), 1)]
              for i, s in enumerate(P.systems)]
        if dom_sys:
            dd = np.array([r[1] for r in res])
            for s in dom_sys:
                v = dd[:, s][~np.isnan(dd[:, s])]
                dom_ci[s] = [round(float(np.quantile(v, q)), 1), round(float(np.quantile(v, 1 - q)), 1)]

    langs = {}
    for s, item, dim, _, _ in obs:
        _, task, lang = item.split("|")
        langs.setdefault(s, {t: set() for t in SETS})[task].add(item)
    parts = breakdown(P, x_hat, a, b, obs, metrics, dims)
    systems = []
    for i in np.argsort(-index):
        s = P.systems[i]
        n = P.si == i
        core = {t: len({it.split("|")[2] for it in langs[s][t]}) for t in TASKS}
        systems.append({
            "name": s,
            "index": round(float(index[i]), 1),
            "ci": ci[i],
            "anchor": s in dict(ANCHORS),
            "n_items": int(n.sum()),
            "langs": core,
            **({"declared": declared_coverage(s, declared),
                "excluded": int((excluded or {}).get(s, 0))} if declared is not None else {}),
            **({"family_items": len(langs[s][FAMILY_SET])} if langs[s][FAMILY_SET] else {}),
            **({"families_only": True} if langs[s][FAMILY_SET] and not any(core.values()) else {}),
            **system_meta(s),
            "breakdown": parts[i],
        })
    n_langs = {t: len({it.split("|")[2] for it in P.items if it.split("|")[1] == t}) for t in TASKS}
    payload = {
        "method": {
            "model": "performance = sigmoid(slope_item * (capability_system - difficulty_item))",
            "reference": "Epoch Capabilities Index, https://epoch.ai/data/eci-documentation/methodology",
            "anchors": dict(ANCHORS),
            "dimensions": [d for d in dims if any(o[2] == d for o in obs)],
            "metrics": {k: metric_meta(k, v) for k, v in metrics.items()},
            "ridge": RIDGE,
            "ci_level": CI_LEVEL,
            "bootstrap": args.bootstrap,
            "n_obs": len(obs),
            "n_items": P.nI,
            "n_langs": n_langs,
            "n_family_items": sum(1 for it in P.items if it.split("|")[1] == FAMILY_SET),
            "min_items": MIN_ITEMS,
            "languages": ({"rule": "declared", "source": "assets/system_languages.json",
                           "n_excluded": int(sum((excluded or {}).values()))}
                          if declared is not None else {"rule": "all"}),
        },
        "systems": systems,
        **item_curves(P, x_hat, a, b, obs),
    }
    if dom_sys:
        payload["domain"] = domain_payload(P, x_hat, a, b, obs, domain, metrics, dom_rows,
                                           dom_sys, dom_items, dom_index, dom_ci, args)
    return payload


def declared_coverage(system, declared):
    """{set: languages of its basket (utils.benchmark.langs_for) the system declares}."""
    langs = declared_for(system, declared)
    return {t: len(langs_for(t) if langs is None else langs & set(langs_for(t))) for t in TASKS}


def metric_meta(key, spec):
    d, _, desc, only = spec
    return {"dimension": d, "performance": desc, **({"set": only} if only else {}),
            "native": dict(zip(("label", "unit", "kind", "lower"), NATIVE[key]))}


def system_meta(s):
    return {**({"release": RELEASES[s][0], "release_source": RELEASES[s][1]}
               if s in RELEASES else {}),
            **({"params": {"total": PARAMS[s][0], "active": PARAMS[s][1],
                           "source": PARAMS[s][2]}} if s in PARAMS else {})}


def domain_payload(P, x_hat, a, b, obs, domain, metrics, rows, systems, n_items, index, ci, args):
    """The domain index's payload, shaped like the general one: `systems` ranked by the
    refit index, the domain's item curves (their parameters are the general fit's)."""
    fams = {}
    for r in rows:
        fams.setdefault(int(P.si[r]), set()).add(obs[r][1].split("|")[0])
    keys = [k for k, v in metrics.items() if v[0] == domain]
    out = []
    for s in sorted(systems, key=lambda s: -index[s]):
        name = P.systems[s]
        out.append({"name": name, "index": round(float(index[s]), 1), "ci": ci.get(s),
                    "anchor": False, "n_items": int((P.si[rows] == s).sum()),
                    "families": sorted(fams[s]), **system_meta(name)})
    sub = [obs[r] for r in rows]
    curves = item_curves(P, x_hat, a, b, obs)
    want = {o[1] for o in sub}
    return {
        "method": {
            "model": "performance = sigmoid(slope_item * (capability_system - difficulty_item))",
            "reference": "ECI domain-specific index, https://epoch.ai/data/eci-documentation/domain-specific-eci",
            "anchors": dict(ANCHORS),
            "dimensions": [domain],
            "metrics": {k: metric_meta(k, metrics[k]) for k in keys},
            "item_parameters": "the capability index's fit (difficulty and slope fixed)",
            "ridge": DOMAIN_RIDGE / (len(systems) + 2 * n_items - 1),
            "ci_level": CI_LEVEL,
            "bootstrap": args.bootstrap,
            "n_obs": len(sub),
            "n_items": n_items,
            "min_families": DOMAIN_MIN_FAMILIES,
            "score_range": list(DOMAIN_SCORE_RANGE),
        },
        "systems": out,
        "fit_systems": curves["fit_systems"],
        "items": [it for it in curves["items"] if it["key"] in want],
    }


def item_curves(P, x_hat, a, b, obs):
    """Every item's fitted curve on the index scale plus its observations, for the
    "interpreting the index" panels (ECI's "Interpreting the ECI"). With index = a + b·C,

        performance = sigmoid(slope · (index − difficulty)),

    difficulty = a + b·D (the index at which the expected performance is ½) and
    slope = α / b (per index point). `obs` rows are [system, raw value] with the system
    an index into `fit_systems`, the raw value in the metric's own unit."""
    _, D, A = P.unpack(x_hat)
    per = {it: [] for it in P.items}
    for o, s in zip(obs, P.si):
        per[o[1]].append([int(s), round(o[4], 4)])
    return {
        "fit_systems": list(P.systems),
        "items": [{"key": it, "difficulty": round(float(a + b * D[i]), 2),
                   "slope": round(float(A[i] / b), 5), "obs": per[it]}
                  for i, it in enumerate(P.items)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=SNAPSHOT_PATH, help="results snapshot (build_results.py)")
    ap.add_argument("--speaking-rate", default=SPEAKING_RATE,
                    help="speaking-rate payload (build_speaking_rate.py), for the prosody index")
    ap.add_argument("--families", default=FAMILIES,
                    help="families payload (build_families.py), the reading-family items")
    ap.add_argument("--languages", default=LANGUAGES,
                    help="each system's declared languages (assets/system_languages.json)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--bootstrap", type=int, default=500, help="bootstrap refits for the CIs (0 = none)")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    rows = load_snapshot(args.snapshot)
    obs = observations(rows)
    if not obs:
        raise SystemExit(f"error: no scored full-set leaves in {args.snapshot}")
    if not os.path.isfile(args.speaking_rate):
        raise SystemExit(f"error: {args.speaking_rate} missing -- run build_speaking_rate.py first "
                         "(the prosody index needs its char/s pace items)")
    if not os.path.isfile(args.families):
        raise SystemExit(f"error: {args.families} missing -- run build_families.py first "
                         "(the capability index takes the reading families' grades)")
    with open(args.speaking_rate, encoding="utf-8") as f:
        pros_all = (observations(rows, PROSODY_METRICS)
                    + charsec_observations(json.load(f), scored_leaves(rows)))
    with open(args.families, encoding="utf-8") as f:
        cap_all = obs + family_observations(json.load(f))
    declared = load_declared(args.languages)
    cap_obs, excluded = in_distribution(cap_all, declared)
    pros_obs, pros_excluded = in_distribution(pros_all, declared)
    cap_obs, few = with_enough_items(cap_obs)
    all_obs, few_all = with_enough_items(cap_all)
    if few:
        print(f"[capability_index] fewer than {MIN_ITEMS} declared-language items, left out: {', '.join(few)}")
    if few_all:
        print(f"[capability_index] all languages: fewer than {MIN_ITEMS} items, left out: {', '.join(few_all)}")
    print("[capability_index] out-of-distribution scores left out: "
          + (", ".join(f"{s} {n}" for s, n in sorted(excluded.items(), key=lambda kv: -kv[1]))
             or "none"))

    t0 = time.time()
    payload = build_index(cap_obs, {**METRICS, **FAMILY_METRICS}, DIMENSIONS, args,
                          domain=READING, declared=declared, excluded=excluded)
    payload["reading"] = payload.pop("domain")
    payload["prosody"] = build_index(pros_obs, PROSODY_METRICS, ASPECTS, args,
                                     declared=declared, excluded=pros_excluded)
    payload["all_languages"] = build_index(all_obs, {**METRICS, **FAMILY_METRICS}, DIMENSIONS, args)
    write_json_atomic(args.out, payload, indent=1)
    for name, p in (("capability", payload), ("reading", payload["reading"]),
                    ("prosody", payload["prosody"]), ("all languages", payload["all_languages"])):
        m = p["method"]
        print(f"[capability_index] {name}: {len(p['systems'])} systems · {m['n_items']} items · "
              f"{m['n_obs']} scores")
    print(f"[capability_index] {args.bootstrap} bootstrap refits each · {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
