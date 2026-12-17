#!/usr/bin/env python3
"""Does hearing the dialogue context change a model's tone, and is it the
conversation or just the voices? Paired analysis of the dialogue families'
emotion2vec+ scores across one model's context arms.

    python scripts/analysis/analyze_dialogue_context.py           # one-screen summary
    python scripts/analysis/analyze_dialogue_context.py --full    # + every comparison by subset
    python scripts/analysis/analyze_dialogue_context.py --families multidialog --out /tmp/ctx.md

Each model runs in up to three arms on the same items: `real` (the turns that
really preceded the target), `none` (the target line alone) and `mismatched`
(`dialogue_mismatch.jsonl`: the same speakers in the same order, turns from
another conversation). `real - none` is the effect of context; `real -
mismatched` is the part of it that comes from what was said rather than from
hearing the voices and the recording; `mismatched - none` is the part that
does not.

`RESULTS_CONDITIONS.md` reports each arm's top-1 match rate separately, which
throws away most of the signal: the arms ran on the same items, and the scorer
already stores every item's nine class scores. This script reads those files
(no model, no GPU) and compares two arms item by item on three measures:

* `match`  top-1 emotion2vec+ class == gold (the published headline);
* `p_gold` the score emotion2vec+ gives the gold class -- the continuous
           version of `match`;
* `JS`     Jensen-Shannon divergence (base 2, 0..1, lower = closer) between the
           generation's nine-class score vector and the real recording's
           (`human_emotion_scores.jsonl`, from `score_emotion.py --human`) --
           tone fit judged against the real turn instead of its label;
* `AVD`, `L-emo`, `L-tone` distances to the real recording in continuous
           representations, when the per-clip scorers have run
           (`VECTOR_METRICS`): arousal / dominance / valence
           (scripts/score/score_avd.py), LAION's 40 emotion intensities and its
           nine affective delivery dimensions (scripts/score/score_laion_ev.py).

The distances are reported in % of the set's chance distance -- the mean
distance between the real recordings of two different items -- so 0 is the
real recording itself and 100 is no closer than an unrelated real turn, on
every measure alike. Each row also gives the share of items on which the first
arm is the better one (`better`, ties counted half).

A generation counts as failed when it has no wav or emotion2vec+ row, is a
runaway or stopped at its length cap (`generation_report.json`,
utils/runaway.py), or holds nothing the ASR can read as the line: the
transcript recovers none of its words (`wav_res_ref_text.wer.raw`, including
UNSCOREABLE imputations). Failed generations are left out of every measure,
pair by pair: an item's difference averages the reference conditions in which
both arms succeeded, and an item with none left is dropped. Each table gives
both arms' failure rates over the subset's generations in a column of its own
(`failed`), so a model cannot look better by failing on the hard items. Items
whose target recording shares audio with one of its real context turns (MELD
cuts some utterances with a neighbour inside) are left out altogether: the
real recording would contain the context, or the model would hear the target.

A comparison with the `mismatched` arm covers only the items that have a
control context. The table gives the mean difference, a 95% bootstrap interval
over items, and a two-sided sign-flip permutation p-value over items, for all
items, for the items whose real recording emotion2vec+ itself labels correctly
(`recognizable`: there a miss is the system's, not the scorer's), and for the
carry / shift halves.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.score.score_emotion import LABELS  # noqa: E402
from utils.average_wer import UNSCOREABLE_TAG  # noqa: E402
from utils.dialogue_scoring import load_audio_16k  # noqa: E402
from utils.genclient import MISMATCH_FILE, load_dialogue  # noqa: E402

REF_CONDS = ("clean", "tel", "opus", "gsm", "short")
ARMS = ("real", "none", "mismatched")
#: (label, real-context system, no-context system, mismatched-context system)
DEFAULT_MODELS = (
    ("CSM-turns", "csmturns_zonos3mini-mect60k-lead32-step-25000",
     "csmturnsnoctx_zonos3mini-mect60k-lead32-step-25000",
     "csmturnsmismatch_zonos3mini-mect60k-lead32-step-25000"),
    ("Sesame CSM-1B", "sesame_csm1b", "sesamenoctx_csm1b", "sesamemismatch_csm1b"),
)
COMPARISONS = (("real", "none"), ("real", "mismatched"), ("mismatched", "none"))
METRICS = ("match", "p_gold", "JS", "AVD", "L-emo", "L-tone")
SUBSETS = ("all", "recognizable", "carry", "shift")
#: Peak normalised cross-correlation from which a target and a context turn
#: share audio: the MELD pairs that do score 0.99-1.0, every other pair <= 0.34.
OVERLAP_CORR = 0.9


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _vector(scores):
    """Nine-class score dict -> probability vector in `LABELS` order, or None."""
    if not scores:
        return None
    v = np.array([float(scores[lab]) for lab in LABELS])
    return v / v.sum() if v.sum() > 0 else None


def js_divergence(p, q):
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint), along
    the last axis (so a batch of vectors against one gives a vector)."""
    m = (p + q) / 2

    def kl(a):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, a * np.log2(a / m), 0.0).sum(axis=-1)
    return (kl(p) + kl(q)) / 2


def _avd(row):
    """An `avd_scores.jsonl` row (scripts/score/score_avd.py) -> (arousal, dominance, valence)."""
    return np.array([row["arousal"], row["dominance"], row["valence"]])


#: LAION's Empathic Insight extras that describe how something is said, not who
#: says it or how it was recorded (age, gender, pitch, noise and quality left out).
LAION_TONE = ("eiv_extra:Arousal", "eiv_extra:Valence", "eiv_extra:Submissive_vs._Dominant",
              "eiv_extra:Serious_vs._Humorous", "eiv_extra:Soft_vs._Harsh",
              "eiv_extra:Warm_vs._Cold", "eiv_extra:Monotone_vs._Expressive",
              "eiv_extra:Confident_vs._Hesitant",
              "eiv_extra:Vulnerable_vs._Emotionally_Detached")


def _laion(row, names=None):
    """A `laion_scores.jsonl` row (scripts/score/score_laion_ev.py) -> the z-scores of
    `names` (default: the 40 `emo_*` intensities), or None if one is missing."""
    z = row["z"]
    keys = names or [k for k in z if k.startswith("emo_")]
    vals = [z.get(k) for k in keys]
    return None if any(v is None for v in vals) else np.array(vals, float)


def euclidean(a, b):
    return np.linalg.norm(a - b, axis=-1)


def rms_difference(a, b):
    """Root-mean-square difference of two z-score vectors (in SDs)."""
    return np.sqrt(np.mean((a - b) ** 2, axis=-1))


def chance_distance(vectors, dist):
    """Mean distance between the real recordings of two different items: the
    distance a response would have if it were an unrelated real turn of the
    set. None when fewer than two items have a vector."""
    v = [x for x in vectors if x is not None]
    if len(v) < 2:
        return None
    v = np.stack(v)
    total = sum(float(dist(row, v).sum()) for row in v)   # the diagonal adds 0
    return total / (len(v) * (len(v) - 1))


#: Continuous representations scored per clip: the file stem of the scorer
#: (`<stem>_scores.jsonl` per leaf, `human_<stem>_scores.jsonl` and
#: `context_<stem>_scores.jsonl` in the set dir), row -> vector, distance, label.
VECTOR_METRICS = {
    "AVD": {"stem": "avd", "parse": _avd, "dist": euclidean,
            "label": "arousal / dominance / valence, Euclidean distance"},
    "L-emo": {"stem": "laion", "parse": _laion, "dist": rms_difference,
              "label": "LAION 40 emotion intensities (z), RMS difference"},
    "L-tone": {"stem": "laion", "parse": lambda r: _laion(r, LAION_TONE),
               "dist": rms_difference,
               "label": "LAION 9 affective delivery dimensions (z), RMS difference"},
}


def _vectors_by_uid(path, parse):
    return {r["uttid"]: parse(r) for r in _read_jsonl(path)} if os.path.exists(path) else None


def _peak_correlation(a, b):
    """Peak normalised cross-correlation of the shorter clip slid along the
    longer one: 1 when the shorter is a verbatim stretch of the longer."""
    big, small = (a, b) if len(a) >= len(b) else (b, a)
    big, small = big.astype(np.float64), small.astype(np.float64)
    e_small = float(np.sum(small ** 2))
    if e_small == 0.0:
        return 0.0
    n = len(big) + len(small)
    cc = np.fft.irfft(np.fft.rfft(big, n) * np.conj(np.fft.rfft(small, n)), n)
    cc = cc[:len(big) - len(small) + 1]
    cum = np.concatenate([[0.0], np.cumsum(big ** 2)])
    window = cum[len(small):] - cum[:-len(small)]
    # a window far quieter than the clip cannot hold it; skip it rather than
    # divide rounding noise by almost nothing
    loud = window > 0.01 * e_small
    if not loud.any():
        return 0.0
    return float(np.max(cc[loud] / np.sqrt(window[loud] * e_small)))


def overlapping_items(dialogue, items):
    """Uttids whose target recording shares audio with one of its real context
    turns (peak correlation >= `OVERLAP_CORR`); `dialogue` is `load_dialogue`'s."""
    def overlaps(it):
        target = load_audio_16k(os.path.join(REPO, it["target_wav"]))
        return any(_peak_correlation(target, load_audio_16k(c["wav"])) >= OVERLAP_CORR
                   for c in dialogue[it["uttid"]]["context"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        flags = list(pool.map(overlaps, items))
    return [it["uttid"] for it, f in zip(items, flags) if f]


def load_family(data_root, family):
    """The clean set's items: uttids, gold, level, `recognizable`, the real
    recordings' score vectors, which items have a control context, who spoke
    the turn before the target (`prev_speaker`; the control context keeps the
    speakers), and each item's conversation (the resampling unit: items of one
    conversation share context; a set without `conversation` in provenance has
    one item each). Items whose target shares audio with a context turn are
    left out and listed in `dropped`."""
    d = os.path.join(data_root, f"{family}_clean", "en")
    with open(os.path.join(d, "provenance.json"), encoding="utf-8") as f:
        items = json.load(f)["items"]
    dialogue = load_dialogue(d)
    if dialogue is None:
        raise SystemExit(f"error: {d}/dialogue.jsonl does not exist; not a dialogue set")
    dropped = overlapping_items(dialogue, items)
    drop = set(dropped)
    items = [it for it in items if it["uttid"] not in drop]
    uids = [it["uttid"] for it in items]
    gold = [it["emotion"] for it in items]
    human = {r["uttid"]: r for r in _read_jsonl(os.path.join(d, "human_emotion_scores.jsonl"))}
    missing = [u for u in uids if u not in human]
    if missing:
        raise SystemExit(f"error: {d}/human_emotion_scores.jsonl lacks {len(missing)} items "
                         f"(first {missing[0]}); rerun score_emotion.py --human --overwrite")
    mpath = os.path.join(d, MISMATCH_FILE)
    with_mismatch = {r["uttid"] for r in _read_jsonl(mpath)} if os.path.exists(mpath) else set()
    human_vectors = {}
    for name, spec in VECTOR_METRICS.items():
        got = _vectors_by_uid(os.path.join(d, f"human_{spec['stem']}_scores.jsonl"),
                              spec["parse"])
        human_vectors[name] = [got.get(u) for u in uids] if got is not None else None
    hvec = [_vector(human[u]["scores"]) for u in uids]
    chance = {"JS": chance_distance(hvec, js_divergence)}
    chance.update({name: chance_distance(vecs, VECTOR_METRICS[name]["dist"])
                   for name, vecs in human_vectors.items() if vecs is not None})
    return {"uids": uids, "gold": gold, "level": np.array([it["level"] for it in items]),
            "recognizable": np.array([human[u]["hyp_emotion"] == g for u, g in zip(uids, gold)]),
            "hvec": hvec, "human_vectors": human_vectors, "chance": chance,
            "has_mismatch": np.array([u in with_mismatch for u in uids]),
            "prev_speaker": np.array([dialogue[u]["context"][-1]["name"] for u in uids]),
            "cluster": np.array([it.get("conversation", it["uttid"]) for it in items]),
            "dropped": dropped}


def generation_failures(leaf, uids):
    """Bool per uid: no wav, a runaway or a cut at the length cap
    (`generation_report.json`), or audio in which the ASR recovers none of the
    line's words (`wav_res_ref_text.wer.raw`: no hit, or an UNSCOREABLE row)."""
    report = os.path.join(leaf, "generation_report.json")
    raw = os.path.join(leaf, "wav_res_ref_text.wer.raw")
    for path in (report, raw):
        if not os.path.exists(path):
            raise SystemExit(f"error: {path} does not exist; run the leaf's WER scoring first")
    with open(report, encoding="utf-8") as f:
        verdicts = json.load(f)["items"]
    heard = {}
    with open(raw, encoding="utf-8") as f:
        for line in f:
            wav, _, _, hyp, _, dele, sub = line.rstrip("\n").split("\t")
            heard[os.path.basename(wav)[:-4]] = (not hyp.startswith(UNSCOREABLE_TAG)
                                                 and float(dele) + float(sub) < 1 - 1e-6)
    return np.array([not os.path.isfile(os.path.join(leaf, "wavs", f"{u}.wav"))
                     or verdicts.get(u, {}).get("runaway", False)
                     or verdicts.get(u, {}).get("truncated_at_cap", False)
                     or not heard.get(u, False) for u in uids])


def system_failures(results_root, system, family, refs, uids):
    """`bool[n_items, n_refs]`: which of one system's generations failed."""
    return np.stack([generation_failures(os.path.join(results_root, system,
                                                      f"{family}_{ref}", "en"), uids)
                     for ref in refs], axis=1)


def arm_metrics(results_root, system, family, fam, refs):
    """(`{metric: array[n_items, n_refs]}`, `failed[n_items, n_refs]`) of one
    system on one family, or None when the system has no scored leaf of the
    family. A failed generation is NaN in every metric. A `VECTOR_METRICS`
    entry (distance to the real recording) is present only when every leaf and
    the real recordings were scored that way."""
    leaves = [os.path.join(results_root, system, f"{family}_{ref}", "en") for ref in refs]
    paths = [os.path.join(leaf, "emotion_scores.jsonl") for leaf in leaves]
    if not any(os.path.exists(p) for p in paths):
        return None
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"error: {missing[0]} does not exist; score that leaf first")
    n = len(fam["uids"])
    failed = system_failures(results_root, system, family, refs, fam["uids"])
    out = {m: np.full((n, len(refs)), np.nan) for m in ("match", "p_gold", "JS")}
    for name, spec in VECTOR_METRICS.items():
        human = fam["human_vectors"][name]
        gen = [_vectors_by_uid(os.path.join(leaf, f"{spec['stem']}_scores.jsonl"),
                               spec["parse"]) for leaf in leaves]
        if human is None or any(g is None for g in gen):
            continue
        out[name] = np.array([[spec["dist"](g[u], h) if g.get(u) is not None and h is not None
                               else np.nan for g in gen]
                              for u, h in zip(fam["uids"], human)])
    for j, path in enumerate(paths):
        got = {r["uttid"]: _vector(r["scores"]) for r in _read_jsonl(path)}
        for i, (u, g) in enumerate(zip(fam["uids"], fam["gold"])):
            v = got.get(u)
            if v is None:
                failed[i, j] = True
                continue
            h = fam["hvec"][i]
            out["JS"][i, j] = js_divergence(v, h) if h is not None else np.nan
            # emotion2vec+ has no class for some golds ("curious"): no match possible
            if g in LABELS:
                out["match"][i, j] = float(LABELS[int(np.argmax(v))] == g)
                out["p_gold"][i, j] = v[LABELS.index(g)]
    for m in out.values():
        m[failed] = np.nan
    return out, failed


def _row_mean(x):
    """Mean of each row over its non-NaN cells; NaN for a row with none."""
    ok = ~np.isnan(x)
    n = ok.sum(axis=1)
    return np.where(n > 0, np.where(ok, x, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)


def paired_test(a, b, rng, n_boot, clusters=None):
    """Mean of each arm, mean per-item difference (a - b over the refconds in
    which both are present), its 95% bootstrap interval and sign-flip p-value.
    A cell that is NaN in either arm (a failed generation, a gold with no
    class) leaves the pair out; an item with no pair left is left out. With
    `clusters` (one label per row), whole clusters are resampled and
    sign-flipped together, since their items are not independent."""
    both = ~(np.isnan(a) | np.isnan(b))
    keep = both.any(axis=1)
    if not keep.any():
        return None
    a = np.where(both, a, np.nan)[keep]
    b = np.where(both, b, np.nan)[keep]
    am, bm = _row_mean(a), _row_mean(b)
    d = am - bm
    labels = np.arange(len(d)) if clusters is None else np.asarray(clusters)[keep]
    _, inv = np.unique(labels, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    counts = np.bincount(inv).astype(float)
    c = len(sums)
    obs = d.mean()
    idx = rng.integers(0, c, size=(n_boot, c))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    perm = (rng.choice((-1.0, 1.0), size=(n_boot, c)) * sums).sum(axis=1) / counts.sum()
    p = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (n_boot + 1)
    return {"n": len(d), "clusters": c, "a": am.mean(), "b": bm.mean(), "diff": obs,
            "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5), "p": p,
            "pos": float(np.mean(d > 0)), "neg": float(np.mean(d < 0))}


#: Measures where higher is better; every other one is a distance to the real recording.
RATES = ("match", "p_gold")


def _scale(metric, chance):
    """Display factor: % for a rate, % of the chance distance for a distance."""
    return 100.0 if metric in RATES else 100.0 / chance[metric]


def _better(metric, r):
    """Share of items on which the first arm is better, ties counted half."""
    wins = r["pos"] if metric in RATES else r["neg"]
    return wins + (1.0 - r["pos"] - r["neg"]) / 2


def _n(r):
    """Items, and the conversations they were resampled by when fewer."""
    return f"{r['n']} ({r['clusters']})" if r["clusters"] != r["n"] else f"{r['n']}"


def _pct(x):
    return f"{100 * x:.1f}"


def _chance_line(chance):
    return ("Chance distance (mean distance between the real recordings of two "
            "different items) = 100: " +
            ", ".join(f"{m} {v:.3f}" for m, v in chance.items() if v is not None) + ".")


def render(blocks):
    lines, family_seen = [], None
    for (family, label, a, b, n_refs), table, failed, chance in blocks:
        if family != family_seen:
            lines += [f"## `{family}`", "", _chance_line(chance), ""]
            family_seen = family
        lines += [f"### `{family}` — {label}: {a} − {b} ({n_refs} refconds pooled)", "",
                  f"| items | n (conversations) | metric | {a} | {b} | Δ | 95% CI | p "
                  f"| {a} better | failed % {a} / {b} |",
                  "|---|--:|---|--:|--:|--:|---|--:|--:|--:|"]
        for subset, metric, r in table:
            if r is None:
                continue
            k = _scale(metric, chance)
            unit = "%" if metric in RATES else "% of chance"
            fa, fb = failed[subset]
            lines.append(f"| {subset} | {_n(r)} | {metric} ({unit}) | {k * r['a']:.1f} | "
                         f"{k * r['b']:.1f} | {k * r['diff']:+.1f} | "
                         f"[{k * r['lo']:+.1f}, {k * r['hi']:+.1f}] | {r['p']:.3f} "
                         f"| {_pct(_better(metric, r))}% | {_pct(fa)} / {_pct(fb)} |")
        lines.append("")
    lines += ["`match` and `p_gold` in %, higher = closer to the gold emotion. The "
              "distances to the real recording — `JS` (emotion2vec+ class scores), "
              "`AVD` (arousal / dominance / valence), `L-emo` / `L-tone` (LAION's 40 "
              "emotion intensities / nine affective delivery dimensions) — are in % of "
              "the set's chance distance: 0 = the real recording itself, 100 = no "
              "closer than an unrelated real turn; lower = closer. Δ and its interval "
              "are in points of the same scale; Δ > 0 on `match` / `p_gold` and Δ < 0 "
              "on a distance favour the first arm. `better` = share of items on which "
              "the first arm is closer (ties counted half). Failed generations "
              "(runaway, stopped at the length cap, no word of the line recovered by "
              "the ASR, missing) are left out pair by pair; `failed` is each arm's "
              "failure rate over the subset's generations (items × refconds) before "
              "that.", ""]
    return "\n".join(lines)


#: The representations tone following is measured in: the context-turn file in
#: the set dir, the per-leaf file, row -> vector, the real recordings' vectors,
#: the distance and the measure whose chance distance scales it.
FOLLOW_KINDS = (
    ("emotion2vec+ class scores, JS divergence",
     {"context": "context_emotion_scores.jsonl", "leaf": "emotion_scores.jsonl",
      "parse": lambda r: _vector(r["scores"]), "human": lambda fam: fam["hvec"],
      "dist": js_divergence, "metric": "JS"}),
    *((spec["label"],
       {"context": f"context_{spec['stem']}_scores.jsonl",
        "leaf": f"{spec['stem']}_scores.jsonl", "parse": spec["parse"],
        "human": lambda fam, name=name: fam["human_vectors"][name], "dist": spec["dist"],
        "metric": name})
      for name, spec in VECTOR_METRICS.items()),
)


def load_previous_turns(data_root, family, kind):
    """{"real": {uttid: vec}, "mismatched": {uttid: vec}}: the turn right before
    the target in the real and in the control context, in `kind`'s
    representation, or None when the context turns were not scored that way."""
    path = os.path.join(data_root, f"{family}_clean", "en", kind["context"])
    if not os.path.exists(path):
        return None
    last = {}
    for r in _read_jsonl(path):
        key = (r["uttid"], r["arm"])
        if key not in last or r["turn"] > last[key][0]:
            last[key] = (r["turn"], kind["parse"](r))
    out = {"real": {}, "mismatched": {}}
    for (u, arm), (_, v) in last.items():
        out[arm][u] = v
    return out


def arm_vectors(results_root, system, family, refs, kind):
    """[{uttid: vector}] per refcond of one system, or None when not all scored."""
    paths = [os.path.join(results_root, system, f"{family}_{ref}", "en", kind["leaf"])
             for ref in refs]
    if not all(os.path.exists(p) for p in paths):
        return None
    return [{r["uttid"]: kind["parse"](r) for r in _read_jsonl(p)} for p in paths]


def partnered(heard, speakers, clusters):
    """Bool per item: it has a heard turn, and an item of another conversation
    has one by the same speaker -- the items `following` can score."""
    has = np.array([h is not None for h in heard])
    return np.array([bool(has[i] and np.any(has & (speakers == speakers[i])
                                             & (clusters != clusters[i])))
                     for i in range(len(heard))])


def following(responses, heard, speakers, clusters, dist):
    """Per item: how much closer the response is to the turn heard before it
    than to the turns heard before the other items -- the mean distance to the
    partners' turns minus the distance to its own. Partners are the items whose
    previous turn has the same speaker, from another conversation: their turns
    went through the same item selection as this one's, so a response unrelated
    to its own turn scores 0 on average, whatever it sounds like. NaN where the
    response is missing or the item is not `partnered`."""
    out = np.full(len(responses), np.nan)
    has = np.array([h is not None for h in heard])
    for i in np.flatnonzero(partnered(heard, speakers, clusters)):
        if responses[i] is None:
            continue
        group = np.flatnonzero(has & (speakers == speakers[i]) & (clusters != clusters[i]))
        d = dist(responses[i], np.stack([heard[j] for j in group]))
        out[i] = float(d.mean()) - float(dist(responses[i], heard[i]))
    return out


def tone_following(fam, prev, kind, models, results_root, family, refs, rng, n_boot):
    """Rows of one tone-following table: the real recording, then every model arm,
    each scored by `following` against the turns it heard -- the real previous
    turns, or for the mismatched arm the control ones (for the no-context arm,
    the real ones it never heard: what its text alone follows). Failed
    generations are left out; each arm's row carries its failure rate."""
    uids, dist = fam["uids"], kind["dist"]
    speakers, clusters = fam["prev_speaker"], fam["cluster"]
    heard = {"real": [prev["real"].get(u) for u in uids],
             "mismatched": [prev["mismatched"].get(u) if m else None
                            for u, m in zip(uids, fam["has_mismatch"])]}
    heard["none"] = heard["real"]
    human = following(kind["human"](fam), heard["real"], speakers, clusters, dist)[:, None]
    zero = np.zeros_like(human)
    rows = [("real recording", "real conversation",
             paired_test(human, zero, rng, n_boot, clusters),
             float(np.mean(human[~np.isnan(human)] > 0)), None)]
    for label, *systems in models:
        for arm, sys_ in zip(ARMS, systems):
            vecs = arm_vectors(results_root, sys_, family, refs, kind)
            if vecs is None:
                continue
            failed = system_failures(results_root, sys_, family, refs, uids)
            f = np.stack([following([None if failed[i, j] else v.get(u)
                                     for i, u in enumerate(uids)],
                                    heard[arm], speakers, clusters, dist)
                          for j, v in enumerate(vecs)], axis=1)
            per_item = _row_mean(f)[:, None]
            eligible = partnered(heard[arm], speakers, clusters)
            heard_label = {"real": "real conversation", "none": "nothing",
                           "mismatched": "other conversation"}[arm]
            rows.append((f"{label} ({arm})", heard_label,
                         paired_test(per_item, zero, rng, n_boot, clusters),
                         float(np.mean(f[~np.isnan(f)] > 0)),
                         float(failed[eligible].mean())))
            if arm == "real":
                rows.append((f"real recording − {label} (real)", "",
                             paired_test(human, per_item, rng, n_boot, clusters), None, None))
    return rows


def render_following(sections):
    lines = ["## Tone following", "",
             "Is the response closer to the turn heard right before it than to the "
             "turns heard before the other items whose previous turn has the same "
             "speaker (other conversations)? Value = mean d(response, their turns) − "
             "d(response, its own turn), in % of the set's chance distance (as above): "
             "> 0 means it follows its own turn, +10 = closer to it by a tenth of the "
             "distance between two unrelated real turns. Every turn compared went "
             "through the same item selection, so a response unrelated to its turn "
             "scores 0 on average. The mismatched arm is scored against the control "
             "turns it heard; the no-context arm against the real ones it never heard. "
             "`n` = items with a same-speaker partner; `closer` = share of items "
             "(× refconds) with a positive value; `failed` = the arm's failure rate over "
             "those items' generations, which are left out.", ""]
    for family, kind_label, _, rows, chance in sections:
        k = 100.0 / chance
        lines += [f"### `{family}` — {kind_label} (chance distance {chance:.3f})", "",
                  "| response | heard | n (conversations) | following (% of chance) "
                  "| 95% CI | p | closer | failed % |",
                  "|---|---|--:|--:|---|--:|--:|--:|"]
        for who, heard, r, closer, failed in rows:
            if r is None:
                continue
            lines.append(f"| {who} | {heard} | {_n(r)} | {k * r['diff']:+.1f} | "
                         f"[{k * r['lo']:+.1f}, {k * r['hi']:+.1f}] "
                         f"| {r['p']:.3f} | {'' if closer is None else f'{100 * closer:.0f}%'} "
                         f"| {'' if failed is None else _pct(failed)} |")
        lines.append("")
    return "\n".join(lines)


def family_refs(data_root, family):
    """The reference conditions the family was built in (`data/<family>_<ref>/en`)."""
    return [ref for ref in REF_CONDS
            if os.path.isdir(os.path.join(data_root, f"{family}_{ref}", "en"))]


#: Names and measures of the summary tables.
SET_NAMES = {"dialogue": "MELD", "multidialog": "MultiDialog",
             "multidialogroll": "MultiDialog, every turn",
             "dialogueroll": "MELD dev/train, every turn"}
SHORT = {"p_gold": "gold-class score", "JS": "emotion2vec+", "AVD": "A/V/D",
         "L-emo": "LAION emotions", "L-tone": "LAION tone"}
EFFECTS = {("real", "none"): "context (real − none)",
           ("real", "mismatched"): "content (real − mismatched)"}


def _cell(value, r):
    """`value` to one decimal, bold when `r`'s 95% interval excludes 0."""
    if r is None:
        return "–"
    s = f"{value:+.1f}"
    return f"**{s}**" if r["lo"] > 0 or r["hi"] < 0 else s


def _gain(metric, r, chance):
    """How much better the first arm is: points of `p_gold`, or points of the
    chance distance closed toward the real recording."""
    if r is None:
        return "–"
    k = 100.0 if metric in RATES else -100.0 / chance[metric]
    return _cell(k * r["diff"], r)


def render_summary(blocks, sections, labels):
    """The two headline tables: what context and its content gain, over all
    items; and whether each response follows the tone of the turn before it."""
    metrics = [m for m in METRICS if m != "match"]
    lines = ["## Summary", "",
             "Gain from hearing the dialogue, all items: `gold-class score` in "
             "percentage points, the other columns in points of the chance distance "
             "closed toward the real recording (100 = the whole distance between two "
             "unrelated real turns). > 0 = the first arm is better; **bold** = the 95% "
             "interval excludes 0. `failed` = failed generations of the first / second "
             "arm (%), left out of every column.", "",
             "| set | model | effect | " + " | ".join(SHORT[m] for m in metrics)
             + " | failed % |",
             "|---|---|---|" + "--:|" * (len(metrics) + 1)]
    for (family, label, a, b, _), table, failed, chance in blocks:
        if (a, b) not in EFFECTS:
            continue
        got = {m: r for s, m, r in table if s == "all"}
        fa, fb = failed["all"]
        lines.append(f"| {SET_NAMES.get(family, family)} | {label} | {EFFECTS[a, b]} | "
                     + " | ".join(_gain(m, got.get(m), chance) for m in metrics)
                     + f" | {_pct(fa)} / {_pct(fb)} |")
    by_family = {}
    for family, _, metric, rows, chance in sections:
        by_family.setdefault(family, {})[metric] = (
            {who: r for who, _, r, _, _ in rows}, 100.0 / chance)
    if not by_family:
        return "\n".join(lines) + "\n"
    cols = [m for m in METRICS if any(m in kinds for kinds in by_family.values())]
    lines += ["", "Tone following: is the response closer to the turn right before it "
              "than to the turns before other items, by the same speaker in other "
              "conversations? Points of the chance distance; a response unrelated to "
              "its turn scores 0 on average, > 0 = it follows its turn; **bold** = the "
              "95% interval excludes 0. Models: with the context / without it (the line "
              "alone: what they follow from the text). The real recording's following "
              "includes shared recording conditions (its previous turn comes from the "
              "same scene or session).", "",
              "| set | response | " + " | ".join(SHORT[m] for m in cols) + " |",
              "|---|---|" + "--:|" * len(cols)]
    for family, kinds in by_family.items():
        def cell(metric, who):
            if metric not in kinds:
                return "–"
            rows, k = kinds[metric]
            r = rows.get(who)
            return "–" if r is None else _cell(k * r["diff"], r)
        name = SET_NAMES.get(family, family)
        lines.append(f"| {name} | real recording | "
                     + " | ".join(cell(m, "real recording") for m in cols) + " |")
        for label in labels:
            lines.append(f"| {name} | {label} | "
                         + " | ".join(f"{cell(m, f'{label} (real)')} / "
                                      f"{cell(m, f'{label} (none)')}" for m in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--families", nargs="+",
                    help="dialogue families (default: every one in `SET_NAMES` whose "
                         "clean set is built)")
    ap.add_argument("--refs", nargs="+", choices=REF_CONDS,
                    help="reference conditions to pool (default: every one the "
                         "family was built in)")
    ap.add_argument("--model", nargs=4, action="append",
                    metavar=("LABEL", "REAL", "NONE", "MISMATCHED"),
                    help="a model's three context systems (repeatable; default: "
                         "CSM-turns and Sesame CSM-1B); an arm never run is skipped")
    ap.add_argument("--results", default=os.path.join(REPO, "results"))
    ap.add_argument("--data", default=os.path.join(REPO, "data"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full", action="store_true",
                    help="also every comparison by subset with intervals and p-values, "
                         "and the full tone-following tables")
    ap.add_argument("--out", help="also write the markdown here")
    args = ap.parse_args()

    models = args.model or DEFAULT_MODELS
    families = args.families or [f for f in SET_NAMES
                                 if os.path.isdir(os.path.join(args.data, f"{f}_clean", "en"))]
    fams = {family: load_family(args.data, family) for family in families}
    refs = {family: args.refs or family_refs(args.data, family) for family in fams}
    notes = [f"- {SET_NAMES.get(family, family)}: {len(fam['dropped'])} item(s) left out, "
             f"their target recording shares audio with a context turn "
             f"({', '.join(fam['dropped'])})"
             for family, fam in fams.items() if fam["dropped"]]
    blocks = []
    for family, fam in fams.items():
        masks = {"all": np.ones(len(fam["uids"]), bool), "recognizable": fam["recognizable"],
                 "carry": fam["level"] == "carry", "shift": fam["level"] == "shift"}
        for label, *systems in models:
            arms = {arm: arm_metrics(args.results, sys_, family, fam, refs[family])
                    for arm, sys_ in zip(ARMS, systems)}
            for a, b in COMPARISONS:
                if arms[a] is None or arms[b] is None:
                    continue
                (ma, fa), (mb, fb) = arms[a], arms[b]
                scope = fam["has_mismatch"] if "mismatched" in (a, b) else masks["all"]
                rng = np.random.default_rng(args.seed)
                metrics = [m for m in METRICS if m in ma and m in mb]
                table = [(s, m, paired_test(ma[m][masks[s] & scope], mb[m][masks[s] & scope],
                                            rng, args.n_boot, fam["cluster"][masks[s] & scope]))
                         for s in SUBSETS for m in metrics]
                failed = {s: (fa[masks[s] & scope].mean(), fb[masks[s] & scope].mean())
                          for s in SUBSETS}
                blocks.append(((family, label, a, b, len(refs[family])), table, failed,
                               fam["chance"]))
    sections = []
    for family, fam in fams.items():
        for kind_label, kind in FOLLOW_KINDS:
            prev = load_previous_turns(args.data, family, kind)
            if (prev is None or kind["human"](fam) is None
                    or fam["chance"].get(kind["metric"]) is None):
                continue
            rows = tone_following(fam, prev, kind, models, args.results, family,
                                  refs[family], np.random.default_rng(args.seed), args.n_boot)
            sections.append((family, kind_label, kind["metric"], rows,
                             fam["chance"][kind["metric"]]))
    text = render_summary(blocks, sections, [label for label, *_ in models])
    if notes:
        text += "\nLeft out:\n\n" + "\n".join(notes) + "\n"
    if args.full:
        text += "\n" + render(blocks)
        if sections:
            text += "\n" + render_following(sections)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
