#!/usr/bin/env python3
"""Build RESULTS_CONDITIONS.md: one table per question, over the fixed roster.

Part 1 (reading) grades the clean-prompt text families over up to 3 draws per
item (draw 1 is `results/<sys>/<set>/<lang>`, draw k >= 2
`results/_draws/run<k>/<sys>/<set>/<lang>`). Part 2 (prompt robustness) is one
draw of `vbsent` and `emotionx` under every reference condition, each condition
a per-item paired contrast against `clean` (paired bootstrap stratified by
language, Holm over the five non-clean conditions). Part 3 holds the sets kept
for comparability with published numbers (CV3 `emotion`, `nonverbal`).

Every value is read per item from the leaf's own score files, and the failure
rule (`utils/failures.py`) is applied per leaf before anything is aggregated: a
failed generation is wrong on a binary metric, WER_CLIP 100, capped Kana-CER 1,
and dropped from speaker similarity and MOS. Every table shows `fail %`.

A missing measurement prints as `-`. It is never zero and never imputed.

    python scripts/results_doc/build_conditions.py
    python scripts/results_doc/build_conditions.py --results results --out RESULTS_CONDITIONS.md
    python scripts/results_doc/build_conditions.py --families "vbsent emotionx" --langs "en zh"
    python scripts/results_doc/build_conditions.py --write-lock
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils import roster as R  # noqa: E402  (utils/roster.py)
from scripts.results_doc.rd_common import (RESULTS_ROOT, data_langs, label,  # noqa: E402
                       ordered_langs)
from utils.atomic import write_json_atomic  # noqa: E402
from utils.failures import failures as leaf_failures  # noqa: E402
from utils.paired_stats import holm, mcnemar, paired_bootstrap  # noqa: E402
from utils.per_uid import load_leaf, parse_score_path, parse_spk as parse_spk_items  # noqa: E402
from utils.per_uid import parse_text  # noqa: E402

#: Reference conditions, in degradation order. `clean` is the control.
REF_CONDS = ("clean", "tel", "gsm", "short", "room", "xling")
NON_CLEAN = REF_CONDS[1:]
DEGRADING = ("tel", "gsm", "short", "room")
#: Families run under every reference condition; every other family is clean only.
ROBUST_FAMILIES = ("vbsent", "emotionx")
#: The cross (Coverage table) and, last, the drama3 set reported for comparability.
CROSS_FAMILIES = ("vbsent", "emotionx", "nsw", "entityx", "norm", "normcase", "homograph",
                  "names", "longform", "oration", "joyo", "emotion")
FAMILIES = CROSS_FAMILIES + ("nonverbal",)
NSW_CLASSES = ("digits", "characters", "telephone", "money", "date", "address", "cardinal",
               "ordinal", "decimal", "percent", "time", "measure")
MAX_DRAWS = 3
MDE_POINTS = 3.0
ALPHA = 0.05
N_BOOT = 10000
SEED = 20260717
MULTIPLICITY = "Holm over the five non-clean conditions per system, family and metric"

SET_RE = re.compile(r"^(?P<family>[a-z]+)_(?P<ref>" + "|".join(REF_CONDS) + r")$")
DATA_ROOT = os.path.join(REPO, "data")
LOCK = os.path.join(REPO, "assets", "locks", "ztts3_protocol.json")
#: The code whose sha256 the lock records.
LOCKED_CODE = ("scripts/results_doc/build_conditions.py", "utils/paired_stats.py",
               "utils/failures.py", "utils/nsw_value.py")
MISSING = "-"
WER_RE = re.compile(r"WER:\s*([\d.naife-]+),.*WER_CLIP:\s*([\d.naife-]+)")
GOP_DIR = os.path.join(REPO, "assets", "gop")


def family_refs(family):
    return REF_CONDS if family in ROBUST_FAMILIES else ("clean",)


# --------------------------------------------------------------------------- #
# leaf-level parsers kept for importers (build_entity, build_gop_dashboard,
# build_reliability) and for the nonverbal NVMOS cells
# --------------------------------------------------------------------------- #
def parse_set_dir(name):
    """`vbsent_tel` -> `("vbsent", "tel")`, or None if not a cross set."""
    m = SET_RE.match(name)
    if not m:
        return None
    return m.group("family"), m.group("ref")


def _tail(path, nbytes=512):
    try:
        with open(path, "rb") as f:
            try:
                f.seek(-nbytes, os.SEEK_END)
            except OSError:
                f.seek(0)
            return f.read().decode(errors="replace")
    except OSError:
        return ""


def _float(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return None if v != v else v          # NaN is not a measurement


def parse_wer_clip(path):
    """WER_CLIP from a `wav_res_ref_text.wer` footer, or None (`WER: nan` is unscored)."""
    for line in reversed(_tail(path).splitlines()):
        if line.startswith("WER:"):
            m = WER_RE.search(line)
            return _float(m.group(2)) if m else None
    return None


def parse_spk(path):
    """Mean hypothesis-vs-reference similarity (x100) from an `avg` line, or None."""
    for line in reversed(_tail(path, 256).splitlines()):
        if line.startswith("avg "):
            parts = line.split()
            return _float(parts[2]) if len(parts) >= 3 else None
    return None


def parse_sota_mos(path):
    """SOTA-MOS mean, or None. A 0.0 mean is the scorer's crash stub."""
    try:
        with open(path) as f:
            v = _float(f.read().strip())
    except OSError:
        return None
    return v if v and v > 0.0 else None


def parse_avg_rate(path):
    """Rate as a percentage from an `entity_match.txt` / `gop.txt` `avg` line, or None."""
    for line in reversed(_tail(path, 4096).splitlines()):
        if line.startswith("avg "):
            v = _float(line.split()[1] if len(line.split()) >= 2 else None)
            return None if v is None else v * 100.0
    return None


def parse_nvmos(path):
    """The macro NVMOS (0-5) from an `nvmos.txt` / `human_nvmos.txt` `avg` line, or None."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("avg "):
                    return _float(line.split()[1] if len(line.split()) >= 2 else None)
    except OSError:
        return None
    return None


# --------------------------------------------------------------------------- #
# per-item loaders: leaf dir -> {key: value}; key is the uttid, `uttid#k` for norm units
# --------------------------------------------------------------------------- #
def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _norm_items(path):
    with open(path, encoding="utf-8") as f:
        return {it["uttid"]: it for it in json.load(f)["items"]}


def _norm_module():
    from utils import norm_eval
    if not hasattr(norm_eval, "verified_units"):
        raise ImportError("utils.norm_eval.verified_units is missing: the verified norm "
                          "channel needs it (plan step D2)")
    return norm_eval


def load_wer(leaf):
    return load_leaf(leaf)["wer_clip"]


def load_spk(name):
    return lambda leaf: parse_spk_items(os.path.join(leaf, name))


def load_mos(leaf):
    return parse_score_path(os.path.join(leaf, "sota_mos_scores.txt"))


def load_ok(name):
    def load(leaf):
        return {r["uttid"]: int(bool(r["ok"])) for r in _jsonl(os.path.join(leaf, name))}
    return load


def load_gop(leaf):
    """`gop.txt` rows `<uttid> <1|0|NA> ...`; NA -> None."""
    out = {}
    with open(os.path.join(leaf, "gop.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2 or parts[0] == "avg" or parts[0].startswith("#"):
                continue
            out[parts[0]] = None if parts[1] == "NA" else int(parts[1] == "1")
    return out


def load_joyo_exact(leaf):
    return {r["uttid"]: int(r.get("kana_cer") == 0) for r in
            _jsonl(os.path.join(leaf, "joyo_scores.jsonl"))}


def load_joyo_cer(leaf):
    """Kana-CER capped at 1 per item; an unscored item counts 1 (scripts/score/score_joyo.py)."""
    return {r["uttid"]: (1.0 if r.get("kana_cer") is None else min(float(r["kana_cer"]), 1.0))
            for r in _jsonl(os.path.join(leaf, "joyo_scores.jsonl"))}


def load_emotion(leaf):
    out = {}
    for r in _jsonl(os.path.join(leaf, "emotion_scores.jsonl")):
        ref, hyp = r.get("ref_emotion", r.get("ref")), r.get("hyp_emotion", r.get("hyp"))
        out[r["uttid"]] = int(ref is not None and ref == hyp)
    return out


def load_norm_written(leaf):
    """Written-channel norm units: `uttid#k` -> 1 when the unit is read correctly;
    `asr_artifact` units are left out."""
    N = _norm_module()
    out = {}
    for uttid, it in _norm_items(os.path.join(leaf, "norm_eval.json")).items():
        for k, u in enumerate(N._units(it["spans"])):
            if u["verdict"] != "asr_artifact":
                out[f"{uttid}#{k}"] = int(u["verdict"] == "correct")
    return out


def _verified(leaf):
    N = _norm_module()
    return N.verified_units(_norm_items(os.path.join(leaf, "norm_eval.json")),
                            _norm_items(os.path.join(leaf, "norm_eval.spoken.json")))


def load_norm_verified(leaf):
    """Verified norm units (`utils.norm_eval.verified_units`); artifacts left out."""
    return {f"{r['uttid']}#{r['k']}": int(r["verified_ok"]) for r in _verified(leaf)
            if not r["artifact"]}


def load_nsw_form(leaf):
    """`nsw` en form accuracy: an item is right when every non-artifact unit is verified."""
    by = {}
    for r in _verified(leaf):
        if not r["artifact"]:
            by.setdefault(r["uttid"], []).append(r["verified_ok"])
    return {u: int(all(v)) for u, v in by.items()}


WER_FILES = ("wav_res_ref_text.wer.raw", "wav_res_ref_text.wer")
#: metric -> (files any of which marks a scored leaf, loader, kind). The kind sets
#: the failure rule: bin -> 0, wer -> 100, cer -> 1, cont -> dropped.
METRICS = {
    "wer": (WER_FILES, load_wer, "wer"),
    "xrec": (("spk_simi_scores.xrec.txt",), load_spk("spk_simi_scores.xrec.txt"), "cont"),
    "asheard": (("spk_simi_scores.txt",), load_spk("spk_simi_scores.txt"), "cont"),
    "cleanref": (("spk_simi_scores.cleanref.txt",), load_spk("spk_simi_scores.cleanref.txt"),
                 "cont"),
    "mos": (("sota_mos_scores.txt",), load_mos, "cont"),
    "entity": (("entity_match.items.jsonl",), load_ok("entity_match.items.jsonl"), "bin"),
    "nsw": (("nsw_eval.items.jsonl",), load_ok("nsw_eval.items.jsonl"), "bin"),
    "nsw_form": (("norm_eval.spoken.json",), load_nsw_form, "bin"),
    "norm_w": (("norm_eval.json",), load_norm_written, "bin"),
    "norm_v": (("norm_eval.spoken.json",), load_norm_verified, "bin"),
    "gop": (("gop.txt",), load_gop, "bin"),
    "joyo": (("joyo_scores.jsonl",), load_joyo_exact, "bin"),
    "joyo_cer": (("joyo_scores.jsonl",), load_joyo_cer, "cer"),
    "emotion": (("emotion_scores.jsonl",), load_emotion, "bin"),
}
FAIL_VALUE = {"bin": 0, "wer": 100.0, "cer": 1.0}
#: The file that marks a leaf done in the Coverage table.
COVER_METRIC = {"vbsent": "xrec", "emotionx": "emotion", "emotion": "emotion", "nsw": "nsw",
                "entityx": "entity", "norm": "norm_w", "normcase": "norm_w", "homograph": "gop",
                "names": "wer", "longform": "wer", "oration": "wer", "joyo": "joyo"}


def _uid(key):
    return key.split("#", 1)[0]


def apply_failures(values, fails, kind, universe=()):
    """The failure rule on one leaf's `{key: value}`: a failed item is set to the
    kind's failure value (added when the scorer left it out), or dropped for `cont`."""
    if kind == "cont":
        return {k: v for k, v in values.items() if _uid(k) not in fails}
    bad = FAIL_VALUE[kind]
    out = {k: (bad if _uid(k) in fails else v) for k, v in values.items()}
    present = {_uid(k) for k in out}
    for u in fails:
        if u not in present and (not universe or u in universe):
            out[u] = bad
    return out


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _groups(n, strata):
    if strata is None:
        return [np.arange(n)]
    lab = np.asarray(strata, dtype=object)
    return [np.flatnonzero(lab == s) for s in sorted(set(strata))]


def _boot_means(cols, strata, n_boot=N_BOOT, seed=SEED):
    """(n_boot, m) bootstrap means of the (n, m) per-item columns, items resampled
    with replacement within each stratum."""
    n = cols.shape[0]
    rng = np.random.default_rng(seed)
    sums = np.zeros((n_boot, cols.shape[1]))
    for g in _groups(n, strata):
        cg = cols[g]
        chunk = max(1, 2_000_000 // max(1, len(g) * cols.shape[1]))
        for start in range(0, n_boot, chunk):
            k = min(chunk, n_boot - start)
            idx = rng.integers(0, len(g), size=(k, len(g)))
            sums[start:start + k] += cg[idx].sum(axis=1)
    return sums / n


def _boot_category_means(cats, values, strata, n_boot=N_BOOT, seed=SEED):
    """`_boot_means` for items that fall into a few categories (`cats`, ints) with
    per-category column values `values` (ncat, m): resampling n items with
    replacement is a multinomial draw of the category counts, so each resample
    costs O(categories), not O(items)."""
    n = len(cats)
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, values.shape[0]))
    for g in _groups(n, strata):
        freq = np.bincount(cats[g], minlength=values.shape[0]) / len(g)
        counts += rng.multinomial(len(g), freq, size=n_boot)
    return counts @ values / n


def pass_stats(T, strata=None):
    """pass@1 / pass@k / pass^k (`utils.entity_stats.pass_metrics`' definitions) of
    an (n items, k draws) matrix, each with a 95% item-bootstrap percentile interval
    (`bootstrap_pass_metrics`' percentile indexes, vectorized); for a continuous
    metric only `pass_at_1` (the mean) is meaningful."""
    T = np.asarray(T, dtype=float)
    n, k = T.shape
    if n == 0 or k == 0:
        return None
    hits = (T > 0.5).sum(axis=1)
    if np.isin(T, (0.0, 1.0)).all():
        h = np.arange(k + 1, dtype=float)
        values = np.stack([h / k, (h > 0).astype(float), (h == k).astype(float)], 1)
        point = values[hits].mean(axis=0)
        boots = _boot_category_means(hits, values, strata)
    else:
        cols = np.stack([T.mean(axis=1), (hits > 0).astype(float),
                         (hits == k).astype(float)], 1)
        point = cols.mean(axis=0)
        boots = _boot_means(cols, strata)
    boots = np.sort(boots, axis=0)
    lo_i, hi_i = int(N_BOOT * ALPHA / 2), int(N_BOOT * (1 - ALPHA / 2)) - 1
    out = {"n": n, "k": k, "never": int((hits == 0).sum()),
           "sometimes": int(((hits > 0) & (hits < k)).sum()), "always": int((hits == k).sum())}
    for j, key in enumerate(("pass_at_1", "pass_at_k", "pass_all_k")):
        out[key] = float(point[j])
        out[key + "_ci"] = (float(boots[lo_i, j]), float(boots[hi_i, j]))
    return out


class Trials:
    """Per-item draws of one metric: `keys` (uttid or `uttid#k`), `T` (n, k),
    `strata` (language per row), and the failure count over (item, draw)."""

    def __init__(self, keys, T, strata, nfail, ntot):
        self.keys, self.T, self.strata = list(keys), np.asarray(T, dtype=float), list(strata)
        self.nfail, self.ntot = nfail, ntot

    @property
    def k(self):
        return self.T.shape[1] if self.T.ndim == 2 and len(self.keys) else 0

    def stats(self):
        if not self.keys:
            return None
        return pass_stats(self.T, self.strata if len(set(self.strata)) > 1 else None)

    @staticmethod
    def pool(parts):
        parts = [p for p in parts if p is not None and p.keys]
        if not parts:
            return None
        k = min(p.k for p in parts)
        return Trials([(s, key) for p in parts for s, key in zip(p.strata, p.keys)],
                      np.concatenate([p.T[:, :k] for p in parts]),
                      [s for p in parts for s in p.strata],
                      sum(p.nfail for p in parts), sum(p.ntot for p in parts))


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #
def _pct(v, d=1):
    return MISSING if v is None else f"{100 * v:.{d}f}"


def fmt_ci(st, key="pass_at_1", scale=100.0, d=1):
    if not st or st.get(key) is None:
        return MISSING
    lo, hi = st[key + "_ci"]
    return f"{scale * st[key]:.{d}f} [{scale * lo:.{d}f}, {scale * hi:.{d}f}]"


def fmt_delta(r, scale=1.0, d=1, star=False):
    if not r or r.get("delta") is None:
        return MISSING
    return (f"{scale * r['delta']:+.{d}f} [{scale * r['lo']:+.{d}f}, {scale * r['hi']:+.{d}f}]"
            + ("*" if star else ""))


def fail_pct(parts):
    parts = [p for p in parts if p is not None]
    ntot = sum(p.ntot for p in parts)
    return MISSING if not ntot else f"{100 * sum(p.nfail for p in parts) / ntot:.1f}"


def table(head, rows, align=None):
    align = align or ["---"] + [":-:"] * (len(head) - 1)
    return (["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"]
            + ["| " + " | ".join(r) + " |" for r in rows] + [""])


def _sys(s):
    return f"`{label(s)}`"


# --------------------------------------------------------------------------- #
# homograph instrument notes (assets/gop/*.json)
# --------------------------------------------------------------------------- #
def _gop_json(name):
    try:
        with open(os.path.join(GOP_DIR, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _acc(v, ci):
    return "-" if v is None else f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def pron_note():
    """How the three homograph languages are graded, validation numbers from
    `assets/gop/instrument_<lang>.json` and `bench_exc_whd_en.json`."""
    inst = _gop_json("instrument_en.json") or {}
    xwhd = _gop_json("bench_exc_whd_en.json") or {}
    s = (f"English is graded by the `{inst.get('homograph_winner', 'ctc')}` instrument "
         f"(held-out human speech: CTC {_acc(xwhd.get('acc_ctc'), xwhd.get('acc_ctc_ci') or [0, 0])}, "
         f"exemplar {_acc(xwhd.get('acc_exc'), xwhd.get('acc_exc_ci') or [0, 0])}).")
    zh = _gop_json("instrument_zh.json")
    if zh:
        ev = zh["evidence"]
        s += (f" Chinese by the exemplar instrument (held-out-speaker accuracy "
              f"{_acc(ev['test_acc'], ev['test_ci'])}, bar {ev['bar']}); only words with both "
              "readings in the exemplar bank are built.")
    ja = _gop_json("instrument_ja.json")
    if ja:
        ev = ja["evidence"]
        hum, wr = ev["human_jsut_read_right"], ev["probe_wrong_flagged"]
        s += (f" Japanese by kana transcription of the target span (human speech read right "
              f"{_acc(hum['rate'], hum['ci'])}, a TTS's wrong reading flagged "
              f"{_acc(wr['rate'], wr['ci'])}).")
    return s


# --------------------------------------------------------------------------- #
# the report
# --------------------------------------------------------------------------- #
def code_sha256(root=REPO):
    h = hashlib.sha256()
    for rel in LOCKED_CODE:
        path = os.path.join(root, rel)
        h.update(rel.encode() + b"\0")
        if os.path.isfile(path):
            with open(path, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def lock_line(lock_path=LOCK):
    sha = code_sha256()
    if not os.path.isfile(lock_path):
        return f"Locked code: NO — no lock recorded (sha256 `{sha[:16]}`)"
    with open(lock_path, encoding="utf-8") as f:
        lock = json.load(f)
    if lock.get("code_sha256") == sha:
        return f"Locked code: yes (sha256 `{sha[:16]}`)"
    return f"Locked code: NO — changed since {lock.get('locked_on')}"


class Report:
    def __init__(self, results_root=RESULTS_ROOT, data_root=DATA_ROOT, roster=None,
                 families=FAMILIES, langs=None, systems=None):
        self.results, self.data = results_root, data_root
        self.roster = roster or R.load()
        self.families = tuple(families)
        self.lang_filter = set(langs) if langs else None
        self.sys_filter = set(systems) if systems else None
        self.systems = [s["name"] for s in self.roster["systems"]
                        if not self.sys_filter or s["name"] in self.sys_filter]
        self._c = {}
        self.records = []

    # ---- data side ----------------------------------------------------------
    def _cached(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def langs(self, set_):
        return [l for l in data_langs(os.path.join(self.data, set_))
                if not self.lang_filter or l in self.lang_filter]

    def universe(self, set_, lang):
        return self._cached(("U", set_, lang), lambda: set(
            parse_text(os.path.join(self.data, set_, lang, "text"))))

    def meta(self, set_, lang):
        def load():
            try:
                with open(os.path.join(self.data, set_, lang, "provenance.json"),
                          encoding="utf-8") as f:
                    items = json.load(f).get("items", [])
            except (OSError, ValueError):
                return {}
            return {it["uttid"]: it for it in items if "uttid" in it}
        return self._cached(("M", set_, lang), load)

    def prompt_ok(self, set_, lang):
        """`{uttid: 0|1}` from the set's `prompt_emotion.txt` (scripts/score/score_emotion.py)."""
        def load():
            out = {}
            try:
                with open(os.path.join(self.data, set_, lang, "prompt_emotion.txt"),
                          encoding="utf-8") as f:
                    for line in f:
                        p = line.split()
                        if len(p) >= 2 and p[0] != "avg" and not p[0].startswith("#"):
                            out[p[0]] = int(p[1] == "1")
            except OSError:
                pass
            return out
        return self._cached(("P", set_, lang), load)

    def supports(self, system, set_, lang):
        try:
            return R.supports(system, set_, lang, roster=self.roster)
        except KeyError:
            return False

    # ---- results side -------------------------------------------------------
    def leaves(self, system, set_, lang, files):
        """Draw leaves holding any of `files`, draw 1 first, at most MAX_DRAWS."""
        def run_no(p):
            m = re.search(r"/run(\d+)/", p)
            return int(m.group(1)) if m else 0
        cands = [os.path.join(self.results, system, set_, lang)] + sorted(
            glob.glob(os.path.join(self.results, "_draws", "run*", system, set_, lang)),
            key=run_no)
        return [c for c in cands if any(os.path.isfile(os.path.join(c, f)) for f in files)
                ][:MAX_DRAWS]

    def fails(self, set_, lang, leaf):
        return self._cached(("F", leaf), lambda: leaf_failures(
            os.path.join(self.data, set_, lang), leaf))

    def draws(self, system, set_, lang, metric, one=False):
        """`[(values, fails)]` per draw leaf, failure rule applied."""
        def load():
            files, loader, kind = METRICS[metric]
            U = self.universe(set_, lang)
            out = []
            for leaf in self.leaves(system, set_, lang, files):
                try:
                    vals = loader(leaf)
                except (OSError, ValueError, KeyError):
                    continue
                if U:
                    vals = {k: v for k, v in vals.items() if _uid(k) in U}
                f = {u: r for u, r in self.fails(set_, lang, leaf).items() if not U or u in U}
                out.append((apply_failures(vals, f, kind, U), f))
            return out
        ds = self._cached(("D", system, set_, lang, metric), load)
        return ds[:1] if one else ds

    def trials(self, system, set_, lang, metric, gate=None, one=False):
        ds = self.draws(system, set_, lang, metric, one)
        if not ds:
            return None
        keys = set.intersection(*({k for k, v in d.items() if v is not None} for d, _ in ds))
        if gate is not None:
            keys = {k for k in keys if _uid(k) in gate}
        keys = sorted(keys)
        T = np.array([[d[k] for d, _ in ds] for k in keys], dtype=float).reshape(len(keys), len(ds))
        U = self.universe(set_, lang) or {_uid(k) for k in keys}
        if gate is not None:
            U = U & set(gate)
        nfail = sum(len(set(f) & U) for _, f in ds)
        return Trials(keys, T, [lang] * len(keys), nfail, len(U) * len(ds))

    def record(self, table_name, row, col, stats):
        self.records.append({"table": table_name, "row": row, "col": col, "stats": stats})

    def want(self, *families):
        return any(f in self.families for f in families)

    # ---- header & coverage ----------------------------------------------------
    def header(self):
        roster = ", ".join(
            f"`{s['name']}` ({' '.join(s['langs'])}; "
            f"{'clone' if s['clone'] else 'preset voice'}"
            f"{', deterministic' if s['deterministic'] else ''})"
            for s in self.roster["systems"])
        return [
            "# ZTTS3-Eval — Results", "",
            "Regenerated from the `results/` tree by `scripts/results_doc/build_conditions.py`.",
            "One table per question; every number is aggregated from per-item score files.", "",
            lock_line(), "",
            f"**Roster** (`assets/roster.json`): {roster}.", "",
            "**Failure rule** (`utils/failures.py`): an item whose generation is missing, runs "
            "away, stops at its length cap or transcribes empty counts as wrong on a binary "
            "metric, WER_CLIP 100 and capped Kana-CER 1, and is dropped from speaker similarity "
            "and MOS (a similarity of garbage audio is not an identity score). Every table "
            "shows `fail %`: failed (item, draw) pairs over all of them.", "",
            f"**Minimum resolvable difference** (pre-registered): {MDE_POINTS:.0f} points on "
            "binary metrics, cells sized at ≥1,000 items where the data allows. Intervals are "
            f"95% percentile intervals from an item bootstrap ({N_BOOT} resamples, seed {SEED}); "
            "items, never draws, are resampled.", "",
            "**Draws**: Part 1 uses up to 3 draws per item (pass@1 = mean per-draw pass rate, "
            "pass@k = right in at least one draw, pass^k = right in every draw); a system with "
            "one draw (deterministic) shows `-` for pass@k / pass^k. Items are those present in "
            f"every draw used. `{MISSING}` = not measured.", ""]

    def coverage(self):
        rows = []
        for family in CROSS_FAMILIES:
            if not self.want(family):
                continue
            for ref in family_refs(family):
                set_ = f"{family}_{ref}"
                for lang in self.langs(set_):
                    cells = []
                    for s in self.systems:
                        if not self.supports(s, set_, lang):
                            cells.append("n/a")
                            continue
                        need = min(R.draws(s, family, roster=self.roster), MAX_DRAWS)
                        have = len(self.leaves(s, set_, lang, METRICS[COVER_METRIC[family]][0]))
                        cells.append("✓" if have >= need else
                                     "missing" if have == 0 else f"missing ({have}/{need} draws)")
                    rows.append([f"`{set_}/{lang}`"] + cells)
        if not rows:
            return []
        return (["## Coverage", "",
                 "Each built set × roster system: `✓` scored in every draw the protocol asks "
                 "for, `missing` not (yet), `n/a` the system does not run this language or, on a "
                 "voice-cloning family, has no clone input (`utils/roster.py supports`).", ""]
                + table(["set / lang"] + [_sys(s) for s in self.systems], rows))

    # ---- Part 1 -----------------------------------------------------------------
    def _rate_by_lang(self, title, family, metric, note, scale=100.0, d=1):
        """Rows = systems, columns = languages, cells pass@1 [CI] (or a mean)."""
        set_ = f"{family}_clean"
        langs = self.langs(set_)
        rows = []
        for s in self.systems:
            trs = {l: self.trials(s, set_, l, metric) if self.supports(s, set_, l) else None
                   for l in langs}
            if not any(trs.values()):
                continue
            cells = []
            for l in langs:
                st = trs[l].stats() if trs[l] else None
                self.record(title, s, l, st)
                cells.append(fmt_ci(st, scale=scale, d=d))
            rows.append([_sys(s)] + cells + [fail_pct(trs.values())])
        if not rows:
            return []
        return [f"### {title}", "", note, ""] + table(
            ["System"] + [f"`{l}`" for l in langs] + ["fail %"], rows)

    def nsw_classes(self, title, metric, langs, note):
        """Rows = systems, columns = the 12 classes + all, pooled over `langs`."""
        rows = []
        for s in self.systems:
            parts = []
            for l in langs:
                if not self.supports(s, "nsw_clean", l):
                    continue
                tr = self.trials(s, "nsw_clean", l, metric)
                if tr and tr.keys:
                    parts.append(tr)
            pooled = Trials.pool(parts)
            if pooled is None:
                continue
            meta = {}
            for l in langs:
                meta.update(self.meta("nsw_clean", l))
            cells = []
            for cls in NSW_CLASSES:
                idx = [i for i, (_, k) in enumerate(pooled.keys)
                       if meta.get(_uid(k), {}).get("class") == cls]
                sub = Trials([pooled.keys[i] for i in idx], pooled.T[idx],
                             [pooled.strata[i] for i in idx], 0, 0)
                st = sub.stats()
                self.record(title, s, cls, st)
                cells.append(fmt_ci(st))
            st = pooled.stats()
            self.record(title, s, "all", st)
            rows.append([_sys(s)] + cells + [fmt_ci(st), fail_pct(parts)])
        if not rows:
            return []
        return [f"### {title}", "", note, ""] + table(
            ["System"] + list(NSW_CLASSES) + ["all", "fail %"], rows)

    def entityx(self):
        title = "4. `entityx` — entity match"
        rows = []
        for s in self.systems:
            if not self.supports(s, "entityx_clean", "en"):
                continue
            tr = self.trials(s, "entityx_clean", "en", "entity")
            st = tr.stats() if tr else None
            if not st:
                continue
            self.record(title, s, "en", st)
            multi = st["k"] > 1
            rows.append([_sys(s), str(st["k"]), str(st["n"]), fmt_ci(st),
                         fmt_ci(st, "pass_at_k") if multi else MISSING,
                         fmt_ci(st, "pass_all_k") if multi else MISSING,
                         f"{st['never']} / {st['sometimes']} / {st['always']}" if multi else MISSING,
                         fail_pct([tr])])
        if not rows:
            return []
        return [f"### {title}", "",
                "Alphanumeric entities in authored carriers, 1,500 per category, graded by "
                "`utils/entity_match.py` on Qwen3-ASR transcripts. never / sometimes / always: "
                "items no draw, some draws, every draw got right. The instrument validation is "
                "in `RESULTS_ENTITY.md`.", ""] + table(
            ["System", "k", "n", "pass@1", "pass@k", "pass^k", "never / sometimes / always",
             "fail %"], rows)

    def norm(self):
        title = "5. `norm` (EngConf) — span accuracy"
        rows = []
        for s in self.systems:
            if not self.supports(s, "norm_clean", "en"):
                continue
            w = self.trials(s, "norm_clean", "en", "norm_w")
            try:
                v = self.trials(s, "norm_clean", "en", "norm_v")
            except ImportError as e:
                raise SystemExit(f"error: {e}")
            if not (w and w.keys):
                continue
            sw, sv = w.stats(), (v.stats() if v and v.keys else None)
            self.record(title, s, "written", sw)
            self.record(title, s, "verified", sv)
            rows.append([_sys(s), str(sw["k"]), str(sw["n"]), fmt_ci(sw), fmt_ci(sv),
                         fail_pct([w])])
        if not rows:
            return []
        return [f"### {title}", "",
                "Units are annotated tokens (`utils/norm_eval.py`); written = graded on the "
                "written-form transcript (Qwen3-ASR), verified = also right on the spoken-form "
                "transcript (Parakeet) where the written one wrote digits or an abbreviation. "
                "The spoken channel's known limit: 2–7% Parakeet disagreement where the reading "
                "is known (`docs/norm_eval.md`). `_notn` rows read the raw text; plain `zonos*` "
                "rows run the NeMo normalizer first.", ""] + table(
            ["System", "k", "units", "written pass@1", "verified pass@1", "fail %"], rows)

    def normcase(self):
        title = "6. `normcase` — reported failures, per case"
        texts = parse_text(os.path.join(self.data, "normcase_clean", "en", "text"))
        per = {}
        for s in self.systems:
            if not self.supports(s, "normcase_clean", "en"):
                continue
            ds = self.draws(s, "normcase_clean", "en", "norm_w")
            if not ds:
                continue
            cases = {}
            for d, _ in ds:
                by = {}
                for k, v in d.items():
                    by.setdefault(_uid(k), []).append(v)
                for u in by:
                    cases.setdefault(u, []).append(int(all(by[u])))
            per[s] = (cases, len(ds))
        if not per:
            return []
        systems = [s for s in self.systems if s in per]
        rows = []
        for u in sorted(set(texts) | {u for c, _ in per.values() for u in c}):
            cells = []
            for s in systems:
                c, k = per[s]
                cells.append(f"{sum(c[u])}/{k}" if u in c else MISSING)
            rows.append([f"`{u}` {texts.get(u, '')}".replace("|", "\\|")] + cells)
        self.record(title, "*", "*", {s: per[s][0] for s in systems})
        return [f"### {title}", "", "Draws in which every graded token of the case was read "
                "right (written channel; a failed generation counts as not right).", ""] + table(
            ["case"] + [_sys(s) for s in systems], rows)

    def homograph_trials(self, system, lang):
        """`(pair Trials, item accuracy)`: a pair is right in a draw when both its items
        are; a pair with an `NA` item (after the failure rule) is left out."""
        set_ = "homograph_clean"
        ds = self.draws(system, set_, lang, "gop")
        if not ds:
            return None, None
        pairs = {}
        for u, it in self.meta(set_, lang).items():
            if it.get("pair_id"):
                pairs.setdefault(it["pair_id"], []).append(u)
        keys, rows = [], []
        for pid in sorted(pairs):
            us = pairs[pid]
            if len(us) != 2:
                continue
            vals = [[d.get(u) for u in us] for d, _ in ds]
            if any(v is None for vs in vals for v in vs):
                continue
            keys.append(pid)
            rows.append([int(all(vs)) for vs in vals])
        items = [u for u in self.universe(set_, lang) or set(ds[0][0])
                 if all(d.get(u) is not None for d, _ in ds)]
        item_acc = (sum(d[u] for d, _ in ds for u in items) / (len(items) * len(ds))
                    if items else None)
        U = {u for us in pairs.values() for u in us}
        nfail = sum(len(set(f) & U) for _, f in ds)
        T = np.array(rows, dtype=float).reshape(len(keys), len(ds))
        return Trials(keys, T, [lang] * len(keys), nfail, len(U) * len(ds)), item_acc

    def homograph(self):
        title = "7. `homograph` — minimal-pair accuracy"
        langs = self.langs("homograph_clean")
        rows = []
        for s in self.systems:
            res = {l: self.homograph_trials(s, l) if self.supports(s, "homograph_clean", l)
                   else (None, None) for l in langs}
            if not any(tr and tr.keys for tr, _ in res.values()):
                continue
            cells = []
            for l in langs:
                tr, acc = res[l]
                st = tr.stats() if tr and tr.keys else None
                self.record(title, s, l, dict(st or {}, item_acc=acc))
                cells.append(MISSING if not st else
                             f"k={st['k']} n={st['n']}: {fmt_ci(st)}"
                             + (f", pass^k {_pct(st['pass_all_k'])}" if st["k"] > 1 else "")
                             + f" ({_pct(acc)})")
            rows.append([_sys(s)] + cells + [fail_pct([tr for tr, _ in res.values()])])
        if not rows:
            return []
        return [f"### {title}", "",
                "Each pair is one word in its two readings (two consecutive items). A pair is "
                "right in a draw when both items are read in their gold reading; pairs with an "
                "ungradable (`NA`) item are left out. Cells: pair pass@1 [CI] (pass^k), item "
                "accuracy in parentheses. " + pron_note(), ""] + table(
            ["System"] + [f"`{l}`" for l in langs] + ["fail %"], rows)

    def joyo(self):
        title = "8. `joyo` — kanji readings"
        rows = []
        for s in self.systems:
            if not self.supports(s, "joyo_clean", "ja"):
                continue
            ex = self.trials(s, "joyo_clean", "ja", "joyo")
            cer = self.trials(s, "joyo_clean", "ja", "joyo_cer")
            if not (ex and ex.keys):
                continue
            se, sc = ex.stats(), (cer.stats() if cer and cer.keys else None)
            self.record(title, s, "exact", se)
            self.record(title, s, "kana_cer_capped", sc)
            rows.append([_sys(s), str(se["k"]), str(se["n"]), fmt_ci(se),
                         fmt_ci(se, "pass_all_k") if se["k"] > 1 else MISSING,
                         fmt_ci(sc), fail_pct([ex])])
        if not rows:
            return []
        return [f"### {title}", "",
                "The Joyo Kanji Yomi Benchmark scored by its own toolkit (`scripts/score/score_joyo.py`): "
                "exact = the target kanji's kana span heard exactly; Kana-CER capped at 1 per item "
                "(an unscored item counts 1), lower better.", ""] + table(
            ["System", "k", "n", "exact pass@1", "exact pass^k", "capped Kana-CER %", "fail %"],
            rows)

    def family_trials(self, system, family):
        """The pooled per-family binary trials the reliability table reads."""
        if family == "nsw":
            return Trials.pool([self.trials(system, "nsw_clean", l, "nsw")
                                for l in self.langs("nsw_clean")
                                if self.supports(system, "nsw_clean", l)])
        if family == "homograph":
            return Trials.pool([self.homograph_trials(system, l)[0]
                                for l in self.langs("homograph_clean")
                                if self.supports(system, "homograph_clean", l)])
        set_, lang, metric = {"entityx": ("entityx_clean", "en", "entity"),
                              "norm": ("norm_clean", "en", "norm_w"),
                              "normcase": ("normcase_clean", "en", "norm_w"),
                              "joyo": ("joyo_clean", "ja", "joyo")}[family]
        if not self.supports(system, set_, lang):
            return None
        return self.trials(system, set_, lang, metric)

    def reliability(self):
        title = "9. Reliability over draws"
        fams = [f for f in ("nsw", "entityx", "norm", "normcase", "homograph", "joyo")
                if self.want(f)]
        rows = []
        for s in self.systems:
            for f in fams:
                tr = self.family_trials(s, f)
                st = tr.stats() if tr else None
                if not st:
                    continue
                self.record(title, s, f, st)
                multi = st["k"] > 1
                rows.append([f"{_sys(s)} · `{f}`", str(st["k"]), str(st["n"]), fmt_ci(st),
                             fmt_ci(st, "pass_at_k") if multi else MISSING,
                             fmt_ci(st, "pass_all_k") if multi else MISSING,
                             f"{100 * st['sometimes'] / st['n']:.1f}" if multi else MISSING])
        if not rows:
            return []
        return [f"### {title}", "",
                "k = draws used. % sometimes-right: items some but not all draws got right — a "
                "reliability gap a single run cannot see. `nsw` value and `homograph` pairs are "
                "pooled over languages (bootstrap within language); `norm` / `normcase` count "
                "written-channel units.", ""] + table(
            ["System · family", "k", "n", "pass@1", "pass@k", "pass^k", "% sometimes"], rows)

    def normalizer(self):
        title = "10. Normalizer contribution (tn − notn)"
        cols = [("`nsw` en", lambda s: self.trials(s, "nsw_clean", "en", "nsw")
                 if self.supports(s, "nsw_clean", "en") else None),
                ("`nsw` all", lambda s: self.family_trials(s, "nsw")),
                ("`entityx`", lambda s: self.family_trials(s, "entityx")),
                ("`norm`", lambda s: self.family_trials(s, "norm"))]
        if not self.want("nsw", "entityx", "norm"):
            return []
        rows = []
        for tn, notn in self.roster.get("normalizer_pairs", []):
            if self.sys_filter and not {tn, notn} <= self.sys_filter:
                continue
            cells, any_cell = [], False
            for name, get in cols:
                a, b = get(notn), get(tn)
                if not (a and b and a.keys and b.keys):
                    cells.append(MISSING)
                    continue
                ia = {k: i for i, k in enumerate(a.keys)}
                common = [k for k in b.keys if k in ia]
                ib = {k: i for i, k in enumerate(b.keys)}
                if not common:
                    cells.append(MISSING)
                    continue
                xa = [float(a.T[ia[k]].mean()) for k in common]
                xb = [float(b.T[ib[k]].mean()) for k in common]
                strata = [a.strata[ia[k]] for k in common]
                r = paired_bootstrap(xa, xb, strata if len(set(strata)) > 1 else None)
                mc = mcnemar([int(a.T[ia[k], 0] > 0.5) for k in common],
                             [int(b.T[ib[k], 0] > 0.5) for k in common])
                self.record(title, f"{tn}|{notn}", name, dict(r, mcnemar=mc))
                cells.append(f"{fmt_delta(r, 100)} p={mc['p']:.3g}")
                any_cell = True
            if any_cell:
                rows.append([f"{_sys(tn)} − {_sys(notn)}"] + cells)
        if not rows:
            return []
        return [f"### {title}", "",
                "Δ pass@1 in points (with the NeMo text normalizer − without), paired by item over "
                "per-item draw means, 95% bootstrap CI; p = exact McNemar on draw 1.", ""] + table(
            ["Pair"] + [c for c, _ in cols], rows)

    def part1(self):
        out = ["## Part 1 — Reading (clean prompts, up to 3 draws)", ""]
        if self.want("nsw"):
            out += self._rate_by_lang(
                "1. `nsw` — value accuracy", "nsw", "nsw",
                "Numbers and written forms in 12 classes (125 items each per language), carriers "
                "authored without digits or number words. Value graded by `utils/nsw_value.py` "
                "(en: the value-level verdict of `utils/norm_eval.py`).")
            out += self.nsw_classes(
                "2. `nsw` en — form accuracy (verified)", "nsw_form", ["en"]
                if "en" in self.langs("nsw_clean") else [],
                "English only: the written form read in an accepted spoken form, verified on the "
                "spoken-form transcript where the written-form one wrote digits.")
            out += self.nsw_classes(
                "3. `nsw` — value accuracy by class, pooled over languages", "nsw",
                self.langs("nsw_clean"),
                "Pooled over each system's languages (bootstrap within language).")
        if self.want("entityx"):
            out += self.entityx()
        if self.want("norm"):
            out += self.norm()
        if self.want("normcase"):
            out += self.normcase()
        if self.want("homograph"):
            out += self.homograph()
        if self.want("joyo"):
            out += self.joyo()
        out += self.reliability()
        out += self.normalizer()
        wer_note = "WER_CLIP % (per item capped at 100), lower better; mean [95% CI]."
        if self.want("longform"):
            out += self._rate_by_lang("11. `longform` — WER_CLIP", "longform", "wer",
                                      "16–25 s passages, one request each. " + wer_note, 1.0, 2)
        if self.want("oration"):
            out += self._rate_by_lang("12. `oration` — WER_CLIP", "oration", "wer",
                                      "4–6 min speeches through the sentence harness, scored by "
                                      "the chunked long-audio scorer. " + wer_note, 1.0, 2)
        if self.want("names"):
            out += self._rate_by_lang(
                "13. `names` — WER_CLIP (intelligibility only — not a pronunciation grade)",
                "names", "wer", "Person and place names in authored carriers. The ASR's spelling "
                "of a name says little about how it was pronounced. " + wer_note, 1.0, 2)
        return out

    # ---- Part 2 -----------------------------------------------------------------
    def gate(self, family, ref, lang):
        """The items of `family_<ref>/<lang>` that enter the comparison: every item, or for
        `emotionx` those whose clean prompt (and, under `xling`, the partner-language
        prompt it borrows) emotion2vec+ recognizes."""
        if family != "emotionx":
            return None
        ok = self.prompt_ok("emotionx_clean", lang)
        g = {u for u, v in ok.items() if v}
        if ref == "xling":
            meta = self.meta("emotionx_xling", lang)
            g = {u for u in g if u in meta and self.prompt_ok(
                "emotionx_clean", meta[u].get("xling_prompt_lang", ""))
                .get(meta[u].get("prompt_source_uttid"), 0)}
        return g

    def leaf_values(self, system, family, ref, lang, metric):
        """`({uttid: value}, fails)` of draw 1, or None."""
        ds = self.draws(system, f"{family}_{ref}", lang, metric, one=True)
        return ds[0] if ds else None

    def paired(self, system, family, ref, lang, metric):
        """`(a clean, b condition)` aligned per item, and the item count of the gate."""
        cond = self.leaf_values(system, family, ref, lang, metric)
        if cond is None:
            return None
        g = self.gate(family, ref, lang)
        cv = cond[0]
        if ref == "xling" and metric == "xrec":
            meta = self.meta(f"{family}_xling", lang)
            a, b = [], []
            for u, v in cv.items():
                it = meta.get(u, {})
                part, src = it.get("xling_prompt_lang"), it.get("prompt_source_uttid")
                if not part or not src or (g is not None and u not in g):
                    continue
                cl = self.leaf_values(system, family, "clean", part, metric)
                if cl is not None and cl[0].get(src) is not None and v is not None:
                    a.append(cl[0][src])
                    b.append(v)
            return a, b
        clean = self.leaf_values(system, family, "clean", lang, metric)
        if clean is None:
            return None
        keys = sorted(k for k in cv if cv[k] is not None and clean[0].get(k) is not None
                      and (g is None or _uid(k) in g))
        return [clean[0][k] for k in keys], [cv[k] for k in keys]

    def leaf_fail(self, system, family, ref, lang, metric):
        lv = self.leaf_values(system, family, ref, lang, metric)
        if lv is None:
            return None
        g = self.gate(family, ref, lang)
        U = self.universe(f"{family}_{ref}", lang) or set(lv[0])
        if g is not None:
            U &= g
        return Trials([], np.zeros((0, 1)), [], len(set(lv[1]) & U), len(U))

    def robust_row(self, system, family, metric, langs, scale, d, binary):
        """`(cells, records)` of one row: clean absolute, then Δ per condition with Holm."""
        clean_parts = []
        for l in langs:
            tr = self.trials(system, f"{family}_clean", l, metric,
                             gate=self.gate(family, "clean", l), one=True)
            if tr and tr.keys:
                clean_parts.append(tr)
        pooled = Trials.pool(clean_parts)
        st = pooled.stats() if pooled else None
        res = {}
        for ref in NON_CLEAN:
            a, b, strata = [], [], []
            for l in langs:
                p = self.paired(system, family, ref, l, metric)
                if p and p[0]:
                    a += p[0]
                    b += p[1]
                    strata += [l] * len(p[0])
            if not a:
                res[ref] = None
                continue
            r = paired_bootstrap(a, b, strata if len(set(strata)) > 1 else None)
            if binary:
                r["p"] = mcnemar([int(x > 0.5) for x in a], [int(x > 0.5) for x in b])["p"]
            res[ref] = r
        adj = holm([res[r]["p"] if res[r] else None for r in NON_CLEAN])
        for r, p in zip(NON_CLEAN, adj):
            if res[r]:
                res[r]["p_holm"] = p
        if st is None and not any(res.values()):
            return None
        fails = []
        for ref in REF_CONDS:
            fs = [self.leaf_fail(system, family, ref, l, metric) for l in langs]
            fails.append(fail_pct(fs))
        cells = ([fmt_ci(st, scale=scale, d=d)]
                 + [fmt_delta(res[r], scale, d, star=bool(res[r]) and res[r]["p_holm"] < ALPHA)
                    for r in NON_CLEAN]
                 + [" / ".join(fails)])
        n = st["n"] if st else 0
        return cells, {"clean": st, **res}, n

    ROBUST = (
        ("1. Speaker identity", "vbsent", "xrec", 1.0, 1, False,
         "Cosine ×100 of the generation against **another recording** of the prompt speaker "
         "(the same YODAS3 video, a distinct segment, `spk_ref_wav.scp`), higher better. "
         "Under `xling` the "
         "item is paired with the clean item whose prompt it borrows (same speaker)."),
        ("3. Intelligibility", "vbsent", "wer", 1.0, 2, False,
         "WER_CLIP % on the In-The-Wild (YODAS3) target text, lower better."),
        ("4. Quality", "vbsent", "mos", 1.0, 2, False, "SOTA-MOS, higher better."),
        ("5. Emotion transfer", "emotionx", "emotion", 100.0, 1, True,
         "emotion2vec+ top class equals the ESD prompt's acted emotion, % — **gated**: only "
         "items whose clean prompt emotion2vec+ itself recognizes (and, under `xling`, whose "
         "borrowed partner-language prompt it recognizes). Δ p-values are exact McNemar."),
    )

    def robust_tables(self, per_lang=False):
        out = []
        head_tail = [f"`{r}` Δ" for r in NON_CLEAN] + ["fail % (" + "/".join(REF_CONDS) + ")"]
        for name, family, metric, scale, d, binary, note in self.ROBUST:
            if not self.want(family):
                continue
            langs = self.langs(f"{family}_clean")
            groups = [[l] for l in langs] if per_lang else [langs]
            rows = []
            for s in self.systems:
                for g in groups:
                    g = [l for l in g if self.supports(s, f"{family}_clean", l)]
                    if not g:
                        continue
                    r = self.robust_row(s, family, metric, g, scale, d, binary)
                    if r is None:
                        continue
                    cells, rec, n = r
                    row_name = _sys(s) + (f" · {g[0]}" if per_lang else "")
                    self.record(("A. " if per_lang else "") + name, row_name, metric, rec)
                    extra = [str(n)] if family == "emotionx" else []
                    rows.append([row_name] + extra + cells)
            if name.startswith("3.") and not per_lang:
                out += self.channel_copying()
            elif name.startswith("3.") and per_lang:
                out += self.channel_copying(per_lang=True)
            if not rows:
                continue
            extra_h = ["gated n"] if family == "emotionx" else []
            out += ([f"### {name}" + (" — per language" if per_lang else ""), "", note, ""]
                    + table(["System"] + extra_h + ["`clean`"] + head_tail, rows))
            if family == "emotionx":
                out += self.ceiling_lines("emotionx", groups, per_lang)
        return out

    def ceiling_lines(self, family, groups, per_lang=False):
        lines = []
        for g in groups:
            cells = []
            for ref in REF_CONDS:
                hits = n = 0
                for l in g:
                    ok = self.prompt_ok(f"{family}_{ref}", l)
                    hits += sum(ok.values())
                    n += len(ok)
                cells.append(f"`{ref}` {100 * hits / n:.1f}" if n else f"`{ref}` {MISSING}")
            lines.append("Prompt ceiling (emotion2vec+ on the prompt itself, match %"
                         + (f", {g[0]}" if per_lang else "") + "): " + " · ".join(cells))
        return lines + [""]

    def channel_copying(self, per_lang=False):
        if not self.want("vbsent"):
            return []
        langs = self.langs("vbsent_clean")
        groups = [[l] for l in langs] if per_lang else [langs]
        rows = []
        for s in self.systems:
            for g in groups:
                g = [l for l in g if self.supports(s, "vbsent_clean", l)]
                cells, rec = [], {}
                for ref in DEGRADING:
                    a, b, strata = [], [], []
                    for l in g:
                        h = self.leaf_values(s, "vbsent", ref, l, "asheard")
                        c = self.leaf_values(s, "vbsent", ref, l, "cleanref")
                        if not (h and c):
                            continue
                        for u in sorted(set(h[0]) & set(c[0])):
                            a.append(c[0][u])
                            b.append(h[0][u])
                            strata.append(l)
                    r = (paired_bootstrap(a, b, strata if len(set(strata)) > 1 else None)
                         if a else None)
                    rec[ref] = r
                    cells.append(fmt_delta(r, 1.0, 1))
                if any(rec.values()):
                    row_name = _sys(s) + (f" · {g[0]}" if per_lang else "")
                    self.record(("A. " if per_lang else "") + "2. Channel copying", row_name,
                                "asheard-cleanref", rec)
                    rows.append([row_name] + cells)
        if not rows:
            return []
        return [f"### 2. Channel copying" + (" — per language" if per_lang else ""), "",
                "Mean per item of (speaker sim against the degraded prompt the model heard − "
                "against the clean original), cosine ×100 [95% CI]. Positive: the generation "
                "copies the prompt's channel rather than only its voice.", ""] + table(
            ["System"] + [f"`{r}`" for r in DEGRADING], rows)

    def part2(self):
        if not self.want(*ROBUST_FAMILIES):
            return []
        out = ["## Part 2 — Prompt robustness (one draw)", "",
               "Items pooled over languages (bootstrap strata = language). `clean` is the absolute "
               "value [95% CI]; every other column is the paired difference condition − clean "
               f"[95% CI], `*` when the Holm-adjusted p < {ALPHA} ({MULTIPLICITY}). Conditions: "
               "`tel` G.711 µ-law 8 kHz, `gsm` GSM 06.10, `short` first 3 s, `room` measured "
               "room response + noise at 10–20 dB SNR, `xling` a clean prompt from another "
               "language (same text, another speaker; uttids pair by text).", ""]
        out += self.robust_tables()
        appendix = self.robust_tables(per_lang=True)
        if appendix:
            out += ["## Appendix — Prompt robustness per language", ""] + appendix
        return out

    # ---- Part 3 -----------------------------------------------------------------
    def cv3_emotion(self):
        title = "CV3 `emotion` — emotion match (clean)"
        langs = self.langs("emotion_clean")
        rows = []
        for s in self.systems:
            cells, trs, seen = [], [], False
            for l in langs:
                if not self.supports(s, "emotion_clean", l):
                    cells += [MISSING, MISSING]
                    continue
                gate = {u for u, v in self.prompt_ok("emotion_clean", l).items() if v}
                g = self.trials(s, "emotion_clean", l, "emotion", gate=gate, one=True)
                a = self.trials(s, "emotion_clean", l, "emotion", one=True)
                sg = g.stats() if g and g.keys else None
                sa = a.stats() if a and a.keys else None
                seen |= bool(sa)
                trs.append(a)
                self.record(title, s, l, {"gated": sg, "all": sa})
                cells += [f"{fmt_ci(sg)} (n={sg['n']})" if sg else MISSING, fmt_ci(sa)]
            if seen:
                rows.append([_sys(s)] + cells + [fail_pct(trs)])
        if not rows:
            return []
        head = ["System"]
        for l in langs:
            head += [f"`{l}` gated", f"`{l}` all"]
        return [f"### {title}", "",
                "CV3-Eval's emotional prompts (angry / happy / sad × high / low). Gated: only "
                "items whose prompt emotion2vec+ recognizes (`prompt_emotion.txt`); all: every "
                "item, as CV3-Eval reports it.", ""] + table(head + ["fail %"], rows)

    def nonverbal(self):
        title = "`nonverbal` — NVMOS"
        if not os.path.isdir(self.results):
            return []
        systems = sorted((s for s in os.listdir(self.results) if not s.startswith("_")
                          and os.path.isdir(os.path.join(self.results, s, "nonverbal_clean"))
                          and (not self.sys_filter or s in self.sys_filter)),
                         key=lambda s: (label(s), s))
        langs = self.langs("nonverbal_clean") or sorted(
            {l for s in systems for l in os.listdir(os.path.join(self.results, s,
                                                                 "nonverbal_clean"))})
        out = []
        for l in ordered_langs(langs):
            rows = []
            for s in systems:
                leaf = os.path.join(self.results, s, "nonverbal_clean", l)
                if not os.path.isdir(leaf):
                    continue
                rec = {"nvmos": parse_nvmos(os.path.join(leaf, "nvmos.txt")),
                       "wer": parse_wer_clip(os.path.join(leaf, "wav_res_ref_text.wer")),
                       "spk": parse_spk(os.path.join(leaf, "spk_simi_scores.txt")),
                       "spk_cleanref": parse_spk(os.path.join(leaf,
                                                              "spk_simi_scores.cleanref.txt")),
                       "mos": parse_sota_mos(os.path.join(leaf, "sota_mos_mean.txt"))}
                if all(v is None for v in rec.values()):
                    continue
                self.record(title, s, l, rec)
                rows.append([_sys(s), nvmos_cell(rec)])
            if not rows:
                continue
            ceil = parse_nvmos(os.path.join(self.data, "nonverbal_clean", l, "human_nvmos.txt"))
            out += ([f"#### {l}", ""] + table(["System", "`clean`"], rows)
                    + [f"Human ceiling (NVMOS on the real recordings, 0–5): `clean` "
                       f"{MISSING if ceil is None else f'{ceil:.2f}'}", ""])
        if not out:
            return []
        return [f"### {title}", "",
                "Real non-verbal vocalizations voiced by another clip of the same speaker (not "
                "on the roster: drama3 systems). Cells: **NVMOS 0–5, macro over NV tags (higher "
                "better)** · WER_CLIP % · speaker sim (as-heard) · speaker sim (clean-ref) · "
                "SOTA-MOS.", ""] + out

    def part3(self):
        out = []
        if self.want("emotion"):
            out += self.cv3_emotion()
        if self.want("nonverbal"):
            out += self.nonverbal()
        return (["## Part 3 — Comparability", ""] + out) if out else []

    def render(self):
        lines = self.header() + self.coverage() + self.part1() + self.part2() + self.part3()
        return "\n".join(lines).rstrip("\n") + "\n"


def _fmt(value, digits=2):
    return MISSING if value is None else f"{value:.{digits}f}"


def nvmos_cell(rec):
    """`NVMOS · WER · sim · sim(clean-ref) · MOS`, each `-` when unmeasured."""
    return " · ".join([_fmt(rec["nvmos"]), _fmt(rec["wer"]), _fmt(rec["spk"], 1),
                       _fmt(rec["spk_cleanref"], 1), _fmt(rec["mos"], 2)])


# --------------------------------------------------------------------------- #
# the lock
# --------------------------------------------------------------------------- #
def _protocol_scored(results_root):
    """Any new-protocol leaf already scored: the lock must predate them."""
    return any(glob.glob(os.path.join(results_root, "*", f"{fam}_*", "*",
                                      "wav_res_ref_text.wer"))
               for fam in ("vbsent", "emotionx", "nsw"))


def write_lock(results_root, data_root, lock_path=LOCK, roster=None):
    if os.path.exists(lock_path):
        raise SystemExit(f"error: {lock_path} exists; a lock is written once")
    if _protocol_scored(results_root):
        raise SystemExit("error: vbsent / emotionx / nsw leaves are already scored; the lock "
                         "must predate them")
    roster = roster or R.load()
    n = {}
    for family in CROSS_FAMILIES:
        for ref in family_refs(family):
            for lang in data_langs(os.path.join(data_root, f"{family}_{ref}")):
                n[f"{family}_{ref}/{lang}"] = len(parse_text(
                    os.path.join(data_root, f"{family}_{ref}", lang, "text")))
    sha = code_sha256()
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump({"locked_on": datetime.date.today().isoformat(), "code_sha256": sha,
                   "files": list(LOCKED_CODE),
                   "spec": {"mde_points": MDE_POINTS, "alpha": ALPHA,
                            "multiplicity": MULTIPLICITY, "n_boot": N_BOOT, "seed": SEED,
                            "draws": dict(R.FAMILY_DRAWS), "n": n,
                            "roster": roster["systems"]}}, f, indent=1)
        f.write("\n")
    print(f"[lock] {os.path.relpath(lock_path, REPO)}: code sha256 {sha}")


def main():
    ap = argparse.ArgumentParser(
        description="Build RESULTS_CONDITIONS.md (one table per question) from results/.")
    ap.add_argument("--results", default=RESULTS_ROOT,
                    help="results tree to walk (default: <repo>/results)")
    ap.add_argument("--data", default=DATA_ROOT,
                    help="set tree: item lists, provenance, prompt ceilings (default: <repo>/data)")
    ap.add_argument("--out", default=os.path.join(REPO, "RESULTS_CONDITIONS.md"),
                    help="markdown file to write (default: <repo>/RESULTS_CONDITIONS.md)")
    ap.add_argument("--families", default="",
                    help="space-separated subset of " + " ".join(FAMILIES))
    ap.add_argument("--langs", default="", help="space-separated language subset")
    ap.add_argument("--systems", default="", help="space-separated roster subset")
    ap.add_argument("--json", default="", help="also dump the computed cells as JSON here")
    ap.add_argument("--write-lock", action="store_true",
                    help=f"record the analysis code's sha256 in {os.path.relpath(LOCK, REPO)} "
                         "(once, before any vbsent/emotionx/nsw leaf is scored)")
    args = ap.parse_args()

    if args.write_lock:
        write_lock(os.path.abspath(args.results), os.path.abspath(args.data))
        return 0
    families = tuple(args.families.split()) if args.families else FAMILIES
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        ap.error(f"unknown text family: {' '.join(unknown)}")
    rep = Report(os.path.abspath(args.results), os.path.abspath(args.data),
                 families=families, langs=args.langs.split() or None,
                 systems=args.systems.split() or None)
    body = rep.render()
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"[conditions] {args.out}: {len(rep.records)} cells")
    if args.json:
        write_json_atomic(args.json, rep.records, indent=1, default=str)
        print(f"[conditions] {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
