#!/usr/bin/env python3
"""Build the same-recipe scaling arms & codec-floor summary payload.

Reads `assets/scaling_arms.json` and joins each arm's systems against every
explorer payload currently present in `scripts/results_doc/_cache/` (falling
back to `explorer/snapshot/`), so it runs last in `scripts/results_doc/run.sh`:

  1. capability_index.json  — general / prosody / reading IRT indices (+ 90% CI)
  2. results_snapshot.json  — Clean & In-The-Wild WER_CLIP, SPK held-out, SOTA-MOS,
                              plus measured `codec_*` vs `gt_*` floor comparisons
  3. frequency.json         — corpus_10pct f50, e50, rare-word tail mass (sub10)
  4. reliability.json       — p99 edits, P(edits >= 5), duration fail slope & collapse ratio
  5. voice_rarity.json      — Q5 rare-speaker held-out similarity & Q5-Q1 drop
  6. families.json          — headline reading families + 3-draw ICC / bimodal mass /
                              pairwise Guttman order violations along the arm
  7. likelihood.json        — teacher-forced semantic cb0 NLL, acoustic cb1..K NLL,
                              minimal-pair accuracies (punctuation / lexical / speaker)

Writes (deterministic: date stamp only):
    scripts/results_doc/_cache/scaling.json
"""
from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from scripts.results_doc.rd_common import PARAMS, is_reference, label  # noqa: E402
from utils.atomic import write_json_atomic  # noqa: E402

CACHE = os.path.join(REPO, "scripts", "results_doc", "_cache")
SNAP_DIR = os.path.join(REPO, "explorer", "snapshot")
ARMS_PATH = os.path.join(REPO, "assets", "scaling_arms.json")
OUT_JSON = os.path.join(CACHE, "scaling.json")


def _load_json_cache(fname: str) -> Any:
    for d in (CACHE, SNAP_DIR):
        p = os.path.join(d, fname)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    return None


def _index_capability(ci: dict | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not ci:
        return out
    for s in ci.get("systems") or []:
        out.setdefault(s["name"], {})["capability_index"] = s.get("index")
        out[s["name"]]["capability_ci"] = s.get("ci")
    for sub in ("prosody", "reading"):
        sub_obj = ci.get(sub) or {}
        for s in sub_obj.get("systems") or []:
            out.setdefault(s["name"], {})[f"{sub}_index"] = s.get("index")
            out[s["name"]][f"{sub}_ci"] = s.get("ci")
    return out


def _index_snapshot(rows: list[dict] | None) -> dict[str, dict[str, Any]]:
    """Board metrics per model: ITW/Clean `ALL` rows and the English rows."""
    by_model: dict[str, dict[str, Any]] = {}
    for r in rows or []:
        m, t, s = r["model"], r["task"], r["set"]
        if s == "ALL" and t in ("in-the-wild", "clean"):
            rec = by_model.setdefault(m, {})
            pfx = "itw" if t == "in-the-wild" else "clean"
            if r.get("wer"):
                rec[f"{pfx}_wer"] = r["wer"][2]
            if r.get("tail50") is not None:
                rec[f"{pfx}_tail50"] = r["tail50"]
            if r.get("spk_xutt") is not None:
                rec[f"{pfx}_spk_xutt"] = r["spk_xutt"]
            if r.get("spk") is not None:
                rec[f"{pfx}_spk"] = r["spk"]
            if r.get("sota_mos") is not None:
                rec[f"{pfx}_mos"] = r["sota_mos"]
        elif s == "en" and t in ("in-the-wild_mini", "clean_mini", "in-the-wild", "clean"):
            rec = by_model.setdefault(m, {})
            tag = t.replace("in-the-wild", "itw")
            if r.get("wer"):
                rec[f"{tag}_en_wer"] = r["wer"][2]
            if r.get("spk_xutt") is not None:
                rec[f"{tag}_en_spk_xutt"] = r["spk_xutt"]
            if r.get("sota_mos") is not None:
                rec[f"{tag}_en_mos"] = r["sota_mos"]
    return by_model


def _index_frequency(freq: dict | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not freq:
        return out
    for ds in freq.get("datasets") or []:
        key = ds.get("key")
        if key not in ("models_in-the-wild", "models"):
            continue
        pfx = "itw" if key == "models_in-the-wild" else "clean"
        for s in ds.get("series") or []:
            nm = s.get("name")
            sub10 = (s.get("modes") or {}).get("sub10") or {}
            f50 = sub10.get("f50") or {}
            e50 = sub10.get("e50") or {}
            tm = sub10.get("tail_mass") or {}
            rec = out.setdefault(nm, {})
            rec[f"{pfx}_token_acc"] = s.get("token_acc")
            rec[f"{pfx}_f50_log10"] = f50.get("log10")
            rec[f"{pfx}_f50_val"] = f50.get("val")
            rec[f"{pfx}_f50_censored"] = f50.get("censored")
            rec[f"{pfx}_e50_log10"] = e50.get("log10")
            rec[f"{pfx}_e50_val"] = e50.get("val")
            rec[f"{pfx}_rare_err_pp"] = tm.get("rare_err_pp")
            rec[f"{pfx}_err_share_rare"] = tm.get("err_share_rare")
    return out


def _index_reliability(rel: dict | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not rel:
        return out
    for ds in rel.get("datasets") or []:
        key = ds.get("key")
        if key not in ("models_in-the-wild", "models"):
            continue
        pfx = "itw" if key == "models_in-the-wild" else "clean"
        for s in ds.get("series") or []:
            nm = s.get("name")
            rec = out.setdefault(nm, {})
            rec[f"{pfx}_p99"] = s.get("p99")
            ks = s.get("k") or []
            ss = s.get("s") or []
            if 5 in ks:
                rec[f"{pfx}_p_ge5"] = ss[ks.index(5)]
            bd = s.get("by_duration") or {}
            if isinstance(bd, dict):
                rec[f"{pfx}_dur_slope"] = bd.get("fail_slope_per_10")
                rec[f"{pfx}_dur_collapse"] = bd.get("collapse_ratio")
    return out


def _index_voice_rarity(vr: dict | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not vr:
        return out
    for s in vr.get("series") or []:
        m = s.get("model")
        tq = (s.get("axes") or {}).get("train_q") or {}
        bins = tq.get("bins") or []
        q5 = bins[-1] if bins else {}
        q1 = bins[0] if bins else {}
        d = tq.get("delta_q5_q1") or {}
        out[m] = {
            "voice_q1_spk_xutt": q1.get("spk_xutt"),
            "voice_q5_spk_xutt": q5.get("spk_xutt"),
            "voice_q5_q1_drop": d.get("spk_xutt"),
            "voice_q5_wer": q5.get("wer"),
        }
    return out


def _index_families(fam: dict | None) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    by_sys: dict[str, dict[str, Any]] = {}
    order_viols: list[dict[str, Any]] = []
    if not fam:
        return by_sys, order_viols

    # Mean headline reading family pass rate (EN) per system
    en_scores: dict[str, list[float]] = {}
    for f in fam.get("families") or []:
        fkey = f.get("key")
        for c in f.get("cells") or []:
            if c.get("lang") == "en" and c.get("value") is not None:
                # Track entityx / homograph / norm / nsw headline
                s = c["system"]
                met = c.get("metric")
                if (fkey, met) in (
                    ("entityx", "pass"), ("homograph", "pair"),
                    ("norm", "verified"), ("nsw", "value"),
                ):
                    by_sys.setdefault(s, {})[f"fam_{fkey}_en"] = c["value"]
                    en_scores.setdefault(s, []).append(float(c["value"]))
    for s, vals in en_scores.items():
        by_sys.setdefault(s, {})["fam_reading_en_mean"] = round(sum(vals) / len(vals), 2)

    disc = fam.get("discreteness") or {}
    # Mean 3-draw ICC & excess bimodality per system
    icc_by_sys: dict[str, list[float]] = {}
    bim_by_sys: dict[str, list[float]] = {}
    for b in disc.get("bimodality") or []:
        s = b.get("system")
        if b.get("icc") is not None:
            icc_by_sys.setdefault(s, []).append(float(b["icc"]))
        if b.get("excess_bimodal") is not None:
            bim_by_sys.setdefault(s, []).append(float(b["excess_bimodal"]))
    for s, vals in icc_by_sys.items():
        by_sys.setdefault(s, {})["disc_icc_mean"] = round(sum(vals) / len(vals), 4)
    for s, vals in bim_by_sys.items():
        by_sys.setdefault(s, {})["disc_excess_bimodal"] = round(sum(vals) / len(vals), 2)

    order_viols = list(disc.get("order_violations") or [])
    return by_sys, order_viols


def _index_likelihood(lik: dict | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not lik:
        return out
    # Prefer in-the-wild_en, then clean_en for primary NLL so points along a scaling arm
    # never mix NLL across different datasets (e.g. homograph_en vs in-the-wild_en).
    ds_map = lik.get("datasets") or {}
    ds_order = sorted(
        ds_map.keys(),
        key=lambda k: (0 if k == "in-the-wild_en" else 1 if k == "clean_en" else 2, k),
    )
    for ds_id in ds_order:
        ds = ds_map[ds_id]
        for s in ds.get("systems") or []:
            sys_name = s["system"]
            rec = out.setdefault(sys_name, {})
            nll = s.get("nll") or {}
            if nll and "cb0_nll" not in rec:
                rec["cb0_nll"] = nll.get("cb0_nll")
                rec["acoustic_nll"] = nll.get("acoustic_nll")
                rec["total_nll"] = nll.get("total_nll")
                rec["eos_nll"] = nll.get("eos_nll")
                rec["nll_n_utts"] = nll.get("n_utts")
                rec["nll_dataset"] = ds_id
            for p in s.get("pairs") or []:
                st = p.get("suite")
                if st and f"pair_{st}_acc_cb0" not in rec:
                    rec[f"pair_{st}_acc_cb0"] = p.get("acc_cb0")
                    rec[f"pair_{st}_acc_total"] = p.get("acc_total")
                    rec[f"pair_{st}_delta_cb0"] = p.get("mean_delta_cb0")
                    rec[f"pair_{st}_delta_ac"] = p.get("mean_delta_acoustic")
                    # summed / target-span / window margins (the Kokoro probe pairs, data/lik_probes)
                    for tag in ("sum", "span", "win"):
                        for cb in ("cb0", "total"):
                            if p.get(f"acc_{cb}_{tag}") is not None:
                                rec[f"pair_{st}_acc_{cb}_{tag}"] = p[f"acc_{cb}_{tag}"]
                                rec[f"pair_{st}_delta_{cb}_{tag}"] = p.get(f"mean_delta_{cb}_{tag}")
    return out


def _leaf_pass(system: str, set_: str, items_file: str, field: str = "ok") -> float | None:
    """EN pass rate (%, the items' `field`, those where it is not None) of `results/<system>/<set_>/en/<items_file>`,
    or None below 98% coverage of the set's `text`."""
    items = Path(REPO) / "results" / system / set_ / "en" / items_file
    text = Path(REPO) / "data" / set_ / "en" / "text"
    if not items.is_file() or not text.is_file():
        return None
    n_text = sum(1 for ln in text.read_text(encoding="utf-8").splitlines() if ln.strip())
    vals = [json.loads(ln).get(field) for ln in items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    oks = [int(v) for v in vals if v is not None]
    if not oks or len(oks) < 0.98 * n_text:
        return None
    return round(100 * sum(oks) / len(oks), 2)


def _arm_pass(system: str, set_: str, items_file: str, arm: str) -> float | None:
    """`_leaf_pass` over the items of one `arm` of a two-arm set (the invented words of `pseudoword_v2_clean`;
    its regular words are the control); coverage is still judged on the whole leaf."""
    items = Path(REPO) / "results" / system / set_ / "en" / items_file
    text = Path(REPO) / "data" / set_ / "en" / "text"
    if not items.is_file() or not text.is_file():
        return None
    n_text = sum(1 for ln in text.read_text(encoding="utf-8").splitlines() if ln.strip())
    rows = [json.loads(ln) for ln in items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    oks = [int(r["ok"]) for r in rows if r.get("arm") == arm]
    if not oks or len(rows) < 0.98 * n_text:
        return None
    return round(100 * sum(oks) / len(oks), 2)


def _entityx_subset(system: str) -> float | None:
    """EN entityx pass rate on the stratified subset `entityx_clean_sub1500` (≥98% coverage)."""
    return _leaf_pass(system, "entityx_clean_sub1500", "entity_match.items.jsonl")


def _norm_spoken(system: str, set_: str) -> float | None:
    """EN norm unit accuracy (%) on the spoken-form channel (`norm_eval.spoken.json`: Parakeet, no
    ITN, so a correct reading is never lost to the written ASR printing symbols; units as
    `utils.norm_eval._units`, ASR artifacts left out), or None below 98% item coverage."""
    spoken = Path(REPO) / "results" / system / set_ / "en" / "norm_eval.spoken.json"
    text = Path(REPO) / "data" / set_ / "en" / "text"
    if not (spoken.is_file() and text.is_file()):
        return None
    from utils import norm_eval
    d = json.loads(spoken.read_text(encoding="utf-8"))
    items = d["items"]
    n_text = sum(1 for ln in text.read_text(encoding="utf-8").splitlines() if ln.strip())
    if len(items) + len(d.get("gold_excluded", [])) < 0.98 * n_text:   # excluded = read, not graded
        return None
    units = [u for it in items for u in norm_eval._units(it["spans"]) if u["verdict"] != "asr_artifact"]
    return round(100 * sum(u["verdict"] == "correct" for u in units) / len(units), 2) if units else None


#: Suites of the Kokoro minimal audio pairs (data/lik_probes, scripts/prep/build_lik_probes.py).
PROBE_SUITES = ("magnitude", "unit", "norm", "homograph", "irregular")

#: The harder tiers of saturated families (sets built 2026-12-07; lengthsweep_hard 2026-12-13, rated intact) and the
#: sets aimed at what the zonos3-large checkpoints still fail (norm_tail, nsw units / magnitude / money; built
#: 2026-12-12): metric key -> (set, items file); an items file of None is a norm-graded set (`_norm_spoken`), "gop"
#: homograph's gop.txt; sets with ungraded items (gop NA, irregular `ungraded`) are rated over their graded items
#: (`_graded_pass`).
HARD_SETS = {"fam_nsw_hard_en": ("nsw_hard_clean", "nsw_eval.items.jsonl"),
             "fam_repetition_hard_en": ("repetition_hard_clean", "repetition.jsonl"),
             "fam_norm_hard_en": ("norm_hard_clean", None),
             "fam_homograph_hard_en": ("homograph_hard_clean", "gop"),
             "fam_irregular_hard_en": ("irregular_hard_clean", "irregular.jsonl"),
             "fam_norm_tail_en": ("norm_tail_clean", None),
             "fam_nsw_units_en": ("nsw_units_clean", "nsw_eval.items.jsonl"),
             "fam_nsw_magnitude_en": ("nsw_magnitude_clean", "nsw_eval.items.jsonl"),
             "fam_nsw_money_en": ("nsw_money_clean", "nsw_eval.items.jsonl"),
             "fam_lengthsweep_hard_en": ("lengthsweep_hard_clean", "lengthsweep.jsonl")}


def _leaf_rows(system: str, set_: str, items_file: str) -> list[dict] | None:
    """The rows of `results/<system>/<set_>/en/<items_file>`, or None below 98% coverage of the set's `text`."""
    items = Path(REPO) / "results" / system / set_ / "en" / items_file
    text = Path(REPO) / "data" / set_ / "en" / "text"
    if not items.is_file() or not text.is_file():
        return None
    n_text = sum(1 for ln in text.read_text(encoding="utf-8").splitlines() if ln.strip())
    rows = [json.loads(ln) for ln in items.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows if rows and len(rows) >= 0.98 * n_text else None


def _pct_of(rows: list[dict], keep=lambda r: True, field: str = "ok") -> float | None:
    vals = [r.get(field) for r in rows if keep(r) and r.get(field) is not None]
    return round(100 * sum(map(bool, vals)) / len(vals), 2) if vals else None


def _pooled(rows: list[dict], num: str, den: str) -> float | None:
    d = sum(r.get(den) or 0 for r in rows)
    return round(100 * sum(r.get(num) or 0 for r in rows) / d, 2) if d else None


def _pct_mean(rows: list[dict], field: str, keep=lambda r: True) -> float | None:
    """100 x the mean of a per-item fraction `field` over the kept rows where it is set."""
    vals = [float(r[field]) for r in rows if keep(r) and r.get(field) is not None]
    return round(100 * sum(vals) / len(vals), 2) if vals else None


def _streamed(r: dict) -> bool:
    return r.get("form") != "whole"


#: The controls the model is trained on (sets built 2026-12-14): metric key -> (set, items file, value of the leaf's
#: rows). stream_clean: streamed forms intact, and the mean share of chunks the model voiced (>= 2 frames); duet_clean:
#: dialogues whose every turn is in its speaker's voice and read intact, and turns attributed right; pauses_clean: items
#: whose marks all land in their bucket with no unrequested pause, marks in bucket, and unmarked controls without a pause;
#: instruct_clean: instructed takes that move the delivery the asked way against the same voice's neutral take.
CONTROL_SETS = {
    "fam_stream_intact_en": ("stream_clean", "stream.jsonl", lambda rows: _pct_of(rows, _streamed)),
    "fam_stream_voiced_en": ("stream_clean", "stream.jsonl",
                             lambda rows: _pct_mean(rows, "voiced_chunk_frac", _streamed)),
    "fam_duet_pass_en": ("duet_clean", "duet.jsonl", _pct_of),
    "fam_duet_turn_attr_en": ("duet_clean", "duet.jsonl",
                              lambda rows: _pooled(rows, "n_correct_turns", "n_scored_turns")),
    "fam_pauses_pass_en": ("pauses_clean", "pauses.jsonl", _pct_of),
    "fam_pauses_mark_hit_en": ("pauses_clean", "pauses.jsonl", lambda rows: _pooled(rows, "mark_hits", "n_marks")),
    "fam_pauses_control_en": ("pauses_clean", "pauses.jsonl",
                              lambda rows: _pct_of(rows, lambda r: r.get("form") == "control")),
    "fam_instruct_en": ("instruct_clean", "instruct.jsonl", _pct_of),
    "fam_instruct_v2_en": ("instruct_v2_clean", "instruct.jsonl", _pct_of),
    "fam_instruct_v2_cloned_en": ("instruct_v2_clean", "instruct.jsonl",
                                  lambda rows: _pct_of(rows, lambda r: r.get("voice_mode") == "cloned")),
    "fam_instruct_v2_vd_en": ("instruct_v2_clean", "instruct.jsonl",
                              lambda rows: _pct_of(rows, lambda r: r.get("voice_mode") == "voice_design")),
    "fam_punctprosody_v2_en": ("punctprosody_v2_clean", "punctprosody.jsonl", _pct_of),
    "fam_punctprosody_v2_comma_en": ("punctprosody_v2_clean", "punctprosody.jsonl",
                                     lambda rows: _pct_of(rows, lambda r: r.get("contrast") == "comma_boundary")),
}


def _graded_pass(system: str, set_: str, items_file: str) -> float | None:
    """EN pass rate (%) over the graded items of `results/<system>/<set_>/en` (`_item_verdicts`), or
    None below `DISC_MIN_COVERAGE` of the set's `text`."""
    text = Path(REPO) / "data" / set_ / "en" / "text"
    if not text.is_file():
        return None
    v = _item_verdicts(Path(REPO) / "results" / system / set_ / "en", None if items_file == "gop" else items_file)
    n_text = sum(1 for ln in text.read_text(encoding="utf-8").splitlines() if ln.strip())
    if not v or len(v) < DISC_MIN_COVERAGE * n_text:
        return None
    return round(100 * sum(v.values()) / len(v), 2)


#: Item-level families scored again on their discriminative items: those at least one leaf in
#: results/ fails (every system and draw, every checkpoint; 80-90% of items pass everywhere and
#: only dilute a pass rate). key -> (set, items file with per-item `ok`; None = homograph's gop.txt).
#: The subset is recomputed at every build and is the same for every point of an arm.
DISC_FAMILIES = {"nsw": ("nsw_clean", "nsw_eval.items.jsonl"),
                 "entityx": ("entityx_clean_sub1500", "entity_match.items.jsonl"),
                 "homograph": ("homograph_clean", None),
                 "irregular": ("irregular_clean", "irregular.jsonl"),
                 "pseudoword": ("pseudoword_clean", "pseudoword.jsonl"),
                 "phoneseq": ("phoneseq_clean", "phoneseq.jsonl"),
                 "repetition": ("repetition_clean", "repetition.jsonl")}
#: A leaf joins the pool only with verdicts for this share of its set's `text` (homograph NA rows
#: and ungraded irregular items are not verdicts).
DISC_MIN_COVERAGE = 0.9


def _item_verdicts(leaf: Path, items_file: str | None) -> dict[str, int]:
    """`{uttid: 1|0}` of one leaf (items without a verdict left out); {} when it has no scores."""
    if items_file is None:
        if not (leaf / "gop.txt").is_file():
            return {}
        from scripts.results_doc.build_conditions import load_gop
        return {u: v for u, v in load_gop(str(leaf)).items() if v is not None}
    path = leaf / items_file
    if not path.is_file():
        return {}
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("ok") is not None:
                out[r["uttid"]] = int(bool(r["ok"]))
    return out


def _disc_index() -> tuple[dict[str, set[str]], dict[str, dict[str, dict[str, int]]]]:
    """(`{family: discriminative uttids}`, `{family: {system: verdicts}}`) over every covered
    leaf of results/ and results/_draws/ (the second map: draw-1 leaves only)."""
    disc: dict[str, set[str]] = {}
    by_sys: dict[str, dict[str, dict[str, int]]] = {}
    root = Path(REPO) / "results"
    for fam, (set_, items_file) in DISC_FAMILIES.items():
        text = Path(REPO) / "data" / set_ / "en" / "text"
        if not text.is_file():
            continue
        n_text = sum(1 for ln in text.read_text(encoding="utf-8").splitlines() if ln.strip())
        failed: set[str] = set()
        for leaf in [*root.glob(f"*/{set_}/en"), *root.glob(f"_draws/*/*/{set_}/en")]:
            v = _item_verdicts(leaf, items_file)
            if len(v) < DISC_MIN_COVERAGE * n_text:
                continue
            failed |= {u for u, ok in v.items() if not ok}
            if leaf.parent.parent.parent == root:
                by_sys.setdefault(fam, {})[leaf.parent.parent.name] = v
        disc[fam] = failed
    return disc, by_sys


# Key metrics tracked along every scaling arm: (key, label, unit, lower_is_better, group)
METRIC_CATALOG = [
    ("capability_index",    "Capability index",         "",      False, "index"),
    ("prosody_index",       "Prosody index",            "",      False, "index"),
    ("reading_index",       "Reading index",            "",      False, "index"),
    ("itw_wer",             "ITW WER (48 langs)",       "%",     True,  "board"),
    ("itw_spk_xutt",        "ITW SPK held-out",         "×100",  False, "board"),
    ("itw_mos",             "ITW SOTA-MOS",             "1–5",   False, "board"),
    ("itw_f50_log10",       "Frontier log10(f50)",      "log10", True,  "frequency"),
    ("itw_e50_log10",       "Exposure log10(e50)",      "log10", True,  "frequency"),
    ("itw_rare_err_pp",     "Rare-tail error mass",     "pp",    True,  "frequency"),
    ("itw_p99",             "Reliability p99 edits",    "edits", True,  "reliability"),
    ("itw_p_ge5",           "P(edits ≥ 5)",             "%",     True,  "reliability"),
    ("itw_dur_slope",       "Duration fail slope",      "pp/10s",True,  "reliability"),
    ("voice_q5_spk_xutt",   "Rare-speaker Q5 SPK",      "×100",  False, "voice"),
    ("voice_q5_q1_drop",    "Speaker rarity Q5−Q1",     "pts",   False, "voice"),
    ("fam_reading_en_mean", "Reading families EN",      "%",     False, "families"),
    ("fam_nsw_hard_en",     "NSW hard tier EN",         "%",     False, "families"),
    ("fam_repetition_hard_en", "Repetition hard tier EN", "%",   False, "families"),
    ("fam_norm_hard_en",    "Norm hard tier EN (spoken)", "%",   False, "families"),
    ("fam_homograph_hard_en", "Homograph hard tier EN", "%",     False, "families"),
    ("fam_irregular_hard_en", "Irregular hard tier EN", "%",     False, "families"),
    ("fam_norm_tail_en",    "Norm long tail EN (spoken)", "%",   False, "families"),
    ("fam_nsw_units_en",    "NSW units EN",             "%",     False, "families"),
    ("fam_nsw_magnitude_en", "NSW magnitude ladder EN", "%",     False, "families"),
    ("fam_nsw_money_en",    "NSW money formats EN",     "%",     False, "families"),
    ("fam_lengthsweep_hard_en", "Length sweep hard EN (intact)", "%", False, "families"),
    ("fam_lengthsweep_hard_voice_en", "Length sweep hard EN (voice held)", "%", False, "families"),
    ("fam_stream_intact_en", "Streaming TTS EN (intact)", "%", False, "families"),
    ("fam_stream_voiced_en", "Streaming chunks voiced EN", "%", False, "families"),
    ("fam_duet_pass_en", "Two-speaker dialogue EN (pass)", "%", False, "families"),
    ("fam_duet_turn_attr_en", "Two-speaker turns in the right voice", "%", False, "families"),
    ("fam_pauses_pass_en", "Pause control EN (pass)", "%", False, "families"),
    ("fam_pauses_mark_hit_en", "Pause marks in bucket", "%", False, "families"),
    ("fam_pauses_control_en", "Unmarked pause controls held", "%", False, "families"),
    ("fam_instruct_en",     "Style instructions followed EN", "%", False, "families"),
    ("fam_instruct_v2_en",  "Style instructions v2 EN",   "%", False, "families"),
    ("fam_instruct_v2_cloned_en", "Style instruct v2 (cloned)", "%", False, "families"),
    ("fam_instruct_v2_vd_en", "Style instruct v2 (voice design)", "%", False, "families"),
    ("fam_punctprosody_v2_en", "Punctuation prosody v2 EN", "%", False, "families"),
    ("fam_punctprosody_v2_comma_en", "Punct v2: comma boundary", "%", False, "families"),
    ("fam_pseudoword_v2_en", "Invented words EN (rebuilt set)", "%", False, "families"),
    ("disc_icc_mean",       "3-draw ICC ρ",             "",      False, "discreteness"),
    ("cb0_nll",             "Semantic cb0 NLL",         "nats",  True,  "likelihood"),
    ("acoustic_nll",        "Acoustic cb1..K NLL",      "nats",  True,  "likelihood"),
    ("pair_lexical_acc_cb0","Lexical min-pair (cb0)",   "%",     False, "likelihood"),
    ("pair_punctuation_acc_cb0", "Punct min-pair (cb0)","%",     False, "likelihood"),
    # The probe pairs: the summed cb0 NLL margin over equal-length windows from the target's start (nats; > 0 =
    # prefers the correct reading; the plain span margin ranks readings of different length by length) and its
    # accuracy
    *[row for s in PROBE_SUITES for row in (
        (f"pair_{s}_delta_cb0_win", f"Probe {s}: cb0 window margin", "nats", False, "probes"),
        (f"pair_{s}_acc_cb0_win", f"Probe {s}: cb0 window acc", "%", False, "probes"))],
    *[(f"fam_{f}_disc_en", f"{f} EN, discriminative items", "%", False, "families_disc")
      for f in DISC_FAMILIES],
    ("fam_disc_en_mean",    "Discriminative items EN, family mean", "%", False, "families_disc"),
    # The quanta probes (scripts/results_doc/build_quanta.py): mean pair accuracy over the narrow skills and how
    # many of them the checkpoint has acquired (acc >= 80%)
    ("quanta_mean_acc",     "Quanta probes: mean acc",   "%",     False, "quanta"),
    ("quanta_acquired_n",   "Quanta acquired (acc ≥ 80%)", "skills", False, "quanta"),
]


def build_payload(arms_path: str = ARMS_PATH) -> dict[str, Any]:
    spec = json.loads(Path(arms_path).read_text(encoding="utf-8"))
    ci = _load_json_cache("capability_index.json")
    snap = _load_json_cache("results_snapshot.json")
    freq = _load_json_cache("frequency.json")
    rel = _load_json_cache("reliability.json")
    vr = _load_json_cache("voice_rarity.json")
    fam = _load_json_cache("families.json")
    lik = _load_json_cache("likelihood.json")
    quanta = _load_json_cache("quanta.json")
    quanta_idx = {pt["system"]: {"quanta_mean_acc": round(100 * a["mean_acc"], 2), "quanta_acquired_n": a["acquired_n"]}
                  for pt, a in zip((quanta or {}).get("points", []), (quanta or {}).get("aggregate", []))}

    ci_idx = _index_capability(ci)
    snap_idx = _index_snapshot(snap)
    freq_idx = _index_frequency(freq)
    rel_idx = _index_reliability(rel)
    vr_idx = _index_voice_rarity(vr)
    fam_idx, order_viols = _index_families(fam)
    lik_idx = _index_likelihood(lik)
    disc_items, disc_verdicts = _disc_index()

    arms_out = []
    for arm in spec.get("arms") or []:
        # metrics an arm leaves out of its progress view (e.g. a metric its points already max out)
        excluded = set(arm.get("exclude_metrics") or [])
        pts_out = []
        sys_set = set()
        for pt in arm.get("points") or []:
            sys_name = pt["system"]
            sys_set.add(sys_name)
            disp = label(sys_name)
            merged: dict[str, Any] = {}
            merged.update(ci_idx.get(sys_name) or {})
            merged.update(snap_idx.get(sys_name) or {})
            # frequency.json and reliability.json key series by rd_common.label(system)
            merged.update(freq_idx.get(disp) or freq_idx.get(sys_name) or {})
            merged.update(rel_idx.get(disp) or rel_idx.get(sys_name) or {})
            merged.update(vr_idx.get(sys_name) or {})
            merged.update(fam_idx.get(sys_name) or {})
            merged.update(lik_idx.get(sys_name) or {})
            if quanta and quanta.get("arm") == arm["id"]:
                merged.update(quanta_idx.get(sys_name) or {})
            if "fam_entityx_en" not in merged:
                ent_sub = _entityx_subset(sys_name)
                if ent_sub is not None:
                    merged["fam_entityx_en"] = ent_sub
                    merged["fam_entityx_en_source"] = "entityx_clean_sub1500"
                    fam_vals = [float(merged[k]) for k in ("fam_entityx_en", "fam_homograph_en", "fam_norm_en", "fam_nsw_en")
                                if merged.get(k) is not None]
                    merged["fam_reading_en_mean"] = round(sum(fam_vals) / len(fam_vals), 2)
            for key, (set_, items_file) in HARD_SETS.items():
                v = (_norm_spoken(sys_name, set_) if items_file is None
                     else _graded_pass(sys_name, set_, items_file) if items_file in ("gop", "irregular.jsonl")
                     else _leaf_pass(sys_name, set_, items_file))
                if v is not None:
                    merged[key] = v
            v = _leaf_pass(sys_name, "lengthsweep_hard_clean", "lengthsweep.jsonl", "voice_held")
            if v is not None:                        # lengthsweep_hard's voice grade (score_lengthsweep VOICE_DRIFT_MAX)
                merged["fam_lengthsweep_hard_voice_en"] = v
            for key, (set_, items_file, value) in CONTROL_SETS.items():
                rows = _leaf_rows(sys_name, set_, items_file)
                v = value(rows) if rows else None
                if v is not None:
                    merged[key] = v
            v = _arm_pass(sys_name, "pseudoword_v2_clean", "pseudoword.jsonl", "pseudoword")
            if v is not None:                        # the rebuilt invented-word set (2026-12-13), invented arm
                merged["fam_pseudoword_v2_en"] = v
            disc_vals = []
            for fam, items in disc_items.items():
                v = disc_verdicts.get(fam, {}).get(sys_name)
                hit = [v[u] for u in items if v and u in v]
                if hit:
                    merged[f"fam_{fam}_disc_en"] = round(100 * sum(hit) / len(hit), 2)
                    merged[f"fam_{fam}_disc_n"] = len(items)
                    disc_vals.append(merged[f"fam_{fam}_disc_en"])
            if disc_vals:
                merged["fam_disc_en_mean"] = round(sum(disc_vals) / len(disc_vals), 2)
            for k in excluded:
                merged.pop(k, None)

            p_info = PARAMS.get(sys_name)
            params_b = pt.get("params_b") if pt.get("params_b") is not None else (p_info[0] if p_info else None)
            pts_out.append({
                "system": sys_name,
                "label": pt.get("label") or disp,
                "params_b": params_b,
                "active_params_b": pt.get("active_params_b") if pt.get("active_params_b") is not None else (p_info[1] if p_info else None),
                "tokens_b": pt.get("tokens_b"),
                "compute_flops": pt.get("compute_flops"),
                "step": pt.get("step"),
                "metrics": {k: merged.get(k) for k, *_ in METRIC_CATALOG if merged.get(k) is not None},
                "extra": {
                    k: merged.get(k)
                    for k in ("capability_ci", "prosody_ci", "reading_ci", "itw_f50_censored",
                              "clean_mini_en_wer", "clean_mini_en_mos",
                              "itw_mini_en_wer", "itw_mini_en_spk_xutt", "itw_mini_en_mos",
                              "fam_entityx_en", "fam_entityx_en_source", "fam_homograph_en", "fam_norm_en", "fam_nsw_en",
                              "eos_nll", "nll_n_utts", *[f"fam_{f}_disc_n" for f in DISC_FAMILIES])
                    if merged.get(k) is not None
                },
            })

        # Pairwise Guttman order violations between consecutive points along this arm
        arm_viols = [
            v for v in order_viols
            if v.get("system_a") in sys_set and v.get("system_b") in sys_set
        ]

        # Deltas between first and last scored point for each metric (handles partially-scored arms)
        deltas = {}
        if len(pts_out) >= 2:
            for key, _lab, _unit, low, _grp in METRIC_CATALOG:
                vals_k = [p["metrics"][key] for p in pts_out if key in p["metrics"] and p["metrics"][key] is not None]
                if len(vals_k) >= 2:
                    dv = round(float(vals_k[-1]) - float(vals_k[0]), 4)
                    improved = (dv < 0) if low else (dv > 0)
                    deltas[key] = {"delta": dv, "improved": improved}

        n_scored_pts = sum(1 for p in pts_out if p["metrics"])
        status = arm.get("status", "planned")
        if status == "planned" and n_scored_pts >= 2:
            status = "measured"

        arms_out.append({
            "id": arm["id"],
            "label": arm["label"],
            "recipe": arm.get("recipe", ""),
            "axis": arm.get("axis", "parameters"),
            "axis_label": arm.get("axis_label", ""),
            "x_key": arm.get("x_key", "params_b"),
            "status": status,
            "codec_floor": arm.get("codec_floor"),
            "notes": arm.get("notes", ""),
            "points": pts_out,
            "deltas": deltas,
            "order_violations": arm_viols,
            # per-skill acquisition curves of this arm (build_quanta.py: probe skills and generated-set subclasses),
            # drawn by the explorer's quanta mode; the training-data rates stay in the internal cache, the payload
            # carries their rank only
            **({"quanta": {**{k: quanta[k] for k in ("points", "rules", "aggregate", "order_test", "generation")},
                           "quanta": [{k: v for k, v in q.items() if k != "freq"} for q in quanta["quanta"]]}}
               if quanta and quanta.get("arm") == arm["id"] else {}),
        })

    # Codec-floor comparison rows (from likelihood.json or directly from snapshot)
    codec_floors = (lik or {}).get("codec_floors") or []
    # Attach matched TTS model rows on the same (task, lang) so the codec-floor chart
    # can plot GT -> CODEC -> TTS models on one scale!
    snap_by_tl: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in snap or []:
        if r["set"] == "ALL" or is_reference(r["model"]):
            continue
        snap_by_tl.setdefault((r["task"], r["set"]), []).append({
            "model": r["model"],
            "wer": r["wer"][2] if r.get("wer") else None,
            "spk": r.get("spk"),
            "spk_xutt": r.get("spk_xutt"),
            "sota_mos": r.get("sota_mos"),
        })
    for cf in codec_floors:
        peers = snap_by_tl.get((cf["task"], cf["lang"])) or []
        cf["peer_models"] = sorted(
            [p for p in peers if p["wer"] is not None],
            key=lambda p: p["wer"],
        )

    # Parameter-overlay list for explorer/capability.js (arms along axis='parameters' with >=2 points)
    param_overlays = [
        {
            "id": a["id"],
            "label": a["label"],
            "systems": [p["system"] for p in a["points"]],
        }
        for a in arms_out
        if a["axis"] == "parameters" and a["status"] == "measured" and len(a["points"]) >= 2
    ]

    return {
        "generated": datetime.date.today().isoformat(),
        "metric_catalog": [
            {"key": k, "label": lab, "unit": u, "low": low, "group": grp}
            for k, lab, u, low, grp in METRIC_CATALOG
        ],
        "arms": arms_out,
        "codec_floors": codec_floors,
        "param_overlays": param_overlays,
    }


def main() -> int:
    os.makedirs(CACHE, exist_ok=True)
    payload = build_payload()
    write_json_atomic(OUT_JSON, payload, indent=2, allow_nan=False)
    n_meas = sum(1 for a in payload["arms"] if a["status"] == "measured")
    print(
        f"[build_scaling] wrote {OUT_JSON}: {len(payload['arms'])} arms ({n_meas} measured), "
        f"{len(payload['codec_floors'])} codec floor slices, {len(payload['param_overlays'])} param overlays"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
