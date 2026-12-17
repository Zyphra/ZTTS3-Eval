#!/usr/bin/env python3
"""Build the teacher-forced likelihood & codec-floor explorer payload.

Walks `results/<system>/likelihood*/` for:
  - `likelihood_nll.jsonl` + `likelihood_meta.json`: per-codebook NLL (`cb0`
    semantic vs `cb1..K-1` acoustic), duration quartiles (onset -> tail), and
    `corpus_10pct` corpus-frequency band profiles.
  - `likelihood_pairs.jsonl`: teacher-forced minimal-pair preference
    (`delta_NLL = NLL(foil) - NLL(correct)`) across suites (`punctuation`,
    `lexical`, `speaker_match`, or custom).

Also reads `_cache/results_snapshot.json` to summarize any measured `codec_*`
resynthesis floors alongside `gt_*` real-speech baselines so the explorer can
separate codec distortion from LM likelihood in one view, and `_cache/families.json`
for each system's generation scores on English (the `vs_gen` comparison).

Writes (deterministic: seeded bootstraps, date stamp):
    scripts/results_doc/_cache/likelihood.json
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from scripts.results_doc.rd_common import PARAMS, SNAPSHOT_PATH, load_snapshot  # noqa: E402
from utils.atomic import write_json_atomic  # noqa: E402
from utils.benchmark import CODEC_PREFIX  # noqa: E402
from utils.freq import CORPUS_BANDS  # noqa: E402

CACHE = os.path.join(REPO, "scripts", "results_doc", "_cache")
OUT_JSON = os.path.join(CACHE, "likelihood.json")
RESULTS_ROOT = os.path.join(REPO, "results")
# Families whose English cells set generation against likelihood (vs_gen). The y key is
# the metric's set without `_clean` + `_en` (stylechan has one set per condition).
GEN_FAMILIES = ("irregular", "pseudoword", "phoneseq", "repetition", "lengthsweep",
                "punctprosody", "stylechan")


def boot_mean_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float | None, float | None]:
    if len(vals) < 2:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return round(max(0.0, cen - rad) * 100.0, 2), round(min(1.0, cen + rad) * 100.0, 2)


def discover_likelihood_dirs(root: str = RESULTS_ROOT) -> list[tuple[str, str, str]]:
    """Return [(system, sub_dir_name, abs_dir)] for every results/<sys>/likelihood*/ dir."""
    out = []
    if not os.path.isdir(root):
        return out
    for sys_name in sorted(os.listdir(root)):
        if sys_name.startswith("_"):
            continue
        sdir = os.path.join(root, sys_name)
        if not os.path.isdir(sdir):
            continue
        for sub in sorted(os.listdir(sdir)):
            if not sub.startswith("likelihood"):
                continue
            ldir = os.path.join(sdir, sub)
            if os.path.isdir(ldir) and (
                os.path.isfile(os.path.join(ldir, "likelihood_nll.jsonl"))
                or os.path.isfile(os.path.join(ldir, "likelihood_pairs.jsonl"))
            ):
                out.append((sys_name, sub, ldir))
    return out


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def aggregate_nll(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    cb0s = [float(r["cb0_nll"]) for r in rows if r.get("cb0_nll") is not None]
    acs = [float(r["acoustic_nll"]) for r in rows if r.get("acoustic_nll") is not None]
    tots = [float(r["nll_total"]) for r in rows if r.get("nll_total") is not None]
    eoss = [float(r["eos_nll"]) for r in rows if r.get("eos_nll") is not None]
    n_cb = len(rows[0]["nll_per_cb"]) if rows and rows[0].get("nll_per_cb") else int(meta.get("num_codebooks") or 0)

    per_cb = []
    for k in range(n_cb):
        vals = [float(r["nll_per_cb"][k]) for r in rows if r.get("nll_per_cb") and len(r["nll_per_cb"]) > k]
        lo, hi = boot_mean_ci(vals)
        per_cb.append({
            "cb": k,
            "kind": "semantic" if k == 0 else "acoustic",
            "mean": round(float(np.mean(vals)), 4) if vals else None,
            "ci": [lo, hi] if lo is not None else None,
        })

    # By corpus_10pct corpus frequency band (using rarest word per utterance)
    band_order = [b["key"] for b in CORPUS_BANDS]
    band_label = {b["key"]: b["label"] for b in CORPUS_BANDS}
    by_band = []
    for bid in band_order:
        brows = [r for r in rows if r.get("freq_band") == bid]
        if not brows:
            continue
        b_cb0 = [float(r["cb0_nll"]) for r in brows]
        b_ac = [float(r["acoustic_nll"]) for r in brows]
        b_tot = [float(r["nll_total"]) for r in brows]
        lo0, hi0 = boot_mean_ci(b_cb0)
        loa, hia = boot_mean_ci(b_ac)
        by_band.append({
            "band": bid,
            "label": band_label.get(bid, bid),
            "n": len(brows),
            "cb0_nll": round(float(np.mean(b_cb0)), 4),
            "cb0_ci": [lo0, hi0] if lo0 is not None else None,
            "acoustic_nll": round(float(np.mean(b_ac)), 4),
            "acoustic_ci": [loa, hia] if loa is not None else None,
            "total_nll": round(float(np.mean(b_tot)), 4),
        })

    # By utterance duration position (4 quartiles: onset -> tail)
    q_labels = ["0–25% (onset)", "25–50%", "50–75%", "75–100% (tail)"]
    by_pos = []
    for q in range(4):
        q0 = [float(r["quarter_cb0_nll"][q]) for r in rows
              if r.get("quarter_cb0_nll") and len(r["quarter_cb0_nll"]) > q and r["quarter_cb0_nll"][q] is not None]
        qa = [float(r["quarter_acoustic_nll"][q]) for r in rows
              if r.get("quarter_acoustic_nll") and len(r["quarter_acoustic_nll"]) > q and r["quarter_acoustic_nll"][q] is not None]
        if not q0:
            continue
        lo0, hi0 = boot_mean_ci(q0)
        loa, hia = boot_mean_ci(qa)
        by_pos.append({
            "quartile": q,
            "label": q_labels[q],
            "n": len(q0),
            "cb0_nll": round(float(np.mean(q0)), 4),
            "cb0_ci": [lo0, hi0] if lo0 is not None else None,
            "acoustic_nll": round(float(np.mean(qa)), 4) if qa else None,
            "acoustic_ci": [loa, hia] if loa is not None else None,
        })

    cb0_ci = boot_mean_ci(cb0s)
    ac_ci = boot_mean_ci(acs)
    tot_ci = boot_mean_ci(tots)
    return {
        "n_utts": len(rows),
        "n_frames": int(sum(int(r.get("n_frames") or 0) for r in rows)),
        "total_dur_s": round(float(sum(float(r.get("dur_s") or 0.0) for r in rows)), 2),
        "cb0_nll": round(float(np.mean(cb0s)), 4) if cb0s else None,
        "cb0_ci": list(cb0_ci) if cb0_ci[0] is not None else None,
        "acoustic_nll": round(float(np.mean(acs)), 4) if acs else None,
        "acoustic_ci": list(ac_ci) if ac_ci[0] is not None else None,
        "total_nll": round(float(np.mean(tots)), 4) if tots else None,
        "total_ci": list(tot_ci) if tot_ci[0] is not None else None,
        "eos_nll": round(float(np.mean(eoss)), 4) if eoss else None,
        "per_cb": per_cb,
        "by_freq_band": by_band,
        "by_position": by_pos,
    }


def aggregate_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_suite.setdefault(r.get("suite", "custom"), []).append(r)
    out = []
    for suite, srows in sorted(by_suite.items()):
        n = len(srows)
        k_cb0 = sum(1 for r in srows if r.get("preferred_cb0"))
        k_tot = sum(1 for r in srows if r.get("preferred_total"))
        k_ac = sum(1 for r in srows if float(r.get("delta_acoustic") or 0.0) > 0.0)
        d_cb0 = [float(r["delta_cb0"]) for r in srows]
        d_ac = [float(r["delta_acoustic"]) for r in srows]
        d_tot = [float(r["delta_total"]) for r in srows]
        ci_cb0 = wilson_ci(k_cb0, n)
        ci_ac = wilson_ci(k_ac, n)
        ci_tot = wilson_ci(k_tot, n)
        entry = {
            "suite": suite,
            "pair_type": srows[0].get("pair_type", "text"),
            "n": n,
            "acc_cb0": round(100.0 * k_cb0 / n, 2),
            "acc_cb0_ci": list(ci_cb0) if ci_cb0[0] is not None else None,
            "acc_acoustic": round(100.0 * k_ac / n, 2),
            "acc_acoustic_ci": list(ci_ac) if ci_ac[0] is not None else None,
            "acc_total": round(100.0 * k_tot / n, 2),
            "acc_total_ci": list(ci_tot) if ci_tot[0] is not None else None,
            "mean_delta_cb0": round(float(np.mean(d_cb0)), 4),
            "delta_cb0_ci": list(boot_mean_ci(d_cb0)),
            "mean_delta_acoustic": round(float(np.mean(d_ac)), 4),
            "delta_acoustic_ci": list(boot_mean_ci(d_ac)),
            "mean_delta_total": round(float(np.mean(d_tot)), 4),
            "delta_total_ci": list(boot_mean_ci(d_tot)),
        }
        # Summed margins (whole utterance), span margins (target frames only) and window margins (equal frame counts
        # from the target's start), when the rows carry them: acc_<cb0|total>_<sum|span|win> = % of pairs with
        # margin > 0, mean_delta_<cb0|total>_<sum|span|win> in nats.
        for tag in ("sum", "span", "win"):
            for cb in ("cb0", "total"):
                vals = [float(r[f"delta_{cb}_{tag}"]) for r in srows if r.get(f"delta_{cb}_{tag}") is not None]
                if not vals:
                    continue
                k = sum(1 for v in vals if v > 0.0)
                ci = wilson_ci(k, len(vals))
                entry[f"n_{tag}"] = len(vals)
                entry[f"acc_{cb}_{tag}"] = round(100.0 * k / len(vals), 2)
                entry[f"acc_{cb}_{tag}_ci"] = list(ci) if ci[0] is not None else None
                entry[f"mean_delta_{cb}_{tag}"] = round(float(np.mean(vals)), 4)
                entry[f"delta_{cb}_{tag}_ci"] = list(boot_mean_ci(vals))
        out.append(entry)
    return out


def collect_codec_floors(snapshot_path: str = SNAPSHOT_PATH) -> list[dict[str, Any]]:
    """Summarize every measured codec_* resynthesis leaf alongside its matched gt_* row."""
    if not os.path.isfile(snapshot_path):
        return []
    recs = load_snapshot(snapshot_path)
    gt_idx = {}
    for r in recs:
        if r["model"].startswith("gt_"):
            base_task = r["task"] or r["model"][3:]
            gt_idx[(base_task, r["set"])] = r
    out = []
    for r in recs:
        if not r["model"].startswith(CODEC_PREFIX) or r["set"] == "ALL":
            continue
        task, lang = r["task"], r["set"]
        gt = gt_idx.get((task, lang))
        wer = r["wer"][2] if r.get("wer") else None
        gt_wer = gt["wer"][2] if gt and gt.get("wer") else None
        leaf = os.path.join(RESULTS_ROOT, r["model"], task, lang)
        gmeta = _read_json(os.path.join(leaf, "gen_meta.json"))
        stats = _read_json(os.path.join(leaf, "codec_stats.json"))
        out.append({
            "model": r["model"],
            "task": task,
            "lang": lang,
            "n": r.get("n"),
            "wer": wer,
            "gt_wer": gt_wer,
            "delta_wer_vs_gt": round(wer - gt_wer, 3) if wer is not None and gt_wer is not None else None,
            "spk": r.get("spk"),
            "spk_xutt": r.get("spk_xutt"),
            "gt_spk_xutt": gt.get("spk_xutt") if gt else None,
            "sota_mos": r.get("sota_mos"),
            "gt_mos": gt.get("sota_mos") if gt else None,
            "delta_mos_vs_gt": round(r["sota_mos"] - gt["sota_mos"], 4)
            if r.get("sota_mos") is not None and gt and gt.get("sota_mos") is not None else None,
            "frame_rate_hz": gmeta.get("frame_rate_hz"),
            "num_codebooks": gmeta.get("num_codebooks"),
            "bitrate_kbps": gmeta.get("bitrate_kbps"),
            "sample_rate": gmeta.get("sample_rate"),
            "median_snr_db": stats.get("median_snr_db"),
        })
    return sorted(out, key=lambda x: (x["task"], x["lang"], x["model"]))


def _read_json(path: str) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def collect_gen_metrics(snapshot_path: str = SNAPSHOT_PATH,
                        families_path: str = os.path.join(CACHE, "families.json")) -> dict[str, dict[str, Any]]:
    """Per-system generation metrics to set against teacher-forced likelihood (vs_gen view)."""
    out: dict[str, dict[str, Any]] = {}
    if os.path.isfile(snapshot_path):
        for r in load_snapshot(snapshot_path):
            if r.get("set") != "en" or not r.get("wer"):
                continue
            key = {"clean": "clean_en_wer", "in-the-wild": "itw_en_wer"}.get(r.get("task"))
            if key:
                out.setdefault(r["model"], {})[key] = r["wer"][2]
    if os.path.isfile(families_path):
        try:
            fam = json.loads(Path(families_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            fam = {}
        for f in fam.get("families") or []:
            if f.get("key") != "homograph":
                continue
            for c in f.get("cells") or []:
                if c.get("lang") == "en" and c.get("metric") in ("pair", "item") and c.get("value") is not None:
                    out.setdefault(c["system"], {})[f"homograph_{c['metric']}_en"] = c["value"]
        for f in fam.get("families") or []:
            if f.get("key") not in GEN_FAMILIES:
                continue
            sets = {m["key"]: m["set"] for m in f.get("metrics") or []}
            for c in f.get("cells") or []:
                if c.get("lang") != "en" or c.get("value") is None or c.get("metric") not in sets:
                    continue
                key = sets[c["metric"]].removesuffix("_clean") + "_en"
                out.setdefault(c["system"], {})[key] = c["value"]
    return out


def public_model_id(model_id: str | None) -> str | None:
    """HF ids stay; a local checkpoint path keeps only its last two components (no host paths)."""
    if not model_id or not os.path.isabs(model_id):
        return model_id
    return "/".join(Path(model_id).parts[-2:])


def build_payload(results_root: str = RESULTS_ROOT, snapshot_path: str = SNAPSHOT_PATH) -> dict[str, Any]:
    found = discover_likelihood_dirs(results_root)
    # Group by dataset key (e.g. "in-the-wild_en" or sub dir suffix)
    datasets: dict[str, dict[str, Any]] = {}
    for sys_name, sub, ldir in found:
        meta_path = os.path.join(ldir, "likelihood_meta.json")
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if os.path.isfile(meta_path) else {}
        nll_rows = _read_jsonl(os.path.join(ldir, "likelihood_nll.jsonl"))
        pair_rows = _read_jsonl(os.path.join(ldir, "likelihood_pairs.jsonl"))
        ds_key = sub[len("likelihood_"):] if sub.startswith("likelihood_") else (
            f"{meta.get('task', 'eval')}_{meta.get('lang', 'en')}"
        )
        ds = datasets.setdefault(ds_key, {
            "id": ds_key,
            "task": meta.get("task") or ds_key,
            "lang": meta.get("lang") or "en",
            "systems": [],
        })
        p_info = PARAMS.get(sys_name)
        entry: dict[str, Any] = {
            "system": sys_name,
            "backend": meta.get("backend"),
            "model_id": public_model_id(meta.get("model_id")),
            "codec": meta.get("codec"),
            "frame_rate_hz": meta.get("frame_rate_hz"),
            "num_codebooks": meta.get("num_codebooks"),
            "speaker_mode": meta.get("speaker_mode"),
            "non_streaming": meta.get("non_streaming"),
            "params_b": meta.get("params_b") or (p_info[0] if p_info else None),
        }
        if nll_rows:
            entry["nll"] = aggregate_nll(nll_rows, meta)
        if pair_rows:
            entry["pairs"] = aggregate_pairs(pair_rows)
        ds["systems"].append(entry)

    # Group by family/codec so same-codec pairs sit adjacent (Zonos3 first, then Qwen3, etc.)
    for ds in datasets.values():
        ds["systems"].sort(key=lambda s: (0 if s["system"].startswith("zonos3") else 1, s.get("params_b") or 999.0, s["system"]))

    codec_floors = collect_codec_floors(snapshot_path)
    gen = collect_gen_metrics(snapshot_path)
    for ds in datasets.values():
        for s in ds["systems"]:
            if s["system"] in gen:
                s["gen_metrics"] = gen[s["system"]]
    return {
        "generated": datetime.date.today().isoformat(),
        "datasets": datasets,
        "codec_floors": codec_floors,
        "notes": {
            "cb0": "Semantic codebook 0 NLL (nats/frame) predicted by the main AR talker backbone.",
            "acoustic": "Mean acoustic residual NLL across codebooks 1..K-1 (nats/frame/cb) predicted by the depth code predictor.",
            "minimal_pairs": "Teacher-forced delta_NLL = NLL(foil) - NLL(correct); >0 means the model assigns higher probability to the ground-truth item without generation or ASR.",
            "minimal_pairs_sum_span": "acc_*_sum / mean_delta_*_sum: margin = summed NLL over the whole utterance (nats, EOS excluded) instead of the per-frame mean. acc_*_span / mean_delta_*_span: summed NLL over the target word's audio frames only (audio pairs with Kokoro word timestamps, e.g. lik_probes_en). acc_*_win / mean_delta_*_win: summed NLL over the same number of frames on both renderings from the target's start, as many as the longer target holds, so readings of different length are not ranked by length.",
            "vs_gen": "Teacher-forced likelihood set against the same system's generation scores (WER, homograph pair accuracy, the irregular-word, pseudoword, phone-sequence, repetition, length-sweep, punctuation-prosody and style/channel families): a model that ranks the right reading but fails to produce it has a decoding gap, not a knowledge gap.",
            "codec_floors": "Encode -> decode round-trip of real ground-truth recordings through the audio codec alone (no TTS LM), scored by the pinned ZTTS3-Eval scorers.",
        },
    }


def main() -> int:
    os.makedirs(CACHE, exist_ok=True)
    payload = build_payload()
    write_json_atomic(OUT_JSON, payload, indent=2, allow_nan=False)
    n_sys = sum(len(d["systems"]) for d in payload["datasets"].values())
    print(
        f"[build_likelihood] wrote {OUT_JSON}: {len(payload['datasets'])} dataset(s), "
        f"{n_sys} system-dataset entries, {len(payload['codec_floors'])} codec floor rows"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
