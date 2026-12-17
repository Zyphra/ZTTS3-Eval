#!/usr/bin/env python3
"""Build the FLEURS-Multilingual-102 page payload: each system's run beside OmniVoice's published numbers.

Reads, under --media-root, every `results/<system>/fleurs_multilingual_102/` report the
FLEURS-102 adapter writes (summary.json, per_language.csv) and, when the system also ran
the FLEURS-R arm, its paired comparison (`fleurs_r_matched/summary.json`,
`fleurs102_comparison/{summary.json,per_language.csv}`); and the OmniVoice paper's Table 4
averages and Table 10 per-language CERs (`assets/fleurs102_omnivoice_paper.json`).
Nothing is recomputed: the reports' values are carried as written.

Writes `explorer/snapshot/fleurs102.json` (no host paths).

    python scripts/results_doc/build_fleurs102.py --media-root <checkout holding results/>
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os
import sys
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.atomic import write_json_atomic  # noqa: E402

PAPER = os.path.join(REPO, "assets", "fleurs102_omnivoice_paper.json")
OUT = os.path.join(REPO, "explorer", "snapshot", "fleurs102.json")
SET = "fleurs_multilingual_102"      # the published pairs, original prompts
RESTORED = "fleurs_r_matched"        # the same pairs, FLEURS-R prompts
COMPARISON = "fleurs102_comparison"  # FLEURS-R minus original on identical pairs


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _r(x):
    return round(float(x), 4)


def _arm(m):
    """A report's averages (means over languages, as the paper's)."""
    return {"cer": _r(m["cer_pct"]), "sim_o": _r(m["sim_o"]), "sim_fixed_original": _r(m["sim_fixed_original"]),
            "langs_cer_le5": m["langs_cer_le5"], "langs_cer_le10": m["langs_cer_le10"]}


def restored_entry(sysdir):
    """The system's FLEURS-R arm and its paired comparison, or None when it has none."""
    cmp_dir = os.path.join(sysdir, COMPARISON)
    if not os.path.isfile(os.path.join(cmp_dir, "summary.json")):
        return None
    c = _json(os.path.join(cmp_dir, "summary.json"))
    fr = _json(os.path.join(sysdir, RESTORED, "summary.json"))["inputs"]["fleurs_r"]
    cov = c["coverage"]
    scopes = {}
    for key, s in c["scopes"].items():
        scopes[key] = {"n_items": s["n_items"], "n_languages": s["n_languages"],
                       "original": _arm(s["original"]), "restored": _arm(s["restored"])}
    langs = {}
    for r in _csv(os.path.join(cmp_dir, "per_language.csv")):
        langs[r["language_id"]] = {
            "prompts": int(r["prompts_matched"]), "items": int(r["items"]), "complete": r["complete"] == "True",
            # partial languages: the original audio re-decoded in the FLEURS-R run's ASR batches
            "original_redecoded": r["original_cer_source"] != "cer.log",
            "cer_original": _r(r["cer_original"]), "cer_restored": _r(r["cer_restored"]),
            "sim_o_original": _r(r["sim_o_original"]), "sim_o_restored": _r(r["sim_o_restored"]),
            "sim_fixed_restored": _r(r["sim_fixed_original_restored"]),
        }
    return {
        "dataset": f"{fr['dataset']}@{fr['revision']}",
        "coverage": {k: cov[k] for k in ("release_prompts", "matched_prompts", "paired_items", "paired_languages",
                                         "complete_languages", "complete_items", "excluded_items",
                                         "languages_without_prompts", "prompt_sample_rates")},
        "scopes": scopes,
        "langs": langs,
    }


def system_entry(sysdir, paper_ids):
    """`(entry, None)` for one system's run, or `(None, reason)` when it is not shown."""
    s = _json(os.path.join(sysdir, SET, "summary.json"))
    if s["smoke"]:
        return None, "smoke run"
    langs = {r["language_id"]: {"cer": _r(r["cer_pct"]), "sim_o": _r(r["sim_o"]), "hit_max_tokens": int(r["hit_max_tokens"])}
             for r in _csv(os.path.join(sysdir, SET, "per_language.csv"))}
    if set(langs) != paper_ids:
        sys.exit(f"[build_fleurs102] {sysdir}: languages differ from the paper's Table 10: "
                 f"{sorted(set(langs) ^ paper_ids)}")
    m, g, sc = s["metrics"], s["generation"], s["scorers"]
    return {
        "system": s["system"],
        "protocol": {
            "generator": s["generator"], "prompt_mode": s["prompt_mode"], "seed": g["seed"],
            "max_tokens": g["max_tokens"], "hit_max_tokens": g["hit_max_tokens"], "asr_model": sc["asr_model_card"],
            "asr_batch_size": sc["asr_batch_size"], "sim_scorer": sc["sim"], "scorer_commit": sc["omnivoice_commit"],
            "dataset": f"{s['inputs']['tts_eval_datasets']['repo']}@{s['inputs']['tts_eval_datasets']['revision']}",
        },
        "summary": {"n_items": m["n_items"], "n_languages": m["n_languages"], "cer": _r(m["cer_pct"]),
                    "sim_o": _r(m["sim_o"]), "langs_cer_le5": m["langs_cer_le5"],
                    "langs_cer_le10": m["langs_cer_le10"]},
        "langs": langs,
        "restored": restored_entry(sysdir),
    }, None


def build(media_root):
    paper = _json(PAPER)
    paper_ids = set(paper["cer"])
    systems, not_shown = [], []
    for summ in sorted(glob.glob(os.path.join(media_root, "results", "*", SET, "summary.json"))):
        sysdir = os.path.dirname(os.path.dirname(summ))
        entry, reason = system_entry(sysdir, paper_ids)
        if entry:
            systems.append(entry)
        else:
            not_shown.append({"system": os.path.basename(sysdir), "reason": reason})
    # the systems under test first, OmniVoice's own run (the paper's check) last
    systems.sort(key=lambda e: (e["protocol"]["generator"] == "omnivoice", e["system"]))
    return {
        "generated": datetime.date.today().isoformat(),
        "paper": {"source": paper["source"], "averages": paper["averages"]},
        "languages": [{"id": k, "name": v["name"], "gt_cer": v["ground_truth"], "omnivoice_cer": v["omnivoice"]}
                      for k, v in sorted(paper["cer"].items())],
        "systems": systems,
        "not_shown": not_shown,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--media-root", default=REPO, help="checkout whose results/ holds the FLEURS-102 reports")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    payload = build(os.path.abspath(args.media_root))
    write_json_atomic(args.out, payload, indent=1)
    print(f"[build_fleurs102] wrote {args.out}: {len(payload['systems'])} system(s)"
          + "".join(f"\n  not shown: {n['system']} ({n['reason']})" for n in payload["not_shown"]))


if __name__ == "__main__":
    main()
