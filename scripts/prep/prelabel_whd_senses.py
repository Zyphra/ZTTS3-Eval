#!/usr/bin/env python3
"""§D.5 text pre-labeler: assign a WHD sense to each sentence, and validate it.

5.5's readability has two steps. This is step 1: a text-input LLM labels which
sense of a homograph a sentence uses, and must agree with WHD's own human sense
labels at **>= 0.975** (2.5th bootstrap percentile; 0.98 before 2026-10-29, lowered by the
benchmark owner) before it may label anything else. Step 2 (the forced
choice on human audio) may not be read until this passes.

Three properties the protocol requires, implemented rather than asserted:

**Validation is on held-out-from-nothing ground truth.** WHD ships a human
`wordid` per sentence, so accuracy here is measured against human labels on the
identical task the labeler will later perform on LibriTTS text. No audio is
involved at any point -- §D.5 admits text labels only.

**The prompt is frozen and pinned.** Model, date, prompt version and
temperature 0 are recorded in the output; a later edit to the prompt is a new
version and re-baselines every gate reading the labels (§D.5).

**Labels are produced before any SUT audio exists.** This runs in Phase 2 on
vendored human corpora only.

The sense inventory comes from `wordids.tsv` (label + IPA per sense), so the
model chooses among the same senses the gold uses -- never free text.

The labeler is a local, pinned Qwen3-8B served by vLLM (utils/llm_client.py).

CLI:
    python scripts/prep/prelabel_whd_senses.py --validate --json OUT.json   # step 1; exits 1 under the bar
    python scripts/prep/prelabel_whd_senses.py --label IN.jsonl --out OUT.jsonl
"""
import argparse
import collections
import csv
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
WHD = REPO / "vendor" / "whd" / "data"
PROMPT_VERSION = "whd-sense-v1"
BAR = 0.975
BATCH = 20


def sense_inventory() -> dict[str, list[dict]]:
    inv: dict[str, list[dict]] = collections.defaultdict(list)
    with open(WHD / "wordids.tsv", encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t", quotechar='"'):
            inv[x["homograph"]].append({"wordid": x["wordid"], "label": x["label"],
                                        "ipa": x["pronunciation"]})
    return inv


def whd_sentences(split: str) -> list[dict]:
    out = []
    for tsv in sorted((WHD / split).glob("*.tsv")):
        with open(tsv, encoding="utf-8") as f:
            for x in csv.DictReader(f, delimiter="\t", quotechar='"'):
                out.append({"homograph": x["homograph"], "wordid": x["wordid"],
                            "sentence": x["sentence"],
                            "start": int(x["start"]), "end": int(x["end"])})
    return out


def build_prompt(items: list[dict], inv: dict) -> str:
    """One call per batch; the model picks a sense id, never free text."""
    lines = ["For each numbered sentence, choose which sense of the marked word "
             "is being used. Answer with the sense id exactly as given.", ""]
    for i, it in enumerate(items, 1):
        senses = inv[it["homograph"]]
        opts = "; ".join(f"{s['wordid']} = {s['label']} (/{s['ipa']}/)" for s in senses)
        marked = (it["sentence"][:it["start"]] + "<<" +
                  it["sentence"][it["start"]:it["end"]] + ">>" +
                  it["sentence"][it["end"]:])
        lines.append(f"{i}. word: {it['homograph']}")
        lines.append(f"   sentence: {marked}")
        lines.append(f"   senses: {opts}")
    lines += ["", "Reply with one line per item, formatted exactly:",
              "<number>: <sense id>", "No other text."]
    return "\n".join(lines)


def parse_reply(text: str, items: list[dict], inv: dict) -> list[str | None]:
    got: dict[int, str] = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s*[:.)]\s*(\S+)", line.strip())
        if m:
            got[int(m.group(1))] = m.group(2).strip().strip(".,;")
    out = []
    for i, it in enumerate(items, 1):
        v = got.get(i)
        valid = {s["wordid"] for s in inv[it["homograph"]]}
        out.append(v if v in valid else None)
    return out


def run_batches(items: list[dict], inv: dict, model: str, kernel, batch: int = BATCH) -> list[str | None]:
    """Batched, order-preserving; a malformed or out-of-inventory reply -> None."""
    preds: list[str | None] = []
    handles = []
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        handles.append((chunk, kernel(build_prompt(chunk, inv), model)))
    for chunk, h in handles:
        try:
            preds.extend(parse_reply(h.wait(), chunk, inv))
        except Exception:
            preds.extend([None] * len(chunk))
    return preds


MODEL_REV = {"Qwen/Qwen3-8B": "b968826", "Qwen/Qwen3-32B": "9216db5", "Qwen/Qwen3.8-27B": "1d4bf0f"}


def bootstrap_ci(hits: list[int], n: int = 2000, seed: int = 20261026) -> tuple[float, float]:
    import numpy as np
    h = np.asarray(hits, dtype=float)
    rng = np.random.default_rng(seed)
    reps = [h[rng.integers(0, len(h), len(h))].mean() for _ in range(n)]
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def main() -> int:
    import datetime
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true",
                    help="label the whole --split and compare with WHD's human senses")
    ap.add_argument("--label", default=None, help="IN.jsonl: rows with homograph, sentence, start, end")
    ap.add_argument("--out", default=None, help="OUT.jsonl for --label")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--thinking", action="store_true",
                    help="reasoning on (template-default effort, xhigh), 5 sentences per prompt, 6000-token replies; "
                         "an unparsed reply is asked once more on its own")
    args = ap.parse_args()

    from utils.llm_client import DEFAULT_BASE_URL, LocalLLM
    llm = LocalLLM(args.base_url or DEFAULT_BASE_URL, args.model, max_workers=64 if args.thinking else 32,
                   thinking=args.thinking, max_tokens=6000 if args.thinking else 400)
    kernel = lambda p, m: llm.submit(p)  # noqa: E731
    batch = 5 if args.thinking else BATCH
    inv = sense_inventory()
    model_id = f"{args.model}@{MODEL_REV.get(args.model, 'unpinned')}"
    print(f"WHD sense inventory: {len(inv)} homographs, "
          f"{sum(len(v) for v in inv.values())} senses")
    print(f"prompt {PROMPT_VERSION}, model {model_id}, temperature 0\n")
    meta = {"model": model_id, "prompt_version": PROMPT_VERSION,
            "date": datetime.date.today().isoformat(), "temperature": 0, "seed": 0,
            "frozen_before_sut_audio": True, "thinking": args.thinking,
            "reasoning_effort": "xhigh (chat-template default)" if args.thinking else None}
    rc = 0
    if args.validate:
        items = whd_sentences(args.split)
        if args.limit:
            items = items[:args.limit]
        preds = run_batches(items, inv, args.model, kernel, batch)
        unparsed_first = sum(p is None for p in preds)
        if args.thinking:                       # same policy as scripts/analysis/labeler_gold.py
            redo = [(i, kernel(build_prompt([items[i]], inv), args.model)) for i, p in enumerate(preds) if p is None]
            for i, h in redo:
                try:
                    preds[i] = parse_reply(h.wait(), [items[i]], inv)[0]
                except Exception:
                    pass
        hits = [int(p == it["wordid"]) for p, it in zip(preds, items)]
        acc = sum(hits) / len(hits)
        lo, hi = bootstrap_ci(hits)
        val = {"split": args.split, "n": len(items), "accuracy": round(acc, 4),
               "ci": [round(lo, 4), round(hi, 4)], "bar": BAR, "passes": lo >= BAR,
               "errors": len(hits) - sum(hits), "unparsed_first_pass": unparsed_first,
               "unparsed": sum(p is None for p in preds)}
        print(json.dumps(val))
        meta["validation"] = val
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        rc = 0 if val["passes"] else 1
    if args.label:
        if not args.out:
            ap.error("--label needs --out")
        rows = [json.loads(l) for l in open(args.label, encoding="utf-8")]
        items = [{"homograph": r["homograph"], "sentence": r["sentence"],
                  "start": r["start"], "end": r["end"]} for r in rows]
        preds = run_batches(items, inv, args.model, kernel, batch)
        with open(args.out, "w", encoding="utf-8") as f:
            for r, p in zip(rows, preds):
                f.write(json.dumps({**r, "sense": p}, ensure_ascii=False) + "\n")
        meta["labeled"] = {"n": len(rows), "unparsed": sum(p is None for p in preds)}
        Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"labeled {len(rows)} rows -> {args.out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
