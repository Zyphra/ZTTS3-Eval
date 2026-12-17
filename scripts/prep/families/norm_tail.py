"""Text family `norm_tail`: the long tail of `norm_hard` at curve size.

The `norm_hard_clean` classes that every Zonos3 final-run checkpoint (6.6k-118.8k steps) misreads
-- Latin, reference, organisation and address abbreviations, Dr./St. by context, weekday and
month abbreviations, weekday ranges, ISO and US numeric dates, comparison / math / tilde / hash
symbols, dash ranges, version and status codes -- hold 1-3 items each there. Here each holds
>= 35 authored sentences (`NORM_TAIL_ITEMS`, schema of `assets/norm/hard_items_en.jsonl`:
{id, category, text, nsw: [{written, class}], accepted, rejected}), one graded token per
sentence (two for `abbrev_title_vs_street`), interleaved by category in the file so any prefix
keeps the mix. `category` is the curve class, the token `class` (`<category>:<subclass>`) the
grader's unit class. Every item is checked against utils/norm_eval by tests/test_norm_tail.py:
each accepted reading grades all-correct with zero edits, each rejected reading leaves a graded
region not correct, and every grader region is an annotated token.
"""
import collections
import json
import os

NORM_TAIL_ITEMS = "assets/norm/tail_items_en.jsonl"
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def norm_tail_items():
    with open(os.path.join(_REPO, NORM_TAIL_ITEMS), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


FAMILY_N = {"norm_tail": len(norm_tail_items())}


def texts_norm_tail(lang, n, seed, pool):
    """The first `n` authored `NORM_TAIL_ITEMS` sentences (file order), each with a seeded voice prompt."""
    from scripts.prep.build_eval_sets import pick_prompts_cycled, rng_for, sha256_file
    if lang != "en":
        raise SystemExit(f"[build] norm_tail: English only, got {lang!r}")
    cases = norm_tail_items()
    if not 0 < n <= len(cases):
        raise SystemExit(f"[build] norm_tail: {len(cases)} items in {NORM_TAIL_ITEMS}, need {n}")
    prompts = pick_prompts_cycled(pool, n, rng_for("norm_tail", lang, seed, "prompts"))
    items = []
    for i, (case, p) in enumerate(zip(cases[:n], prompts), 1):
        uttid = f"normtail_{lang}_{i:04d}"
        for tok in case["nsw"]:
            if case["text"].count(tok["written"]) != 1:
                raise SystemExit(f"[build] norm_tail {uttid}: {tok['written']!r} must occur once "
                                 f"in {case['text']!r}")
        items.append({"uttid": uttid, "text": case["text"],
                      "nsw": [{"written": t["written"], "class": t["class"]} for t in case["nsw"]],
                      "gold_spoken": case["accepted"][0],
                      "accepted_spoken": list(case["accepted"]),
                      "rejected_spoken": list(case["rejected"]),
                      "semiotic_class": case["category"],
                      "subclass": [t["class"] for t in case["nsw"]],
                      "source_id": case["id"],
                      **{k: p[k] for k in ("source_uttid", "prompt_text", "clean_source_wav")}})
    path = os.path.join(_REPO, NORM_TAIL_ITEMS)
    src = {"kind": "authored_norm_items", "file": NORM_TAIL_ITEMS, "sha256": sha256_file(path),
           "categories": dict(collections.Counter(c["category"] for c in cases[:n])),
           "subclasses": dict(collections.Counter(t["class"] for c in cases[:n] for t in c["nsw"])),
           "gold": "authored: `accepted_spoken` are every correct reading of the whole sentence, "
                   "`rejected_spoken` plausible misreadings; each checked against utils/norm_eval "
                   "(tests/test_norm_tail.py)",
           "seed": int(seed),
           "selection": "first n items in file order (interleaved by category)"}
    return items, src
