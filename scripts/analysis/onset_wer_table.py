"""Pooled 9-language onset-drop and WER table for streaming TTS runs.

`onset drop` is the failure mode where the model omits the first word(s) of an
utterance: the hypothesis is the reference with a prefix missing. It is scored
here as a prefix-shift match rather than through WER, because one dropped word
in a 20-word utterance moves WER by ~5 points -- inside the run-to-run noise --
while the drop rate moves by a whole percentage point.

Two things about this metric are load-bearing, both learned the hard way:

* Score every language, not just English. Per-language n is ~1035 clips, so
  English alone resolves onset to about +-1.0pp, which is wider than the gap
  between any two of the runs compared here. Pooling nine languages gives
  n~9300 and +-0.4pp. English-only scoring gave the wrong verdict on five of
  six consecutive comparisons during the investigation this script comes from.
* CJK needs a wider k window. `prepare` character-tokenizes the CHAR_LANGS
  (zh/ja/ko/th) because those scripts have no inter-word spaces, so one dropped
  *word* is several dropped tokens. Latin languages use k <= 3, CJK k <= 8.

WER here is corpus-micro (total edits / total reference tokens) per language,
then unweighted-averaged across languages. That is deliberately not what
`utils/average_wer.py` computes (a per-utterance mean); the two differ by
several points on the same files, so do not mix them in one table.

Usage:
    python scripts/analysis/onset_wer_table.py --runs s1dac_stream_20k_v23,s1dac_stream_20k_v24
    python scripts/analysis/onset_wer_table.py --runs <run> --json results/<run>/onset_wer.json
"""

import argparse
import json
import math
import os
import sys

from utils.text_norm import CHAR_LANGS, base_lang, prepare  # noqa: E402

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

#: The nine languages the streaming runs were evaluated on.
LANGS = ("en", "zh", "de", "es", "fr", "it", "ja", "ko", "ru")

#: Eval set leaf under each run directory.
SET_DIR = "in-the-wild"

#: Max prefix length, in tokens, considered a dropped onset. CJK is
#: character-tokenized, so a dropped word spans several tokens.
KMAX_WORD = 3
KMAX_CHAR = 8

#: .wer.raw is tab-separated: path, wer, reference, hypothesis, ins, del, sub.
REF_FIELD = 2
HYP_FIELD = 3


def raw_path(run, lang):
    return os.path.join(REPO, "results", run, SET_DIR, lang, "wav_res_ref_text.wer.raw")


def read_pairs(run, lang):
    """[(reference, hypothesis)] for one run/language, or None if not scored."""
    path = raw_path(run, lang)
    if not os.path.exists(path):
        return None
    pairs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                continue
            pairs.append((fields[REF_FIELD], fields[HYP_FIELD]))
    return pairs


def edit_distance(ref, hyp):
    """Levenshtein distance between two token lists (two-row DP)."""
    if not ref:
        return len(hyp)
    previous = list(range(len(ref) + 1))
    for j, h in enumerate(hyp, start=1):
        current = [j]
        for i, r in enumerate(ref, start=1):
            current.append(
                previous[i - 1] if r == h
                else 1 + min(previous[i], previous[i - 1], current[i - 1])
            )
        previous = current
    return previous[-1]


def dropped_onset(ref_tokens, hyp_tokens, kmax):
    """True when the hypothesis is the reference missing a 1..kmax token prefix.

    The tail comparison is truncated to the reference length so a hypothesis
    that also runs long at the end still registers as an onset drop.
    """
    for k in range(1, kmax + 1):
        if len(ref_tokens) <= k:
            break
        if hyp_tokens[: len(ref_tokens) - k] == ref_tokens[k:]:
            return True
    return False


def score_run(run, langs):
    """{"drops", "clips", "onset", "wer": {lang: wer}, "meanWER", "langs"}."""
    drops = clips = 0
    wer = {}
    for lang in langs:
        pairs = read_pairs(run, lang)
        if pairs is None:
            continue
        base = base_lang(lang)
        kmax = KMAX_CHAR if base in CHAR_LANGS else KMAX_WORD
        edits = ref_tokens_total = 0
        for reference, hypothesis in pairs:
            ref_tokens = prepare(reference, base).split()
            hyp_tokens = prepare(hypothesis, base).split()
            edits += edit_distance(ref_tokens, hyp_tokens)
            ref_tokens_total += len(ref_tokens)
            clips += 1
            if dropped_onset(ref_tokens, hyp_tokens, kmax):
                drops += 1
        if ref_tokens_total:
            wer[lang] = 100.0 * edits / ref_tokens_total
    return {
        "drops": drops,
        "clips": clips,
        "onset": (100.0 * drops / clips) if clips else float("nan"),
        "wer": wer,
        "meanWER": (sum(wer.values()) / len(wer)) if wer else float("nan"),
        "langs": sorted(wer),
    }


def ci95(drops, clips):
    """Normal-approximation 95% CI on a proportion, in percentage points."""
    if not clips:
        return (float("nan"), float("nan"))
    p = drops / clips
    half = 1.96 * math.sqrt(p * (1.0 - p) / clips)
    return (100.0 * (p - half), 100.0 * (p + half))


def two_proportion_z(drops1, clips1, drops2, clips2):
    """(z, two-sided p) for H0: the two onset rates are equal."""
    if not clips1 or not clips2:
        return (float("nan"), float("nan"))
    p1, p2 = drops1 / clips1, drops2 / clips2
    pooled = (drops1 + drops2) / (clips1 + clips2)
    denominator = math.sqrt(pooled * (1.0 - pooled) * (1.0 / clips1 + 1.0 / clips2))
    if denominator == 0.0:
        return (float("nan"), float("nan"))
    z = (p2 - p1) / denominator
    return (z, math.erfc(abs(z) / math.sqrt(2.0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", required=True,
                        help="comma-separated run directory names under results/")
    parser.add_argument("--langs", default=",".join(LANGS),
                        help="comma-separated languages (default: the nine scored)")
    parser.add_argument("--json", dest="json_path",
                        help="write the scores for the single given run to this path")
    args = parser.parse_args()

    runs = [r for r in args.runs.split(",") if r]
    langs = [l for l in args.langs.split(",") if l]
    scores = {run: score_run(run, langs) for run in runs}

    width = max(len(r) for r in runs)
    print(f"{'run':<{width}}  {'onset':>7}  {'95% CI':>16}  {'n':>6}  {'meanWER':>8}")
    for run, s in scores.items():
        low, high = ci95(s["drops"], s["clips"])
        print(f"{run:<{width}}  {s['onset']:6.2f}%  "
              f"[{low:5.2f}, {high:5.2f}]  {s['clips']:6d}  {s['meanWER']:8.2f}")

    print()
    print(f"{'run':<{width}}  " + "  ".join(f"{l:>6}" for l in langs))
    for run, s in scores.items():
        cells = "  ".join(
            f"{s['wer'][l]:6.2f}" if l in s["wer"] else f"{'-':>6}" for l in langs
        )
        print(f"{run:<{width}}  {cells}")

    if len(runs) > 1:
        print()
        print("onset, two-proportion z-test")
        for i, a in enumerate(runs):
            for b in runs[i + 1:]:
                sa, sb = scores[a], scores[b]
                z, p = two_proportion_z(sa["drops"], sa["clips"],
                                        sb["drops"], sb["clips"])
                verdict = "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"
                print(f"  {a} -> {b}: {sb['onset'] - sa['onset']:+.2f}pp  "
                      f"z = {z:+.2f}  {verdict}")

    if args.json_path:
        if len(runs) != 1:
            parser.error("--json takes a single run")
        with open(args.json_path, "w", encoding="utf-8") as fh:
            json.dump(scores[runs[0]], fh, indent=2, sort_keys=True)
            fh.write("\n")


if __name__ == "__main__":
    main()
