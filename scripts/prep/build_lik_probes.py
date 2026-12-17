#!/usr/bin/env python3
"""Build the sample-free teacher-forced likelihood probe set `data/lik_probes/en/`.

Each pair is one written sentence (the text the TTS model reads, e.g. "The router logged 9,799,683
connection attempts overnight.") with two Kokoro-82M renderings in the same voice: the correct reading
and a foil reading that differs only at the target words. `scripts/score/score_likelihood.py --mode
minimal_pairs --pairs-jsonl data/lik_probes/en/pairs.jsonl` scores NLL(audio | text) of both under the
model, so a positive margin means the model assigns more probability to the correct reading. No sampling,
no ASR.

Suites (sources are the English reading sets; `uid` is the source item):
  magnitude  data/nsw_hard_clean cardinal + money items with a 7-10 digit integer part. Correct: the gold
             reading. Foil: the observed Zonos3-final error, the two leading digit groups read as one
             thousands number with the second group's scale word, 9,799,683 -> "nine thousand seven
             hundred ninety-nine thousand six hundred eighty-three".
  unit       data/nsw_hard_clean measure items. Correct: the gold reading with the full unit word.
             Foil: the unit spelled as letters ("thirty-one point seven K G"). Degree units (°C/°F) and
             mph (where "M P H" is an accepted reading) are left out.
  norm       data/norm_hard_clean, --norm-per-class items per semiotic class. Correct: accepted_spoken[0].
             Foil: each rejected_spoken reading (one pair per rejected reading).
  homograph  data/homograph_clean/en, one item per homograph word (gold reading alternating between the
             two readings). Correct: the item's WHD pronunciation of the target word; foil: the other
             reading's pronunciation. Both forced with Kokoro's phoneme override `[word](/phonemes/)`.
  irregular  data/irregular_clean/en, --n-irregular items proportional by category (largest remainder).
             canonical_ipa vs foil_ipa, both forced with the phoneme override; both get primary stress on
             the syllable misaki's own reading of the word stresses (the bank's IPA is unstressed).

Voices alternate per pair within each suite over --voices (American English, lang_code "a"). Each pair's
`ref_audio` is a Kokoro clip of the same voice reading a neutral, unrelated passage (Harvard sentences,
--refs-per-voice per voice, picked by hash of the pair id).

Spans: Kokoro's duration predictor gives each word token a start/end time (`KPipeline.join_timestamps`).
The target region of a pair is the run of tokens whose phonemes differ between the correct and foil
renderings (longest common token prefix and suffix removed); `correct_span_s` / `foil_span_s` are
[first differing token start, last differing token end] in seconds of each wav. When one side has no
differing token (a pure deletion, e.g. "five to ten" -> "five ten"), both regions are widened by one token on
each side (`span_widened`). The scorer maps the spans to
the backend's audio frames (floor(start*rate), ceil(end*rate); 15 Hz for the opus-dual codec). The NLL
backends return per-frame NLL already aligned to audio frames (the codebook delay is undone: cb k of
frame t is read at sequence row t+k), so the same frame range is used for every codebook.

Quality gates (a pair is dropped and counted in provenance.json `dropped` when one fails):
  same_phonemes     the two renderings have identical phonemes;
  override          the target token did not receive the forced phonemes;
  no_span           the differing region lacks timestamps;
  multi_chunk       Kokoro split the sentence into several chunks;
  context_drift     the audio outside the span differs in duration by more than --max-context-drift s.

Deterministic: item selection is seeded by --seed, every clip is synthesized after
torch.manual_seed(hash(seed, pair id)) (correct and foil of one pair share the seed), CPU, fixed threads.
The output dir must not exist; it is built in <out>.partial and renamed. Run with the Kokoro venv on a
CPU node (no GPU needed; ~1,200 clips, about 20 min at 16 threads):

    HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python scripts/prep/build_lik_probes.py \\
        --out data/lik_probes/en --seed 20261207 --threads 16
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.atomic import write_json_atomic, write_text_atomic  # noqa: E402
from utils.kokoro_pairs import (KOKORO_REPO, REF_TEXTS, SR, VOICES, Synth, hash_int,  # noqa: E402
                                pair_row, render_pair, render_refs, stressed_nucleus)

SUITES = ("magnitude", "unit", "norm", "homograph", "irregular")

# ----------------------------------------------------------------------------- number words
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_SCALES = ("", "thousand", "million", "billion", "trillion")


def _under_1000(n: int) -> list[str]:
    out = []
    if n >= 100:
        out += [_ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        out.append(_TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else ""))
    elif n:
        out.append(_ONES[n])
    return out


def _groups(n: int) -> list[int]:
    g = []
    while n:
        g.append(n % 1000)
        n //= 1000
    return g[::-1] or [0]


def cardinal(n: int) -> str:
    """American cardinal in the gold style of the nsw sets: no "and", hyphenated tens."""
    if n == 0:
        return "zero"
    g = _groups(n)
    words = []
    for i, v in enumerate(g):
        if v:
            words += _under_1000(v)
            scale = _SCALES[len(g) - 1 - i]
            if scale:
                words.append(scale)
    return " ".join(words)


def magnitude_foil(n: int) -> str:
    """The leading two digit groups read as one thousands number, then the second group's scale word and the
    rest as usual: 9,799,683 -> "nine thousand seven hundred ninety-nine thousand six hundred eighty-three"."""
    g = _groups(n)
    assert len(g) >= 3, n
    lead = g[0] * 1000 + g[1]
    words = [cardinal(lead), _SCALES[len(g) - 2]]
    for i, v in enumerate(g[2:], start=2):
        if v:
            words += _under_1000(v)
            scale = _SCALES[len(g) - 1 - i]
            if scale:
                words.append(scale)
    return " ".join(words)


# ----------------------------------------------------------------------------- units
UNIT_WORDS = {
    "kg": r"kilograms?", "g": r"grams?", "mg": r"milligrams?", "l": r"liters?", "ml": r"milliliters?",
    "km": r"kilometers?", "m": r"meters?", "cm": r"centimeters?", "mm": r"millimeters?",
    "ft": r"(?:feet|foot)", "in": r"inch(?:es)?", "mi": r"miles?", "km/h": r"kilometers? per hour",
    "oz": r"ounces?", "lb": r"pounds?",
}


def unit_letters(unit: str) -> str:
    return " ".join(c.upper() for c in unit if c.isalpha())


# ----------------------------------------------------------------------------- plan
def _items(set_dir: str) -> list[dict]:
    return json.loads((REPO / "data" / set_dir / "provenance.json").read_text(encoding="utf-8"))["items"]


def _largest_remainder(counts: dict[str, int], n: int) -> dict[str, int]:
    tot = sum(counts.values())
    quota = {k: n * v / tot for k, v in counts.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def plan_magnitude(skipped: Counter) -> list[dict]:
    out = []
    for it in _items("nsw_hard_clean/en"):
        if it["category"] not in ("cardinal", "money"):
            continue
        digits = re.sub(r"\D", "", it["written"].split(".")[0])
        if not 7 <= len(digits) <= 10:
            continue
        n = int(digits)
        good, bad = cardinal(n), magnitude_foil(n)
        gold = it["gold_spoken"]
        if gold.count(good) != 1:
            skipped["magnitude:gold_style"] += 1
            continue
        out.append({"suite": "magnitude", "uid": it["uttid"], "text": it["text"], "source": "nsw_hard_clean/en",
                    "correct_spoken": gold, "foil_spoken": gold.replace(good, bad),
                    "contrast": f"{it['written']}: {good} -> {bad}"})
    return out


def plan_unit(skipped: Counter) -> list[dict]:
    out = []
    for it in _items("nsw_hard_clean/en"):
        if it["category"] != "measure":
            continue
        unit = it["value"]["unit"]
        if unit not in UNIT_WORDS:
            skipped[f"unit:excluded_{unit}"] += 1
            continue
        phrase, gold = it["nsw"][0]["accepted"][0], it["gold_spoken"]
        m = re.search(rf"\b{UNIT_WORDS[unit]}$", phrase)
        if not m or gold.count(phrase) != 1:
            skipped["unit:no_unit_word"] += 1
            continue
        foil_phrase = phrase[: m.start()] + unit_letters(unit)
        out.append({"suite": "unit", "uid": it["uttid"], "text": it["text"], "source": "nsw_hard_clean/en",
                    "correct_spoken": gold, "foil_spoken": gold.replace(phrase, foil_phrase),
                    "contrast": f"{it['written']}: {m.group(0)} -> {unit_letters(unit)}"})
    return out


def plan_norm(seed: int, per_class: int, skipped: Counter) -> list[dict]:
    by_cls = defaultdict(list)
    for it in _items("norm_hard_clean/en"):
        by_cls[it["semiotic_class"]].append(it)
    chosen = set()
    for cls, its in sorted(by_cls.items()):
        uids = sorted(x["uttid"] for x in its)
        chosen.update(random.Random(f"{seed}:norm:{cls}").sample(uids, min(per_class, len(uids))))
    out = []
    for it in _items("norm_hard_clean/en"):
        if it["uttid"] not in chosen:
            continue
        good = it["accepted_spoken"][0]
        for j, bad in enumerate(it["rejected_spoken"]):
            if bad in it["accepted_spoken"]:
                skipped["norm:rejected_is_accepted"] += 1
                continue
            out.append({"suite": "norm", "uid": it["uttid"], "rid": j, "text": it["text"],
                        "source": "norm_hard_clean/en", "correct_spoken": good, "foil_spoken": bad,
                        "contrast": f"{it['semiotic_class']}: rejected[{j}]"})
    return out


def plan_homograph(seed: int, n_max: int, skipped: Counter) -> list[dict]:
    items = _items("homograph_clean/en")
    readings = defaultdict(dict)          # homograph -> wordid -> pron_ipa
    by_word = defaultdict(list)
    for it in items:
        readings[it["homograph"]][it["wordid"]] = it["pron_ipa"]
        if it.get("excluded") or it.get("pair_dissolved"):
            continue
        by_word[it["homograph"]].append(it)
    words = sorted(by_word)
    if n_max and n_max < len(words):
        words = sorted(random.Random(f"{seed}:homograph:words").sample(words, n_max))
    out = []
    for i, w in enumerate(words):
        wids = sorted(readings[w])
        if len(wids) != 2 or readings[w][wids[0]] == readings[w][wids[1]]:
            skipped["homograph:readings"] += 1
            continue
        gold_wid = wids[i % 2]
        cands = sorted((x for x in by_word[w] if x["wordid"] == gold_wid), key=lambda x: x["uttid"])
        if not cands:
            gold_wid = wids[1 - i % 2]
            cands = sorted((x for x in by_word[w] if x["wordid"] == gold_wid), key=lambda x: x["uttid"])
        it = random.Random(f"{seed}:homograph:{w}").choice(cands)
        other = wids[1] if gold_wid == wids[0] else wids[0]
        out.append({"suite": "homograph", "uid": it["uttid"], "text": it["text"], "source": "homograph_clean/en",
                    "span": it["span"], "correct_ipa": it["pron_ipa"], "foil_ipa": readings[w][other],
                    "contrast": f"{it['text'][it['span'][0]:it['span'][1]]}: {gold_wid} vs {other}"})
    return out


def plan_irregular(seed: int, n: int, skipped: Counter) -> list[dict]:
    items = _items("irregular_clean/en")
    by_cat = defaultdict(list)
    for it in items:
        if it["canonical_ipa"] != it["foil_ipa"]:
            by_cat[it["category"]].append(it["uttid"])
    alloc = _largest_remainder({k: len(v) for k, v in by_cat.items()}, min(n, sum(map(len, by_cat.values()))))
    chosen = set()
    for cat, k in sorted(alloc.items()):
        chosen.update(random.Random(f"{seed}:irregular:{cat}").sample(sorted(by_cat[cat]), k))
    return [{"suite": "irregular", "uid": it["uttid"], "text": it["text"], "source": "irregular_clean/en",
             "span": it["span"], "word": it["word"], "correct_ipa": it["canonical_ipa"], "foil_ipa": it["foil_ipa"],
             "contrast": f"{it['word']} ({it['category']}): {it['canonical_ipa']} vs {it['foil_ipa']}"}
            for it in items if it["uttid"] in chosen]


def build_plan(args, skipped: Counter) -> list[dict]:
    plan = (plan_magnitude(skipped) + plan_unit(skipped) + plan_norm(args.seed, args.norm_per_class, skipped)
            + plan_homograph(args.seed, args.n_homograph, skipped) + plan_irregular(args.seed, args.n_irregular, skipped))
    voices = args.voices.split(",")
    per_suite = Counter()
    out = []
    for p in plan:
        i = per_suite[p["suite"]]
        if args.limit_per_suite and i >= args.limit_per_suite:
            continue
        per_suite[p["suite"]] += 1
        p["pair_id"] = f"{p['suite']}_{p['uid']}" + (f"_r{p['rid']}" if "rid" in p else "")
        p["voice"] = voices[i % len(voices)]
        p["ref_index"] = hash_int(p["pair_id"]) % args.refs_per_voice
        out.append(p)
    return out


def repo_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path.resolve())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/lik_probes/en")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--voices", default=VOICES, help="comma list of American English Kokoro voices")
    ap.add_argument("--refs-per-voice", type=int, default=len(REF_TEXTS))
    ap.add_argument("--norm-per-class", type=int, default=8)
    ap.add_argument("--n-homograph", type=int, default=0, help="homograph words (0 = all)")
    ap.add_argument("--n-irregular", type=int, default=100)
    ap.add_argument("--limit-per-suite", type=int, default=0, help="smoke runs: first N pairs per suite")
    ap.add_argument("--max-context-drift", type=float, default=0.3,
                    help="max |duration outside the span| difference (s) between correct and foil")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--plan-only", action="store_true", help="print the plan counts and exit (no Kokoro)")
    args = ap.parse_args()
    if not 1 <= args.refs_per_voice <= len(REF_TEXTS):
        ap.error(f"--refs-per-voice must be 1..{len(REF_TEXTS)}")

    skipped: Counter = Counter()
    plan = build_plan(args, skipped)
    print(f"[lik_probes] plan: {dict(Counter(p['suite'] for p in plan))} skipped={dict(skipped)}", flush=True)
    if args.plan_only:
        return 0

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    if out.exists():
        sys.exit(f"refusing to overwrite existing {out}")
    part = out.with_name(out.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    wav_dir = part / "wavs"
    wav_dir.mkdir(parents=True)
    final_wavs = out / "wavs"

    from utils.genclient import save_wav_atomic

    t0 = time.time()
    synth = Synth(args.device, args.threads)
    voices = args.voices.split(",")

    refs = {}
    for (v, j), r in render_refs(synth, voices, args.refs_per_voice, args.seed).items():
        name = f"ref_{v}_{j}.wav"
        save_wav_atomic(r["audio"], SR, str(wav_dir / name))
        refs[(v, j)] = {"voice": v, "index": j, "text": REF_TEXTS[j], "wav": repo_rel(final_wavs / name),
                        "dur_s": round(r["dur"], 3)}

    misaki_stress: dict[str, int] = {}
    rows, dropped, drift = [], Counter(), []
    for n, p in enumerate(plan, 1):
        if p["suite"] == "irregular":   # the bank's IPA is unstressed: stress the nucleus misaki stresses
            w = p["word"].lower()
            if w not in misaki_stress:
                misaki_stress[w] = stressed_nucleus(synth.word_ps(w)) or 0
            p["stress_nucleus"] = misaki_stress[w]
        seed = hash_int(f"{args.seed}:{p['pair_id']}")
        r, reason = render_pair(synth, p, seed, args.max_context_drift)
        if r is not None and "drift" in r:
            drift.append(abs(r["drift"]))
        if reason:
            dropped[reason] += 1
            print(f"  drop {p['pair_id']}: {reason}", flush=True)
            continue

        c_name, f_name = f"{p['pair_id']}.correct.wav", f"{p['pair_id']}.foil.wav"
        save_wav_atomic(r["cor"]["audio"], SR, str(wav_dir / c_name))
        save_wav_atomic(r["foi"]["audio"], SR, str(wav_dir / f_name))
        rows.append(pair_row(p, r, seed, repo_rel(final_wavs / c_name), repo_rel(final_wavs / f_name),
                             refs[(p["voice"], p["ref_index"])]["wav"]))
        if n % 50 == 0 or n == len(plan):
            print(f"  {n}/{len(plan)} kept={len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    write_text_atomic(str(part / "pairs.jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    import kokoro
    import misaki
    import torch

    counts = Counter(r["suite"] for r in rows)
    prov = {
        "set": "lik_probes", "lang": "en",
        "description": "Teacher-forced minimal audio pairs (correct vs foil reading of the same written text), "
                       "Kokoro-82M renderings in the same voice; scored by scripts/score/score_likelihood.py "
                       "--mode minimal_pairs --pairs-jsonl data/lik_probes/en/pairs.jsonl.",
        "builder": "scripts/prep/build_lik_probes.py",
        "command": "HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python " + " ".join(
            [repo_rel(Path(sys.argv[0]))] + sys.argv[1:]),
        "seed": args.seed, "voices": voices, "lang_code": "a", "speed": 1.0, "sample_rate": SR,
        "device": args.device, "threads": args.threads,
        "versions": {"kokoro": getattr(kokoro, "__version__", None), "misaki": getattr(misaki, "__version__", None),
                     "torch": torch.__version__, "model": KOKORO_REPO},
        "options": {k: getattr(args, k) for k in ("norm_per_class", "n_homograph", "n_irregular",
                                                   "limit_per_suite", "max_context_drift", "refs_per_voice")},
        "n_pairs": len(rows), "suites": dict(sorted(counts.items(), key=lambda kv: SUITES.index(kv[0]))),
        "voices_per_suite": {s: dict(Counter(r["voice"] for r in rows if r["suite"] == s)) for s in SUITES},
        "skipped_at_plan": dict(skipped), "dropped": dict(dropped),
        "context_drift_s": {"median": round(float(np.median(drift)), 4) if drift else None,
                            "p95": round(float(np.percentile(drift, 95)), 4) if drift else None,
                            "max": round(float(np.max(drift)), 4) if drift else None},
        "refs": list(refs.values()),
        "span_rule": "Kokoro word timestamps (KPipeline.join_timestamps); target = tokens whose phonemes differ "
                     "after removing the longest common token prefix and suffix (widened by one token on each side "
                     "on both renderings when one side is empty: span_widened); span = [first start, last end] s. "
                     "Scorer frames: [floor(start*rate), ceil(end*rate)), same range for every codebook "
                     "(backends return delay-undone per-frame NLL).",
        "built": datetime.date.today().isoformat(),
        "seconds": round(time.time() - t0, 1),
    }
    write_json_atomic(str(part / "provenance.json"), prov, indent=2, ensure_ascii=False)
    part.rename(out)
    print(f"[lik_probes] wrote {out}: {len(rows)} pairs {dict(counts)} dropped={dict(dropped)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
