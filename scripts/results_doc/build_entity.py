#!/usr/bin/env python3
"""Build RESULTS_ENTITY.md: how far the `entity` numbers can be trusted.

`RESULTS_CONDITIONS.md` prints one match rate per (system, reference condition).
This report puts the instrument and the sampling around that number:

1. **Headline with intervals** -- the same rate, with its Wilson 95 % interval.
2. **By category** -- rate, interval and partial-credit edit rate per category.
3. **Second recogniser** -- Qwen3-ASR against Cohere Transcribe on the same audio; raw
   agreement and Cohen's kappa say where the grade depends on the recogniser.
4. **Ceilings** -- what each recogniser scores on speech that reads the entity
   correctly: the items spelled out and read by a preset voice, and SNuC's
   human-read codes (`scripts/prep/build_entity_ceiling.py`).
5. **Letter-level errors** -- which characters of a code the recogniser loses, on
   human speech (SNuC) and on each system's `characters` items. The same
   recogniser and matcher on both sides, so the excess on TTS speech is the TTS's.
6. **Reliability** -- pass@1 / pass@k / pass^k over k independent generations.
7. **Matcher versions** -- published rates under each kept matcher version and the current one.
8. **entityx** -- the same grade at 1,500 items per category: by category, each
   reference condition against `clean` item by item (McNemar), by recogniser, and
   by carrier author (does the authored sentence move the rate?).

Everything is read from the per-item `entity_match*.items.jsonl` that
`scripts/score/score_entity_match.py` writes. A cell with no measurement is `-`, never 0.

    python scripts/results_doc/build_entity.py
    python scripts/results_doc/build_entity.py --results /tmp/res --out /tmp/RESULTS_ENTITY.md
"""
import argparse
import json
import os
import sys

from scipy.stats import chi2_contingency

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.results_doc.build_conditions import REF_CONDS, parse_avg_rate  # noqa: E402
from scripts.results_doc.rd_common import RESULTS_ROOT, label  # noqa: E402
from utils.entity_match import MATCHER_VERSION, char_errors  # noqa: E402
from utils.entity_stats import (agreement, bootstrap_pass_metrics,  # noqa: E402
                                wilson_interval)

MISSING = "-"
#: Per-item files, by recogniser.
ITEMS = {"qwen": "entity_match.items.jsonl", "cohere": "entity_match.cohere.items.jsonl"}
ASR_LABEL = {"qwen": "Qwen3-ASR", "cohere": "Cohere Transcribe"}
#: The recognisers compared against Qwen3-ASR in §3.
SECOND = ("cohere",)
#: A ceiling below this is the recogniser's limit, not a headroom the TTS can use.
CEILING_FLAG = 0.95
CATEGORIES = ("digits", "telephone", "characters", "money", "date", "address")
#: Letters that differ only in a short burst or nasal cue (utils/entity_items.CONFUSABLE).
CONFUSABLE = "BDPTVMN"
#: Earlier matcher grades each published leaf keeps as `entity_match.matcher_v<N>.txt`
#: (written before the regrade that introduced the next version).
KEPT_VERSIONS = (1, 3)
#: The human-speech ceiling source under results/_entity_ceiling/.
HUMAN = "snuc_human"
LANG = "en"
#: The entity sets are built `clean` only (scripts/prep/build_eval_sets.py family_refs).
ENTITY_REFS = ("clean",)


def read_items(path):
    """`{uttid: record}` from an items.jsonl, or None when it does not exist."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return {r["uttid"]: r for r in map(json.loads, filter(str.strip, f))}


def _by_asr(leaf):
    return {asr: read_items(os.path.join(leaf, name)) for asr, name in ITEMS.items()}


def collect(results_root=RESULTS_ROOT, data_root=os.path.join(REPO, "data")):
    """Everything the report reads, keyed by what it is.

    `published[(system, ref)]`   {"qwen": items, "cohere": items,
                                 "kept": {version: avg %} of the kept earlier grades}
    `ceiling[(source, set)]`     {"qwen": items, "cohere": items}
    `draws[system]`              [Qwen items of the published clean leaf, then of
                                 every `_draws/run<N>` leaf in run order]
    `snuc_types`                 {uttid: SNuC number_type} from the human set's
                                 provenance (empty when it is not built)
    `entityx[(system, ref)]`     {"qwen": items, "cohere": items}
    `entityx_authors`            {uttid: carrier author batch} from the entityx
                                 set's provenance (empty when it is not built)
    """
    out = {"published": {}, "ceiling": {}, "draws": {}, "snuc_types": {},
           "entityx": {}, "entityx_authors": {}}
    prov = os.path.join(data_root, "ceiling_snuc", LANG, "provenance.json")
    if os.path.isfile(prov):
        with open(prov, encoding="utf-8") as f:
            out["snuc_types"] = {it["uttid"]: it["number_type"] for it in json.load(f)["items"]}
    prov = os.path.join(data_root, "entityx_clean", LANG, "provenance.json")
    if os.path.isfile(prov):
        with open(prov, encoding="utf-8") as f:
            out["entityx_authors"] = {it["uttid"]: it["author"] for it in json.load(f)["items"]}
    if not os.path.isdir(results_root):
        return out
    for system in sorted(os.listdir(results_root)):
        if system.startswith("_") or not os.path.isdir(os.path.join(results_root, system)):
            continue
        for ref in ENTITY_REFS:
            leaf = os.path.join(results_root, system, f"entity_{ref}", LANG)
            rec = _by_asr(leaf)
            if rec["qwen"] is None:
                continue
            rec["kept"] = {v: parse_avg_rate(os.path.join(leaf, f"entity_match.matcher_v{v}.txt"))
                           for v in KEPT_VERSIONS}
            out["published"][(system, ref)] = rec
        for ref in ENTITY_REFS:
            rec = _by_asr(os.path.join(results_root, system, f"entityx_{ref}", LANG))
            if rec["qwen"] is not None:
                out["entityx"][(system, ref)] = rec
    ceil_root = os.path.join(results_root, "_entity_ceiling")
    for source in sorted(os.listdir(ceil_root)) if os.path.isdir(ceil_root) else []:
        for set_name in sorted(os.listdir(os.path.join(ceil_root, source))):
            rec = _by_asr(os.path.join(ceil_root, source, set_name, LANG))
            if any(v is not None for v in rec.values()):
                out["ceiling"][(source, set_name)] = rec
    seeds_root = os.path.join(results_root, "_draws")
    runs = sorted((d for d in os.listdir(seeds_root) if d.startswith("run")),
                  key=lambda d: int(d[3:]) if d[3:].isdigit() else 0) if os.path.isdir(seeds_root) else []
    for system in sorted({s for s, r in out["published"] if r == "clean"}):
        draws = [out["published"][(system, "clean")]["qwen"]]
        for run in runs:
            items = read_items(os.path.join(seeds_root, run, system, "entity_clean", LANG, ITEMS["qwen"]))
            if items is not None:
                draws.append(items)
        if len(draws) > 1:
            out["draws"][system] = draws
    return out


# --- formatting ------------------------------------------------------------------
def pct(x, digits=1):
    return MISSING if x is None else f"{100 * x:.{digits}f}"


def _rows(items, cat=None):
    return [r for r in (items or {}).values() if cat is None or r["category"] == cat]


def rate_cell(items, cat=None):
    """`88.3 (81.6–92.7)` for the items (of one category when `cat` is given)."""
    rows = _rows(items, cat)
    if not rows:
        return MISSING
    hits = sum(r["ok"] for r in rows)
    lo, hi = wilson_interval(hits, len(rows))
    return f"{pct(hits / len(rows))} ({pct(lo)}–{pct(hi)})"


def mean_edit(items, cat=None):
    rows = _rows(items, cat)
    return None if not rows else sum(r["edit"] for r in rows) / len(rows)


def _rate(items, cat=None):
    rows = _rows(items, cat)
    return None if not rows else sum(r["ok"] for r in rows) / len(rows)


def letter_errors(item_sets):
    """`{key: [errors, tokens]}` over the `characters` items of every items dict.

    Keys: each confusable letter, and the classes `confusable`, `other letters`,
    `digits`. A character is an error when the best alignment of the transcript
    substitutes or drops it (`utils.entity_match.char_errors`).
    """
    acc = {}

    def add(key, err):
        e = acc.setdefault(key, [0, 0])
        e[0] += err
        e[1] += 1
    for items in item_sets:
        for r in _rows(items, "characters"):
            gold, errs = char_errors(r["entity"], r["hyp"], "characters")
            for ch, err in zip(gold, errs):
                if ch.isdigit():
                    add("digits", err)
                elif ch in CONFUSABLE:
                    add("confusable", err)
                    add(ch, err)
                else:
                    add("other letters", err)
    return acc


def err_cell(acc, key):
    e, n = acc.get(key, (0, 0))
    if not n:
        return MISSING
    lo, hi = wilson_interval(e, n)
    return f"{pct(e / n)} ({pct(lo)}–{pct(hi)}) n={n}"


# --- sections --------------------------------------------------------------------
def headline(published):
    systems = sorted({s for s, _ in published}, key=lambda s: (label(s), s))
    refs = [r for r in REF_CONDS if any(rr == r for _, rr in published)]
    lines = ["## 1. Headline with 95 % intervals", "",
             "Entity match rate, % (Wilson 95 % interval), Qwen3-ASR grades, `clean` "
             "prompts (the reference condition moves reading metrics only within noise, "
             "so the entity sets are built clean only). n = 120 "
             "items per cell, which buys an interval of roughly ±6–9 points: a gap "
             "between two systems smaller than that is not a ranking. Re-drawing the "
             "same system moves a cell too (§6, draw range).", "",
             "| System | " + " | ".join(f"`{r}`" for r in refs) + " |",
             "|---|" + "|".join([":-:"] * len(refs)) + "|"]
    for s in systems:
        row = [rate_cell(published[(s, r)]["qwen"]) if (s, r) in published else MISSING
               for r in refs]
        lines.append(f"| `{label(s)}` | " + " | ".join(row) + " |")
    return lines + [""]


def by_category(published):
    lines = ["## 2. By category (`clean` reference)", "",
             "Per category n = 20, so the interval is wide by construction: read the "
             "pattern across systems, not one cell. **edit** is the mean partial-credit "
             "edit rate of the Qwen3-ASR transcripts (0 = entity recovered, 1 = absent); "
             "it separates a one-digit slip from a missing entity.", ""]
    systems = sorted({s for s, r in published if r == "clean"}, key=lambda s: (label(s), s))
    if not systems:
        return lines + ["No `clean` leaves scored.", ""]
    lines += ["| Category | " + " | ".join(f"`{label(s)}` match · edit" for s in systems) + " |",
              "|---|" + "|".join([":-:"] * len(systems)) + "|"]
    for cat in CATEGORIES:
        row = []
        for s in systems:
            items = published[(s, "clean")]["qwen"]
            e = mean_edit(items, cat)
            row.append(f"{rate_cell(items, cat)} · {MISSING if e is None else f'{e:.2f}'}")
        lines.append(f"| {cat} | " + " | ".join(row) + " |")
    return lines + [""]


def recognisers(published):
    lines = ["## 3. Second recogniser", "",
             "The same audio graded from Qwen3-ASR and from Cohere Transcribe 03-2026 "
             "(2 B encoder-decoder, served by vLLM like Qwen3-ASR, greedy); "
             "`docs/entity_eval.md` says why it is the second recogniser. **κ** is "
             "Cohen's kappa over the 0/1 grades (1 = the recognisers always agree, 0 = no "
             "better than chance; unstable when both pass almost everything). **Q only** / "
             "**2nd only** count items one recogniser passed and the other failed: those "
             "items are measurement-limited, not a verdict on the TTS.", ""]
    tables = agreement_tables(published)
    if not tables:
        return lines + ["No leaf has a second recogniser's transcripts yet.", ""]
    return lines + tables


def agreement_tables(leaves, level="###"):
    """One Qwen3-ASR-vs-second-recogniser table per second recogniser with any
    transcripts in `leaves` (`{(system, ref): {"qwen": items, <asr>: items}}`)."""
    lines = []
    for second in SECOND:
        rows = []
        for (s, r) in sorted(leaves, key=lambda k: (label(k[0]), REF_CONDS.index(k[1]))):
            rec = leaves[(s, r)]
            if rec[second] is None:
                continue
            uids = sorted(set(rec["qwen"]) & set(rec[second]))
            a = agreement([rec["qwen"][u]["ok"] for u in uids], [rec[second][u]["ok"] for u in uids])
            kappa = MISSING if a["kappa"] is None else f"{a['kappa']:.2f}"
            rows.append(f"| `{label(s)}` | `{r}` | {pct(_rate(rec['qwen']))} | "
                        f"{pct(_rate(rec[second]))} | {pct(a['agree'])} | {kappa} | "
                        f"{a['only_a']} | {a['only_b']} |")
        if rows:
            lines += [f"{level} Qwen3-ASR vs {ASR_LABEL[second]}", "",
                      f"| System | ref | Qwen % | {ASR_LABEL[second]} % | agree % | κ | Q only | 2nd only |",
                      "|---|---|--:|--:|--:|--:|--:|--:|", *rows, ""]
    return lines


#: SNuC's three code shapes (provenance `number_type`), for the human-ceiling split.
SNUC_TYPES = {"1": "two random letters + 5 digits (+ `P0n`), e.g. `AC38149P01`",
              "2": "`CAT` + 10 digits (+ `-A/B/C`), e.g. `CAT2563774458-A`",
              "3": "`RR` + random letters and digits, e.g. `RRAL230810812`"}


def ceiling_section(ceiling, snuc_types=None):
    lines = ["## 4. Instrument ceilings", "",
             "What each recogniser recovers from speech that reads the entity correctly. "
             "`kokoro` / `ceiling_entity`: the 120 entities spelled out in words (digits as "
             "digit words, letters as NATO words, money / date / address as words) and read "
             "by a preset voice, so the TTS has no reading decision left; NATO words are "
             "acoustically distinct, so it does not bound letter names. `snuc_human` / "
             "`ceiling_snuc`: SNuC, 51 British-English speakers reading alphanumeric codes "
             "as letter names and digits, kept only where every human transcription says "
             "the speaker read the prompt; it bounds letter names, confusable ones "
             "included, but only for `characters`. `†` marks a ceiling below "
             f"{100 * CEILING_FLAG:.0f} %: a system's rate in that category cannot be "
             "read as headroom.", ""]
    if not ceiling:
        return lines + ["Not scored yet.", ""]
    cols = [(key, asr) for key in sorted(ceiling) for asr in ITEMS if ceiling[key][asr] is not None]
    lines += ["| Category | " + " | ".join(f"`{src}` {ASR_LABEL[asr]}" for (src, _), asr in cols) + " |",
              "|---|" + "|".join([":-:"] * len(cols)) + "|"]
    for cat in CATEGORIES + (None,):
        row = []
        for key, asr in cols:
            cell, r = rate_cell(ceiling[key][asr], cat), _rate(ceiling[key][asr], cat)
            row.append(cell + (" †" if r is not None and r < CEILING_FLAG else ""))
        lines.append(f"| {cat or '**all**'} | " + " | ".join(row) + " |")
    human = ceiling.get((HUMAN, "ceiling_snuc"))
    if human and snuc_types:
        asrs = [a for a in ITEMS if human[a] is not None]
        lines += ["", "`snuc_human` by code shape. Types 2 and 3 open with a fixed prefix that "
                  "British speakers read by convention (\"double R\"; \"C A T\", whose \"A T\" "
                  "sounds like \"eighty\"), so type 1 is the cleanest bound on random letter "
                  "names and the one §5 uses.", "",
                  "| SNuC type | Code shape | n | " + " | ".join(ASR_LABEL[a] for a in asrs) + " |",
                  "|---|---|--:|" + "|".join([":-:"] * len(asrs)) + "|"]
        for t, shape in SNUC_TYPES.items():
            subs = {a: {u: r for u, r in human[a].items() if snuc_types.get(u) == t} for a in asrs}
            n = len(subs[asrs[0]]) if asrs else 0
            if n:
                lines.append(f"| {t} | {shape} | {n} | "
                             + " | ".join(rate_cell(subs[a]) for a in asrs) + " |")
    return lines + [""]


def letters_section(tree):
    lines = ["## 5. Letter-level errors: human speech vs TTS", "",
             "Error rate, % of characters (Wilson 95 % interval, n characters), in the "
             "`characters` category: a character is an error when the best alignment of "
             "the transcript to the gold substitutes or drops it. **human** is SNuC type 1 "
             "(§4: random letter pairs, no fixed prefix). "
             "The system columns are Qwen3-ASR grades (the headline recogniser), pooled "
             "over every reference condition and every repeated draw; the human columns "
             "show what each recogniser loses on human speech. With the same recogniser "
             "and matcher on both sides, a system's excess over **human Qwen3-ASR** is "
             "what its articulation or reading adds. Caveats: SNuC speakers are British "
             "and read bare codes; the systems read codes inside a carrier sentence, and a "
             "lost character includes one dropped when a code is cut short.", ""]
    human = tree["ceiling"].get((HUMAN, "ceiling_snuc"))
    types = tree.get("snuc_types") or {}
    systems = sorted({s for s, _ in tree["published"]}, key=lambda s: (label(s), s))
    cols = []
    for asr in ITEMS:
        if human and human[asr] is not None:
            items = {u: r for u, r in human[asr].items() if types.get(u) == "1"} if types else human[asr]
            cols.append((f"human {ASR_LABEL[asr]}", letter_errors([items])))
    for s in systems:
        sets = [rec["qwen"] for (ss, _), rec in tree["published"].items() if ss == s]
        sets += tree["draws"].get(s, [])[1:]
        cols.append((f"`{label(s)}`", letter_errors(sets)))
    if not cols:
        return lines + ["Not scored yet.", ""]
    keys = ["confusable", "other letters", "digits"] + list(CONFUSABLE)
    lines += ["| Characters | " + " | ".join(c for c, _ in cols) + " |",
              "|---|" + "|".join([":-:"] * len(cols)) + "|"]
    for k in keys:
        name = f"**{k}** ({', '.join(CONFUSABLE)})" if k == "confusable" else (
            f"**{k}**" if len(k) > 1 else f"`{k}`")
        lines.append(f"| {name} | " + " | ".join(err_cell(acc, k) for _, acc in cols) + " |")
    return lines + [""]


def reliability(draws):
    lines = ["## 6. Reliability over repeated generations (`clean` reference)", "",
             "k independent generations of the same 120 items (the published leaf plus "
             "`results/_draws/run<N>`, sampled with seed N−1; the vLLM-Omni systems "
             "re-drawn from their unseeded server sampling, as published), Qwen3-ASR "
             "grades. **pass@1** is the mean per-draw rate; **pass@k** the share of items "
             "any draw passed; **pass^k** the share every draw passed; **draw range** the "
             "spread of the k per-draw rates. Intervals are an item bootstrap (draws of one "
             "item are not independent). Kokoro is deterministic and has no row.", ""]
    if not draws:
        return lines + ["Not generated yet.", ""]
    lines += ["| System | k | pass@1 | pass@k | pass^k | draw range |", "|---|--:|--:|--:|--:|--:|"]
    for s in sorted(draws, key=lambda s: (label(s), s)):
        uids = sorted(set.intersection(*(set(d) for d in draws[s])))
        trials = [[d[u]["ok"] for d in draws[s]] for u in uids]
        m = bootstrap_pass_metrics(trials)
        per_draw = [sum(t[k] for t in trials) / len(trials) for k in range(m["k"])]

        def cell(key):
            lo, hi = m[key + "_ci"]
            return f"{pct(m[key])} ({pct(lo)}–{pct(hi)})"
        lines.append(f"| `{label(s)}` | {m['k']} | {cell('pass_at_1')} | {cell('pass_at_k')} "
                     f"| {cell('pass_all_k')} | {pct(min(per_draw))}–{pct(max(per_draw))} |")
    return lines + [""] + draw_breakdown(draws)


def draw_counts(draws):
    """`{category: [never, sometimes, always]}`: how many items of each category
    no draw, some draws, or every draw passed (items common to every draw)."""
    uids = sorted(set.intersection(*(set(d) for d in draws)))
    out = {}
    for u in uids:
        hits = sum(d[u]["ok"] for d in draws)
        c = out.setdefault(draws[0][u]["category"], [0, 0, 0])
        c[0 if hits == 0 else 2 if hits == len(draws) else 1] += 1
    return out


def draw_breakdown(draws):
    """The same draws per category: failures a system makes every time (it cannot
    read the entity) apart from the ones it makes only sometimes (it can, but not
    reliably). The two call for different fixes and a single-run rate mixes them."""
    if not draws:
        return []
    systems = sorted(draws, key=lambda s: (label(s), s))
    counts = {s: draw_counts(draws[s]) for s in systems}
    lines = ["### By category: never / sometimes / always right", "",
             "Items per category (20 each) that no draw, some draws, or every draw passed. "
             "**never** is a capability gap; **sometimes** is a reliability gap, invisible "
             "to a single run.", "",
             "| Category | " + " | ".join(f"`{label(s)}` (k={len(draws[s])})" for s in systems) + " |",
             "|---|" + "|".join([":-:"] * len(systems)) + "|"]
    for cat in CATEGORIES:
        row = [" / ".join(str(n) for n in counts[s][cat]) if cat in counts[s] else MISSING
               for s in systems]
        lines.append(f"| {cat} | " + " | ".join(row) + " |")
    return lines + [""]


def matcher_delta(published):
    lines = ["## 7. Matcher versions", "",
             "v1 compared a transcript to the gold only as canonical digit/letter strings "
             "and as a money value. An ASR that writes numbers as words (\"March fifth, "
             "two thousand four\", \"four thousand nine hundred thirty-five Main "
             "Avenue\") gave it non-positional digit groups, so correct date and address "
             "readings failed; v2 reads the number runs of date and address transcripts "
             "as values. v3 drops spoken separators (\"dash\", \"stroke\") from the "
             "transcript, as the written gold always did. v2 and v3 only turn misses into "
             "hits. v4 only turns hits into misses: a gold found inside a longer number "
             "(\"6048762\" for 604876, \"four hundred twenty-three one dollars and sixteen "
             "six one\" for $4231.16) no longer passes. The v1 and v3 grades of every leaf "
             "are kept as `entity_match.matcher_v<N>.txt`.", "",
             "| System | ref | " + " | ".join(f"v{v} %" for v in KEPT_VERSIONS)
             + f" | v{MATCHER_VERSION} % | Δ v{KEPT_VERSIONS[-1]}→v{MATCHER_VERSION} |",
             "|---|---|" + "--:|" * (len(KEPT_VERSIONS) + 2)]
    n = 0
    for (s, r) in sorted(published, key=lambda k: (label(k[0]), REF_CONDS.index(k[1]))):
        rec = published[(s, r)]
        cur, kept = _rate(rec["qwen"]), rec["kept"]
        if cur is None or all(kept[v] is None for v in KEPT_VERSIONS):
            continue
        cells = [f"{kept[v]:.1f}" if kept[v] is not None else MISSING for v in KEPT_VERSIONS]
        last = kept[KEPT_VERSIONS[-1]]
        # the kept file holds the rate to two decimals: a rounding residue is no change
        d = None if last is None else 100 * cur - last
        delta = MISSING if d is None else f"{d:+.1f}" if abs(d) >= 0.05 else "0.0"
        lines.append(f"| `{label(s)}` | `{r}` | " + " | ".join(cells) + f" | {100 * cur:.1f} | {delta} |")
        n += 1
    if not n:
        return lines[:-2] + ["No leaf kept an earlier grade.", ""]
    return lines + [""]


def author_spread(items, authors, cat):
    """`(rates, p)` for the `cat` items: each carrier author's pass rate, and the
    chi-square p of "every author's carriers pass alike" (None when it is
    undefined: one author, or every item passed or every item failed)."""
    by = {}
    for r in _rows(items, cat):
        if r["uttid"] in authors:
            h = by.setdefault(authors[r["uttid"]], [0, 0])
            h[0] += r["ok"]
            h[1] += 1
    rates = {a: hits / n for a, (hits, n) in by.items()}
    passes = [hits for hits, _ in by.values()]
    fails = [n - hits for hits, n in by.values()]
    if len(by) < 2 or not sum(passes) or not sum(fails):
        return rates, None
    return rates, chi2_contingency([passes, fails])[1]


def entityx_section(leaves, authors):
    lines = ["## 8. `entityx`: 1,500 items per category", "",
             "The `entity` question at scale: 9,000 items per cell, 1,500 per category, "
             "every item in its own carrier sentence, written by one of thirty author "
             "subagents and admitted by `utils/entity_carriers.py` (`docs/entity_eval.md`). "
             "Same recognisers and matcher as §1–3. Match rate, % (Wilson 95 % interval), "
             "Qwen3-ASR grades: a cell is known to about ±1 point, a category to about ±2.", ""]
    if not leaves:
        return lines + ["No scored `entityx` leaves yet.", ""]
    order = sorted(leaves, key=lambda k: (label(k[0]), REF_CONDS.index(k[1])))
    lines += ["| System | ref | all | " + " | ".join(CATEGORIES) + " |",
              "|---|---|" + ":-:|" * (len(CATEGORIES) + 1)]
    for (s, r) in order:
        q = leaves[(s, r)]["qwen"]
        lines.append(f"| `{label(s)}` | `{r}` | {rate_cell(q)} | "
                     + " | ".join(rate_cell(q, c) for c in CATEGORIES) + " |")
    lines += ["", *agreement_tables(leaves)]
    lines += ["### Does the carrier sentence move the rate?", "",
              "Each category's carriers come from five authors, about 300 items each "
              "(±5 points per author). Per category: the lowest and highest author pass "
              "rate (Qwen3-ASR) and the χ² p of \"every author's carriers pass alike\", "
              "six tests per leaf. A small p says the sentence, not only the entity, "
              "decides some readings.", ""]
    if not authors:
        return lines + ["No author map: `data/entityx_clean/en` is not built.", ""]
    lines += ["| System | ref | " + " | ".join(CATEGORIES) + " |",
              "|---|---|" + ":-:|" * len(CATEGORIES)]
    for (s, r) in order:
        row = []
        for cat in CATEGORIES:
            rates, p = author_spread(leaves[(s, r)]["qwen"], authors, cat)
            if not rates:
                row.append(MISSING)
                continue
            row.append(f"{pct(min(rates.values()))}–{pct(max(rates.values()))} · p {p_cell(p)}")
        lines.append(f"| `{label(s)}` | `{r}` | " + " | ".join(row) + " |")
    return lines + [""]


def p_cell(p):
    return MISSING if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"


def render(tree):
    lines = ["# ZTTS3-Eval — Entity family: reading the number", "",
             "Regenerated from the per-item `entity_match*.items.jsonl` of every leaf by "
             "`scripts/results_doc/build_entity.py`. The protocol and the literature "
             "behind it are in `docs/entity_eval.md`. English only (the family is "
             f"English-only); matcher v{MATCHER_VERSION}. `-` means not measured, never zero.", "",
             "The ZONOS rows come in pairs: `zonos2_accurate` and `zonos3-mini_<mode>` "
             "run their NeMo text normalizer on the text before the model (their default), "
             "so the model reads the normalizer's spoken form of each entity; `zonos2_notn` "
             "and `zonos3-mini-notn_<mode>` read the written text, as every "
             "other system does. The gap within a pair is what the front end does for the "
             "entity.", ""]
    if not tree["published"]:
        return "\n".join(lines + ["No scored `entity_*` leaves found under `results/`.", ""])
    for section in (headline(tree["published"]), by_category(tree["published"]),
                    recognisers(tree["published"]),
                    ceiling_section(tree["ceiling"], tree.get("snuc_types")),
                    letters_section(tree), reliability(tree["draws"]),
                    matcher_delta(tree["published"]),
                    entityx_section(tree.get("entityx", {}), tree.get("entityx_authors", {}))):
        lines += section
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Build RESULTS_ENTITY.md from the entity leaves.")
    ap.add_argument("--results", default=RESULTS_ROOT)
    ap.add_argument("--data", default=os.path.join(REPO, "data"),
                    help="set tree holding data/ceiling_snuc/en/provenance.json")
    ap.add_argument("--out", default=os.path.join(REPO, "RESULTS_ENTITY.md"))
    args = ap.parse_args()
    tree = collect(os.path.abspath(args.results), os.path.abspath(args.data))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(render(tree))
    print(f"[entity-report] {args.out}: {len(tree['published'])} published leaves, "
          f"{len(tree['ceiling'])} ceiling sets, {len(tree['draws'])} systems with repeated draws")
    return 0


if __name__ == "__main__":
    sys.exit(main())
