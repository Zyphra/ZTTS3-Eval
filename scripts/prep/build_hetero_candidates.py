#!/usr/bin/env python3
"""Candidate `homograph` sets for Chinese, Japanese and German (zh and ja are built into sets by build_eval_sets.py).

Each set is a list of minimal pairs: one heteronym in two readings, one sentence per reading, with a gold reading per
item and a `pair` index per word (the two items of a pair share `word` and `pair` and differ in `gold`). Sentences are
human-labelled or human-written only (the selection rules below were fixed before any TTS audio exists):

  zh  CPP train split (g2pM, Apache-2.0; Chinese Wikipedia sentences, two native annotators): characters whose two most
      frequent readings each have >= 20 TTS-ready train sentences; 60 by seeded shuffle; per reading K_ZH = 15
      sentences with the character once (seeded sample), sentence p of each reading forming pair p. The two readings
      are the options, with pinyin, IPA (utils.pinyin_ipa) and tone.
  ja  Beam-JA-Yomi homograph sentences (CC-BY-4.0, native-speaker approved) and ja-tts-g2p-bench (CC-BY-SA-4.0) for
      words with both readings attested; filled to 60 words with English-Wiktionary usage examples (CC-BY-SA-4.0) of
      heteronyms with examples for two readings; grown by AOZORA_RULE. Every sentence per reading is kept, up to
      JA_PER_READING (seeded sample past it); a sentence filed under two readings of one word has no gold and is left
      out. Per word, the two readings with the most sentences (ties by reading id) form min(count) pairs, sentence p
      of each (human sentences before Aozora ones) forming pair p.
  de  de.wiktionary usage examples (CC-BY-SA-4.0); no curated list exists, so readings must differ beyond vowel length /
      tenseness notation (labeler_gold.coarse_de), each reading needs >= 2 examples, words of <= 2 letters are left out;
      past 60 words, the 60 with the most Granary transcript hits (word once in a segment), ties by seeded shuffle; one
      sentence per reading (pair 0).

TTS-ready (`tts_ready`): one line, no markup or lyric separators, sentence-final punctuation at the end; zh 10-50
characters starting with a Han character, an opening bracket or quote, or a number followed by a Han character, and no
Latin word of 3+ letters; ja 4-100 characters, no Latin letter, bracket or arrow (dictionary-entry and gloss text) and
no sentence-final punctuation required (the Beam-JA-Yomi sentences carry none); de 30-250 characters starting with a
capital, a quote or a dash. The ja rule was added on 2026-11-05, before any ja audio, when the first ja build carried a
romanized dictionary entry and a poem with its English translation.

Output: assets/gop/hetero_sets/<lang>.jsonl (+ summary.json), in (word, pair, reading id) order. Items: {lang, word,
gold, readings: [{id, pron, ipa, gloss, (zh) tone}], text, span, source, license, pair}; `ipa` is the reading's
segmental IPA (de: the folded inventory key with ʁ restored; zh: from the pinyin, tone apart). `build_hetero_candidates.py
coverage` adds coverage.json: projected in-the-wild hits per word (Emilia sample, Granary for de; for Chinese split by
reading with g2pM if it is on PYTHONPATH).
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "assets" / "gop" / "hetero_sets"
GOLD = REPO / "results" / "_gop_bench" / "wikt" / "gold"
N_WORDS = 60
K_ZH = 15
JA_PER_READING = 30


def tts_ready(text, lang):
    """A sentence a TTS can be asked to read as it stands (rule in the module docstring)."""
    if any(c in text for c in "\n/[]"):
        return False
    if lang == "zh":
        return (10 <= len(text) <= 50 and not re.search(r"[A-Za-z]{3,}", text)
                and bool(re.fullmatch(r"(?:[\u4e00-\u9fff《「“（]|\d+[\u4e00-\u9fff]).*[。！？」”）]", text)))
    if lang == "ja":
        return 4 <= len(text) <= 100 and not re.search(r"[A-Za-z()（）→]", text)
    return (30 <= len(text) <= 250 and bool(re.match(r"[«\"“—A-ZÀ-ÖØ-Þ]", text))
            and text.rstrip()[-1] in ".!?…»\"”")


def item(lang, word, readings, gold_id, text, start, end, source, license_, pair=0):
    return {"lang": lang, "word": word, "gold": gold_id, "readings": readings, "text": text, "span": [start, end],
            "source": source, "license": license_, "pair": pair}


def upto(rng, xs, k):
    """`xs` deduplicated by sentence, or a seeded sample of `k` of them."""
    xs = list({x[0]: x for x in xs}.values())
    return xs if len(xs) <= k else rng.sample(xs, k)


def pair_up(items, max_pairs=None):
    """Minimal pairs: per word, the two readings with the most sentences (ties by reading id); sentence p of each, in
    list order, is pair p (at most `max_pairs` of a word). Words with fewer than two readings left are dropped."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in items:
        by[it["word"]][it["gold"]].append(it)
    out = []
    for w in sorted(by):
        top = sorted(sorted(by[w], key=lambda r: (-len(by[w][r]), r))[:2])
        if len(top) < 2:
            continue
        n = min(len(by[w][r]) for r in top)
        for p in range(n if max_pairs is None else min(n, max_pairs)):
            out += [{**by[w][r][p], "pair": p} for r in top]
    return out


def zh():
    sys.path.insert(0, str(REPO))
    from utils.pinyin_ipa import pinyin_to_ipa
    rng = random.Random("hetero:zh")
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for sent, lb in zip(open(GOLD / "cpp" / "train.sent", encoding="utf-8"), open(GOLD / "cpp" / "train.lb")):
        m = re.search("▁(.)▁", sent)
        text = sent.strip().replace("▁", "")
        ch = m.group(1)
        if tts_ready(text, "zh") and text.count(ch) == 1:
            by[ch][lb.strip()].append((text, text.index(ch)))
    ok = sorted(ch for ch, v in by.items() if len(v) >= 2 and sorted(len(x) for x in v.values())[-2] >= 20)
    rng.shuffle(ok)
    items = []
    for ch in sorted(ok[:N_WORDS]):
        top = sorted(sorted(by[ch], key=lambda r: (-len(by[ch][r]), r))[:2])
        readings = []
        for i, r in enumerate(top):
            ipa, tone = pinyin_to_ipa(r)
            readings.append({"id": f"r{i + 1}", "pron": r, "ipa": ipa, "tone": tone, "gloss": ""})
        picks = {r: rng.sample(by[ch][r], K_ZH) for r in top}
        for p in range(K_ZH):
            for r in top:
                text, s = picks[r][p]
                rid = next(x["id"] for x in readings if x["pron"] == r)
                items.append(item("zh", ch, readings, rid, text, s, s + 1, "CPP train (g2pM)",
                                  "Apache-2.0 (sentences: zh Wikipedia, CC-BY-SA)", p))
    return items, {"candidates": len(ok)}


def ja():
    rng = random.Random("hetero:ja")
    kata2hira = lambda s: "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)  # noqa: E731
    sents = collections.defaultdict(lambda: collections.defaultdict(list))   # word -> reading -> [(text, start, src, lic)]
    for r in map(json.loads, open(GOLD / "ja_beam.jsonl", encoding="utf-8")):
        if r["category"] == "homograph" and "=" in (r.get("note") or ""):
            w, rd = [x.strip() for x in r["note"].split(";")[0].split("=")]
            if r["text"].count(w) == 1 and tts_ready(r["text"], "ja"):
                sents[w][kata2hira(rd)].append((r["text"], r["text"].index(w), "Beam-JA-Yomi", "CC-BY-4.0"))
    for r in map(json.loads, open(GOLD / "ja_g2pbench.jsonl", encoding="utf-8")):
        w = r["target"]
        if r["surface"].count(w) == 1 and tts_ready(r["surface"], "ja"):
            sents[w][r["reading_expected"]].append((r["surface"], r["surface"].index(w), "ja-tts-g2p-bench", "CC-BY-SA-4.0"))
    for w in list(sents):       # a sentence filed under two readings of the word has no gold
        seen = collections.Counter(t for v in sents[w].values() for t in {x[0] for x in v})
        sents[w] = {r: [x for x in v if seen[x[0]] == 1] for r, v in sents[w].items()}
        sents[w] = {r: v for r, v in sents[w].items() if v}
    human = sorted(w for w, v in sents.items() if len(v) >= 2)
    from scripts.prep.wikt_heteronyms import usable_examples
    inv = json.loads((REPO / "results" / "_gop_bench" / "wikt" / "inv_ja.json").read_text())
    wikt = {}
    for w in sorted(inv):
        e = inv[w]
        if not e["lexical"] or w in sents:
            continue
        ue = {g: [x for x in v if tts_ready(x[0], "ja")] for g, v in usable_examples(e, w, "ja").items()}
        seen = collections.Counter(x[0] for v in ue.values() for x in v)
        ue = {g: [x for x in v if seen[x[0]] == 1] for g, v in ue.items()}   # filed under two readings: no gold
        rs = [g for g in e["groups"] if ue[g["id"]]]
        if len(rs) >= 2:
            wikt[w] = (rs[:2], ue)
    fill = sorted(wikt)
    rng.shuffle(fill)
    chosen = human + fill[:max(0, N_WORDS - len(human))]
    core = []
    for w in sorted(chosen):
        if w in sents:
            readings = [{"id": f"r{i + 1}", "pron": r, "gloss": ""} for i, r in enumerate(sorted(sents[w]))]
            for r in sorted(sents[w]):
                rid = next(x["id"] for x in readings if x["pron"] == r)
                for text, s, src, lic in upto(rng, sents[w][r], JA_PER_READING):
                    core.append(item("ja", w, readings, rid, text, s, s + len(w), src, lic))
        else:
            groups, ue = wikt[w]
            readings = [{"id": f"r{i + 1}", "pron": g["keys"][0], "gloss": "; ".join(g["glosses"][:2])}
                        for i, g in enumerate(groups)]
            for i, g in enumerate(groups):
                for text, s, t in upto(rng, ue[g["id"]], JA_PER_READING):
                    core.append(item("ja", w, readings, f"r{i + 1}", text, s, t, "English Wiktionary usage example",
                                     "CC-BY-SA-4.0"))
    modern = ja_modern(core)
    aozora = ja_aozora(core + modern)
    items = pair_up(core + modern + aozora, JA_MAX_PAIRS)
    return items, {"human_words": len(human), "wiktionary_fill_candidates": len(fill), "core_sentences": len(core),
                   "modern_sentences": len(modern), "aozora_sentences": len(aozora),
                   "paired_items_from_modern": sum(1 for i in items if i["source"].startswith("human-labelled")),
                   "paired_items_from_aozora": sum(1 for i in items if i["source"].startswith("Aozora")),
                   "max_pairs_per_word": JA_MAX_PAIRS}


#: Fixed 2026-11-05, before any Qwen label of the pool existed; the third labeler changed from MiMo-V2.5-Pro to
#: GLM-5.3-Flash on 2026-11-05, after Qwen's pool labels and before any GLM pool label, because Zyphra Cloud served no
#: MiMo for hours (404 "Upstream service unavailable"). GLM's ja-v3 accuracy on the human gold sets is in
#: labeler_gold_<set>_glm-5.3-flash_ja-v3.json.
#: Changed 2026-12-12 (owner's decision): OpenJTalk no longer has to agree. Its agreement starved the rarer reading
#: of most words (478 kept sentences, 124 of them paired) and favoured the readings a G2P front end gets right, so
#: systems that read through OpenJTalk scored higher on these items for that reason. The gold is now the
#: transcriber's reading confirmed by both LLM labellers.
AOZORA_RULE = (
    "Aozora growth of the ja set: candidates are labeler_gold ja-aozora-pool (NDL furigana corpus, the reading a human "
    "Braille transcriber wrote, mapped to yomikata's options; TTS-ready, deduplicated, <= 30 per option); a candidate "
    "is kept only when Qwen3.8-27B (reasoning, ja-v3) and GLM-5.3-Flash (ja-v3) both choose the transcriber's option "
    "(until 2026-12-12 OpenJTalk had to choose it too); words whose options merge spelling variants ('あす / あした') "
    "are left out; <= 30 kept sentences per reading, in the pool's seeded order. A word new to the set needs >= 2 "
    "readings with a kept sentence; for a word already in it, a kept sentence joins the reading with the same kana "
    "(labeler_gold.kana_key) and is dropped if the word has no such reading. Unchecked gold: reported apart (source "
    "'Aozora').")
AOZORA_PER_READING = 30
AOZORA_SOURCE = "Aozora (NDL furigana) ∧ Qwen ∧ GLM"
#: A word's pairs in the ja set: the growth above would otherwise let a few words (骨, 米, 表) fill it.
JA_MAX_PAIRS = 30


def ja_aozora(core):
    """Items added to the ja set by AOZORA_RULE."""
    from scripts.analysis import labeler_gold as L
    out = L.OUT
    pool = [json.loads(l) for l in open(out / "items_ja-aozora-pool.jsonl", encoding="utf-8")]
    q = [json.loads(l)["pred"] for l in open(out / "preds_ja-aozora-pool_think_ja-v3.jsonl", encoding="utf-8")]
    m = [json.loads(l)["pred"] for l in open(out / "preds_ja-aozora-pool_glm-5.3-flash_ja-v3.jsonl", encoding="utf-8")]
    taken = {it["text"] for it in core}
    kept = collections.defaultdict(lambda: collections.defaultdict(list))   # word -> option id -> [pool item]
    for it, a, b in zip(pool, q, m):
        if any(" / " in x["pron"] for x in it["options"]) or it["sentence"] in taken:
            continue
        if a == b == it["gold"] and len(kept[it["word"]][it["gold"]]) < AOZORA_PER_READING:
            kept[it["word"]][it["gold"]].append(it)
            taken.add(it["sentence"])          # a sentence serves one word (the gold kana file is keyed by sentence)
    core_readings = {it["word"]: it["readings"] for it in core}
    items = []
    for w in sorted(kept):
        opts = {x["id"]: x["pron"] for x in next(iter(kept[w].values()))[0]["options"]}
        if w in core_readings:
            by_key = {L.kana_key(r["pron"]): r["id"] for r in core_readings[w]}
            readings = core_readings[w]
            pairs = [(by_key[L.kana_key(opts[oid])], its) for oid, its in kept[w].items()
                     if L.kana_key(opts[oid]) in by_key]
        else:
            if len(kept[w]) < 2:
                continue
            ids = sorted(kept[w])
            readings = [{"id": f"r{i + 1}", "pron": opts[oid], "gloss": ""} for i, oid in enumerate(ids)]
            pairs = [(f"r{i + 1}", kept[w][oid]) for i, oid in enumerate(ids)]
        for rid, its in sorted(pairs):
            for it in its:
                items.append(item("ja", w, readings, rid, it["sentence"], it["start"], it["end"],
                                  AOZORA_SOURCE, "No Copyright (NDL)"))
    return items


#: Licence of each human-labelled modern source (labeler_gold ja-modern `type`).
JA_MODERN_LICENSE = {"Tatoeba editor reading": "CC-BY-2.0-FR (Tatoeba)", "JSUT uttered kana": "CC-BY-SA-4.0 (JSUT)",
                     "KWDLC hand-corrected": "KWDLC licence (Kyoto University)"}


def ja_modern(core):
    """Items added from labeler_gold ja-modern: modern sentences whose reading a person fixed (a Tatoeba editor, the
    kana a JSUT speaker uttered, a KWDLC annotator), TTS-ready, the word once in the sentence, not already in the
    set; each joins the reading of its word with the same kana, and is dropped when the word is not in the set or
    has no such reading. Human gold: reported under its own source."""
    from scripts.analysis import labeler_gold as L
    readings = {it["word"]: it["readings"] for it in core}
    taken = {it["text"] for it in core}
    items = []
    for it in map(json.loads, open(L.OUT / "items_ja-modern.jsonl", encoding="utf-8")):
        w, text = it["word"], it["sentence"]
        if w not in readings or text in taken or text.count(w) != 1 or not tts_ready(text, "ja"):
            continue
        pron = next(x["pron"] for x in it["options"] if x["id"] == it["gold"])
        by_key = {L.kana_key(r["pron"]): r["id"] for r in readings[w]}
        if L.kana_key(pron) not in by_key:
            continue
        taken.add(text)
        items.append(item("ja", w, readings[w], by_key[L.kana_key(pron)], text, it["start"], it["end"],
                          f"human-labelled modern text ({it['type']})",
                          JA_MODERN_LICENSE.get(it["type"], "see source")))
    return items


def de():
    from scripts.analysis import labeler_gold as L
    from scripts.prep.wikt_heteronyms import inv_path, usable_examples
    lang = "de"
    rng = random.Random(f"hetero:{lang}")
    inv = json.loads(inv_path(lang, "native").read_text())

    def keep(w, e):
        cs = [{L.coarse_de(k) for k in g["keys"]} for g in e["groups"]]
        return len(re.sub(r"\W", "", w)) > 2 and all(not (a & b) for i, a in enumerate(cs) for b in cs[i + 1:])

    cand = {}
    for w in sorted(inv):
        e = dict(inv[w])
        e["groups"] = [g for g in e["groups"] if not L.acronym(g) and not g.get("proper")]
        if len(e["groups"]) < 2 or any(g["form_of"] for g in e["groups"]) \
                or any(g.get("sub") for g in e["groups"]) or not keep(w, e):
            continue
        ue = {gid: [x for x in xs if tts_ready(x[0], lang)] for gid, xs in usable_examples(e, w, lang).items()}
        rs = [g for g in e["groups"] if len(ue[g["id"]]) >= 2]
        if len(rs) >= 2:
            cand[w] = (rs[:2], ue)
    words = sorted(cand)
    rng.shuffle(words)
    if len(words) > N_WORDS:    # keep the words with the most in-the-wild audio (Granary, CC-BY); ties stay random
        from scripts.prep import wikt_heteronyms as W
        hits = collections.Counter()
        W.count_hits(W.granary_texts(lang), set(words), lang, hits)
        words.sort(key=lambda w: -hits[w])
    items = []
    for w in sorted(words[:N_WORDS]):
        groups, ue = cand[w]
        readings = [{"id": f"r{i + 1}", "pron": g["keys"][0], "ipa": g["keys"][0].replace("R", "ʁ"),
                     "gloss": "; ".join(g["glosses"][:2])} for i, g in enumerate(groups)]
        for i, g in enumerate(groups):
            text, s, t = rng.choice(ue[g["id"]])
            items.append(item(lang, w, readings, f"r{i + 1}", text, s, t, f"{lang}.wiktionary usage example",
                              "CC-BY-SA-4.0"))
    return items, {"candidates": len(words)}


def coverage(n_tars=8):
    """Projected in-the-wild hits per staged word: transcripts with the word exactly once in a 1-30 s segment, from
    Emilia (a sample of `n_tars` tars per language, scaled by the tar count; CC-BY-NC) and, for de, the full
    Granary/YODAS ASR manifests (CC-BY). Chinese counts are split by reading with g2pM when it is importable (its
    reading of the segment, not a label); for the other languages the reading split needs the labeler."""
    from scripts.prep import wikt_heteronyms as W
    res = {}
    try:
        from g2pM import G2pM
        g2p = G2pM()
    except ImportError:
        g2p = None
    for lang in ("zh", "ja", "de"):
        items = [json.loads(l) for l in open(OUT / f"{lang}.jsonl", encoding="utf-8")]
        words = {it["word"].lower() for it in items}
        counts, per_reading = collections.Counter(), collections.defaultdict(collections.Counter)
        total = len(list((W.EMILIA / lang.upper()).glob("*.tar")))
        scale = total / min(n_tars, total)
        for t in W.emilia_texts(lang, n_tars):
            tl = W.plain(t, lang).lower()
            if lang in W.NO_SPACE:
                for w in words:
                    if tl.count(w) == 1:
                        counts[w] += scale
                        if lang == "zh" and g2p is not None and len(w) == 1:
                            p = g2p(t, tone=True, char_split=True)
                            if len(p) == len(t):
                                per_reading[w][p[t.index(w)]] += scale
            else:
                c = collections.Counter(W.TOKEN_RE.findall(tl))
                for w in words:
                    if c.get(w) == 1:
                        counts[w] += scale
        gran = collections.Counter()
        if lang == "de":
            W.count_hits(W.granary_texts(lang), words, lang, gran)
        byword = {w: {"emilia_projected": round(counts[w]), "granary": gran[w],
                      **({"emilia_by_reading_g2pM": {r: round(v) for r, v in per_reading[w].items()}} if w in per_reading else {})}
                  for w in sorted(words)}
        enough = [w for w, v in byword.items() if v["emilia_projected"] + v["granary"] >= 40]
        res[lang] = {"emilia_tars": f"{min(n_tars, total)}/{total}", "words": len(words), "ge40_hits": len(enough),
                     "per_word": byword}
        if lang == "zh" and per_reading:
            res[lang]["both_top2_readings_ge20"] = sum(
                1 for w in words if len(per_reading[w]) >= 2 and sorted(per_reading[w].values())[-2] >= 20)
        print(lang, {k: v for k, v in res[lang].items() if k != "per_word"}, flush=True)
    (OUT / "coverage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def main():
    if sys.argv[1:] == ["coverage"]:
        return coverage()
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT), help="where <lang>.jsonl and summary.json go (default: the live "
                                                    "assets/gop/hetero_sets; another folder stages a rebuild)")
    ap.add_argument("--langs", nargs="+", default=["zh", "ja", "de"], choices=["zh", "ja", "de"])
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = (json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
               if (out_dir / "summary.json").is_file() else {})
    for lang, fn in (("zh", zh), ("ja", ja), ("de", de)):
        if lang not in args.langs:
            continue
        items, info = fn()
        with open(out_dir / f"{lang}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        summary[lang] = {**info, "words": len({i["word"] for i in items}), "items": len(items),
                         "pairs": len({(i["word"], i["pair"]) for i in items}),
                         "sources": dict(collections.Counter(i["source"] for i in items))}
        print(lang, json.dumps(summary[lang], ensure_ascii=False))
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
