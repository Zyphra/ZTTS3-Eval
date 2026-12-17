#!/usr/bin/env python3
"""Validate the heteronym sense labeler against human-labelled sentences in languages other than English.

WHD's human labels are what let the English labeler be held to >= 0.975 (2.5th bootstrap percentile) before it labelled
anything. This applies the same bar, with the same frozen labeler and the language-general prompt of
scripts/prep/wikt_heteronyms.py (`wikt-sense-v1`), to external human-labelled sets:

  ru-stoliar   RussianHomographDataset (iv-stoliar, GPL-3.0; contexts from the Russian National Corpus, annotated by
               hand): 56 homograph pairs + 1 triad, 85k contexts. Lexical (за́мок / замо́к, incl. inflected forms),
               mixed (берег / берёг) and intraparadigmatic (до́ма / дома́) homographs.

The data stays under results/_gop_bench/ (it is not redistributed); only aggregate scores are written to assets/gop/.
The sentence is given as normally written: stress marks removed and ё written е (ё would reveal берёг).

  items     balanced sample: <= PER_READING contexts per (homograph form, reading), word occurring once -> items_<set>.jsonl
  validate  label the items with the served LLM, accuracy + 95% bootstrap CI vs the 0.975 bar -> assets/gop/labeler_gold_<set>.json
            (--thinking: the same prompt with the model's reasoning on -> labeler_gold_<set>_think.json;
            --prompt abstain-v1 --split dev|test: the labeler may answer `unsure`, scored by ABSTAIN_RULE)

Homographs are split alternately (sorted) into dev and test, so a labeler configuration can be chosen on dev and its
accuracy read on test.
"""
import argparse
import collections
import csv
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "results" / "_gop_bench" / "labeler_gold"
RU = REPO / "results" / "_gop_bench" / "wikt" / "gold" / "RussianHomographDataset"
BAR = 0.975                  # 2.5th percentile; was 0.98 until the benchmark owner lowered it (2026-10-29)
SEED = 20261026

#: Fixed 2026-11-03, before any abstain-v1 label was produced.
ABSTAIN_RULE = (
    "abstain-v1 is wikt-sense-v1 plus an `unsure` answer; an abstained item gets no label, so the clip would not be used. "
    "It is scored by precision on answered items (an item still unparsed after the single re-ask counts as answered and "
    "wrong) and coverage = answered / n, both under the same item bootstrap as wikt-sense-v1. Dev homographs are run "
    "first. Test is run only if dev precision is above the reasoning-on wikt-sense-v1 dev accuracy on the same items and "
    "dev coverage is >= 0.80. Test is read once: the labeler passes iff the 2.5th percentile of test precision is >= 0.975 "
    "and test coverage is >= 0.80. Coverage per (homograph, reading) is reported; a reading answered on < 50% of its "
    "items is flagged, because abstaining on one reading would bias the exemplars it labels.")
ABSTAIN_MIN_COVERAGE = 0.80
ABSTAIN_READING_FLAG = 0.50


def stress_key(form: str) -> str:
    """Accented spelling as `word+` notation: '+' after the stressed vowel; ё alone marks its own stress."""
    s = unicodedata.normalize("NFD", form.strip()).replace("\u0301", "+")
    s = unicodedata.normalize("NFC", s).replace("е\u0308", "ё")
    if "+" not in s and "ё" in s:
        s = s.replace("ё", "ё+", 1)
    return s.lower()


def ru_readings():
    """{lemma homograph: [{key, form, ipa, meaning}]} from homographs_info.tsv and села_info.tsv."""
    out = {}
    for name in ("homographs_info.tsv", "села_info.tsv"):
        with open(RU / name, encoding="utf-8") as f:
            for x in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                rs = []
                for k in ("First", "Second", "Third"):
                    p = x.get(f"{k}Pronunciation")
                    if p and p.strip() not in ("", "-"):
                        form, _, ipa = p.strip().partition(" ")
                        rs.append({"key": stress_key(form), "form": form, "ipa": ipa.strip("/ "),
                                   "meaning": x[f"{k}Meaning"].strip(), "type": x["HomographType"]})
                out[x["Homograph"]] = rs
    return out


def ru_items(per_reading):
    from scripts.prep.wikt_heteronyms import plain
    per_reading = per_reading or 50
    readings = ru_readings()
    pools = collections.defaultdict(list)
    skipped = collections.Counter()
    for f in sorted(RU.glob("**/*.tsv")):
        if f.name.endswith("_info.tsv"):
            continue
        rows = list(csv.DictReader(open(f, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
        lemma = f.stem
        if lemma not in readings:
            skipped["no_info"] += len(rows)
            continue
        rs = readings[lemma]
        for r in rows:
            lab = r["Label"].strip()
            if lab in ("1", "2", "3"):
                gold = int(lab) - 1
            else:
                keys = [x["key"] for x in rs]
                k = stress_key(lab)
                if k not in keys:
                    skipped["label_unmapped"] += 1
                    continue
                gold = keys.index(k)
            text = plain(r["Context"], "ru")
            tw = plain(r["TargetWord"], "ru")
            occ = [m.span() for m in re.finditer(r"(?<!\w)" + re.escape(tw) + r"(?!\w)", text)]
            if len(occ) != 1 or len(text) > 600:
                skipped["not_once_or_long"] += 1
                continue
            pools[(r["Homograph"], gold)].append({"sentence": text, "start": occ[0][0], "end": occ[0][1],
                                                  "word": plain(r["Homograph"], "ru"), "lemma": lemma,
                                                  "gold_idx": gold, "type": rs[0]["type"]})
    rng = random.Random(SEED)
    items = []
    for key in sorted(pools):
        pool = pools[key]
        items += rng.sample(pool, min(per_reading, len(pool)))
    for it in items:
        rs = readings[it["lemma"]]
        lex = it["word"] != it["lemma"]       # an inflected form of a lexical homograph: describe readings by lemma
        it["options"] = [{"id": f"r{i + 1}", "pos": ("lemma " if lex else "") + x["form"], "gloss": x["meaning"],
                          "pron": x["ipa"]} for i, x in enumerate(rs)]
        it["gold"] = f"r{it['gold_idx'] + 1}"
        it["lang"] = "ru"
    rng.shuffle(items)
    return items, skipped, {k: len(v) for k, v in pools.items()}


GOLD = REPO / "results" / "_gop_bench" / "wikt" / "gold"


def finish(items, rng, lang, opt_key="options"):
    """Gold option id, language tag, shuffled order (options are already in their final order)."""
    for it in items:
        it["lang"] = lang
        it["gold"] = next(o["id"] for o in it[opt_key] if o.get("is_gold"))
        for o in it[opt_key]:
            o.pop("is_gold", None)
    rng.shuffle(items)
    return items


def balanced(pools, per, rng):
    out = []
    for key in sorted(pools):
        out += rng.sample(pools[key], min(per, len(pools[key])))
    return out


def numbered_pinyin(syl: str) -> str | None:
    """`háng` -> `hang2`, `de` -> `de5`, `lǜ` -> `lu:4`; None for more than one syllable."""
    s = unicodedata.normalize("NFD", syl.strip().lower())
    tone = 5
    for mark, t in (("\u0304", 1), ("\u0301", 2), ("\u030c", 3), ("\u0300", 4)):
        if mark in s:
            tone = t
    s = s.replace("\u0308", ":")                                   # ü -> u:
    s = re.sub(r"[\u0300-\u036f]", "", s)
    return f"{s}{tone}" if re.fullmatch(r"[a-z:]+", s) else None


def zh_glosses():
    """{character: {numbered pinyin: English Wiktionary gloss}}."""
    gloss = collections.defaultdict(dict)
    inv = json.loads((REPO / "results" / "_gop_bench" / "wikt" / "inv_zh.json").read_text())
    for w, e in inv.items():
        if len(w) == 1:
            for g in e["groups"]:
                for k in g["keys"]:
                    n = numbered_pinyin(k)
                    if n and g["glosses"]:
                        gloss[w].setdefault(n, "; ".join(g["glosses"][:2]))
    return gloss


def zh_options(ch, cedict, gloss):
    """Label options of a character: its CC-CEDICT readings, glossed where English Wiktionary has the reading."""
    return [{"id": f"r{i + 1}", "pos": "character", "gloss": gloss[ch].get(c, ""), "pron": c}
            for i, c in enumerate(cedict[ch])]


def wikt_options(e):
    """Label options of a native-Wiktionary entry: every reading group but acronyms and proper names."""
    groups = [g for g in e["groups"] if not acronym(g) and not g.get("proper")]
    return [{"id": f"r{i + 1}", "gid": g["id"], "pos": "/".join(g["pos"]), "gloss": "; ".join(g["glosses"][:3]),
             "pron": g["keys"][0]} for i, g in enumerate(groups)]


def label_options(lang, words):
    """{word: options} for labelling new sentences, built exactly as for the validated sets (zh-cpp, <lang>-wikt)."""
    if lang == "zh":
        import pickle
        cedict = pickle.load(open(GOLD / "cpp" / "digest_cedict.pkl", "rb"))
        gloss = zh_glosses()
        return {w: zh_options(w, cedict, gloss) for w in words}
    from scripts.prep.wikt_heteronyms import inv_path
    inv = json.loads(inv_path(lang, "native").read_text())
    return {w: [{k: v for k, v in o.items() if k != "gid"} for o in wikt_options(inv[w])] for w in words}


def zh_cpp_items(per_reading):
    """CPP test split (g2pM, Apache-2.0): Chinese Wikipedia sentences, one polyphonic character each, annotated by two
    native speakers choosing among the CC-CEDICT readings (disagreements dropped). Options are those CC-CEDICT readings,
    glossed from English Wiktionary where a reading matches."""
    import pickle
    per_reading = per_reading or 6
    cedict = pickle.load(open(GOLD / "cpp" / "digest_cedict.pkl", "rb"))
    gloss = zh_glosses()
    pools, skipped = collections.defaultdict(list), collections.Counter()
    for sent, lb in zip(open(GOLD / "cpp" / "test.sent", encoding="utf-8"), open(GOLD / "cpp" / "test.lb")):
        m = re.search("▁(.)▁", sent)
        ch, gold = m.group(1), lb.strip()
        cands = cedict.get(ch, [])
        if len(cands) < 2 or gold not in cands:
            skipped["gold_not_in_cedict_or_single"] += 1
            continue
        text = sent.strip().replace("▁", "")
        pools[(ch, gold)].append({"sentence": text, "start": m.start(), "end": m.start() + 1, "word": ch, "lemma": ch,
                                  "gold_reading": gold, "type": f"{len(cands)} readings"})
    rng = random.Random(SEED)
    items = balanced(pools, per_reading, rng)
    for it in items:
        it["options"] = [{**o, "is_gold": o["pron"] == it["gold_reading"]}
                         for o in zh_options(it["lemma"], cedict, gloss)]
    return finish(items, rng, "zh"), skipped, {k: len(v) for k, v in pools.items()}


def kata2hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def ja_bench_items(per_reading):
    """Word-level reading choice: Beam-JA-Yomi homograph sentences (CC-BY-4.0, readings approved by a native speaker)
    and ja-tts-g2p-bench (CC-BY-SA-4.0, expected vs alternative reading per item). Options are the readings, shuffled."""
    rng = random.Random(SEED)
    beam = [json.loads(l) for l in open(GOLD / "ja_beam.jsonl", encoding="utf-8")]
    beam = [r for r in beam if r["category"] == "homograph" and "=" in (r.get("note") or "")]
    readings = collections.defaultdict(set)
    for r in beam:
        w, rd = [x.strip() for x in r["note"].split(";")[0].split("=")]
        r["_w"], r["_rd"] = w, kata2hira(rd)
        readings[w].add(r["_rd"])
    items, skipped = [], collections.Counter()
    for r in beam:
        occ = [m.start() for m in re.finditer(re.escape(r["_w"]), r["text"])]
        if len(occ) != 1 or len(readings[r["_w"]]) < 2:
            skipped["beam"] += 1
            continue
        rds = sorted(readings[r["_w"]])
        items.append({"sentence": r["text"], "start": occ[0], "end": occ[0] + len(r["_w"]), "word": r["_w"],
                      "lemma": r["_w"], "type": "beam homograph",
                      "options": [{"id": f"r{i + 1}", "pos": "", "gloss": "", "pron": x, "is_gold": x == r["_rd"]}
                                  for i, x in enumerate(rds)]})
    for r in map(json.loads, open(GOLD / "ja_g2pbench.jsonl", encoding="utf-8")):
        occ = [m.start() for m in re.finditer(re.escape(r["target"]), r["surface"])]
        if len(occ) != 1 or not r.get("reading_alt"):
            skipped["g2pbench"] += 1
            continue
        rds = [r["reading_expected"], r["reading_alt"]]
        random.Random(f"{SEED}:{r['id']}").shuffle(rds)
        items.append({"sentence": r["surface"], "start": occ[0], "end": occ[0] + len(r["target"]), "word": r["target"],
                      "lemma": r["target"], "type": f"g2pbench {r['category']}",
                      "options": [{"id": f"r{i + 1}", "pos": "", "gloss": "", "pron": x,
                                   "is_gold": x == r["reading_expected"]} for i, x in enumerate(rds)]})
    return finish(items, rng, "ja"), skipped, {(it["lemma"], it["type"]): 1 for it in items}


def ja_kanji_items(per_reading):
    """Single-kanji readings in context (Zhang 2023, CC-BY-SA-4.0; UD Japanese-GSD sentences, one annotator): 26 kanji,
    all splits. Options are the readings the annotation uses for that kanji."""
    per_reading = per_reading or 40
    rows = []
    for f in sorted((GOLD / "ja_kanji" / "data").glob("*/*.tsv")):
        with open(f, encoding="utf-8") as fh:
            rows += [x for x in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE) if x.get("reading")]
    readings = collections.defaultdict(set)
    for x in rows:
        readings[x["kanji"]].add(x["reading"].strip())
    pools, skipped = collections.defaultdict(list), collections.Counter()
    for x in rows:
        toks = x["sentence"].split(" ")
        i = int(x["index"]) - 1                                # 1-based token index
        if i >= len(toks) or x["kanji"] not in toks[i] or len(readings[x["kanji"]]) < 2:
            skipped["index_mismatch_or_single"] += 1
            continue
        start = sum(len(t) for t in toks[:i]) + toks[i].index(x["kanji"])
        pools[(x["kanji"], x["reading"].strip())].append(
            {"sentence": "".join(toks), "start": start, "end": start + 1, "word": x["kanji"], "lemma": x["kanji"],
             "gold_reading": x["reading"].strip(), "type": "kanji in context"})
    rng = random.Random(SEED)
    items = balanced(pools, per_reading, rng)
    for it in items:
        rds = sorted(readings[it["lemma"]])
        it["options"] = [{"id": f"r{i + 1}", "pos": "kanji reading", "gloss": "", "pron": x,
                          "is_gold": x == it["gold_reading"]} for i, x in enumerate(rds)]
    return finish(items, rng, "ja"), skipped, {k: len(v) for k, v in pools.items()}


def ja_joyo_items(per_reading):
    """The Joyo Kanji Yomi Benchmark's gold (sbintuitions, MIT; native-speaker-verified): the reading of the target
    kanji in each sentence. Kanji with >= 2 readings in the benchmark, the kanji once in the sentence; options are
    that kanji's readings as the benchmark keys them (on'yomi in katakana, kun'yomi in hiragana with okurigana:
    固 = コ / かたい / かたまる / かためる). Default one sentence per (kanji, reading), seeded."""
    per_reading = per_reading or 1
    rows = [json.loads(l) for l in open(REPO / "vendor" / "joyo_kanji_yomi" / "common_kanji_source.jsonl",
                                        encoding="utf-8")]
    readings = collections.defaultdict(set)
    for r in rows:
        kanji, reading, _ = r["key"].rsplit("_", 2)
        readings[kanji].add(reading)
    pools, skipped = collections.defaultdict(list), collections.Counter()
    for r in rows:
        kanji, reading, _ = r["key"].rsplit("_", 2)
        s = r["normalized_text"]
        if len(readings[kanji]) < 2 or s.count(kanji) != 1:
            skipped["single_reading_or_not_once"] += 1
            continue
        i = s.index(kanji)
        pools[(kanji, reading)].append({"sentence": s, "start": i, "end": i + 1, "word": kanji, "lemma": kanji,
                                        "gold_reading": reading, "joyo_key": r["key"], "type": "joyo kanji"})
    rng = random.Random(SEED)
    items = balanced(pools, per_reading, rng)
    for it in items:
        rds = sorted(readings[it["lemma"]])
        it["options"] = [{"id": f"r{i + 1}", "pos": "kanji reading", "gloss": "", "pron": x,
                          "is_gold": x == it["gold_reading"]} for i, x in enumerate(rds)]
    return finish(items, rng, "ja"), skipped, {k: len(v) for k, v in pools.items()}


JA_MORE = GOLD / "ja_more"
_VOWEL_OF = {c: v for v, cs in {"a": "あかさたなはまやらわがざだばぱ", "i": "いきしちにひみりぎじぢびぴ",
                                "u": "うくすつぬふむゆるぐずづぶぷ", "e": "えけせてねへめれげぜでべぺ",
                                "o": "おこそとのほもよろごぞどぼぽ"}.items() for c in cs}


def kana_key(s):
    """Hiragana as pronounced: long vowels spelled out (ー, おう, えい), を ぢ づ as お じ ず; Braille kana and dictionary
    kana of one reading then compare equal (とーじ = とうじ)."""
    s = re.sub(r"[^ぁ-ゖー]", "", kata2hira(s)).replace("を", "お").replace("ぢ", "じ").replace("づ", "ず")
    out = []
    for c in s:
        pv = ({"ゃ": "a", "ゅ": "u", "ょ": "o"}.get(out[-1]) or _VOWEL_OF.get(out[-1])) if out else None
        if c == "ー" and pv:
            c = {"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お"}[pv]
        elif (c == "う" and pv == "o") or (c == "い" and pv == "e"):
            c = {"o": "お", "e": "え"}[pv]
        out.append(c)
    return "".join(out)


def ja_heteronym_options():
    """yomikata's 130 heteronymous forms (MIT) as reading options, by two rules fixed before any labeler ran on them:
    readings whose first JMdict gloss is the same are variants of one word and form one option (明日 あす / あした,
    故郷 こきょう / ふるさと, 角 かど / すみ), since either is an acceptable reading; readings JMdict does not list for
    that spelling are dropped (表 あら, 係 かか: verb and adjective stems whose okurigana decides the reading).
    -> ({form: [[readings of one option], ...]}, {form: {kana_key(reading): option index}})"""
    from scripts.prep.wikt_heteronyms import jmdict_glosses
    het = json.loads((JA_MORE / "yomikata_heteronyms.json").read_text(encoding="utf-8"))
    jm = jmdict_glosses()

    def gloss(w, r):
        return jm.get((w, r)) or jm.get((w, r.replace("ぢ", "じ").replace("づ", "ず")))
    options = {}
    for w, rs in het.items():
        opts = []
        for r in rs:
            g = gloss(w, r)
            if not g:
                continue
            same = next((o for o in opts if gloss(w, o[0])[0] == g[0]), None)
            (same.append(r) if same is not None else opts.append([r]))
        options[w] = opts
    return options, {w: {kana_key(r): i for i, o in enumerate(opts) for r in o} for w, opts in options.items()}


def ja_finish(pools, options, per_reading, min_per_option):
    """Options with >= min_per_option sentences, forms with >= 2 such options, <= per_reading sentences per option."""
    usable = {k: v for k, v in pools.items() if len(v) >= min_per_option}
    n_opts = collections.Counter(w for w, _ in usable)
    usable = {k: v for k, v in usable.items() if n_opts[k[0]] >= 2}
    rng = random.Random(SEED)
    items = balanced(usable, per_reading, rng)
    for it in items:
        kept = sorted(oi for w, oi in usable if w == it["lemma"])
        it["options"] = [{"id": f"r{j + 1}", "pos": "", "gloss": "", "pron": " / ".join(options[it["lemma"]][oi]),
                          "is_gold": oi == it["gold_opt"]} for j, oi in enumerate(kept)]
        del it["gold_opt"]
    return finish(items, rng, "ja"), {k: len(v) for k, v in usable.items()}


def ja_aozora_items(per_reading):
    """Word-level heteronyms in context, read by people: the NDL furigana corpus (huriganacorpus-aozora, "No Copyright";
    1,944 Aozora Bunko works, 1.5M sentences of literature, mostly Meiji to early Showa). Each kanji token carries the
    reading a human Braille transcriber wrote, aligned to the print text by dictionary matching. Options:
    ja_heteronym_options. Kept: the form once in an 8-150 character sentence, as a kanji token of its own (so not inside
    a longer compound); options with >= 10 such sentences. Sources (results/_gop_bench/wikt/gold/ja_more):
      https://lab.ndl.go.jp/dataset/huriganacorpus/aozora_dataset.zip -> aozora/
      https://raw.githubusercontent.com/passaglia/yomikata/main/yomikata/config/heteronyms.json -> yomikata_heteronyms.json
    """
    pools, skipped = aozora_pools(lambda s: 8 <= len(s) <= 150)
    items, used = ja_finish(pools, ja_heteronym_options()[0], per_reading or 10, 10)
    return items, skipped, used


def aozora_pools(keep_sentence):
    """{(form, option index): [item]} of every Aozora kanji token of a yomikata form, the form once in a sentence that
    `keep_sentence` accepts, the transcriber's reading mapped to its option (see ja_aozora_items)."""
    options, key_to_opt = ja_heteronym_options()
    pools, skipped = collections.defaultdict(list), collections.Counter()
    for f in sorted((JA_MORE / "aozora" / "aozora_dataset").glob("*/*/*.txt")):
        sent = None
        for line in open(f, encoding="utf-8", errors="replace"):
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            if p[2] == "[入力文]":
                sent = p[0]
                continue
            if p[2] != "漢字" or p[0] not in options or not sent:
                continue
            if sent.count(p[0]) != 1 or not keep_sentence(sent):
                skipped["not_once_or_length"] += 1
                continue
            oi = key_to_opt[p[0]].get(kana_key(p[1]))
            if oi is None:
                skipped["reading_not_listed"] += 1
                continue
            s = sent.index(p[0])
            pools[(p[0], oi)].append({"sentence": sent, "start": s, "end": s + len(p[0]), "word": p[0], "lemma": p[0],
                                      "type": "aozora braille", "gold_opt": oi, "work": f.parent.name})
    return pools, skipped


def ja_aozora_pool_items(per_reading):
    """Candidates for growing the Japanese `homograph` set (scripts/prep/build_hetero_candidates.py ja_aozora): the
    Aozora pools of ja_aozora_items with the TTS-ready rule of the staged sets, deduplicated, <= `per_reading` (30)
    per option, options with >= 10 sentences. Not a labeler check: the transcriber's reading is the candidate gold,
    kept only where Qwen, MiMo and OpenJTalk all agree with it."""
    from scripts.prep.build_hetero_candidates import tts_ready
    pools, skipped = aozora_pools(lambda s: tts_ready(s, "ja"))
    for k, v in pools.items():
        seen = set()
        pools[k] = [x for x in v if not (x["sentence"] in seen or seen.add(x["sentence"]))]
    items, used = ja_finish(pools, ja_heteronym_options()[0], per_reading or 30, 10)
    return items, skipped, used


def ja_modern_items(per_reading):
    """Word-level heteronyms in modern text, three small human-labelled sources (results/_gop_bench/wikt/gold/ja_more):
      Tatoeba / Tanaka corpus (CC-BY 2.0 FR): the reading an editor wrote on the word in the B-line index
        (http://ftp.edrdg.org/pub/Nihongo/examples.utf.gz)
      KWDLC (web document leads; readings hand-corrected; no licence file, kept local): the morpheme's reading
        (git clone https://github.com/ku-nlp/KWDLC)
      JSUT basic5000 (CC-BY-SA 4.0): the kana actually uttered (jsut-label text_kana kana_level2); the form's reading
        is the one option whose kana occurs in it (git clone https://github.com/sarulab-speech/jsut-label)
    Options: ja_heteronym_options. Kept: the form once in the sentence; options with >= 3 sentences."""
    import gzip
    import yaml
    options, key_to_opt = ja_heteronym_options()
    pools, skipped = collections.defaultdict(list), collections.Counter()

    def add(sent, form, reading_key, source):
        oi = key_to_opt[form].get(reading_key)
        if sent.count(form) != 1 or oi is None:
            skipped[f"{source}: not_once_or_reading_not_listed"] += 1
            return
        s = sent.index(form)
        pools[(form, oi)].append({"sentence": sent, "start": s, "end": s + len(form), "word": form, "lemma": form,
                                  "type": source, "gold_opt": oi})
    sent = None
    for line in gzip.open(JA_MORE / "examples.utf.gz", "rt", encoding="utf-8"):
        if line.startswith("A: "):
            sent = line[3:].split("\t")[0]
        elif line.startswith("B: ") and sent:
            for tok in line[3:].split():
                m = re.match(r"([^(\[{~]+)(?:\(([^)]+)\))?(?:\[\d+\])?(?:\{([^}]+)\})?", tok)
                if m and m.group(1) in options and m.group(2) and (m.group(3) or m.group(1)) == m.group(1):
                    add(sent, m.group(1), kana_key(m.group(2)), "tatoeba editor reading")
    for f in sorted((JA_MORE / "KWDLC" / "knp").glob("*/*.knp")):
        morphs = []
        for line in open(f, encoding="utf-8"):
            if line.startswith("EOS"):
                text = "".join(m[0] for m in morphs)
                for surf, rd in morphs:
                    if surf in options:
                        add(text, surf, kana_key(rd), "KWDLC hand-corrected")
                morphs = []
            elif not line.startswith(("#", "*", "+")):
                p = line.split(" ")
                if len(p) > 2:
                    morphs.append((p[0], p[1]))
    for v in yaml.safe_load(open(JA_MORE / "jsut-label" / "text_kana" / "basic5000.yaml", encoding="utf-8")).values():
        text, kana = v.get("text_level2", ""), kana_key(v.get("kana_level2", ""))
        for form in options:
            if form in text:
                hit = [k for k in key_to_opt[form] if k and k in kana]
                if len({key_to_opt[form][k] for k in hit}) == 1:
                    add(text, form, hit[0], "JSUT uttered kana")
    items, used = ja_finish(pools, options, per_reading or 10, 3)
    return items, skipped, used


def fr_category_words():
    p = GOLD / "fr_homographes_non_homophones.txt"
    if not p.exists():
        import gzip
        ws = set()
        with gzip.open(REPO / "results" / "_gop_bench" / "wikt" / "native" / "fr-extract.jsonl.gz", "rt",
                       encoding="utf-8") as f:
            for l in f:
                if "Homographes non homophones en français" in l:
                    d = json.loads(l)
                    if d.get("lang_code") == "fr" and "Homographes non homophones en français" in d.get("categories", []):
                        ws.add(d["word"].lower())
        p.write_text("\n".join(sorted(ws)) + "\n")
    return {w for w in p.read_text().split("\n") if w}


def coarse_de(k):
    """Vowel length / tenseness and glottal-stop notation folded: keys equal under this are notation variants."""
    k = k.replace("ː", "").replace("ʔ", "")
    return k.translate(str.maketrans({"ɛ": "e", "ɪ": "i", "ʊ": "u", "ɔ": "o", "ʏ": "y", "œ": "ø", "ə": "e"}))


def acronym(g):
    """A group spelled only in capitals (DE, MIT): an abbreviation that the case-folded page key merged with a word."""
    return all(sum(c.isupper() for c in w) >= 2 and w == w.upper() for w in g.get("spellings", ["x"]))


def wikt_items(lang, per_reading, keep, inflected=False):
    """Usage examples of the native Wiktionary edition, each under the reading it illustrates (human-written,
    bold headword), for the heteronyms `keep(word, entry)` accepts. Acronym readings are dropped; groups that are only
    inflected forms are kept when `inflected` (curated lists, where verb forms such as « couvent » are the point)."""
    from scripts.prep.wikt_heteronyms import inv_path, usable_examples
    per_reading = per_reading or 10
    inv = json.loads(inv_path(lang, "native").read_text())
    pools, skipped = collections.defaultdict(list), collections.Counter()
    for w in sorted(inv):
        e = dict(inv[w])
        e["groups"] = [g for g in e["groups"] if not acronym(g) and not g.get("proper")]
        lexical = not any(g["form_of"] for g in e["groups"]) or inflected
        if len(e["groups"]) < 2 or not lexical or any(g.get("sub") for g in e["groups"]) or not keep(w, e):
            skipped["filtered"] += 1
            continue
        ue = usable_examples(e, w, lang)
        if sum(1 for v in ue.values() if v) < 2:
            skipped["examples_lt2_readings"] += 1
            continue
        opts = wikt_options(e)
        for o in opts:
            for text, s, t in ue[o["gid"]]:
                pools[(w, o["id"])].append({"sentence": text, "start": s, "end": t, "word": w, "lemma": w,
                                            "gold_id": o["id"], "type": "stress" if e["stress_only"] else "segmental",
                                            "options": [dict(x) for x in opts]})
    rng = random.Random(SEED)
    items = balanced(pools, per_reading, rng)
    for it in items:
        for o in it["options"]:
            o["is_gold"] = o["id"] == it["gold_id"]
            o.pop("gid", None)
    return finish(items, rng, lang), skipped, {k: len(v) for k, v in pools.items()}


def fr_wikt_items(per_reading):
    """French: fr.wiktionary examples on words in the editors' category « Homographes non homophones en français »."""
    words = fr_category_words()
    return wikt_items("fr", per_reading, lambda w, e: w in words, inflected=True)


def de_wikt_items(per_reading):
    """German: de.wiktionary examples; no curated heteronym list exists, so pairs whose readings differ only in vowel
    length / tenseness or glottal-stop notation (transcription variants) are dropped."""
    def keep(w, e):
        cs = [{coarse_de(k) for k in g["keys"]} for g in e["groups"]]
        return all(not (a & b) for i, a in enumerate(cs) for b in cs[i + 1:])
    return wikt_items("de", per_reading, keep)


SETS = {"ru-stoliar": ru_items, "zh-cpp": zh_cpp_items, "ja-bench": ja_bench_items, "ja-kanji": ja_kanji_items,
        "ja-aozora": ja_aozora_items, "ja-aozora-pool": ja_aozora_pool_items, "ja-modern": ja_modern_items,
        "ja-joyo": ja_joyo_items, "fr-wikt": fr_wikt_items, "de-wikt": de_wikt_items}


def cmd_items(a):
    OUT.mkdir(parents=True, exist_ok=True)
    items, skipped, pools = SETS[a.set](a.per_reading)
    with open(OUT / f"items_{a.set}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{a.set}: {len(items)} items from {len(pools)} (form, reading) pools, {len({i['lemma'] for i in items})} "
          f"homographs; skipped {dict(skipped)}")


def cmd_validate(a):
    from scripts.prep.prelabel_whd_senses import MODEL_REV, bootstrap_ci
    from utils.llm_client import DEFAULT_BASE_URL, LocalLLM, zyphra_llm
    from scripts.prep.wikt_heteronyms import ABSTAIN_PROMPT, PROMPT_VERSION, UNSURE, build_prompt, parse_reply
    items = [json.loads(l) for l in open(OUT / f"items_{a.set}.jsonl", encoding="utf-8")]
    lemmas = sorted({it["lemma"] for it in items})
    for it in items:
        it["split"] = "dev" if lemmas.index(it["lemma"]) % 2 == 0 else "test"
    abstain = a.prompt == ABSTAIN_PROMPT
    if abstain and a.split == "all":
        raise SystemExit(f"--prompt {ABSTAIN_PROMPT} runs --split dev first, then --split test (ABSTAIN_RULE)")
    if a.provider == "zyphra":      # a cloud reasoning model: always thinks, effort is the provider's default
        a.thinking = True
        llm = zyphra_llm(a.model)
        tag = f"{a.set}_{a.model.split('/')[-1].lower()}"
    else:
        llm = LocalLLM(a.base_url or DEFAULT_BASE_URL, a.model, max_workers=64, thinking=a.thinking,
                       max_tokens=6000 if a.thinking else 400)
        tag = f"{a.set}_think" if a.thinking else a.set
    base_tag = tag
    if a.prompt != PROMPT_VERSION:
        tag += f"_{a.prompt}"
    if a.split != "all":
        tag += f"_{a.split}"
    if abstain:
        # the reference: the same labeler without the way out, on the same items
        ref = [json.loads(l)["pred"] for l in open(OUT / f"preds_{base_tag}.jsonl", encoding="utf-8")]
        ref_dev = [int(p == it["gold"]) for p, it in zip(ref, items) if it["split"] == "dev"]
        ref_dev_acc = sum(ref_dev) / len(ref_dev)
        if a.split == "test":
            dev_path = REPO / "assets" / "gop" / f"labeler_gold_{tag[:-len('test')]}dev.json"
            if not dev_path.exists() or not json.loads(dev_path.read_text())["goes_to_test"]:
                raise SystemExit(f"{dev_path.name}: dev missing or did not clear ABSTAIN_RULE; test stays unread")
    items = [it for it in items if a.split in ("all", it["split"])]
    bs = 5 if a.thinking else 10

    def parse(text, chunk):
        return parse_reply(text, chunk, allow_unsure=abstain)
    if a.reuse:                                    # first-pass labels of a finished run, in item order
        preds = [json.loads(l)["pred"] for l in open(OUT / f"preds_{tag}.jsonl", encoding="utf-8")]
    else:
        hs = [(items[k:k + bs], llm.submit(build_prompt(items[k:k + bs], a.prompt))) for k in range(0, len(items), bs)]
        preds = []
        for chunk, h in hs:
            try:
                preds += parse(h.wait(), chunk)
            except Exception:  # noqa: BLE001
                preds += [None] * len(chunk)
    # A reply without a usable answer (format slip, or reasoning that ran out of tokens) is asked again on its own;
    # labels that parsed in the first pass are never re-asked. What still fails counts as wrong.
    unparsed_first = sum(p is None for p in preds)
    redo = [i for i, p in enumerate(preds) if p is None]
    hs = [(i, llm.submit(build_prompt([items[i]], a.prompt))) for i in redo]
    for i, h in hs:
        try:
            preds[i] = parse(h.wait(), [items[i]])[0]
        except Exception:  # noqa: BLE001
            pass
    answered = [p != UNSURE for p in preds]

    def stats(sel):
        """Accuracy (precision on answered items under abstain-v1) with its CI, over the items `sel` keeps."""
        h = [int(p == it["gold"]) for p, it, ans in zip(preds, items, answered) if ans and sel(it)]
        n = sum(1 for it in items if sel(it))
        lo_, hi_ = bootstrap_ci(h) if h else (0.0, 0.0)
        s = {"n": n, "acc": round(sum(h) / len(h), 4) if h else None, "ci": [round(lo_, 4), round(hi_, 4)]}
        if abstain:
            s |= {"answered": len(h), "coverage": round(len(h) / n, 4) if n else None}
        return s

    def group(key):
        g = collections.defaultdict(list)
        for p, it, ans in zip(preds, items, answered):
            g[it[key]].append((ans, p == it["gold"]))
        return {k: {"n": len(v), "acc": round(sum(c for ans, c in v if ans) / max(1, sum(ans for ans, _ in v)), 4),
                    **({"coverage": round(sum(ans for ans, _ in v) / len(v), 4)} if abstain else {})}
                for k, v in sorted(g.items())}
    whole = stats(lambda it: True)
    out = {"set": a.set, "model": f"{a.model}@{MODEL_REV.get(a.model, 'unpinned')}", "prompt_version": a.prompt,
           "temperature": 0, "split": a.split, "n": len(items), "n_homographs": len({it["lemma"] for it in items}),
           "acc": whole["acc"], "ci": whole["ci"],
           "unparsed_first_pass": unparsed_first, "unparsed": sum(p is None for p in preds), "bar": BAR,
           "passes_bar": whole["ci"][0] >= BAR, "provider": a.provider,
           "thinking": a.thinking,
           "reasoning_effort": ("provider default" if a.provider == "zyphra" else "xhigh (chat-template default)")
           if a.thinking else None,
           "by_type": group("type"), "by_homograph": group("lemma"),
           "labels": "human (dataset annotation)"}
    if a.split == "all":
        out |= {"dev": stats(lambda it: it["split"] == "dev"), "test": stats(lambda it: it["split"] == "test")}
    if abstain:
        by_reading = collections.defaultdict(list)
        for ans, it in zip(answered, items):
            by_reading[f"{it['lemma']}:{it['gold']}"].append(ans)
        cov = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_reading.items())}
        out |= {"rule": ABSTAIN_RULE, "coverage": whole["coverage"], "answered": whole["answered"],
                "coverage_by_reading": cov,
                "readings_flagged": sorted(k for k, c in cov.items() if c < ABSTAIN_READING_FLAG),
                "reference": {"prompt_version": PROMPT_VERSION, "preds": f"preds_{base_tag}.jsonl",
                              "dev_acc": round(ref_dev_acc, 4)}}
        ok_cov = whole["coverage"] >= ABSTAIN_MIN_COVERAGE
        if a.split == "dev":
            out["goes_to_test"] = whole["acc"] > ref_dev_acc and ok_cov
        out["passes_bar"] = out["passes_bar"] and ok_cov
    (REPO / "assets" / "gop" / f"labeler_gold_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    with open(OUT / f"preds_{tag}.jsonl", "w", encoding="utf-8") as f:
        for p, it in zip(preds, items):
            f.write(json.dumps({k: it[k] for k in ("lemma", "word", "sentence", "gold")} | {"pred": p},
                               ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_homograph", "coverage_by_reading", "rule")},
                     ensure_ascii=False))


def cmd_seeds(a):
    """Reasoning on with the model's default sampling (no temperature sent) under several seeds, on a fixed random subset
    of the test homographs. Reports each seed against the bar, the spread, a plurality vote over the seeds (ties wrong),
    and the greedy runs on the same items."""
    from scripts.prep.prelabel_whd_senses import MODEL_REV, bootstrap_ci
    from utils.llm_client import DEFAULT_BASE_URL, LocalLLM
    from scripts.prep.wikt_heteronyms import PROMPT_VERSION, build_prompt, parse_reply
    items = [json.loads(l) for l in open(OUT / f"items_{a.set}.jsonl", encoding="utf-8")]
    lemmas = sorted({it["lemma"] for it in items})
    test = [i for i, it in enumerate(items) if lemmas.index(it["lemma"]) % 2 == 1]
    idx = sorted(random.Random(SEED).sample(test, min(a.limit, len(test))))
    sub = [items[i] for i in idx]
    seeds = [int(s) for s in a.seeds.split(",")]
    llm = LocalLLM(a.base_url or DEFAULT_BASE_URL, a.model, max_workers=96, thinking=True, max_tokens=6000)
    jobs = {s: [(k, llm.submit(build_prompt(sub[k:k + 5]), seed=s, greedy=False)) for k in range(0, len(sub), 5)]
            for s in seeds}
    preds = {}
    for s, hs in jobs.items():
        p = []
        for k, h in hs:
            try:
                p += parse_reply(h.wait(), sub[k:k + 5])
            except Exception:  # noqa: BLE001
                p += [None] * len(sub[k:k + 5])
        preds[s] = p
    first = {s: sum(x is None for x in p) for s, p in preds.items()}
    redo = [(s, i, llm.submit(build_prompt([sub[i]]), seed=s, greedy=False))
            for s, p in preds.items() for i, x in enumerate(p) if x is None]
    for s, i, h in redo:
        try:
            preds[s][i] = parse_reply(h.wait(), [sub[i]])[0]
        except Exception:  # noqa: BLE001
            pass

    def score(p):
        h = [int(x == it["gold"]) for x, it in zip(p, sub)]
        lo, hi = bootstrap_ci(h)
        return {"acc": round(sum(h) / len(h), 4), "ci": [round(lo, 4), round(hi, 4)], "passes_bar": lo >= BAR}
    per_seed = {s: {**score(p), "unparsed_first_pass": first[s], "unparsed": sum(x is None for x in p)}
                for s, p in preds.items()}
    vote = []
    for i in range(len(sub)):
        c = collections.Counter(preds[s][i] for s in seeds if preds[s][i] is not None).most_common()
        vote.append(c[0][0] if c and (len(c) == 1 or c[0][1] > c[1][1]) else None)
    accs = [v["acc"] for v in per_seed.values()]
    greedy = {}
    for tag, name in ((f"{a.set}_think", "greedy_reasoning_on"), (a.set, "greedy_reasoning_off")):
        pf = OUT / f"preds_{tag}.jsonl"
        if pf.exists():
            gp = [json.loads(l)["pred"] for l in open(pf, encoding="utf-8")]
            greedy[name] = score([gp[i] for i in idx])
    out = {"set": a.set, "model": f"{a.model}@{MODEL_REV.get(a.model, 'unpinned')}", "prompt_version": PROMPT_VERSION,
           "reasoning": "on, template default effort (xhigh)", "max_tokens": 6000,
           "sampling": "server default from generation_config.json (temperature 1.0, top_k 20, top_p 0.95)",
           "subset": f"{len(sub)} items drawn at random (rng {SEED}) from the {len(test)} test-homograph items",
           "n": len(sub), "bar": BAR, "per_seed": per_seed,
           "seed_mean": round(sum(accs) / len(accs), 4), "seed_range": [min(accs), max(accs)],
           "plurality_vote": score(vote), "same_items": greedy}
    (REPO / "assets" / "gop" / f"labeler_gold_{a.set}_sampling.json").write_text(json.dumps(out, indent=1))
    with open(OUT / f"preds_{a.set}_sampling.jsonl", "w", encoding="utf-8") as f:
        for j, it in enumerate(sub):
            f.write(json.dumps({"item": idx[j], "gold": it["gold"], "preds": {s: preds[s][j] for s in seeds},
                                "vote": vote[j]}) + "\n")
    print(json.dumps(out, indent=1))



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("--set", choices=sorted(SETS), required=True)
    p.add_argument("--per-reading", type=int, default=None, help="per (word, reading) pool; default per set")
    p = sub.add_parser("validate")
    p.add_argument("--set", choices=sorted(SETS), required=True)
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--base-url", default=None)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--prompt", default="wikt-sense-v1", choices=["wikt-sense-v1", "ja-v2", "ja-v3", "abstain-v1"],
                   help="ja-v2: Japanese reading instructions; ja-v3: + JMdict glosses (wikt_heteronyms.build_prompt_ja); "
                        "abstain-v1: the labeler may answer `unsure` (ABSTAIN_RULE)")
    p.add_argument("--split", choices=["all", "dev", "test"], default="all",
                   help="label only the dev or test homographs (abstain-v1 requires dev, then test)")
    p.add_argument("--provider", choices=["local", "zyphra"], default="local",
                   help="zyphra: Zyphra Cloud (--model e.g. XiaomiMiMo/MiMo-V2.5-Pro); key from $ZYPHRA_API_KEY or "
                        "~/.config/zyphra/api_key")
    p.add_argument("--reuse", action="store_true", help="keep the first-pass labels of the saved run; only re-ask unparsed")
    p = sub.add_parser("seeds")
    p.add_argument("--set", choices=sorted(SETS), required=True)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--limit", type=int, default=1500)
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--base-url", default=None)
    a = ap.parse_args()
    {"items": cmd_items, "validate": cmd_validate, "seeds": cmd_seeds}[a.cmd](a)


if __name__ == "__main__":
    main()
