#!/usr/bin/env python3
"""Heteronym inventories for any language, from Wiktionary (exploratory; docs/pronunciation_gop.md §6).

WHD (the English heteronym gold) has no counterpart in most languages. Wiktionary has, for every language it covers,
entries split by etymology and part of speech, each with its own pronunciation, glosses and human-written usage
examples. A heteronym is a page whose entries fall into >= 2 groups with disjoint pronunciations; the examples attached to
each group's senses are sense-labelled sentences, which is what is needed to validate an LLM sense labeler (the role
WHD's human labels play in English).

Source: the English-Wiktionary extraction by wiktextract (kaikki.org, `raw-wiktextract-data.jsonl.gz`, CC-BY-SA 4.0 /
GFDL like Wiktionary itself). Every output lives under results/_gop_bench/wikt/.

  subset     one pass over the 3 GB dump -> lang/<code>.jsonl.gz with the fields used here, for LANGS only
  inventory  per language: readings, pronunciation groups, heteronyms, their examples -> inv_<code>[.native].json
  recall     share of independent heteronym lists recovered (gold/: WHD en, ru, pt, fa, bg, bn, ja) -> recall_<src>.json
  validate   LLM sense labels on Wiktionary examples vs the group the example belongs to -> validate_<src>.json
Every subcommand takes --source en (English Wiktionary, all languages) or native (the language's own Wiktionary edition,
native/<code>-extract.jsonl.gz from kaikki.org; glosses then in that language).

A "reading" is one (page, part of speech, etymology) entry, split further when its sounds carry a grammatical tag
(noun / verb / past / present ...). Its pronunciation keys: Mandarin pinyin for zh, the kana reading for ja, else the
IPA strings (phonemic /../ preferred over phonetic [..]), normalised (no syllable dots, ties, secondary stress, optional
segments expanded). Native French entries keep only their own headword pronunciation, not the page-wide section the
extraction copies into each (own_sounds_fr). Readings sharing any key are merged into one group (union-find). A reading
counts as "common" unless every sense is tagged archaic, obsolete, dialectal, rare and the like; a heteronym needs >= 2
groups with a common reading.
"""
import argparse
import collections
import functools
import gzip
import itertools
import json
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = REPO / "results" / "_gop_bench" / "wikt"
RAW = OUT / "raw-wiktextract-data.jsonl.gz"

# The 38 benchmark languages (data/clean) in Wiktionary's codes (Croatian is Serbo-Croatian `sh`, Filipino is
# mostly under Tagalog `tl`, Norwegian has `nb` and `no`), plus Bengali for the recall check.
LANGS = ["ar", "bg", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fil", "tl", "fr", "he", "hi", "sh", "hu",
         "id", "it", "ja", "ko", "ms", "nb", "no", "nl", "pl", "pt", "ro", "ru", "sk", "sv", "th", "tr", "uk", "vi",
         "zh", "bn"]
GRAM_TAGS = {"noun", "verb", "adjective", "adverb", "past", "present", "participle", "preposition", "conjunction",
             "pronoun", "imperative", "infinitive"}
RARE_TAGS = {"archaic", "obsolete", "historical", "dialectal", "rare", "nonstandard", "dated", "poetic", "Internet",
             "misspelling", "proscribed", "uncommon", "regional", "literary"}
NO_SPACE = {"zh", "ja", "th"}
NONLEX_POS = {"character", "letter", "symbol", "syllable", "soft-redirect", "punct", "punctuation", "romanization",
              "suffix", "prefix", "affix", "infix", "interfix", "circumfix", "abbrev", "combining_form"}
ASPIRATION_PHONEMIC = {"hi", "th", "bn"}
TRILL_TAP_PHONEMIC = {"es", "pt", "ca"}
LANG_RE = re.compile(rb'"lang_code": "([a-z-]+)"')


# ------------------------------------------------------------------------------------------------ text normalisation

def plain(text: str, lang: str) -> str:
    """Text as it is normally written: dictionary-only diacritics removed (stress marks, harakat, niqqud, tone marks)."""
    s = unicodedata.normalize("NFD", text)
    if lang in ("ru", "uk", "bg", "be"):
        s = s.replace("\u0301", "").replace("\u0300", "")
    elif lang == "sh":
        s = re.sub(r"(?<![cC])\u0301", "", s)
        s = re.sub(r"[\u0300\u030f\u0311\u0304]", "", s)
    elif lang in ("ar", "fa"):
        s = re.sub(r"[\u064b-\u0652\u0670\u0640]", "", s)
    elif lang == "he":
        s = re.sub(r"[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]", "", s)
    s = unicodedata.normalize("NFC", s)
    if lang in ("ru", "be"):
        s = s.replace("ё", "е").replace("Ё", "Е")      # ё is usually written е; leaving it would reveal the reading
    return s


def word_key(word: str, lang: str) -> str:
    return plain(word, lang).lower()


def kata2hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def ipa_keys(ipa: str) -> list[str]:
    """Normalised keys of one IPA string; optional segments `(x)` give the with/without variants (max 2 groups)."""
    s = unicodedata.normalize("NFC", ipa.strip())
    s = s.strip("/[]\\").split(",")[0].strip()          # fr.wiktionary writes \a.kœj\
    s = re.sub(r"[.\u200b‿͜͡ˌ\s-]", "", s).replace("g", "ɡ").replace("ʼ", "").replace("'", "ˈ")
    if not s:
        return []
    out = [s]
    for _ in range(2):
        nxt = []
        for x in out:
            m = re.search(r"\(([^()]*)\)", x)
            if m:
                nxt += [x[:m.start()] + m.group(1) + x[m.end():], x[:m.start()] + x[m.end():]]
            else:
                nxt.append(x)
        out = nxt
    return [x.replace("(", "").replace(")", "") for x in out if x]


def destress(k: str) -> str:
    return k.replace("ˈ", "").replace("ˌ", "")


# ----------------------------------------------------------------------------------------------------------- subset

def compact(d, lc):
    """The fields used here, from one wiktextract record (English or native edition)."""
    rec = {"w": d["word"], "pos": d.get("pos"), "et": d.get("etymology_number"),
           "sounds": [{k: s[k] for k in ("ipa", "zh_pron", "tags", "raw_tags", "note") if k in s}
                      for s in d.get("sounds", []) if ("ipa" in s or "zh_pron" in s)
                      and "SAMPA" not in s.get("raw_tags", []) + s.get("tags", [])],
           "audio": [{"tags": s.get("tags", []), "file": s["audio"]} for s in d.get("sounds", []) if "audio" in s],
           "senses": [{"g": se.get("glosses", [])[:2], "tags": se.get("tags", []),
                       "form_of": bool(se.get("form_of") or se.get("alt_of")),
                       "ex": [{"t": e["text"], "type": e.get("type"), "en": e.get("english") or e.get("translation"),
                               "b": e.get("bold_text_offsets")}
                              for e in se.get("examples", []) if e.get("text")]}
                      for se in d.get("senses", [])]}
    if lc == "ja":
        rec["kana"] = ja_reading(d)
    return rec


def lang_dir(source):
    return OUT / ("lang" if source == "en" else "lang_native")


def inv_path(lang, source):
    return OUT / (f"inv_{lang}.json" if source == "en" else f"inv_{lang}.native.json")


def cmd_subset(a):
    langs = set(a.langs.split(",")) if a.langs else set(LANGS)
    lang_dir(a.source).mkdir(parents=True, exist_ok=True)
    import orjson
    if a.source == "native":                            # one extract per edition; keep the edition's own language
        for lc in sorted(langs):
            src = OUT / "native" / f"{lc}-extract.jsonl.gz"
            if not src.exists():
                continue
            n = 0
            p = subprocess.Popen(["pigz", "-dc", str(src)], stdout=subprocess.PIPE, bufsize=1 << 24)
            with gzip.open(lang_dir("native") / f"{lc}.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as out:
                for line in p.stdout:
                    d = orjson.loads(line)
                    if d.get("lang_code") == lc and "word" in d:
                        out.write(json.dumps(compact(d, lc), ensure_ascii=False) + "\n")
                        n += 1
            p.wait()
            print(f"native {lc}: {n} entries", flush=True)
        return
    outs = {lc: gzip.open(lang_dir("en") / f"{lc}.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) for lc in langs}
    counts = collections.Counter()
    p = subprocess.Popen(["pigz", "-dc", str(RAW)], stdout=subprocess.PIPE, bufsize=1 << 24)
    n = 0
    for line in p.stdout:
        n += 1
        if n % 2_000_000 == 0:
            print(f"  {n} lines, kept {sum(counts.values())}", flush=True)
        codes = {c.decode() for c in LANG_RE.findall(line)}     # nested translations carry lang_code too
        if not codes & langs:
            continue
        d = orjson.loads(line)
        lc = d.get("lang_code")
        if lc not in langs or "word" not in d:
            continue
        outs[lc].write(json.dumps(compact(d, lc), ensure_ascii=False) + "\n")
        counts[lc] += 1
    p.wait()
    for f in outs.values():
        f.close()
    print(f"{n} lines; kept {dict(counts)}")


def ja_reading(d) -> str | None:
    """Kana reading of a Japanese entry: the canonical form with its ruby substituted, else a kana head argument."""
    def is_kana(s):
        return bool(s) and all("\u3040" <= c <= "\u30ff" for c in s)
    for f in d.get("forms", []):
        if "canonical" in f.get("tags", []) and f.get("ruby"):
            form, out, i = f["form"], "", 0
            for r in f["ruby"]:
                base, rd = r[0], (r[1] if len(r) > 1 else r[0])
                j = form.find(base, i)
                if j < 0:
                    break
                out += form[i:j] + rd
                i = j + len(base)
            else:
                out += form[i:]
                if is_kana(out):
                    return kata2hira(out)
    for h in d.get("head_templates", []):
        a1 = h.get("args", {}).get("1", "")
        if h.get("name", "").startswith("ja-") and is_kana(a1):
            return kata2hira(a1)
    w = d.get("word", "")
    return kata2hira(w) if is_kana(w) else None


def fold(k: str, lang: str) -> str:
    """Fold transcription detail that Wiktionary editors write inconsistently but that never separates two words here:
    non-syllabic / syllabic / dental / voicing / tongue-position diacritics, rhotic variants (trill vs tap kept where it
    is contrastive), dark l, aspiration where it is not phonemic. Nasalisation, length and palatalisation are kept."""
    s = unicodedata.normalize("NFD", k)
    s = re.sub(r"[\u032f\u0329\u030d\u032a\u0325\u030a\u031e\u031d\u031f\u0320\u0308\u031a\u0339\u031c\u0334\u0318"
               r"\u0319\u033a\u033b\u033c]", "", s)
    if lang == "de":
        s = s.replace("ɐ\u032f", "R")
    if lang not in ASPIRATION_PHONEMIC:
        s = s.replace("ʰ", "")
    s = s.replace("ɫ", "l")
    if lang == "en":            # GA vs RP notation: length marks, GOAT, LOT/THOUGHT, TRAP/BATH written a
        s = s.replace("ː", "")
        s = re.sub("[əo]ʊ", "o", s)
        s = re.sub("[ɒɔ](?!ɪ)", "ɑ", s)
        s = re.sub("a(?![ɪʊ])", "æ", s)
    if lang in TRILL_TAP_PHONEMIC:
        s = re.sub("[ʁʀχx]" if lang == "pt" else "[ʁʀ]", "r", s)
    else:
        s = re.sub("[rʁʀɾɹɻ]", "R", s)
    return unicodedata.normalize("NFC", s)


# -------------------------------------------------------------------------------------------------------- inventory

def entry_readings(rec, lang):
    """[(gram_tag or None, set(pron keys))] for one entry; [] for letters, affixes, abbreviations and the like."""
    if rec["pos"] in NONLEX_POS and not (lang == "zh" and rec["pos"] == "character"):   # Hanzi pages are words
        return []
    if lang == "zh":
        keys = {unicodedata.normalize("NFC", s["zh_pron"]).split(" (")[0].lower().replace(" ", "")
                for s in rec["sounds"] if "zh_pron" in s and {"Mandarin", "Pinyin"} <= set(s.get("tags", []))
                and "Standard-Chinese" in s.get("tags", [])}
        return [(None, keys)] if keys else []
    if lang == "ja":            # 救助 / 救助する: the suru-verb is written as the noun, its reading carries する
        k = rec.get("kana")
        if k and k.endswith("する") and not rec["w"].endswith("する"):
            k = k[:-2]
        return [(None, {k})] if k else []
    phon = [s for s in rec["sounds"] if "ipa" in s and s["ipa"].strip().startswith("/")]
    use = phon or [s for s in rec["sounds"] if "ipa" in s]
    by_tag = collections.defaultdict(set)
    for s in use:
        tags = set(s.get("tags", [])) | set(s.get("raw_tags", []))
        g = sorted(tags & GRAM_TAGS)
        for k in ipa_keys(s["ipa"]):
            if re.search(r"[^\W\d_ˈˌː…]", k):                 # skip placeholders such as "[…]"
                by_tag[g[0] if g else None].add(fold(k, lang))
    pos_tag = {"noun": "noun", "verb": "verb", "adj": "adjective", "adv": "adverb"}.get(rec["pos"])
    tagged = {t: v for t, v in by_tag.items() if t is not None}
    untagged = by_tag.get(None, set())
    if not tagged:
        return [(None, untagged)] if untagged else []
    if pos_tag in tagged and set(tagged) <= {"noun", "verb", "adjective", "adverb"}:
        return [(None, tagged[pos_tag] | untagged)]          # "(noun) /../ (verb) /../": keep this entry's POS only
    if set(tagged) & {"noun", "verb", "adjective", "adverb"}:
        return [(None, untagged)] if untagged else []
    return [(t, v | untagged) for t, v in tagged.items()]   # e.g. read: present / past


# Native editions often keep the usage label in the gloss text instead of the sense tags.
GLOSS_MARK_RE = re.compile(r"^\W*(рег\.|устар\.|истор\.|диал\.|обл\.|прост\.|veraltet|regional|landschaftlich|historisch|"
                           r"dialektal|vieilli|désuet|régionalisme|archaïsme|vieux|verouderd|gewestelijk|dialect)",
                           re.I)


def is_common(rec) -> bool:
    ss = rec["senses"]
    if not ss:
        return False
    return any(not (set(se["tags"]) & RARE_TAGS) and not (se["g"] and GLOSS_MARK_RE.match(se["g"][-1]))
               for se in ss)


def own_sounds_fr(recs):
    """fr.wiktionary gives each part-of-speech entry its own pronunciation on the headword line (« couvent \\kuv\\ »
    under the verb form, « \\ku.vɑ̃\\ » under the noun); the extraction appends the page's shared « Prononciation »
    section to every entry of the page, so all entries share a key and merge. Keep each entry's own part: what comes
    before the suffix that all entries of the same page (exact spelling) share. Where no entry has an own part the
    page is unchanged; an entry without one, on a page where others have one, gives no pronunciation and is dropped."""
    by_page = collections.defaultdict(list)
    for r in recs:
        by_page[r["w"]].append(r)
    out = []
    for page in by_page.values():
        seqs = [[json.dumps(s, sort_keys=True, ensure_ascii=False) for s in r["sounds"]] for r in page]
        n = 0
        while len(page) > 1 and all(len(s) > n for s in seqs) and len({s[-1 - n] for s in seqs}) == 1:
            n += 1
        own = [r["sounds"][:len(r["sounds"]) - n] for r in page]
        out += page if not any(own) else [{**r, "sounds": o} for r, o in zip(page, own) if o]
    return out


def build_inventory(lang: str, source: str = "en"):
    pages = collections.defaultdict(list)
    path = lang_dir(source) / f"{lang}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            pages[word_key(r["w"], lang)].append(r)
    inv, stats = {}, collections.Counter()
    stats["pages"] = len(pages)
    for key, recs in pages.items():
        if re.search(r"[.\d]", key):                       # abbreviations ("n.", "dd.") and numerals
            continue
        if source == "native" and lang == "fr":
            recs = own_sounds_fr(recs)
        readings = []
        for r in recs:
            for gt, keys in entry_readings(r, lang):
                if keys:
                    readings.append({"rec": r, "gram": gt, "keys": keys})
        if not readings:
            continue
        stats["pages_with_pron"] += 1
        # union-find over readings sharing a pronunciation key
        parent = list(range(len(readings)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        # Union-find over readings sharing a pronunciation key. A key written without any stress mark also matches the
        # same key with stress marks (editors often omit stress on monosyllables): an unmarked key cannot separate.
        owner, by_destressed = {}, collections.defaultdict(list)
        for i, rd in enumerate(readings):
            for k in rd["keys"]:
                if k in owner:
                    parent[find(i)] = find(owner[k])
                else:
                    owner[k] = i
                by_destressed[destress(k)].append(i)
        for i, rd in enumerate(readings):
            for k in rd["keys"]:
                if k == destress(k):
                    for j in by_destressed[k]:
                        parent[find(i)] = find(j)
        groups = collections.defaultdict(list)
        for i in range(len(readings)):
            groups[find(i)].append(readings[i])
        if len(groups) < 2:
            continue
        stats["pages_ge2_groups"] += 1
        out = []
        for gi, (_, rds) in enumerate(sorted(groups.items())):
            keys = sorted(set().union(*[r["keys"] for r in rds]))
            common = any(is_common(r["rec"]) for r in rds)
            glosses, examples, pos = [], [], []
            for r in rds:
                rec = r["rec"]
                pos.append(rec["pos"] + (f":{r['gram']}" if r["gram"] else ""))
                for se in rec["senses"]:
                    if se["g"] and len(glosses) < 3:
                        glosses.append(se["g"][-1][:120])
                    for e in se["ex"]:
                        examples.append({"text": e["t"], "type": e["type"], "en": e["en"], "b": e.get("b")})
            out.append({"id": f"{key}#{gi}", "keys": keys, "pos": sorted(set(pos)), "common": common,
                        "sub": any(r["gram"] for r in rds),      # split from one entry by a sound tag: shared senses
                        "form_of": all(all(se["form_of"] for se in r["rec"]["senses"]) for r in rds),
                        "proper": all(r["rec"]["pos"] == "name" for r in rds),
                        "glosses": glosses, "examples": examples,
                        "spellings": sorted({r["rec"]["w"] for r in rds}),   # the page key is case-folded
                        "audio": sorted({a["file"] for r in rds for a in r["rec"]["audio"]})})
        common = [g for g in out if g["common"]]
        if len(common) < 2:
            stats["drop_not_common"] += 1
            continue
        files = [set(g["audio"]) for g in common]           # an audio file shared by several groups belongs to none
        for g in common:
            g["audio"] = [f for f in g["audio"] if sum(f in s for s in files) == 1][:5]
        ds = [{destress(k) for k in g["keys"]} for g in common]
        stress_only = any(a & b for a, b in itertools.combinations(ds, 2))
        inv[key] = {"groups": common, "stress_only": stress_only,
                    "lexical": not any(g["form_of"] or g["proper"] for g in common)}
        stats["heteronyms"] += 1
        stats["heteronyms_lexical"] += inv[key]["lexical"]
        stats["stress_only"] += stress_only
    return inv, stats


def occurrences(text: str, word: str, lang: str) -> list[tuple[int, int]]:
    t, w = plain(text, lang), plain(word, lang)
    if lang in NO_SPACE:
        return [(m.start(), m.end()) for m in re.finditer(re.escape(w), t)]
    return [(m.start(), m.end()) for m in re.finditer(r"(?<!\w)" + re.escape(w) + r"(?!\w)", t, flags=re.I)]


def usable_examples(entry, word, lang):
    """{group id: [(plain text, start, end)]}: the word occurs exactly once in the written form and, when the example
    marks the headword in bold, that occurrence is the bold one (otherwise the example illustrates another token)."""
    out = {}
    for g in entry["groups"]:
        ok = []
        for e in g["examples"]:
            occ = occurrences(e["text"], word, lang)
            if len(occ) != 1 or not 6 <= len(e["text"]) <= 300 or re.search(r"see Citations:|For quotations", e["text"]):
                continue
            if e.get("b"):
                spans = [(len(plain(e["text"][:s], lang)), len(plain(e["text"][:t], lang))) for s, t in e["b"]]
                if not any(s < occ[0][1] and occ[0][0] < t for s, t in spans):
                    continue
            ok.append((plain(e["text"], lang), occ[0][0], occ[0][1]))
        out[g["id"]] = ok
    return out


def cmd_inventory(a):
    langs = a.langs.split(",") if a.langs else LANGS
    summary = {}
    for lang in langs:
        if not (lang_dir(a.source) / f"{lang}.jsonl.gz").exists():
            continue
        inv, st = build_inventory(lang, a.source)
        n_ex2 = n_ex2_lex = n_items = 0
        for w, e in inv.items():
            ue = usable_examples(e, w, lang)
            e["n_usable_examples"] = {gid: len(v) for gid, v in ue.items()}
            if sum(1 for v in ue.values() if v) >= 2:
                n_ex2 += 1
                n_ex2_lex += e["lexical"]
                n_items += sum(len(v) for v in ue.values())
        st["with_examples_ge2_groups"] = n_ex2
        st["with_examples_ge2_groups_lexical"] = n_ex2_lex
        st["examples_in_those"] = n_items
        st["with_audio_ge2_groups"] = sum(1 for e in inv.values() if sum(1 for g in e["groups"] if g["audio"]) >= 2)
        inv_path(lang, a.source).write_text(json.dumps(inv, ensure_ascii=False, indent=0))
        summary[lang] = dict(st)
        print(lang, json.dumps(dict(st)), flush=True)
    sp = OUT / f"summary_{a.source}.json"
    old = json.loads(sp.read_text()) if sp.exists() else {}
    old.update(summary)
    sp.write_text(json.dumps(old, indent=1))


# ----------------------------------------------------------------------------------------------------------- recall

def gold_lists():
    """{lang: {source: set(plain lowercase words)}} from the independent lists in wikt/gold/."""
    import csv
    G = OUT / "gold"
    out = collections.defaultdict(dict)
    with open(REPO / "vendor" / "whd" / "data" / "wordids.tsv", encoding="utf-8") as f:
        out["en"]["WHD"] = {x["homograph"].lower() for x in csv.DictReader(f, delimiter="\t", quotechar='"')}
    if (G / "ru_stoliar.tsv").exists():
        with open(G / "ru_stoliar.tsv", encoding="utf-8") as f:
            out["ru"]["RussianHomographDataset"] = {word_key(x["Homograph"], "ru")
                                                     for x in csv.DictReader(f, delimiter="\t")}
    if (G / "ru_eval.json").exists():
        out["ru"]["HomographResolutionEval"] = {word_key(x["homograph"], "ru")
                                                for x in json.loads((G / "ru_eval.json").read_text())}
    if (G / "pt_infopedia.csv").exists():
        with open(G / "pt_infopedia.csv", encoding="utf-8") as f:
            out["pt"]["infopedia-pt-heterophones"] = {x["word"].lower() for x in csv.DictReader(f)}
    if (G / "pt_wild.jsonl").exists():
        out["pt"]["bifonia-wild"] = {json.loads(l)["word"].lower() for l in open(G / "pt_wild.jsonl", encoding="utf-8")}
    if (G / "fa_homorich.parquet").exists():
        import pandas as pd
        df = pd.read_parquet(G / "fa_homorich.parquet", columns=["Homograph Grapheme"])
        out["fa"]["HomoRich"] = {word_key(w, "fa") for w in df["Homograph Grapheme"].dropna().unique() if w.strip()}
    if (G / "bg.tsv").exists():
        with open(G / "bg.tsv", encoding="utf-8") as f:
            out["bg"]["bulgarian_homographs"] = {word_key(x["Дума"], "bg") for x in csv.DictReader(f, delimiter="\t")}
    if (G / "bn_words.csv").exists():
        with open(G / "bn_words.csv", encoding="utf-8-sig") as f:
            out["bn"]["bangla-heteronyms"] = {x["spelling"] for x in csv.DictReader(f)}
    if (G / "ja_beam.jsonl").exists():
        ws = set()
        for l in open(G / "ja_beam.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["category"] == "homograph" and r.get("note"):
                ws.add(r["note"].split("=")[0].strip())
        out["ja"]["Beam-JA-Yomi"] = ws
    return out


def cmd_recall(a):
    res = {}
    for lang, srcs in gold_lists().items():
        p = inv_path(lang, a.source)
        if not p.exists():
            continue
        inv = json.loads(p.read_text())
        pages = set()
        with gzip.open(lang_dir(a.source) / f"{lang}.jsonl.gz", "rt", encoding="utf-8") as f:
            for l in f:
                pages.add(word_key(json.loads(l)["w"], lang))
        for src, words in srcs.items():
            words = {w for w in words if w}
            hit = sorted(w for w in words if w in inv)
            res[f"{lang}:{src}"] = {"n": len(words), "has_page": sum(w in pages for w in words),
                                    "heteronym": len(hit), "recall": round(len(hit) / max(len(words), 1), 3),
                                    "recall_given_page": round(len(hit) / max(sum(w in pages for w in words), 1), 3),
                                    "missed_with_page": sorted(w for w in words if w in pages and w not in inv)[:25]}
            print(f"{lang}:{src}", json.dumps({k: v for k, v in res[f'{lang}:{src}'].items()
                                                if k != 'missed_with_page'}), flush=True)
    (OUT / f"recall_{a.source}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


# --------------------------------------------------------------------------------------------------------- validate

PROMPT_VERSION = "wikt-sense-v1"
LANG_NAME = {"ar": "Arabic", "bg": "Bulgarian", "ca": "Catalan", "cs": "Czech", "da": "Danish", "de": "German",
             "el": "Greek", "en": "English", "es": "Spanish", "fa": "Persian", "fi": "Finnish", "fil": "Filipino",
             "tl": "Tagalog", "fr": "French", "he": "Hebrew", "hi": "Hindi", "sh": "Serbo-Croatian", "hu": "Hungarian",
             "id": "Indonesian", "it": "Italian", "ja": "Japanese", "ko": "Korean", "ms": "Malay", "nb": "Norwegian Bokmål",
             "no": "Norwegian", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
             "sk": "Slovak", "sv": "Swedish", "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese",
             "zh": "Chinese (Mandarin)", "bn": "Bengali"}


def val_items(lang, per_word, cap, source="en", seed=20261026):
    """Balanced held-out items: <= per_word examples per group of every heteronym with examples in >= 2 groups."""
    inv = json.loads(inv_path(lang, source).read_text())
    rng = random.Random(f"{seed}:{lang}")
    items = []
    for w in sorted(inv):
        e = inv[w]
        ue = usable_examples(e, w, lang)
        if not e["lexical"] or any(g.get("sub") for g in e["groups"]) or sum(1 for v in ue.values() if v) < 2:
            continue        # inflected forms and names left out; tag-split readings share their examples
        opts = [{"id": f"r{i + 1}", "gid": g["id"], "pos": "/".join(g["pos"]), "gloss": "; ".join(g["glosses"][:3]),
                 "pron": g["keys"][0]} for i, g in enumerate(e["groups"])]
        for o in opts:
            ex = ue[o["gid"]]
            for text, s, t in rng.sample(ex, min(per_word, len(ex))):
                items.append({"lang": lang, "word": w, "sentence": text, "start": s, "end": t, "gold": o["id"],
                              "options": opts, "lexical": e["lexical"], "stress_only": e["stress_only"]})
    rng.shuffle(items)
    return items[:cap]


#: The generic prompt plus an explicit way out: the labeler may answer `unsure` when the sentence does not settle the
#: reading. An abstained item gets no label (the clip is not used), so what is measured is precision on answered items
#: and the share answered (labeler_gold.py validate --prompt abstain-v1).
ABSTAIN_PROMPT = "abstain-v1"
UNSURE = "unsure"


def build_prompt(items, version=PROMPT_VERSION):
    if version in JA_PROMPTS:
        return build_prompt_ja(items, glosses=version == "ja-v3")
    lang = LANG_NAME[items[0]["lang"]]
    lines = [f"Each numbered {lang} sentence contains a marked word that has several readings, each with its own "
             "pronunciation and meaning. Choose the reading used in the sentence. Answer with the reading id exactly "
             "as given."]
    if version == ABSTAIN_PROMPT:
        lines += [f"If the sentence does not settle which reading is meant (more than one would fit, or the context is "
                  f"too short to tell), answer {UNSURE} instead of guessing."]
    lines += [""]
    for i, it in enumerate(items, 1):
        marked = it["sentence"][:it["start"]] + "<<" + it["sentence"][it["start"]:it["end"]] + ">>" + \
            it["sentence"][it["end"]:]
        opts = "; ".join(f"{o['id']} = {o['pos']}: {o['gloss']} [{o['pron']}]" for o in it["options"])
        lines += [f"{i}. word: {it['word']}", f"   sentence: {marked}", f"   readings: {opts}"]
    answer = f"<reading id or {UNSURE}>" if version == ABSTAIN_PROMPT else "<reading id>"
    lines += ["", "Reply with one line per item, formatted exactly:", f"<number>: {answer}", "No other text."]
    return "\n".join(lines)


# Japanese: the generic prompt shows bare kana (the gold sets carry no meanings) and says nothing about kanji inside
# compounds. ja-v2 adds how Japanese readings work; ja-v3 adds JMdict glosses for each (word, reading) it lists.
JA_PROMPTS = ("ja-v2", "ja-v3")
JA_INSTRUCTIONS = """Each numbered Japanese sentence contains marked text (between << and >>) that can be read in more than one way. Decide how a native speaker reading the sentence aloud, as a careful newsreader or audiobook narrator would, pronounces the marked text in this sentence, and choose that reading.

- Readings are written in kana. As in kanji dictionaries, katakana marks an on'yomi (Sino-Japanese) reading and hiragana a kun'yomi (native) reading.
- The marked text may be a whole word or a single kanji inside a longer word: a compound, a word with okurigana, a name, or a number with a counter. First find the whole word it belongs to and how that word is read, then choose the reading of the marked part within it. Voiced and other sound-changed forms (rendaku, gemination) are listed as their own options; choose the form actually pronounced here.
- Fixed expressions, idioms, proverbs, names and counters have conventional readings. Use the reading that is conventional in this context, even when another reading of the same characters is more common elsewhere.
- Use the meaning and register of the sentence: the same characters can have a Sino-Japanese reading and a native reading with different meanings or nuance."""


@functools.lru_cache(maxsize=1)
def jmdict_glosses():
    """{(written form, reading in hiragana): [first glosses]} from JMdict (EDRDG, CC-BY-SA 4.0), sense restrictions
    (stagk / stagr / re_restr) applied. Kept under results/, not redistributed."""
    import xml.etree.ElementTree as ET
    idx = {}
    with gzip.open(OUT / "gold" / "JMdict_e.gz", "rb") as f:
        for _, el in ET.iterparse(f):
            if el.tag != "entry":
                continue
            kebs = [k.findtext("keb") for k in el.findall("k_ele")]
            senses = [([x.text for x in s.findall("stagk")], [x.text for x in s.findall("stagr")],
                       [g.text for g in s.findall("gloss")]) for s in el.findall("sense")]
            for r in el.findall("r_ele"):
                reb, restr = r.findtext("reb"), [x.text for x in r.findall("re_restr")]
                for keb in kebs:
                    if restr and keb not in restr:
                        continue
                    gl = [g for sk, sr, gs in senses if (not sk or keb in sk) and (not sr or reb in sr) for g in gs[:2]]
                    if gl and (keb, reb) not in idx:
                        idx[(keb, reb)] = gl[:4]
            el.clear()
    return idx


def build_prompt_ja(items, glosses=False):
    def hira(s):
        return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)
    lines = [JA_INSTRUCTIONS, "", "Answer with the reading id (r1, r2, ...), not the kana.", ""]
    for i, it in enumerate(items, 1):
        marked = it["sentence"][:it["start"]] + "<<" + it["sentence"][it["start"]:it["end"]] + ">>" + \
            it["sentence"][it["end"]:]
        opts = []
        for o in it["options"]:
            # a merged option lists its variant readings ("あす / あした"): the first one JMdict has gives the gloss
            g = next((jmdict_glosses()[(it["word"], hira(x))] for x in o["pron"].split(" / ")
                      if (it["word"], hira(x)) in jmdict_glosses()), None) if glosses else None
            opts.append(f"{o['id']} = {o['pron']}" + (f" (dictionary: {'; '.join(g)})" if g else ""))
        lines += [f"{i}. marked: {it['word']}", f"   sentence: {marked}", f"   readings: {'; '.join(opts)}"]
    lines += ["", "Reply with one line per item, formatted exactly (for example \"1: r2\"):", "<number>: <reading id>",
              "No other text."]
    return "\n".join(lines)


def parse_reply(text, items, allow_unsure=False):
    """Reading id per item, None where the reply has no valid one; with `allow_unsure`, UNSURE where the labeler
    abstained (abstain-v1)."""
    got = {}
    word = rf"r\d+|{UNSURE}\b" if allow_unsure else r"r\d+"
    for line in text.splitlines():
        m = re.match(rf"\s*(\d+)\s*[:.)]\s*({word})", line.strip(), re.I if allow_unsure else 0)
        if m:
            got[int(m.group(1))] = m.group(2).lower() if allow_unsure else m.group(2)
    return [got.get(i) if got.get(i) in {o["id"] for o in it["options"]} | ({UNSURE} if allow_unsure else set())
            else None for i, it in enumerate(items, 1)]


def cmd_validate(a):
    from scripts.prep.prelabel_whd_senses import MODEL_REV, bootstrap_ci
    from utils.llm_client import DEFAULT_BASE_URL, LocalLLM
    llm = LocalLLM(a.base_url or DEFAULT_BASE_URL, a.model, max_workers=64)
    langs = a.langs.split(",") if a.langs else LANGS
    per_lang, rows = {}, []
    for lang in langs:
        if not inv_path(lang, a.source).exists():
            continue
        items = val_items(lang, a.per_word, a.cap, a.source)
        if len(items) < 20:
            per_lang[lang] = {"n": len(items), "note": "too few items"}
            continue
        hs = []
        for k in range(0, len(items), 10):
            hs.append((items[k:k + 10], llm.submit(build_prompt(items[k:k + 10]))))
        preds = []
        for chunk, h in hs:
            try:
                preds += parse_reply(h.wait(), chunk)
            except Exception:  # noqa: BLE001
                preds += [None] * len(chunk)
        hits = [int(p == it["gold"]) for p, it in zip(preds, items)]
        lex = [h for h, it in zip(hits, items) if it["lexical"]]
        lo, hi = bootstrap_ci(hits)
        base = sum(1 for it in items if it["gold"] == "r1") / len(items)
        per_lang[lang] = {"n": len(items), "n_words": len({it["word"] for it in items}), "acc": round(sum(hits) / len(hits), 4),
                          "ci": [round(lo, 4), round(hi, 4)], "unparsed": sum(p is None for p in preds),
                          "acc_lexical": round(sum(lex) / len(lex), 4) if lex else None, "n_lexical": len(lex),
                          "share_gold_r1": round(base, 3)}
        print(lang, json.dumps(per_lang[lang]), flush=True)
        for p, it in zip(preds, items):
            rows.append({**{k: it[k] for k in ("lang", "word", "sentence", "gold")}, "pred": p})
    # a run over a subset of languages replaces those languages and keeps the others
    jp, rp = OUT / f"validate_{a.source}.json", OUT / f"validate_rows_{a.source}.jsonl"
    old = json.loads(jp.read_text())["langs"] if jp.exists() else {}
    old.update(per_lang)
    out = {"model": f"{a.model}@{MODEL_REV.get(a.model, 'unpinned')}", "prompt_version": PROMPT_VERSION,
           "temperature": 0, "per_word_per_group": a.per_word, "cap": a.cap, "langs": old}
    jp.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    kept = [json.loads(l) for l in open(rp, encoding="utf-8")] if rp.exists() else []
    with open(rp, "w", encoding="utf-8") as f:
        for r in [r for r in kept if r["lang"] not in per_lang] + rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------------------------- coverage

GRANARY_REV = "0fe23a860e3570b111e79a05ebeefc53822161e2"
EMILIA = Path(os.environ.get("EMILIA_ROOT", ""))  # HF snapshot of amphion/Emilia-Dataset
_EMILIA_UNUSED = (""
              "bcaad00d13e7c101485990a46e88f5884ffed3fc")
TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


def lexical_heteronyms(lang):
    out = set()
    for src in ("en", "native"):
        p = inv_path(lang, src)
        if p.exists():
            out |= {w for w, e in json.loads(p.read_text()).items() if e["lexical"]}
    return out


def count_hits(texts, words, lang, counts):
    """Segments in which a heteronym occurs exactly once (substring for scripts without spaces)."""
    for t in texts:
        t = plain(t, lang).lower()
        if lang in NO_SPACE:
            for w in words:
                if t.count(w) == 1:
                    counts[w] += 1
        else:
            c = collections.Counter(TOKEN_RE.findall(t))
            for w, n in c.items():
                if n == 1 and w in words:
                    counts[w] += 1


def granary_texts(lang):
    import requests
    from huggingface_hub import HfApi, hf_hub_url
    files = [f for f in HfApi().list_repo_files("nvidia/Granary", repo_type="dataset", revision=GRANARY_REV)
             if f.startswith(f"{lang}/yodas/") and "_asr" in f]
    for f in files:
        with requests.get(hf_hub_url("nvidia/Granary", f, repo_type="dataset", revision=GRANARY_REV),
                          stream=True, timeout=120) as r:
            r.raise_for_status()
            for ln in r.iter_lines():
                j = json.loads(ln)
                if 1.0 <= float(j["duration"]) <= 30.0:
                    yield j["text"]


def emilia_texts(lang, n_tars):
    import tarfile
    tars = sorted((EMILIA / lang.upper()).glob("*.tar"))
    for tp in tars[::max(1, len(tars) // n_tars)][:n_tars]:
        with tarfile.open(tp, "r:") as tf:
            for mb in tf:
                if mb.name.endswith(".json"):
                    j = json.loads(tf.extractfile(mb).read())
                    if 1.0 <= float(j.get("duration", 0)) <= 30.0:
                        yield j["text"]


def cmd_coverage(a):
    """Projected transcript hits per heteronym: Granary/YODAS ASR manifests in full, Emilia from a sample of tars."""
    res = json.loads((OUT / "coverage.json").read_text()) if (OUT / "coverage.json").exists() else {}
    for lang in a.langs.split(","):
        words = lexical_heteronyms(lang)
        if not words:
            continue
        counts, n = collections.Counter(), 0
        if a.corpus == "granary":
            texts, scale = granary_texts(lang), 1.0
        else:
            total = len(list((EMILIA / lang.upper()).glob("*.tar")))
            texts, scale = emilia_texts(lang, a.emilia_tars), total / min(a.emilia_tars, total)

        def counted(it):
            nonlocal n
            for t in it:
                n += 1
                yield t
        count_hits(counted(texts), words, lang, counts)
        proj = {w: c * scale for w, c in counts.items()}
        res[f"{lang}:{a.corpus}"] = {
            "segments_read": n, "scale": round(scale, 2), "n_heteronyms": len(words),
            "ge10": sum(v >= 10 for v in proj.values()), "ge40": sum(v >= 40 for v in proj.values()),
            "ge100": sum(v >= 100 for v in proj.values()),
            "top": [[w, round(v)] for w, v in sorted(proj.items(), key=lambda x: -x[1])[:15]]}
        print(f"{lang}:{a.corpus}", json.dumps({k: v for k, v in res[f'{lang}:{a.corpus}'].items() if k != 'top'}),
              flush=True)
        (OUT / "coverage.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def cmd_report(a):
    """Merge inventory, recall, validation and coverage into assets/gop/wikt_heteronyms_summary.json (+ a table)."""
    def jl(name):
        p = OUT / name
        return json.loads(p.read_text()) if p.exists() else {}
    inv = {s: jl(f"summary_{s}.json") for s in ("en", "native")}
    val = {s: jl(f"validate_{s}.json").get("langs", {}) for s in ("en", "native")}
    cov, rec = jl("coverage.json"), {**jl("recall_en.json"), **{f"{k} (native)": v for k, v in jl("recall_native.json").items()}}
    langs = {}
    for lang in LANGS:
        row = {}
        for s in ("en", "native"):
            st = inv[s].get(lang)
            if st:
                row[f"inventory_{s}"] = {k: st.get(k, 0) for k in ("heteronyms", "heteronyms_lexical", "stress_only",
                                                                    "with_examples_ge2_groups_lexical")}
            v = val[s].get(lang)
            if v and "acc" in v:
                row[f"labeler_{s}"] = {k: v[k] for k in ("n", "n_words", "acc", "ci")}
        for c in ("granary", "emilia"):
            if f"{lang}:{c}" in cov:
                row[f"hits_{c}"] = {k: cov[f"{lang}:{c}"][k] for k in ("ge10", "ge40", "ge100", "scale")}
        if row:
            langs[lang] = row
    out = {"source": "wiktextract extracts of English Wiktionary and native editions (kaikki.org, 2026-10-25 dump)",
           "labeler": (jl("validate_en.json") or jl("validate_native.json")).get("model"),
           "recall": {k: {kk: v[kk] for kk in ("n", "has_page", "heteronym", "recall", "recall_given_page")}
                      for k, v in rec.items()},
           "languages": langs}
    (REPO / "assets" / "gop" / "wikt_heteronyms_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("| lang | heteronyms (en-wikt / native), excl. inflections & names | with examples | labeler acc [95% CI] (n) "
          "| heteronyms with >= 40 transcript hits |")
    print("|---|---|---|---|---|")
    for lang, r in langs.items():
        het = " / ".join(str(r[f"inventory_{s}"]["heteronyms_lexical"]) if f"inventory_{s}" in r else "-"
                         for s in ("en", "native"))
        ex = max((r[f"inventory_{s}"]["with_examples_ge2_groups_lexical"] for s in ("en", "native")
                  if f"inventory_{s}" in r), default=0)
        lab = max(((r[k]["n"], r[k]) for k in ("labeler_native", "labeler_en") if k in r), key=lambda x: x[0],
                  default=(0, None))[1]
        labs = f"{lab['acc']:.3f} [{lab['ci'][0]:.3f}, {lab['ci'][1]:.3f}] ({lab['n']})" if lab and lab["n"] >= 100 else \
            (f"({lab['n']} items, too few)" if lab else "-")
        hits = ", ".join(f"{c} {r[f'hits_{c}']['ge40']}" for c in ("granary", "emilia") if f"hits_{c}" in r) or "-"
        print(f"| {lang} | {het} | {ex} | {labs} | {hits} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("subset", "inventory", "recall"):
        p = sub.add_parser(nm)
        p.add_argument("--langs", default=None)
        p.add_argument("--source", choices=["en", "native"], default="en")
    p = sub.add_parser("validate")
    p.add_argument("--langs", default=None)
    p.add_argument("--source", choices=["en", "native"], default="en")
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--base-url", default=None)
    p.add_argument("--per-word", type=int, default=3, help="examples per group per heteronym")
    p.add_argument("--cap", type=int, default=600, help="items per language")
    p = sub.add_parser("coverage")
    p.add_argument("--langs", required=True)
    p.add_argument("--corpus", choices=["granary", "emilia"], required=True)
    p.add_argument("--emilia-tars", type=int, default=4)
    sub.add_parser("report")
    a = ap.parse_args()
    {"subset": cmd_subset, "inventory": cmd_inventory, "recall": cmd_recall, "validate": cmd_validate,
     "coverage": cmd_coverage, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
