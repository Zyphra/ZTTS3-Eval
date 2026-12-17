"""Set adapters (base.Adapter) for homograph, joyo, irregular, pseudoword, phoneseq.

homograph   gop.txt rows (build_gop_dashboard.read_leaf) kept by build_families.load_gop_current
            (a row grading another sense than the provenance's intended one is not an item),
            gop.jsonl for the kana heard on ja; senses from the provenance.
joyo        joyo_scores.jsonl; `ok` = Kana-CER on the kanji span == 0 (the families' exact
            reading; an unscored item counts wrong, as in build_conditions.load_joyo_exact).
irregular, pseudoword, phoneseq
            `<key>.txt` (build_families.read_item_scores: the families' verdict) and
            `<key>.jsonl` (the scorer's evidence); spans and categories from the provenance.
"""
import math
import os

from scripts.results_doc.build_families import load_gop_current, read_item_scores
from scripts.results_doc.pron_items import human_accuracy

from .base import Adapter, provenance, read_jsonl

INSTRUMENT = {"exc": "exemplar centroid", "ctc": "CTC forced choice", "kana": "kana transcription",
              "na": "not gradable"}


def _span(it):
    sp = it.get("span")
    text = it.get("text") or ""
    if isinstance(sp, (list, tuple)) and len(sp) == 2 and 0 <= sp[0] < sp[1] <= len(text):
        return [int(sp[0]), int(sp[1])]
    return None


def _band(it):
    b = it.get("freq_band")
    return f"corpus frequency: {b}" if b else None


def _detail(detail):
    """`{key: value}` of a gop.txt detail string (`margin=3.758 pmr=0.0000`)."""
    out = {}
    for tok in detail.split():
        k, sep, v = tok.partition("=")
        if sep:
            out[k] = v
    return out


def _num(v, fmt):
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return v


# --------------------------------------------------------------------------- #
# homograph
# --------------------------------------------------------------------------- #
def _homograph_describe(lang):
    expect = {"en": "intended reading (IPA, part of speech)", "zh": "intended reading (pinyin)",
              "ja": "intended reading (kana)"}.get(lang, "intended reading")
    how = ("a kana transcription of the word's span must equal the intended reading"
           if lang == "ja" else
           "the pronunciation instrument decides which of the word's readings was spoken")
    return {"grade": "intended reading", "kind": "pass", "unit": "", "higher": True,
            "expect": expect, "heard": "reading heard",
            "note": f"One item is a sentence using a homograph in one sense; {how} (✓ = the "
                    "intended one, NA = not gradable).",
            "pairs": {"grade": "pair right (both readings)",
                      "note": "A pair is the same homograph in two sentences asking for its two "
                              "readings; it is right when both are read as intended."}}


#: gop.txt instrument -> its short name in the member's measures (docs/pronunciation_gop.md)
INSTRUMENT_SHORT = {"exc": "EXC", "ctc": "GOP-SF-PC", "kana": "kana transcription",
                    "na": "not gradable"}


def _member(lang, it):
    """Short label of the reading one item asks for: `noun /ˈæbˌstɹækt/` (en), pinyin (zh),
    kana (ja)."""
    wid = it["wordid"]
    if lang == "en":
        ipa, pos = it.get("pron_ipa"), it.get("pos")
        return " ".join(x for x in (pos, f"/{ipa}/" if ipa else None) if x) or wid
    return wid.split(":", 1)[1] if ":" in wid else wid


def _measures(r, d, j):
    """`{name: formatted value}` of the instrument's numbers on one member."""
    out = {"instrument": INSTRUMENT_SHORT.get(r["inst"], r["inst"])}
    if r["ok"] is None:
        if r["detail"] not in ("", "-"):
            out["reason"] = r["detail"].replace("_", " ")
    elif r["inst"] == "ctc":
        out["margin"] = _num(d.get("margin"), "+.2f")
    elif r["inst"] == "exc":
        out["typicality"] = _num(d.get("typ"), ".2f")
        out["other reading"] = _num(d.get("typ_other"), ".2f")
    elif r["inst"] == "kana":
        out["Kana-CER"] = _num(d.get("kana_cer", j.get("kana_cer")), ".2f")
        heard = j.get("heard_span") or d.get("heard")
        if heard:
            out["heard"] = heard
    return out


def _human(h):
    """`0.69 [0.61, 0.76]` of a held-out human accuracy `[acc, lo, hi, n]`, at the decimals of its interval
    (as the explorer's fmtCI)."""
    hw = (h[2] - h[1]) / 2
    dec = min(3, max(0, math.ceil(-math.log10(hw) - 1e-9))) if hw > 0 else 2
    return f"{h[0]:.{dec}f} [{h[1]:.{dec}f}, {h[2]:.{dec}f}]"


def _sense_text(lang, wordid, senses):
    """Readable form of one sense id: `/IPA/ POS` (en), pinyin (zh), kana (ja)."""
    if wordid in (None, "", "-"):
        return ""
    if wordid == "neither":
        return "neither reading"
    s = senses.get(wordid) or {}
    if lang == "en":
        ipa, pos = s.get("ipa"), s.get("pos")
        return " ".join(x for x in (f"/{ipa}/" if ipa else wordid, pos) if x)
    return wordid.split(":", 1)[1] if ":" in wordid else wordid


def _senses(prov):
    """`{wordid: {ipa, pos}}` over every item of the set (each sense is some item's intent)."""
    out = {}
    for it in prov.values():
        out.setdefault(it["wordid"], {"ipa": it.get("pron_ipa"), "pos": it.get("pos")})
    return out


def _homograph_load(leaf, data, lang):
    prov = provenance(data)
    rows = load_gop_current(leaf, {u: it["wordid"] for u, it in prov.items() if "wordid" in it})
    ev = {r["uttid"]: r for r in read_jsonl(os.path.join(leaf, "gop.jsonl")) if "uttid" in r}
    senses = _senses(prov)
    h_reading, _ = human_accuracy(lang)       # en: how well the instrument hears each reading in real speech
    out = {}
    for uid, r in rows.items():
        it = prov[uid]
        j = ev.get(uid, {})
        d = _detail(r["detail"])
        inst = INSTRUMENT.get(r["inst"], r["inst"])
        ok = None if r["ok"] is None else int(r["ok"])
        if lang == "ja":
            kana = next((s.get("pron_kana") for s in it.get("senses", [])
                         if s.get("wordid") == it["wordid"]), None)
            expect = _sense_text(lang, it["wordid"], senses) + (f" ({kana})" if kana else "")
            span = j.get("heard_span") or d.get("heard") or ""
            pred = _sense_text(lang, r["pred"], senses)
            heard = " — ".join(x for x in (span, pred) if x)
        else:
            expect = _sense_text(lang, it["wordid"], senses)
            heard = _sense_text(lang, r["pred"], senses)
        if ok is None:
            evidence = f"{inst}: {r['detail'].replace('_', ' ')}" if r["detail"] not in ("", "-") \
                else inst
            heard = heard or "—"
        elif r["inst"] == "ctc":
            evidence = f"{inst}: margin {_num(d.get('margin'), '+.2f')}"
        elif r["inst"] == "exc":
            evidence = (f"{inst}: typicality {_num(d.get('typ'), '.2f')} vs "
                        f"{_num(d.get('typ_other'), '.2f')} other")
        elif r["inst"] == "kana":
            evidence = f"{inst}: Kana-CER {_num(d.get('kana_cer', j.get('kana_cer')), '.2f')}"
        else:
            evidence = f"{inst}: {r['detail']}"
        tags = [f"homograph: {it.get('homograph') or it.get('category')}"]
        if it.get("homograph_type"):
            tags.append(it["homograph_type"].lower())
        if it.get("source"):
            tags.append(f"source: {it['source']}")
        item = {"ok": ok, "expect": expect, "heard": heard, "evidence": evidence, "tags": tags,
                "member": _member(lang, it), "measures": _measures(r, d, j)}
        if it["wordid"] in h_reading:
            item["measures"]["human acc (reading)"] = _human(h_reading[it["wordid"]])
        if it.get("pair_id"):
            item["pair"] = it["pair_id"]
        span = _span(it)
        if span:
            item["focus"] = span
        out[uid] = item
    return out


# --------------------------------------------------------------------------- #
# joyo
# --------------------------------------------------------------------------- #
def _joyo_describe(lang):
    return {"grade": "exact reading", "kind": "pass", "unit": "", "higher": True,
            "expect": "expected reading (kana)", "heard": "heard (kana of the span)",
            "note": "One item is a sentence using one Jōyō kanji in one reading; ✓ when the "
                    "kana transcription of the kanji's span equals the expected reading "
                    "(Kana-CER 0)."}


def _joyo_focus(it):
    """`[start, end)` of the graded kanji (with its okurigana) in the item text: the
    occurrence followed by the longest run of the reading's trailing kana, ties broken by
    the position of the `<…>` span in the gold kana. A sentence that writes the word in
    kana gives the reading's span; one holding another kanji (a source error) gives None."""
    text, kanji, reading = it.get("text") or "", it.get("kanji") or "", it.get("reading") or ""
    if not kanji:
        return None
    if kanji not in text:
        i = text.find(reading) if reading else -1
        return [i, i + len(reading)] if i >= 0 else None
    gold = it.get("gold_pron") or ""
    rel = gold.find("<") / len(gold) if "<" in gold else 0.0
    best = None
    i = text.find(kanji)
    while i >= 0:
        rest, m = text[i + len(kanji):], 0
        for j in range(1, len(reading)):
            k = 0
            while k < len(rest) and j + k < len(reading) and rest[k] == reading[j + k]:
                k += 1
            m = max(m, k)
        key = (-m, abs(i / max(len(text), 1) - rel))
        if best is None or key < best[0]:
            best = (key, [i, i + len(kanji) + m])
        i = text.find(kanji, i + 1)
    return best[1]


def _joyo_load(leaf, data, lang):
    prov = provenance(data)
    out = {}
    for r in read_jsonl(os.path.join(leaf, "joyo_scores.jsonl")):
        uid = r.get("uttid")
        if uid is None:
            continue
        it = prov.get(uid, {})
        cer = r.get("kana_cer")
        kanji = r.get("kanji") or it.get("kanji") or ""
        reading = r.get("reading") or it.get("reading") or ""
        rtype = r.get("reading_type") or it.get("reading_type")
        nread = r.get("n_kanji_readings") or it.get("n_kanji_readings")
        gold = r.get("gold_span")
        if cer is None:
            evidence = "not transcribed (counts wrong)"
        else:
            evidence = f"Kana-CER {float(cer):.2f}"
            if r.get("sent_kana_cer") is not None:
                evidence += f", sentence {float(r['sent_kana_cer']):.2f}"
        tags = [f"{rtype} reading" if rtype else None,
                f"{nread} reading{'s' if nread != 1 else ''} of {kanji}" if nread else None]
        focus = _joyo_focus(it)
        if focus is None and kanji not in (it.get("text") or ""):
            tags.append(f"{kanji} not in the sentence")
        item = {"ok": int(cer == 0),
                "expect": f"{kanji} → {reading}" + (f" ({gold})" if gold else ""),
                "heard": r.get("heard_span") or "—", "evidence": evidence,
                "tags": [t for t in tags if t]}
        if focus:
            item["focus"] = focus
        out[uid] = item
    return out


# --------------------------------------------------------------------------- #
# item-bank families: irregular, pseudoword, phoneseq
# --------------------------------------------------------------------------- #
def _bank(key, build):
    """`load` of an item-bank family: the verdict of `<key>.txt`, the evidence of
    `<key>.jsonl` through `build(prov_item, jsonl_row) -> item fields`."""
    def load(leaf, data, lang):
        sc = read_item_scores(os.path.join(leaf, f"{key}.txt"))
        if sc is None:
            return {}
        prov = provenance(data)
        ev = {r["uttid"]: r for r in read_jsonl(os.path.join(leaf, f"{key}.jsonl"))
              if "uttid" in r}
        out = {}
        for uid, v in sc[2].items():
            it = prov.get(uid, {})
            item = {"ok": int(v >= 0.5), **build(it, ev.get(uid, {}))}
            item["tags"] = [t for t in item.get("tags", []) if t]
            span = _span(it)
            if span:
                item["focus"] = span
            out[uid] = item
        return out
    return load


def _irregular(it, r):
    word = it.get("word") or r.get("word") or ""
    accepted = it.get("accepted_ipa") or [it.get("canonical_ipa")]
    foil = it.get("foil_ipa")
    pred = r.get("pred")
    heard = {"canonical": f"/{r.get('reading') or accepted[0]}/ established",
             "foil": f"/{foil}/ by the spelling rule"}.get(pred, pred or "—")
    m = r.get("margin")
    return {"expect": f"{word} /{'/ or /'.join(accepted)}/ (not /{foil}/)", "heard": heard,
            "evidence": f"phone recognizer: margin {float(m):+.1f}" if m is not None else "",
            "tags": [(it.get("category") or "").replace("_", " "), _band(it)]}


def _per_evidence(r):
    per = r.get("span_per")
    if per is None:
        return ""
    return f"PER {float(per):.2f} (pass ≤ 0.25)" + (", flagged" if r.get("flagged") else "")


def _pseudoword(it, r):
    word = it.get("word") or r.get("word") or ""
    arm = it.get("arm") or r.get("arm")
    return {"expect": f"{word} /{it.get('canonical_ipa') or r.get('target_ipa')}/",
            "heard": f"/{r['decoded_ipa']}/" if r.get("decoded_ipa") else "—",
            "evidence": _per_evidence(r),
            "tags": [{"regular": "regular word", "pseudoword": "invented word"}.get(arm, arm),
                     _band(it)]}


def _phoneseq(it, r):
    word = it.get("word") or r.get("word") or ""
    tier, cluster = it.get("tier") or r.get("tier"), it.get("cluster") or r.get("cluster")
    return {"expect": f"{word} /{it.get('canonical_ipa') or r.get('target_ipa')}/",
            "heard": f"/{r['decoded_ipa']}/" if r.get("decoded_ipa") else "—",
            "evidence": _per_evidence(r),
            "tags": [f"{tier} cluster" if tier else None,
                     f"cluster /{cluster}/" if cluster else None, _band(it)]}


def _span_describe(what):
    return lambda lang: {
        "grade": "span pass", "kind": "pass", "unit": "", "higher": True,
        "expect": "target word (phones)", "heard": "phones heard",
        "note": f"One item is a carrier sentence with {what}; ✓ when the phone error rate "
                "of the recognized span against the target phones is ≤ 0.25."}


ADAPTERS = {
    "homograph": Adapter(("gop.txt", "gop.jsonl"), _homograph_describe, _homograph_load),
    "joyo": Adapter(("joyo_scores.jsonl",), _joyo_describe, _joyo_load),
    "irregular": Adapter(
        ("irregular.txt", "irregular.jsonl"),
        lambda lang: {
            "grade": "established reading", "kind": "pass", "unit": "", "higher": True,
            "expect": "established pronunciation", "heard": "pronunciation heard",
            "note": "One item is a carrier sentence with an irregularly spelled word; a phone "
                    "recognizer chooses between its established pronunciation and the "
                    "spelling-rule one (✓ = established)."},
        _bank("irregular", _irregular)),
    "pseudoword": Adapter(("pseudoword.txt", "pseudoword.jsonl"),
                          _span_describe("a regular or an invented word"),
                          _bank("pseudoword", _pseudoword)),
    "phoneseq": Adapter(("phoneseq.txt", "phoneseq.jsonl"),
                        _span_describe("a word holding a common, mid or rare consonant cluster"),
                        _bank("phoneseq", _phoneseq)),
}
