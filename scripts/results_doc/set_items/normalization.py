"""Set adapters (base.Adapter) for entityx, norm, normcase, nsw.

entityx   entity_match.items.jsonl (scripts/score/score_entity_match.py): `ok` is the
          match bit the families' `entity` metric reads; the second recogniser's bit
          (entity_match.cohere.items.jsonl) goes to the evidence.
norm      norm_eval.json (scripts/score/score_norm.py, written-form channel): one unit
          per annotated token (`utils.norm_eval._units`), `units` = the `norm_w` bits,
          `ok` = every graded unit right; the verified channel
          (`norm_eval.spoken.json`, `utils.norm_eval.verified_units`) goes to the evidence.
normcase  the same files; one item per reported case, right when every graded token is
          (build_conditions `normcase`).
nsw       nsw_eval.items.jsonl (scripts/score/score_nsw.py): `ok` is the value bit the
          families' `value` metric reads; for en the verified form verdict
          (build_conditions.load_nsw_form) goes to the evidence.
"""
import difflib
import functools
import json
import os
import re

from .base import Adapter, provenance, read_jsonl

UNSCOREABLE = "<UNSCOREABLE"
#: languages whose transcripts are aligned to the carrier character by character
CHAR_LANGS = ("zh", "ja", "ko")
_TRIM = " \t\n,;:!?，、；：！？\"'“”«»「」"
_MARK = {"correct": "✓", "wording": "✗ wording", "value": "✗ value", "missing": "✗ missing",
         "asr_artifact": "ASR artifact"}


def _hyp(text):
    """The transcript, or None when there is none (missing, empty, unscoreable)."""
    if text is None or not str(text).strip() or str(text).startswith(UNSCOREABLE):
        return None
    return str(text)


def _tokens(text, by_char):
    if by_char:
        return [(c.lower(), i, i + 1) for i, c in enumerate(text) if c.isalnum()]
    return [(m.group().lower(), m.start(), m.end()) for m in re.finditer(r"\w+", text)]


def carrier_slot(carrier, hyp, lang):
    """What `hyp` says where `carrier` has its `{}` slot: the transcript between the
    last word aligned to the carrier's text before the slot and the first word aligned
    to its text after it (whole transcript when nothing aligns; "" when nothing is
    between)."""
    at = carrier.index("{}")
    by_char = lang in CHAR_LANGS
    pre, suf = _tokens(carrier[:at], by_char), _tokens(carrier[at + 2:], by_char)
    hyp_t = _tokens(hyp, by_char)
    a = [t[0] for t in pre] + ["\0"] + [t[0] for t in suf]
    lo, hi = 0, len(hyp_t)
    sm = difflib.SequenceMatcher(None, a, [t[0] for t in hyp_t], autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            if blk.a + k < len(pre):
                lo = max(lo, blk.b + k + 1)
            elif blk.a + k > len(pre):
                hi = min(hi, blk.b + k)
    start = hyp_t[lo - 1][2] if lo else 0
    end = hyp_t[hi][1] if hi < len(hyp_t) else len(hyp)
    out = hyp[start:end].strip(_TRIM)
    tail = carrier[at + 2:].lstrip()[:1]
    if tail in ".。" and out.endswith(tail) and hi == len(hyp_t):
        out = out[:-1].rstrip(_TRIM)
    return out


def _slot_focus(item):
    """[start, end) of the slot's written form in the item's text."""
    at = item["carrier"].index("{}")
    return [at, at + len(item["written"])]


# --------------------------------------------------------------------------- #
# entityx
# --------------------------------------------------------------------------- #
def _spoken(entity, category):
    from utils.entity_items import spell_out
    try:
        return spell_out(entity, category)
    except (ValueError, IndexError, KeyError):
        return None


def describe_entityx(lang):
    return {"grade": "entity match", "kind": "pass", "unit": "", "higher": True,
            "expect": "entity · a spoken reading", "heard": "heard at the entity",
            "note": "One carrier sentence holding one code, phone number, amount, date or "
                    "address; right when the transcript holds any accepted reading of the "
                    "entity (utils/entity_match.py)."}


def load_entityx(leaf, data, lang):
    prov = provenance(data)
    second = {r["uttid"]: int(bool(r["ok"]))
              for r in read_jsonl(os.path.join(leaf, "entity_match.cohere.items.jsonl"))}
    out = {}
    for r in read_jsonl(os.path.join(leaf, "entity_match.items.jsonl")):
        u, ok = r["uttid"], int(bool(r["ok"]))
        it = prov.get(u, {})
        cat = r.get("category") or it.get("category")
        spoken = _spoken(r["entity"], cat)
        hyp = _hyp(r.get("hyp"))
        ev = []
        if hyp is None:
            ev.append("no transcript")
        elif not ok and r.get("edit") is not None:
            ev.append(f"edit rate {r['edit']:.2f}")
        if u in second:
            ev.append(f"Cohere ASR: {'match' if second[u] else 'miss'}")
        item = {"ok": ok,
                "expect": r["entity"] + (f" · “{spoken}”" if spoken else ""),
                "heard": (carrier_slot(it["carrier"], hyp, lang)
                          if hyp is not None and "carrier" in it else hyp),
                "evidence": " · ".join(ev) or None,
                "tags": [f"type: {cat}"] if cat else []}
        if "carrier" in it and "written" in it:
            item["focus"] = _slot_focus(it)
        out[u] = item
    return out


# --------------------------------------------------------------------------- #
# norm / normcase: norm_eval units
# --------------------------------------------------------------------------- #
def _norm_eval():
    from utils import norm_eval
    return norm_eval


@functools.lru_cache(maxsize=8)
def _specs(path, mtime):
    """`{uttid: (provenance item, utils.norm_eval.ItemSpec)}` of one data dir."""
    N = _norm_eval()
    return {u: (it, N.ItemSpec(it)) for u, it in provenance(os.path.dirname(path)).items()}


def specs(data):
    path = os.path.join(data, "provenance.json")
    try:
        return _specs(path, os.path.getmtime(path))
    except OSError:
        return {}


def _norm_items(path):
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
    except OSError:
        return {}, []
    return {it["uttid"]: it for it in d["items"]}, d.get("gold_excluded", [])


def unit_spans(spans):
    """The spans of each unit, in `utils.norm_eval._units` order: ungrouped spans one
    by one, then each group of one annotated token."""
    out, groups = [], {}
    for s in spans:
        if s.get("group") is None:
            out.append([s])
        else:
            groups.setdefault(s["group"], []).append(s)
    return out + list(groups.values())


def word_offsets(text):
    """`[(display, start, end)]` of the words `utils.norm_eval._words` keeps."""
    N = _norm_eval()
    out = []
    for m in re.finditer(r"\S+", text):
        w = m.group()
        if N._APOS_RE.sub("", w).strip(N._EDGE).lower():
            disp = w.strip(N._EDGE) or w
            at = m.start() + w.find(disp)
            out.append((disp, at, at + len(disp)))
    return out


def region_focus(text, written_regions):
    """[start, end) per region (`written` = its display words), searched in order."""
    words = word_offsets(text)
    out, cur = [], 0
    for written in written_regions:
        want = written.split()
        hit = None
        for a in range(cur, len(words) - len(want) + 1):
            if want and [w[0] for w in words[a:a + len(want)]] == want:
                hit = a
                break
        if hit is None:
            out.append(None)
            continue
        out.append([words[hit][1], words[hit + len(want) - 1][2]])
        cur = hit + len(want)
    return out


def norm_units(item, spec):
    """`[{written, readings, heard, verdict, adjudicated, known_wrong, cls, focus}]`
    per unit of one graded item (`spec`: its ItemSpec, or None)."""
    spans = item["spans"]
    regions = region_focus(spec.text if spec else "", [s["written"] for s in spans]) \
        if spec else [None] * len(spans)
    focus = {s["region"]: f for s, f in zip(spans, regions)}
    out = []
    for grp, u in zip(unit_spans(spans), _norm_eval()._units(spans)):
        readings = []
        for s in grp:
            ri = s["region"]
            if spec and ri < len(spec.regions) and spec.regions[ri]["written"] == s["written"]:
                readings.append(" / ".join(sorted({v["text"][ri] for v in spec.refs})))
        fs = [focus[s["region"]] for s in grp if focus.get(s["region"])]
        out.append({"written": " … ".join(s["written"] for s in grp),
                    "readings": " … ".join(readings) if len(readings) == len(grp) else None,
                    "heard": " … ".join(s["hyp_text"] or "∅" for s in grp),
                    "verdict": u["verdict"], "adjudicated": u["adjudicated"],
                    "known_wrong": u["known_wrong"], "cls": u["class"],
                    "focus": [min(f[0] for f in fs), max(f[1] for f in fs)] if fs else None})
    return out


def _unit_mark(u):
    mark = _MARK.get(u["verdict"], u["verdict"])
    if u["adjudicated"]:
        mark += " (judged)"
    if u["known_wrong"] and u["verdict"] != "correct":
        mark += " (the reported wrong reading)"
    return f"{u['written']} {mark}"


def _verified(leaf, written):
    spoken, _ = _norm_items(os.path.join(leaf, "norm_eval.spoken.json"))
    if not spoken:
        return {}
    by = {}
    for r in _norm_eval().verified_units(written, spoken):
        by.setdefault(r["uttid"], {})[r["k"]] = r
    return by


def _graded(units):
    """Indexes of the units the written grade counts (`asr_artifact` left out)."""
    return [k for k, u in enumerate(units) if u["verdict"] != "asr_artifact"]


def _norm_load(leaf, data, case, spoken_primary=False):
    sp = specs(data)
    primary_file = "norm_eval.spoken.json" if spoken_primary and os.path.isfile(os.path.join(leaf, "norm_eval.spoken.json")) else "norm_eval.json"
    written, excluded = _norm_items(os.path.join(leaf, primary_file))
    verified = {} if primary_file == "norm_eval.spoken.json" else _verified(leaf, written)
    reported = {}
    if case:
        try:
            with open(os.path.join(data, "provenance.json"), encoding="utf-8") as fh:
                reported = json.load(fh).get("text_source", {}).get("reported", {})
        except OSError:
            pass
    out = {}
    for u, it in written.items():
        prov, spec = sp.get(u, (None, None))
        units = norm_units(it, spec)
        graded = _graded(units)
        bits = [int(units[k]["verdict"] == "correct") for k in graded]
        wrong = [units[k] for k, b in zip(graded, bits) if not b]
        shown = wrong[0] if wrong else (units[graded[0]] if graded else
                                        units[0] if units else None)
        ver = verified.get(u, {})
        ev = [" · ".join(_unit_mark(x) for x in units)] if units else ["no graded token"]
        vk = [k for k in graded if k in ver and not ver[k]["artifact"]]
        if vk:
            ev.append(f"verified {sum(ver[k]['verified_ok'] for k in vk)}/{len(vk)}")
        if it.get("unscoreable"):
            ev.append("no transcript")
        item = {"ok": int(all(bits)) if bits else None,
                "strict": all(s.get("strict") is True for s in it.get("spans") or []) if it.get("spans") else None,
                "evidence": "; ".join(e for e in ev if e),
                "tags": [f"class: {c}" for c in dict.fromkeys(x["cls"] for x in units if x["cls"])]}
        if case:
            item["expect"] = prov.get("gold_spoken") if prov else None
            item["heard"] = _hyp(it.get("hyp"))
            if reported.get(u):
                item["evidence"] += f"; reported: {reported[u]}"
        else:
            item["units"] = bits
            item["expect"] = " · ".join(
                f"{x['written']} → {x['readings']}" if x["readings"] else x["written"]
                for x in units) or None
            item["heard"] = " · ".join(x["heard"] for x in units) or None
        if shown and shown["focus"]:
            item["focus"] = shown["focus"]
        out[u] = item
    for r in excluded:
        prov = sp.get(r["uttid"], ({}, None))[0]
        out.setdefault(r["uttid"], {"ok": None, "expect": prov.get("gold_spoken"),
                                    "evidence": f"not graded: {r.get('reason', 'gold excluded')}"})
    return out


def describe_norm(lang):
    return {"grade": "tokens read right (written channel)", "kind": "pass", "unit": "",
            "higher": True, "expect": "written → accepted reading", "heard": "transcribed",
            "note": "One sentence with 1–5 non-standard tokens (EngConf); each token is right "
                    "when the written-form transcript reads it an accepted way, and the item "
                    "when every token is; the pass rate counts tokens, as the families' "
                    "`written` does. The spoken-form check is the evidence's `verified`."}


def describe_norm_spoken(lang):
    return {"grade": "tokens read right (spoken channel)", "kind": "pass", "unit": "",
            "higher": True, "expect": "written → accepted reading", "heard": "spoken ASR (unnormalized)",
            "note": "One sentence with 1–5 non-standard tokens; graded on the spoken-form CTC "
                    "transcript (lowercase words only, no ITN/digits) so ASR inverse-text-normalization "
                    "cannot mask reading errors."}


def describe_normcase(lang):
    return {"grade": "case read right", "kind": "pass", "unit": "", "higher": True,
            "expect": "correct reading", "heard": "transcribed",
            "note": "One publicly reported normalization failure; right when every graded "
                    "token of the sentence is read correctly on the written-form transcript."}


# --------------------------------------------------------------------------- #
# nsw
# --------------------------------------------------------------------------- #
def value_text(cls, value):
    """The graded value of an nsw item, as text."""
    if cls == "date":
        y, m, d = value
        return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
    if cls == "time":
        h, m = value
        return f"{int(h)}:{int(m):02d}"
    if cls == "address":
        return f"{value['number']} {value['street']}"
    if cls == "measure":
        return f"{value['value']} {value['unit']}"
    if cls == "percent":
        return f"{value}%"
    if cls == "money" and isinstance(value, dict):   # {amount, currency[, per]} (nsw_money_clean)
        return f"{value['amount']} {value['currency']}" + (f"/{value['per']}" if value.get("per") else "")
    return str(value)


_REASON = {"value": "another value read", "missing": "no value heard",
           "empty": "no transcript"}


def describe_nsw(lang):
    how = ("utils/nsw_value.grade_en on the written-form norm_eval tokens; the verified "
           "form verdict is in the evidence" if lang == "en" else
           "utils/nsw_value.grade on the WER transcript's numbers")
    return {"grade": "value read right", "kind": "pass", "unit": "", "higher": True,
            "expect": "written → value", "heard": "heard at the span",
            "note": f"One carrier sentence holding one number or written form of 12 classes; "
                    f"right when the transcript says its value ({how})."}


def load_nsw(leaf, data, lang):
    from utils.nsw_value import numbers
    prov = provenance(data)
    form = {}
    if lang == "en":
        from scripts.results_doc.build_conditions import load_nsw_form
        try:
            form = load_nsw_form(leaf)
        except OSError:
            form = {}
    out = {}
    for r in read_jsonl(os.path.join(leaf, "nsw_eval.items.jsonl")):
        u = r["uttid"]
        it = prov.get(u, {})
        cls = r.get("class") or it.get("class")
        hyp = _hyp(r.get("heard_spoken") if r.get("channel") == "spoken" and r.get("heard_spoken") else r.get("heard"))
        expect = it.get("written")
        if "value" in it and cls:
            vt = value_text(cls, it["value"])
            if vt != expect:
                expect = f"{expect} → {vt}"
        acc = [a for s in it.get("nsw") or [] for a in s.get("accepted", [])]
        if acc and expect:
            expect += f" · “{acc[0]}”"
        ev = [_REASON.get(r.get("reason"), "") if not r["ok"] else ""]
        if hyp is not None and lang != "en" and cls != "characters":
            try:
                nums = numbers(lang, hyp, decimals=cls != "time")
            except Exception:  # noqa: BLE001 - the reading is a diagnostic only
                nums = []
            if nums:
                ev.append("numbers read: " + ", ".join(str(n) for n in nums if n is not None))
        if u in form:
            ev.append(f"form {'verified ✓' if form[u] else 'not verified ✗'}")
        item = {"ok": int(bool(r["ok"])), "expect": expect,
                "heard": (carrier_slot(it["carrier"], hyp, lang)
                          if hyp is not None and "carrier" in it else hyp),
                "evidence": " · ".join(e for e in ev if e) or None,
                "tags": [f"class: {cls}"] if cls else []}
        if "carrier" in it and "written" in it:
            item["focus"] = _slot_focus(it)
        out[u] = item
    return out


ADAPTERS = {
    "entityx": Adapter(("entity_match.items.jsonl", "entity_match.cohere.items.jsonl"),
                       describe_entityx, load_entityx),
    "norm": Adapter(("norm_eval.json", "norm_eval.spoken.json"), describe_norm,
                    lambda leaf, data, lang: _norm_load(leaf, data, case=False)),
    "norm_spoken": Adapter(("norm_eval.spoken.json", "norm_eval.json"), describe_norm_spoken,
                           lambda leaf, data, lang: _norm_load(leaf, data, case=False, spoken_primary=True)),
    "normcase": Adapter(("norm_eval.json", "norm_eval.spoken.json"), describe_normcase,
                        lambda leaf, data, lang: _norm_load(leaf, data, case=True)),
    "nsw": Adapter(("nsw_eval.items.jsonl", "norm_eval.json", "norm_eval.spoken.json"),
                   describe_nsw, load_nsw),
}
