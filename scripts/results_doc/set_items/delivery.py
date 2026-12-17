"""Set adapters (base.Adapter) for the delivery families: longform, oration, lengthsweep
(WER_CLIP per item), emotion (emotion match), nonverbal (NVMOS), repetition (exact count),
punctprosody (pair verdict), stylechan (style followed / prompt held).

The verdicts are the families view's own: WER and emotion match from build_conditions
METRICS (the dispatcher then applies the report's failure rule), emotion gated by the
set's prompt_emotion.txt, NVMOS from nvmos.txt (the view's macro is the mean of the
per-tag means), and the item-bank families from `<key>.txt` through
build_families.read_item_scores; the scorers' JSONL beside them only adds the detail.
"""
import json
import math
import os
import re

from scripts.results_doc.build_conditions import METRICS
from scripts.results_doc.build_families import read_item_scores
from utils.per_uid import parse_text

from .base import Adapter, provenance, read_jsonl

WER_FILES = METRICS["wer"][0]


def _num(v, nd=1, sign=False):
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _split_lines(path):
    """`[fields]` of the non-comment, non-`avg` lines of a whitespace table ([] when missing)."""
    try:
        with open(path, encoding="utf-8") as fh:
            rows = [line.split() for line in fh]
    except OSError:
        return []
    return [p for p in rows if len(p) >= 2 and p[0] != "avg" and not p[0].startswith("#")]


def _scores(leaf, key):
    """`{unit: value}` of the leaf's `<key>.txt` ({} when unreadable)."""
    sc = read_item_scores(os.path.join(leaf, f"{key}.txt"))
    return sc[2] if sc else {}


def _gen_report(leaf):
    """`{uttid: {duration_s, expected_s, ...}}` of generation_report.json."""
    d = _json(os.path.join(leaf, "generation_report.json")) or {}
    items = d.get("items")
    return items if isinstance(items, dict) else {}


def _scored(leaf, data, metric):
    """`{uttid: value}` of the METRICS loader on the set's items (build_conditions
    Report.draws before its failure rule); {} when the leaf has no score file."""
    try:
        vals = METRICS[metric][1](leaf)
    except (OSError, ValueError, KeyError):
        return {}
    U = set(parse_text(os.path.join(data, "text")))
    return {k: v for k, v in vals.items() if not U or k in U}


# --------------------------------------------------------------------------- #
# WER families: longform, oration, lengthsweep
# --------------------------------------------------------------------------- #
def _describe_wer(note):
    def describe(lang):
        return {"grade": "WER_CLIP", "kind": "value", "unit": "%", "higher": False,
                "expect": "", "heard": "", "note": note}
    return describe


def _load_longform(leaf, data, lang):
    prov = provenance(data)
    gen = _gen_report(leaf)
    vals = _scored(leaf, data, "wer")
    out = {}
    for uid, v in vals.items():
        it, g = prov.get(uid, {}), gen.get(uid, {})
        tags = []
        if it.get("n_units") is not None:
            tags.append(f"{it['n_units']} sentence{'s' if it['n_units'] != 1 else ''}")
        if it.get("n_chars") is not None:
            tags.append(f"{it['n_chars']} characters")
        ev = []
        if g.get("duration_s") is not None:
            ev.append(f"{g['duration_s']:.1f} s spoken"
                      + (f", {g['expected_s']:.1f} s expected"
                         if g.get("expected_s") is not None else ""))
        out[uid] = {"value": v, "tags": tags, "evidence": ev[0] if ev else None}
    return out


def _load_oration(leaf, data, lang):
    prov = provenance(data)
    gen = _gen_report(leaf)
    segs = {r["uttid"]: r for r in read_jsonl(os.path.join(leaf, "wav_res_ref_text.segments.jsonl"))
            if "uttid" in r}
    vals = _scored(leaf, data, "wer")
    out = {}
    for uid, v in vals.items():
        it, g, s = prov.get(uid, {}), gen.get(uid, {}), segs.get(uid, {})
        tags = []
        n_sent = it.get("n_sentences", it.get("n_units"))
        if n_sent is not None:
            tags.append(f"{n_sent} sentences")
        if it.get("n_chars") is not None:
            tags.append(f"{it['n_chars']} characters")
        if it.get("author"):
            tags.append(it["author"])
        ev = []
        dur = s.get("duration_s", g.get("duration_s"))
        if dur is not None:
            ev.append(f"{dur / 60:.1f} min")
        if s.get("n_segments"):
            ev.append(f"{s['n_segments']} segments")
        if s.get("n_failed_segments"):
            ev.append(f"{s['n_failed_segments']} segment(s) failed to transcribe")
        if s.get("status") and s["status"] != "scored":
            ev.append(s["status"])
        out[uid] = {"value": v, "tags": tags, "evidence": " · ".join(ev) or None}
    return out


def _load_lengthsweep(leaf, data, lang):
    prov = provenance(data)
    detail = {r["uttid"]: r for r in read_jsonl(os.path.join(leaf, "lengthsweep.jsonl"))
              if "uttid" in r}
    out = {}
    for uid, v in _scores(leaf, "lengthsweep").items():
        it, r = prov.get(uid, {}), detail.get(uid, {})
        bucket = r.get("bucket_s", it.get("target_bucket_s"))
        tags = [f"{bucket} s bucket"] if bucket is not None else []
        exp = r.get("expected_s", it.get("expected_s"))
        if exp is not None:
            tags.append(f"≈{exp:.0f} s expected")
        if r.get("runaway"):
            tags.append("runaway")
        if r.get("fail"):
            tags.append("failed")
        ev = []
        if r.get("onset_err") is not None or r.get("tail_err") is not None:
            ev.append(f"error first quarter {_num(r.get('onset_err'))} · "
                      f"last quarter {_num(r.get('tail_err'))}")
        if r.get("spk_drift") is not None:
            ev.append(f"speaker drift {r['spk_drift']:.3f}")
        if r.get("voice_held") is True:
            tags.append("voice held ✓")
        elif r.get("voice_held") is False:
            tags.append("voice drifted ✕")
        out[uid] = {"value": v, "tags": tags, "evidence": " · ".join(ev) or None}
    return out


# --------------------------------------------------------------------------- #
# emotion
# --------------------------------------------------------------------------- #
def _prompt_emotion(data):
    """`{uttid: (ok, heard)}` of the set's prompt_emotion.txt (the gate of the gated metric;
    read like build_conditions Report.prompt_ok)."""
    return {p[0]: (int(p[1] == "1"), p[3] if len(p) > 3 else None)
            for p in _split_lines(os.path.join(data, "prompt_emotion.txt"))}


def _describe_emotion(lang):
    return {"grade": "emotion match", "kind": "pass", "unit": "", "higher": True,
            "expect": "prompt's emotion", "heard": "recognized emotion",
            "note": "One item: a sentence spoken on an emotional CV3-Eval prompt; it passes when "
                    "emotion2vec+'s top class of the speech equals the prompt's emotion (a "
                    "missing, runaway or empty item counts wrong). The gated metric counts only "
                    "items whose prompt emotion2vec+ itself recognizes."}


def _load_emotion(leaf, data, lang):
    prov = provenance(data)
    gate = _prompt_emotion(data)
    vals = _scored(leaf, data, "emotion")
    rows = {r["uttid"]: r for r in read_jsonl(os.path.join(leaf, "emotion_scores.jsonl"))
            if "uttid" in r}
    out = {}
    for uid, ok in vals.items():
        r, it = rows.get(uid, {}), prov.get(uid, {})
        ref = r.get("ref_emotion", r.get("ref", it.get("emotion")))
        hyp = r.get("hyp_emotion", r.get("hyp"))
        level = r.get("level", it.get("level"))
        tags = [f"{ref}·{level}" if level else str(ref)]
        g = gate.get(uid)
        if g is None:
            tags.append("prompt not checked")
        elif g[0]:
            tags.append("gated")
        else:
            tags.append(f"not gated: prompt heard as {g[1]}")
        sc = r.get("scores") or {}
        ev = []
        if hyp in sc:
            ev.append(f"{hyp} {sc[hyp]:.2f}")
        if ref != hyp and ref in sc:
            ev.append(f"{ref} {sc[ref]:.2f}")
        out[uid] = {"ok": ok, "expect": f"{ref} ({level})" if level else ref,
                    "heard": hyp, "evidence": " · ".join(ev) or None, "tags": tags}
    return out


# --------------------------------------------------------------------------- #
# nonverbal
# --------------------------------------------------------------------------- #
def _describe_nonverbal(lang):
    return {"grade": "NVMOS", "kind": "value", "unit": "0–5", "higher": True,
            "expect": "tagged sound", "heard": "",
            "note": "One item: a sentence with a tagged non-verbal sound ([laugh], [sigh], …), "
                    "voiced from another clip of the same speaker; NVMOS rates the sound 0–5 "
                    "(a wav the scorer fails on counts 0). The system's score is the mean of "
                    "the per-tag means."}


_NV_POS = {"initial": "at the start", "medial": "mid-sentence", "final": "at the end"}


def _load_nonverbal(leaf, data, lang):
    prov = provenance(data)
    human = {p[0]: float(p[1]) for p in _split_lines(os.path.join(data, "human_nvmos.txt"))}
    trunc = {r["uttid"]: r.get("truncated") for r in
             read_jsonl(os.path.join(leaf, "nvmos_scores.jsonl")) if "uttid" in r}
    out = {}
    for p in _split_lines(os.path.join(leaf, "nvmos.txt")):
        uid, it = p[0], prov.get(p[0], {})
        tag = p[3] if len(p) > 3 else it.get("nv_tag")
        pos = p[4] if len(p) > 4 else it.get("nv_position")
        failed = len(p) > 6 and p[6] == "1"
        tags = [tag] + ([f"position: {pos}"] if pos else [])
        if len(p) > 5:
            tags.append(f"source: {p[5]}")
        if failed:
            tags.append("scorer failed (counts 0)")
        if trunc.get(uid):
            tags.append("rated on the first 12 s")
        ev = f"human recording {human[uid]:.2f}" if uid in human else None
        text = it.get("text") or ""
        m = re.search(r"\[" + re.escape(tag) + r"\]", text) if tag else None
        item = {"value": float(p[1]), "expect": f"[{tag}] {_NV_POS.get(pos, pos or '')}".strip(),
                "evidence": ev, "tags": tags}
        if m:
            item["focus"] = [m.start(), m.end()]
        out[uid] = item
    return out


# --------------------------------------------------------------------------- #
# repetition
# --------------------------------------------------------------------------- #
def _describe_repetition(lang):
    return {"grade": "exact count", "kind": "pass", "unit": "", "higher": True,
            "expect": "requested", "heard": "counted",
            "note": "One item: a word or clause written out 2–5 times; it passes when the "
                    "transcript repeats it exactly that many times (not under, over or runaway)."}


_SUBTYPE = {"exact_count": "repeated word", "near_loop": "near-identical clauses",
            "shared_prefix": "shared-prefix list"}


def _unit_span(text, unit):
    """[start, end) from the first to the last whole-word occurrence of `unit` in `text`."""
    hits = [m.span() for m in re.finditer(r"\b" + re.escape(unit) + r"\b", text, re.IGNORECASE)]
    return [hits[0][0], hits[-1][1]] if hits else None


def _load_repetition(leaf, data, lang):
    prov = provenance(data)
    detail = {r["uttid"]: r for r in read_jsonl(os.path.join(leaf, "repetition.jsonl"))
              if "uttid" in r}
    out = {}
    for uid, v in _scores(leaf, "repetition").items():
        it, r = prov.get(uid, {}), detail.get(uid, {})
        unit = r.get("target_unit", it.get("target_unit"))
        want = r.get("target_count", it.get("target_count"))
        got = r.get("heard_count")
        sub = r.get("subtype", it.get("subtype"))
        tags = [_SUBTYPE.get(sub, sub)] if sub else []
        if r.get("outcome"):
            tags.append(r["outcome"])
        item = {"ok": int(v), "expect": f"{want} × “{unit}”",
                "heard": None if got is None else f"{got} × “{unit}”",
                "evidence": None if r.get("count_err") in (None, 0)
                else f"count off by {r['count_err']:+d}", "tags": tags}
        span = _unit_span(it.get("text") or "", unit) if unit else None
        if span:
            item["focus"] = span
        out[uid] = item
    return out


# --------------------------------------------------------------------------- #
# punctprosody
# --------------------------------------------------------------------------- #
def _describe_punctprosody(lang):
    return {"grade": "pair accuracy", "kind": "pass", "unit": "", "higher": True,
            "expect": "punctuation contrast", "heard": "measured",
            "note": "One item: a pair of texts differing only in punctuation, same prompt "
                    "(plain arm a, marked arm b); both arms carry the pair's verdict: does the "
                    "marked text sound the way its punctuation asks?",
            "pairs": {"grade": "contrast realized",
                      "note": "One pair: the same sentence spoken twice on the same prompt, "
                              "plain and with the punctuation mark, graded on whether the marked "
                              "take differs from the plain one the way the mark asks."}}


#: contrast -> (tag, expectation)
_CONTRAST = {
    "question_vs_decl": ("? vs .", "the question ends rising: terminal F0 slope of ? ≥ that of . "
                                   "+ 1 st/s"),
    "comma_boundary": (", vs none", "a longer pause at the comma: ≥ 45 ms more than without it"),
    "dash_ellipsis": ("— / … vs none", "a longer pause at the dash or ellipsis: ≥ 45 ms more "
                                       "than without it"),
    "exclaim_vs_decl": ("! vs .", "the exclamation is livelier: pitch range ≥ 0.8 st wider or "
                                  "peak emphasis ≥ 1.5 dB stronger than the statement"),
}


def _pair_heard(r):
    fa, fb = r.get("feat_a") or {}, r.get("feat_b") or {}
    c = r.get("contrast")
    if c == "question_vs_decl":
        return (f"terminal F0 slope: marked {_num(fb.get('term_slope_st_s'), sign=True)}, plain "
                f"{_num(fa.get('term_slope_st_s'), sign=True)} st/s")
    if c in ("comma_boundary", "dash_ellipsis"):
        pa = r["pause_a_ms"] if r.get("pause_a_ms") is not None else fa.get("max_pause_ms")
        pb = r["pause_b_ms"] if r.get("pause_b_ms") is not None else fb.get("max_pause_ms")
        how = "aligned" if r.get("pause_a_ms") is not None else "longest pause"
        return f"{how}: marked {_num(pb, 0)} ms, plain {_num(pa, 0)} ms"
    if c == "exclaim_vs_decl":
        db = (fb["peak_boost_db"] - fa["peak_boost_db"]
              if fa.get("peak_boost_db") is not None and fb.get("peak_boost_db") is not None
              else None)
        return (f"pitch range: marked {_num(fb.get('f0_range_st'))}, plain "
                f"{_num(fa.get('f0_range_st'))} st; peak emphasis {_num(db, sign=True)} dB")
    return None


#: contrast -> (plain arm's mark, marked arm's mark); dash_ellipsis reads its mark from the text
_MARKS = {"question_vs_decl": (".", "?"), "exclaim_vs_decl": (".", "!"),
          "comma_boundary": ("no comma", ","), "dash_ellipsis": ("no mark", None)}


def _pair_member(contrast, arm, text):
    """The arm as the reader sees it: "plain ." / "marked ?"; the marked arm carries the mark."""
    plain, marked = _MARKS.get(contrast, ("", ""))
    if arm == "a":
        return f"plain {plain}".strip()
    if marked is None:
        marked = "—" if "—" in text else "…" if ("..." in text or "…" in text) else ""
    return f"marked {marked}".strip()


def _arm_measures(feat, pause_ms):
    """One arm's prosody features, with units."""
    m = {"terminal F0 slope": f"{_num(feat.get('term_slope_st_s'), 1, True)} st/s",
         "F0 range": f"{_num(feat.get('f0_range_st'))} st",
         "longest pause": f"{_num(feat.get('max_pause_ms'), 0)} ms",
         "peak boost": f"{_num(feat.get('peak_boost_db'))} dB",
         "duration": f"{_num(feat.get('dur_s'), 2)} s"}
    if pause_ms is not None:
        m["boundary pause (aligned)"] = f"{_num(pause_ms, 0)} ms"
    return m


def _diff_span(text, other):
    """[start, end) of where `text` differs from its pair partner `other`, widened back to the
    start of the word before it (so a plain arm, which lacks the mark, still shows where it
    would be) and trimmed of surrounding spaces."""
    p = 0
    while p < min(len(text), len(other)) and text[p] == other[p]:
        p += 1
    s = 0
    while s < min(len(text), len(other)) - p and text[-1 - s] == other[-1 - s]:
        s += 1
    end = len(text) - s
    start = p
    while start > 0 and text[start - 1] == " ":
        start -= 1
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end > start and text[end - 1] == " ":
        end -= 1
    return [start, end] if end > start else None


def _load_punctprosody(leaf, data, lang):
    prov = provenance(data)
    detail = {r["pair_id"]: r for r in read_jsonl(os.path.join(leaf, "punctprosody.jsonl"))
              if "pair_id" in r}
    arms = {}
    for it in prov.values():
        arms.setdefault(it.get("pair_id"), {})[it.get("arm")] = it
    out = {}
    for pid, v in _scores(leaf, "punctprosody").items():
        r, pair = detail.get(pid, {}), arms.get(pid, {})
        contrast = r.get("contrast") or next((it.get("contrast") for it in pair.values()), None)
        label, expect = _CONTRAST.get(contrast, (contrast, contrast))
        uids = {"a": r.get("uttid_a"), "b": r.get("uttid_b")}
        for arm in ("a", "b"):
            it = pair.get(arm) or prov.get(uids[arm]) or {}
            uid = uids[arm] or it.get("uttid")
            if not uid:
                continue
            other = pair.get("b" if arm == "a" else "a", {})
            item = {"ok": int(v), "expect": expect, "heard": _pair_heard(r),
                    "evidence": None if r.get("delta") is None
                    else f"{r.get('metric')}={r['delta']}",
                    "tags": [label, f"{pid} · {'plain' if arm == 'a' else 'marked'} arm"],
                    "pair": pid, "member": _pair_member(contrast, arm, it.get("text") or "")}
            if r.get(f"feat_{arm}"):
                item["measures"] = _arm_measures(r[f"feat_{arm}"], r.get(f"pause_{arm}_ms"))
            span = _diff_span(it.get("text") or "", other.get("text") or "")
            if span:
                item["focus"] = span
            out[uid] = item
    return out


# --------------------------------------------------------------------------- #
# stylechan (stylechan_whisper / shout / room / tel; the set name is the leaf's parent)
# --------------------------------------------------------------------------- #
def _describe_stylechan(lang):
    return {"grade": "style followed / prompt held", "kind": "pass", "unit": "", "higher": True,
            "expect": "condition", "heard": "measured vs the neutral take",
            "note": "One item: a sentence on an EARS prompt of one speaker, graded against the "
                    "same system's speech on that speaker's neutral prompt: a whispered or "
                    "shouted prompt passes when the style carries over; a room or telephone "
                    "prompt passes when the voicing stays as in the neutral take.",
            "pairs": {"grade": "style carried over / voicing held",
                      "note": "One pair: the same text spoken by the same system on the styled "
                              "(or channel-degraded) prompt and on the same speaker's neutral "
                              "prompt."}}


_STYLE_EXPECT = {
    "whisper": "whispered: voicing confidence ≥ 0.08 or voiced fraction ≥ 0.06 lower, or "
               "≥ 5 dB quieter, or HF tilt ≥ 4 dB up and ≥ 2 dB quieter",
    "shout": "shouted: ≥ 3 LU louder, HF tilt ≥ 2.5 dB up or median F0 ≥ 2.5 st higher",
    "room": "room prompt, neutral voice kept: voiced fraction within 0.14 of the neutral take",
    "tel": "telephone prompt, neutral voice kept: voiced fraction within 0.14 of the neutral "
           "take",
}


def _style_heard(cond, f, n):
    def d(k):
        return f[k] - n[k] if f.get(k) is not None and n.get(k) is not None else None
    if cond in ("whisper", "shout"):
        f0 = (12.0 * math.log2(f["f0_med_hz"] / n["f0_med_hz"])
              if f.get("f0_med_hz") and n.get("f0_med_hz") else None)
        return (f"voicing {_num(d('voicing'), 3, True)}, voiced {_num(d('voiced_frac'), 3, True)}, "
                f"loudness {_num(d('lufs'), 1, True)} LU, HF tilt {_num(d('hf_tilt_db'), 1, True)} "
                f"dB, F0 {_num(f0, 1, True)} st")
    return (f"voiced fraction {_num(f.get('voiced_frac'), 3)} vs {_num(n.get('voiced_frac'), 3)} "
            f"neutral")


def _style_measures(f):
    """One take's style features, with units."""
    return {"voiced fraction": _num(f.get("voiced_frac"), 3),
            "voicing": _num(f.get("voicing"), 3),
            "loudness": f"{_num(f.get('lufs'))} LUFS",
            "median F0": f"{_num(f.get('f0_med_hz'), 0)} Hz",
            "HF tilt": f"{_num(f.get('hf_tilt_db'))} dB"}


def _scp(path):
    """`{uttid: path}` of a Kaldi scp ({} when missing)."""
    try:
        with open(path, encoding="utf-8") as fh:
            return dict(p for p in (line.split(None, 1) for line in fh) if len(p) == 2)
    except OSError:
        return {}


def _load_stylechan(leaf, data, lang):
    prov = provenance(data)
    leaf = os.path.normpath(leaf)
    set_ = os.path.basename(os.path.dirname(leaf))
    model = os.path.basename(os.path.dirname(os.path.dirname(leaf)))
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.normpath(data))))
    neutral_prompt = {u: p.strip() for u, p in _scp(os.path.join(
        root, "data", "stylechan_clean", lang, "prompt_wav.scp")).items()}
    detail = {r["uttid"]: r for r in read_jsonl(os.path.join(leaf, "stylechan.jsonl"))
              if "uttid" in r}
    out = {}
    for uid, v in _scores(leaf, "stylechan").items():
        it, r = prov.get(uid, {}), detail.get(uid, {})
        cond = r.get("condition") or it.get("condition") or set_.rpartition("_")[2]
        tags = [cond] + ([f"speaker {it['speaker']}"] if it.get("speaker") else [])
        meta = it.get("channel_meta") or {}
        if meta.get("room_id"):
            tags.append(f"room {meta['room_id']}")
        if meta.get("realized_loss") is not None:
            tags.append(f"{100 * meta['realized_loss']:.0f}% packets lost")
        item = {"ok": int(v), "expect": _STYLE_EXPECT.get(cond, cond),
                "heard": _style_heard(cond, r.get("feat") or {}, r.get("neutral_feat") or {})
                if r else None,
                "evidence": None if r.get("delta") is None else f"{r.get('metric')}={r['delta']}",
                "tags": tags, "pair": uid, "member": f"{cond} prompt",
                "partner": {"member": "neutral prompt",
                            "wav": f"results/{model}/stylechan_clean/{lang}/wavs/{uid}.wav",
                            "prompt_wav": neutral_prompt.get(uid)}}
        if r.get("feat"):
            item["measures"] = _style_measures(r["feat"])
        if r.get("neutral_feat"):
            item["partner"]["measures"] = _style_measures(r["neutral_feat"])
        out[uid] = item
    return out




# --------------------------------------------------------------------------- #
# instruct (style instructions paired against the same base_id's neutral take)
# --------------------------------------------------------------------------- #
def _describe_instruct(lang):
    return {"grade": "style instruction followed", "kind": "pass", "unit": "", "higher": True,
            "expect": "instruction", "heard": "measured vs neutral take",
            "note": "One pair: the same sentence spoken with a style instruction (whisper, loud, "
                    "fast, slow, high/low pitch, happy/sad/angry) and without any instruction "
                    "(neutral baseline) by the same system.",
            "pairs": {"grade": "style instruction followed",
                      "note": "One pair: styled take (left) vs unstyled neutral baseline of the "
                              "same text and speaker (right)."}}


def _instruct_measures(r):
    m = {
        "duration": f"{_num(r.get('speech_s'), 2)} s",
        "median F0": f"{_num(r.get('f0_med_hz'), 0)} Hz",
        "loudness": f"{_num(r.get('lufs'), 1)} LUFS",
        "voicing": _num(r.get("voicing"), 3),
        "voiced fraction": _num(r.get("voiced_frac"), 3),
        "speaker sim": _num(r.get("spk_sim"), 3),
    }
    if r.get("emo_top"):
        et = f" ({r['emo_target']:.2f})" if r.get("emo_target") is not None else ""
        m["emotion2vec+"] = f"{r['emo_top']}{et}"
    return m


def _instruct_heard(r, n):
    metric, val, cat = r.get("metric"), r.get("value"), r.get("category") or ""
    if metric == "duration_ratio":
        return (f"duration {_num(val, 2)}× neutral "
                f"({_num(r.get('speech_s'), 1)} s vs {_num(n.get('speech_s'), 1)} s)")
    if metric == "voicing_drop":
        dl = (r["lufs"] - n["lufs"]) if r.get("lufs") is not None and n.get("lufs") is not None else None
        return (f"voicing drop {_num(val, 3, True)} ({_num(r.get('voicing'), 3)} vs "
                f"{_num(n.get('voicing'), 3)}), loudness {_num(dl, 1, True)} LU")
    if metric == "lufs_rise_db":
        return (f"loudness {_num(val, 1, True)} dB "
                f"({_num(r.get('lufs'), 1)} vs {_num(n.get('lufs'), 1)} LUFS)")
    if metric == "f0_shift_st":
        return (f"F0 shift {_num(val, 1, True)} st "
                f"({_num(r.get('f0_med_hz'), 0)} vs {_num(n.get('f0_med_hz'), 0)} Hz)")
    if metric == "emotion_gain":
        return (f"emotion2vec+ {cat} {_num(r.get('emo_target'), 2)} "
                f"(top: {r.get('emo_top') or 'n/a'}), gain {_num(val, 2, True)}")
    return None if val is None else f"{metric}={_num(val, 3)}"


def _load_instruct(leaf, data, lang):
    prov = provenance(data)
    leaf = os.path.normpath(leaf)
    set_ = os.path.basename(os.path.dirname(leaf))
    model = os.path.basename(os.path.dirname(os.path.dirname(leaf)))
    rows = [r for r in read_jsonl(os.path.join(leaf, "instruct.jsonl")) if "uttid" in r]
    neutrals = {r["base_id"]: r for r in rows if r.get("category") == "neutral" and r.get("base_id")}
    out = {}
    for r in rows:
        uid = r["uttid"]
        cat = r.get("category")
        if cat == "neutral":
            continue
        it = prov.get(uid, {})
        neut = neutrals.get(r.get("base_id") or it.get("base_id")) or {}
        phr = r.get("phrasing_style") or it.get("phrasing_style") or ""
        vm = r.get("voice_mode") or it.get("voice_mode") or ""
        instr = it.get("instruction") or ""
        expect = f"{cat}" + (f" ({phr})" if phr else "") + (f": “{instr}”" if instr else "")
        tags = [t for t in (cat, phr, vm, "strict ✓" if r.get("strict") else None,
                            "words missed" if r.get("words_ok") is False else None) if t]
        ev = []
        if r.get("metric") and r.get("value") is not None:
            ev.append(f"{r['metric']}={_num(r['value'], 3)}")
        if r.get("sim_drop") is not None:
            ev.append(f"spk drop {_num(r['sim_drop'], 3, True)}")
        item = {
            "ok": 1 if r.get("ok") else 0,
            "expect": expect,
            "heard": _instruct_heard(r, neut),
            "evidence": " · ".join(ev) or None,
            "tags": tags,
            "pair": uid,
            "member": f"{cat}" + (f" ({phr})" if phr else ""),
            "measures": _instruct_measures(r),
        }
        if neut.get("uttid"):
            item["partner"] = {
                "member": "neutral baseline",
                "wav": f"results/{model}/{set_}/{lang}/wavs/{neut['uttid']}.wav",
                "measures": _instruct_measures(neut),
            }
        out[uid] = item
    return out


# --------------------------------------------------------------------------- #
# duet
# --------------------------------------------------------------------------- #
def _describe_duet(lang):
    return {"grade": "duet pass", "kind": "pass", "unit": "", "higher": True,
            "expect": "speakers & form", "heard": "turn attribution",
            "note": "One item: a 6–10 turn two-speaker dialogue (structured turns or inline "
                    "[speaker:N] labels) with two cloned reference voices; passes when the "
                    "dialogue is intact and ≥80% of scored turns match their assigned speaker's "
                    "embedding (click any turn timestamp to play that turn)."}


def _load_duet(leaf, data, lang):
    prov = provenance(data)
    rows = [r for r in read_jsonl(os.path.join(leaf, "duet.jsonl")) if "uttid" in r]
    out = {}
    for r in rows:
        uid = r["uttid"]
        it = prov.get(uid, {})
        form = r.get("form") or it.get("form") or ""
        gcls = r.get("gender_class") or it.get("gender_class") or ""
        pg = r.get("pair_genders") or it.get("pair_genders") or ""
        dlg = r.get("dialogue_id") or it.get("dialogue_id") or ""
        turn_texts = it.get("turn_texts") or []
        turn_spks = r.get("turn_speakers") or it.get("turn_speakers") or []
        attributed = r.get("attributed") or []
        spans = r.get("turn_spans") or []
        coses = r.get("turn_cos") or []
        n_turns = r.get("n_turns") or len(turn_spks) or len(turn_texts)

        turns = []
        units = []
        for i in range(n_turns):
            spk = turn_spks[i] if i < len(turn_spks) else (1 if i % 2 == 0 else 2)
            txt = turn_texts[i] if i < len(turn_texts) else ""
            attr = attributed[i] if i < len(attributed) else None
            span = spans[i] if i < len(spans) else None
            cos = coses[i] if i < len(coses) else None
            ok_t = None if attr is None else (1 if attr == spk else 0)
            if ok_t is not None:
                units.append(ok_t)
            turns.append({
                "idx": i + 1,
                "speaker": spk,
                "text": txt,
                "heard": attr,
                "ok": ok_t,
                "span": span,
                "cos": cos,
            })

        voice_wavs = (it.get("gen") or {}).get("voices") or []
        voice_spks = it.get("voice_speakers") or []
        voice_txts = it.get("voice_texts") or []
        voices = []
        for k in range(max(len(voice_wavs), len(voice_spks), 2)):
            if k >= len(voice_wavs) and k >= len(voice_spks):
                break
            voices.append({
                "speaker": k + 1,
                "id": voice_spks[k] if k < len(voice_spks) else f"spk{k + 1}",
                "wav": voice_wavs[k] if k < len(voice_wavs) else None,
                "text": voice_txts[k] if k < len(voice_txts) else "",
            })

        n_corr = r.get("n_correct_turns") or 0
        n_sc = r.get("n_scored_turns") or 0
        intact = r.get("intact")
        seg = r.get("seg") or ""
        if r.get("seg_failed"):
            heard = "segmentation failed"
        else:
            heard = f"{n_corr}/{n_sc} turns right · {'intact' if intact else 'not intact'}"

        ev = []
        if seg:
            ev.append(f"seg: {seg}")
        if r.get("ref_similarity") is not None:
            ev.append(f"ref sim {r['ref_similarity']:.2f}")
        if r.get("align_error"):
            ev.append(str(r["align_error"]))

        tags = [t for t in (form, gcls, pg, dlg) if t]
        if r.get("collapsed"):
            tags.append("collapsed")
        if intact is False:
            tags.append("not intact")

        item = {
            "ok": 1 if r.get("ok") else 0,
            "expect": f"{n_turns} turns · {form}" + (f" · {pg}" if pg else ""),
            "heard": heard,
            "evidence": " · ".join(ev) or None,
            "tags": tags,
            "turns": turns,
            "voices": voices,
        }
        if units:
            item["units"] = units
        out[uid] = item
    return out


# --------------------------------------------------------------------------- #
# pauses
# --------------------------------------------------------------------------- #
def _describe_pauses(lang):
    return {"grade": "pause control", "kind": "pass", "unit": "", "higher": True,
            "expect": "marked pauses", "heard": "measured gaps",
            "note": "One item: a sentence with explicit pause markers (or an unmarked control); "
                    "passes when intact and each marked pause lands in its target duration bucket "
                    "without spurious false gaps."}


def _load_pauses(leaf, data, lang):
    prov = provenance(data)
    rows = [r for r in read_jsonl(os.path.join(leaf, "pauses.jsonl")) if "uttid" in r]
    out = {}
    for r in rows:
        uid = r["uttid"]
        it = prov.get(uid, {})
        form = r.get("form") or it.get("form") or ""
        at = r.get("at") or it.get("at") or ""
        marks = r.get("marks") or []
        if form == "control":
            expect = "no spurious pauses (control)"
            mg = r.get("max_unmarked_gap")
            heard = f"max gap {mg:.2f}s" + (" · false gap" if r.get("false_gap") else " · clean") if mg is not None else "—"
        else:
            expect = ", ".join(f"{m.get('word','')} [{m.get('lo',0):.2f}–{m.get('hi',0):.2f}s]" for m in marks) or f"{r.get('n_marks',0)} marks"
            heard = ", ".join(f"{m.get('gap',0):.2f}s ({'✓' if m.get('hit') else '✕'})" for m in marks) or "not aligned"
        tags = [t for t in (form, at, "false gap" if r.get("false_gap") else None,
                            "not intact" if r.get("intact") is False else None) if t]
        out[uid] = {
            "ok": 1 if r.get("ok") else 0,
            "expect": expect,
            "heard": heard,
            "evidence": r.get("align_error") or (f"WER {r['wer']:.1f}%" if r.get("wer") is not None else None),
            "tags": tags,
        }
    return out


# --------------------------------------------------------------------------- #
# stream
# --------------------------------------------------------------------------- #
def _describe_stream(lang):
    return {"grade": "stream intact", "kind": "pass", "unit": "", "higher": True,
            "expect": "streaming passage", "heard": "intactness & joins",
            "note": "One item: a passage streamed in chunks (or spoken whole as control); "
                    "passes when intact with low WER and clean chunk joins."}


def _load_stream(leaf, data, lang):
    prov = provenance(data)
    rows = [r for r in read_jsonl(os.path.join(leaf, "stream.jsonl")) if "uttid" in r]
    out = {}
    for r in rows:
        uid = r["uttid"]
        it = prov.get(uid, {})
        form = r.get("form") or it.get("form") or ""
        n_ch = r.get("n_chunks")
        vcf = r.get("voiced_chunk_frac")
        ev = []
        if r.get("wer_clip") is not None:
            ev.append(f"WER {r['wer_clip']:.1f}%")
        if vcf is not None:
            ev.append(f"voiced chunks {vcf * 100:.0f}%")
        if r.get("spk_drift") is not None:
            ev.append(f"spk drift {r['spk_drift']:.3f}")
        tags = [t for t in (form, f"{n_ch} chunks" if n_ch else None,
                            "runaway" if r.get("runaway") else None) if t]
        out[uid] = {
            "ok": 1 if r.get("ok") else 0,
            "expect": f"{form} ({n_ch} chunks)" if n_ch else form,
            "heard": "intact ✓" if r.get("ok") else (f"WER {r['wer_clip']:.1f}%" if r.get("wer_clip") is not None else "failed"),
            "evidence": " · ".join(ev) or None,
            "tags": tags,
        }
    return out


ADAPTERS = {
    "longform": Adapter(
        WER_FILES + ("generation_report.json",),
        _describe_wer("One item: a 16–25 s passage spoken in one request; WER_CLIP of its "
                      "transcript (capped at 100%; a missing, runaway, length-capped or empty "
                      "item counts 100)."),
        _load_longform),
    "oration": Adapter(
        WER_FILES + ("generation_report.json", "wav_res_ref_text.segments.jsonl"),
        _describe_wer("One item: a 4–6 min speech through the sentence harness, transcribed in "
                      "15–28 s pieces cut at silences; WER_CLIP of the joined transcript (a "
                      "missing, runaway, length-capped or empty item counts 100)."),
        _load_oration),
    "lengthsweep": Adapter(
        ("lengthsweep.txt", "lengthsweep.jsonl"),
        _describe_wer("One item: a text sized for one rung of the 3–100 s ladder, in one request "
                      "without the harness; WER_CLIP of its transcript (capped at 100%)."),
        _load_lengthsweep),
    "emotion": Adapter(("emotion_scores.jsonl",), _describe_emotion, _load_emotion),
    "nonverbal": Adapter(("nvmos.txt", "nvmos_scores.jsonl"), _describe_nonverbal,
                         _load_nonverbal),
    "repetition": Adapter(("repetition.txt", "repetition.jsonl"), _describe_repetition,
                          _load_repetition),
    "punctprosody": Adapter(("punctprosody.txt", "punctprosody.jsonl"), _describe_punctprosody,
                            _load_punctprosody),
    "stylechan": Adapter(("stylechan.txt", "stylechan.jsonl"), _describe_stylechan,
                         _load_stylechan),
    "instruct": Adapter(("instruct.txt", "instruct.jsonl"), _describe_instruct,
                        _load_instruct),
    "duet": Adapter(("duet.txt", "duet.jsonl"), _describe_duet, _load_duet),
    "pauses": Adapter(("pauses.txt", "pauses.jsonl"), _describe_pauses, _load_pauses),
    "stream": Adapter(("stream.txt", "stream.jsonl"), _describe_stream, _load_stream),
}
