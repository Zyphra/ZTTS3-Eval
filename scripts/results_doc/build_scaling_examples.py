#!/usr/bin/env python3
"""Select one representative early-vs-late audio example for each set on the Scaling overview.

Reads `explorer/snapshot/scaling.json` and the scored per-item leaves on disk (via
`scripts.results_doc.set_items`), classifies each overview set as `improved`, `flat`,
or `regressed` across its earliest and latest scored checkpoints, and picks a clear,
listenable utterance that illustrates that outcome:

  - improved  -> early failed (or high error), late passed (clean)
  - regressed -> early passed (clean), late failed (or high error)
  - flat      -> both early and late fail (showing what stayed stuck), or both pass

Writes `explorer/snapshot/scaling_examples.json` using repo-relative audio paths so
it stays portable and passes release hygiene checks.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from scripts.results_doc import set_items as si
from utils.per_uid import parse_wer
from utils.scp import load_scp, load_text

# Primary metric key on Scaling overview -> (task dir on disk, lang)
OVERVIEW_SET_METRICS = [
    ("fam_nsw_hard_en", "nsw_hard_clean", "en"),
    ("fam_repetition_hard_en", "repetition_hard_clean", "en"),
    ("fam_norm_hard_en", "norm_hard_clean", "en"),
    ("fam_homograph_hard_en", "homograph_hard_clean", "en"),
    ("fam_irregular_hard_en", "irregular_hard_clean", "en"),
    ("fam_norm_tail_en", "norm_tail_clean", "en"),
    ("fam_nsw_units_en", "nsw_units_clean", "en"),
    ("fam_nsw_magnitude_en", "nsw_magnitude_clean", "en"),
    ("fam_nsw_money_en", "nsw_money_clean", "en"),
    ("fam_lengthsweep_hard_en", "lengthsweep_hard_clean", "en"),
    ("fam_stream_intact_en", "stream_clean", "en"),
    ("fam_duet_pass_en", "duet_clean", "en"),
    ("fam_pauses_pass_en", "pauses_clean", "en"),
    ("fam_instruct_en", "instruct_clean", "en"),
    ("fam_instruct_v2_en", "instruct_v2_clean", "en"),
    ("fam_punctprosody_v2_en", "punctprosody_v2_clean", "en"),
    ("fam_pseudoword_v2_en", "pseudoword_v2_clean", "en"),
    ("fam_nsw_disc_en", "nsw_clean", "en"),
    ("fam_entityx_disc_en", "entityx_clean_sub1500", "en"),
    ("fam_pseudoword_disc_en", "pseudoword_clean", "en"),
    ("fam_phoneseq_disc_en", "phoneseq_clean", "en"),
    ("fam_repetition_disc_en", "repetition_clean", "en"),
]


def _resolve_wav_rel(media_root: str, leaf_rel: str, uid: str, scp: dict[str, str]) -> str | None:
    if uid in scp:
        cand = os.path.join(leaf_rel, "wavs", os.path.basename(scp[uid]))
        full = os.path.join(media_root, cand)
        if os.path.isfile(full) and os.path.getsize(full) > 4096:
            return cand
    cand = os.path.join(leaf_rel, "wavs", f"{uid}.wav")
    full = os.path.join(media_root, cand)
    if os.path.isfile(full) and os.path.getsize(full) > 4096:
        return cand
    return None


def _text_len_score(text: str) -> float:
    """Prefer concise, listenable utterances (40–180 chars)."""
    n = len(text or "")
    if 35 <= n <= 180:
        return 0.0
    if n < 35:
        return (35 - n) * 0.05
    return min(20.0, (n - 180) * 0.02)


def _pick_example(
    trend: str,
    desc: dict,
    common_uids: list[str],
    early_items: dict,
    late_items: dict,
    early_wer: dict,
    late_wer: dict,
    texts: dict[str, str],
) -> tuple[str | None, str]:
    kind = desc.get("kind", "pass")
    higher = bool(desc.get("higher", True))

    if kind == "pass":
        def score_cand(uid: str, want_e: int, want_l: int) -> tuple | None:
            ei, li = early_items.get(uid) or {}, late_items.get(uid) or {}
            eo, lo = ei.get("ok"), li.get("ok")
            if eo is None or lo is None:
                return None
            if int(bool(eo)) != want_e or int(bool(lo)) != want_l:
                return None
            # Prefer non-failed-generation examples with explicit heard text when possible
            ew = (early_wer.get(uid) or {}).get("wer")
            lw = (late_wer.get(uid) or {}).get("wer")
            has_heard = 0 if (ei.get("heard") and li.get("heard")) else 1
            not_missing = 0 if (not ei.get("failed") and not li.get("failed")) else 1
            # For norm/norm_spoken: prefer literal spoken-word matches (strict=True) on the passing side
            pass_it = li if want_l == 1 else (ei if want_e == 1 else None)
            not_strict = 0 if (pass_it is None or pass_it.get("strict") is not False and pass_it.get("strict") is not None) else 1
            # For improved: prefer low late WER; for regressed: prefer low early WER
            clean_wer = (lw if lw is not None else 0.1) if want_l == 1 else (ew if ew is not None else 0.1)
            # Prefer distinct heard strings on flips so the contrast is obvious
            diff_heard = 0 if (want_e != want_l and ei.get("heard") != li.get("heard")) else 1
            # For duet, prefer shorter dialogues with clean turn attribution contrast
            len_pen = _text_len_score(texts.get(uid, ""))
            return (not_missing, not_strict, has_heard, diff_heard, round(clean_wer, 2), round(len_pen, 1), uid)

        if trend == "improved":
            order = [(0, 1, "early failed → late passed"), (1, 1, "both passed (no flip available)")]
        elif trend == "regressed":
            order = [(1, 0, "early passed → late failed"), (0, 0, "both failed (no flip available)")]
        else:
            order = [(0, 0, "both early & late fail (flat)"), (1, 1, "both early & late pass (flat)")]

        for want_e, want_l, reason in order:
            cands = []
            for uid in common_uids:
                sc = score_cand(uid, want_e, want_l)
                if sc is not None:
                    cands.append((sc, uid))
            if cands:
                cands.sort(key=lambda x: x[0])
                return cands[0][1], reason
        return None, ""

    # value kind (e.g. lengthsweep_hard_clean: WER_CLIP, lower is better)
    cands = []
    for uid in common_uids:
        ei, li = early_items.get(uid) or {}, late_items.get(uid) or {}
        ev, lv = ei.get("value"), li.get("value")
        if ev is None or lv is None:
            continue
        gain = (lv - ev) if higher else (ev - lv)
        len_pen = _text_len_score(texts.get(uid, ""))
        if trend == "improved":
            if gain > 5:
                # Prefer clean late result + big improvement + listenable length
                good_late = 0 if ((lv >= 90) if higher else (lv <= 10)) else 1
                cands.append(((good_late, round(len_pen / 5.0), -round(gain, 1), uid), uid,
                              f"error dropped {ev:.1f} → {lv:.1f}" if not higher else f"rose {ev:.1f} → {lv:.1f}"))
        elif trend == "regressed":
            if gain < -5:
                cands.append(((round(len_pen / 5.0), round(gain, 1), uid), uid,
                              f"error rose {ev:.1f} → {lv:.1f}" if not higher else f"dropped {ev:.1f} → {lv:.1f}"))
        else:
            cands.append(((abs(gain), round(len_pen, 1), uid), uid, f"similar ({ev:.1f} → {lv:.1f})"))
    if cands:
        cands.sort(key=lambda x: x[0])
        return cands[0][1], cands[0][2]
    return None, ""


def _pack_side(pt: dict, metric_val: float, it: dict, w: dict, wav_rel: str) -> dict:
    out = {
        "system": pt["system"],
        "label": pt.get("label") or f"step {pt.get('step')}",
        "step": pt.get("step"),
        "metric_val": round(metric_val, 2),
        "ok": it.get("ok"),
        "value": it.get("value"),
        "expect": it.get("expect"),
        "heard": it.get("heard"),
        "evidence": it.get("evidence"),
        "tags": it.get("tags") or [],
        "wer": round(min(w["wer"], 1.0) * 100.0, 1) if w and w.get("wer") is not None else None,
        "gen_wav": wav_rel,
    }
    if it.get("units"):
        out["units_right"] = sum(1 for u in it["units"] if u)
        out["units_total"] = len(it["units"])
    if it.get("turns"):
        out["turns"] = it["turns"]
    return out


def build(release_root: str, media_root: str) -> dict:
    scaling_path = os.path.join(release_root, "explorer", "snapshot", "scaling.json")
    scaling = json.load(open(scaling_path, encoding="utf-8"))
    catalog = {m["key"]: m for m in scaling.get("metric_catalog", [])}
    arm = scaling["arms"][0]
    pts = arm["points"]

    examples = []
    seen_tasks = set()

    for mkey, task, lang in OVERVIEW_SET_METRICS:
        if task in seen_tasks:
            continue
        m = catalog.get(mkey)
        if not m:
            continue
        scored_pts = [p for p in pts if (p.get("metrics") or {}).get(mkey) is not None]
        if len(scored_pts) < 2:
            continue

        # Find earliest and latest checkpoints that have result dirs + wavs on disk
        # (check release_root first, then media_root)
        avail = []
        for p in scored_pts:
            leaf_rel = os.path.join("results", p["system"], task, lang)
            for cand_root in (release_root, media_root):
                if os.path.isdir(os.path.join(cand_root, leaf_rel)):
                    avail.append((p, leaf_rel, cand_root))
                    break
        if len(avail) < 2:
            continue

        early_pt, early_leaf_rel, early_root = avail[0]
        late_pt, late_leaf_rel, late_root = avail[-1]
        early_v = float(early_pt["metrics"][mkey])
        late_v = float(late_pt["metrics"][mkey])
        low = bool(m.get("low", False))
        gain = (early_v - late_v) if low else (late_v - early_v)
        if gain >= 2.0:
            trend = "improved"
        elif gain <= -2.0:
            trend = "regressed"
        else:
            trend = "flat"

        if not si.family_of(task):
            continue

        desc, early_items = si.attach(early_root, early_pt["system"], task, lang)
        _, late_items = si.attach(late_root, late_pt["system"], task, lang)

        ddir_rel = os.path.join("data", task, lang)
        ddir_root = release_root if os.path.isdir(os.path.join(release_root, ddir_rel)) else media_root
        ddir = os.path.join(ddir_root, ddir_rel)
        texts = load_text(os.path.join(ddir, "text"), missing_ok=True)
        prompt_texts = load_text(os.path.join(ddir, "prompt_text"), missing_ok=True)
        prompt_scp = load_scp(os.path.join(ddir, "prompt_wav.scp"), resolve=False, missing_ok=True)

        early_scp = load_scp(os.path.join(early_root, early_leaf_rel, "wav.scp"), resolve=False, missing_ok=True)
        late_scp = load_scp(os.path.join(late_root, late_leaf_rel, "wav.scp"), resolve=False, missing_ok=True)
        early_wer = parse_wer(os.path.join(early_root, early_leaf_rel, "wav_res_ref_text.wer"))
        late_wer = parse_wer(os.path.join(late_root, late_leaf_rel, "wav_res_ref_text.wer"))

        common_uids = []
        wav_pairs = {}
        for uid in sorted(set(early_items) & set(late_items)):
            ew = _resolve_wav_rel(early_root, early_leaf_rel, uid, early_scp)
            lw = _resolve_wav_rel(late_root, late_leaf_rel, uid, late_scp)
            if ew and lw:
                common_uids.append(uid)
                wav_pairs[uid] = (ew, lw)

        uid, reason = _pick_example(trend, desc, common_uids, early_items, late_items, early_wer, late_wer, texts)
        if not uid:
            continue

        seen_tasks.add(task)
        ei, li = early_items[uid], late_items[uid]
        ew_rel, lw_rel = wav_pairs[uid]

        # Resolve prompt wav (always repo-relative so snapshots stay portable)
        p_wav = prompt_scp.get(uid)
        if p_wav:
            if os.path.isabs(p_wav):
                for root_cand in (release_root, media_root):
                    if p_wav.startswith(os.path.abspath(root_cand) + os.sep):
                        p_wav = os.path.relpath(p_wav, os.path.abspath(root_cand))
                        break
            if os.path.isabs(p_wav) or not os.path.isfile(os.path.join(ddir_root, p_wav)) and not os.path.isfile(os.path.join(media_root, p_wav)):
                p_wav = None

        entry = {
            "task": task,
            "lang": lang,
            "family": desc.get("family"),
            "title": desc.get("title") or task,
            "metric_key": mkey,
            "metric_label": m["label"],
            "grade": desc.get("grade"),
            "kind": desc.get("kind"),
            "unit": m.get("unit") or "",
            "low": low,
            "trend": trend,
            "delta": round(late_v - early_v, 2),
            "uid": uid,
            "text": texts.get(uid) or "",
            "focus": li.get("focus") or ei.get("focus"),
            "reason": reason,
            "prompt_wav": p_wav,
            "prompt_text": prompt_texts.get(uid) or "",
            "early": _pack_side(early_pt, early_v, ei, early_wer.get(uid), ew_rel),
            "late": _pack_side(late_pt, late_v, li, late_wer.get(uid), lw_rel),
        }
        # For duet, include both speaker reference wavs
        if li.get("voices"):
            voices = []
            for v in li["voices"]:
                vw = v.get("wav")
                if vw and os.path.isfile(os.path.join(media_root, vw)):
                    voices.append({"speaker": v.get("speaker"), "id": v.get("id"), "wav": vw, "text": v.get("text", "")})
            if voices:
                entry["voices"] = voices

        examples.append(entry)

    return {
        "generated": datetime.date.today().isoformat(),
        "arm_id": arm["id"],
        "arm_label": arm["label"],
        "examples": examples,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release-root", default=REPO)
    ap.add_argument("--media-root", default=REPO)
    ap.add_argument("--out", default=os.path.join(REPO, "explorer", "snapshot", "scaling_examples.json"))
    args = ap.parse_args()
    payload = build(args.release_root, args.media_root)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    by_t = {}
    for e in payload["examples"]:
        by_t[e["trend"]] = by_t.get(e["trend"], 0) + 1
    print(f"[build_scaling_examples] wrote {len(payload['examples'])} examples to {args.out} ({by_t})")
    for e in payload["examples"]:
        print(f"  [{e['trend']:9s}] {e['task']:24s} {e['early']['step']}({e['early']['metric_val']})->{e['late']['step']}({e['late']['metric_val']})  {e['uid']}  {e['reason']}")


if __name__ == "__main__":
    main()
