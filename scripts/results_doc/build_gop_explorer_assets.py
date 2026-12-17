#!/usr/bin/env python3
"""Precompute what explorer/gop_explorer.py serves but should not compute itself.

    .venv/bin/python scripts/results_doc/build_gop_explorer_assets.py [--out results/_gop_bench/explorer]

Writes under --out:
  human/h_<sha>.wav + human_index.json   short human reference clips per heteronym-sense exemplar class.
                                         Only LibriTTS (CC BY 4.0) and Granary/YODAS (CC BY) are exported: VoxBlink2 and
                                         Emilia are CC-BY-NC and mostly YouTube voices, so they never leave the machine.
  phone.json                             Kokoro single-phone-edit renditions with the GOP-SF-PC percentile of every phone.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

A = os.path.join(REPO, "assets", "gop")
BENCH = os.path.join(REPO, "results", "_gop_bench")
CLIPS_PER_CLASS = 3


class WavAudio:
    """Drop-in for build_gop_listening.Audio.tensor: writes a 16 kHz wav crop, returns its file name."""

    def __init__(self, out):
        self.out = out
        os.makedirs(out, exist_ok=True)

    def tensor(self, wav16k, key, t0=None, t1=None, pad=0.6):
        import soundfile as sf
        x = wav16k.numpy()
        if t0 is not None:
            x = x[max(0, int((t0 - pad) * 16000)):min(len(x), int((t1 + pad) * 16000))]
        name = "h_" + hashlib.sha1(key.encode()).hexdigest()[:14] + ".wav"
        path = os.path.join(self.out, name)
        if not os.path.exists(path):
            sf.write(path, x, 16000, subtype="PCM_16")
        return name


def humans(out):
    from scripts.results_doc.build_gop_listening import Humans
    audio = WavAudio(os.path.join(out, "human"))
    hm = Humans(audio)
    index = {}
    for cls in sorted(hm.by_cls):
        if not cls.startswith("hom:"):
            continue
        clips = hm.clips(cls, CLIPS_PER_CLASS)
        if clips:
            index[cls] = [{"file": c["audio"], "corpus": c["corpus"], "text": c["text"]} for c in clips]
    with open(os.path.join(out, "human_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False)
    return len(index), sum(len(v) for v in index.values())


def phone(out):
    from scripts.analysis import bench_gop as B
    from utils.pron import Calibration, IpaTokenizer, load_vocab, misaki_to_ipa
    cfg = json.load(open(os.path.join(A, "config_en.json")))
    cal = Calibration(os.path.join(REPO, cfg["calibration"]))
    tok = IpaTokenizer(load_vocab())
    raw = pickle.load(open(os.path.join(BENCH, "cache_inject.pkl"), "rb"))
    rows = [json.loads(l) for l in open(os.path.join(A, "kokoro_inject_en.jsonl"), encoding="utf-8")]
    text = {}
    for l in open(os.path.join(BENCH, "kokoro_inject", "en", "text"), encoding="utf-8"):
        k, _, v = l.rstrip("\n").partition(" ")
        text[k] = v
    canon, sents = {}, {}
    for r in rows:
        sid = r["sent_id"]
        if sid not in canon:
            labels, ul = [], []
            for u in r["units"]:
                ids = tok(misaki_to_ipa(u))
                ul.append(list(range(len(labels), len(labels) + len(ids))))
                labels += ids
            canon[sid] = (labels, ul)
        s = sents.setdefault(sid, {"id": sid, "text": text.get(r["uttid"], ""), "words": r["words"],
                                   "units": [misaki_to_ipa(u) for u in r["units"]], "unit_word": r["unit_word"],
                                   "voices": {}})
        pct = None
        if r["uttid"] in raw and "error" not in raw[r["uttid"]]:
            labels, ul = canon[sid]
            us = B.unit_method_scores(raw[r["uttid"]], labels, ul, cal, tok.inv, cfg, None)["gop_sf_pc"]
            pct = [None if x != x else round(float(x), 4) for x in us]
        s["voices"].setdefault(r["voice"], []).append({
            "uttid": r["uttid"], "kind": r["kind"], "split": r["split"], "target_unit": r["target_unit"],
            "edit": ({"from": misaki_to_ipa(r["edit"]["from"]),
                      "to": misaki_to_ipa(r["edit"]["to"]) if r["edit"]["to"] else ""} if r["edit"] else None),
            "pct": pct})
    items = [sents[k] for k in sorted(sents)]
    with open(os.path.join(out, "phone.json"), "w", encoding="utf-8") as f:
        json.dump({"flag_percentile": cfg["flag_percentile"], "items": items}, f, ensure_ascii=False)
    return len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BENCH, "explorer"))
    ap.add_argument("--skip-humans", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.skip_humans:
        nc, nf = humans(args.out)
        print(f"[explorer assets] human clips: {nf} for {nc} classes")
    print(f"[explorer assets] phone sentences: {phone(args.out)}")


if __name__ == "__main__":
    main()
