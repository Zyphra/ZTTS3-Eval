#!/usr/bin/env python3
"""Pick listening examples for the pronunciation dashboard and write docs/gop_listen/.

    .venv/bin/python scripts/results_doc/build_gop_listening.py [--out docs/gop_listen]

Writes compact mono MP3s plus `examples.json`, which build_gop_dashboard.py embeds. Two groups:

  heteronym  one WHD item per card: what each system said (clean reference), what EXC and the CTC forced choice
             decided, and human recordings of both senses of the word. Categories are defined on zonos2_accurate's clean
             leaf by agreement with the sense the TEXT intends, not by correctness: on TTS audio a system can
             really say the other sense, in which case the instrument that disagrees with the text is the right
             one (see assets/gop/listening_judgments.json). Stress-only pairs are a separate category.
  phone      Kokoro single-phone edits: the faithful and the edited rendition side by side with the GOP-SF-PC
             percentile of the edited phone. Categories: edit flagged, edit missed, false alarm on the faithful take.

Selection inside a category is by sha256 of the item id, never by looking at the result, and the category sizes are
written next to the examples. Human reference clips come only from LibriTTS (CC BY 4.0) and Granary/YODAS (CC BY):
the VoxBlink2 and Emilia exemplars are CC-BY-NC and mostly YouTube voices, so they are never exported.
"""
import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from scripts.results_doc.rd_common import label  # noqa: E402

A = os.path.join(REPO, "assets", "gop")
EXC = os.path.join(REPO, "results", "_gop_bench", "exc")
BENCH = os.path.join(REPO, "results", "_gop_bench")
SYSTEMS = ["zonos2_accurate", "omni_voxcpm2", "omni_qwen3-tts-1.7b", "kokoro"]
OPEN_CORPORA = {"libritts", "granary"}
PER_CAT = {"heteronym": {"exc_right_ctc_wrong": 3, "ctc_right_exc_wrong": 2, "both_wrong": 1, "stress_only": 3},
           "phone": {"flagged": 3, "missed": 3, "false_alarm": 1}}


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


class Audio:
    """MP3 export with content-addressed names, so reruns are idempotent."""

    def __init__(self, out):
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.n = 0

    def _enc(self, wav_path, name):
        dst = os.path.join(self.out, name)
        if not os.path.exists(dst):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-ac", "1", "-ar", "24000",
                            "-b:a", "56k", dst], check=True)
        self.n += 1
        return os.path.relpath(dst, os.path.dirname(self.out))

    def file(self, wav):
        real = os.path.realpath(wav)
        return self._enc(real, hashlib.sha1(real.encode()).hexdigest()[:14] + ".mp3")

    def tensor(self, wav16k, key, t0=None, t1=None, pad=0.6):
        import soundfile as sf
        x = wav16k.numpy()
        if t0 is not None:
            a, b = max(0, int((t0 - pad) * 16000)), min(len(x), int((t1 + pad) * 16000))
            x = x[a:b]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
        try:
            sf.write(tmp, x, 16000, subtype="PCM_16")
            return self._enc(tmp, hashlib.sha1(key.encode()).hexdigest()[:14] + ".mp3")
        finally:
            os.remove(tmp)


class Humans:
    """Human exemplar clips (open-licence corpora only), looked up by class."""

    def __init__(self, audio):
        from scripts.prep import mine_pron_exemplars as M
        self.M, self.audio = M, audio
        sel = {(r["cls"], r["corpus"], r["key"]): r for r in jl(os.path.join(EXC, "selected.jsonl"))}
        self.by_cls = {}
        for name in ("index_hn_hom.jsonl",):
            p = os.path.join(EXC, name)
            if not os.path.exists(p):
                continue
            for r in jl(p):
                if r["qc"] != "ok" or r["corpus"] not in OPEN_CORPORA:
                    continue
                s = sel.get((r["cls"], r["corpus"], r["key"]))
                if s is None:
                    continue
                if s["corpus"] == "granary" and not os.path.exists(os.path.join(
                        BENCH, "exemplars", "granary", s["audio"]["utt_id"] + ".wav")):
                    continue
                self.by_cls.setdefault(r["cls"], []).append({**s, "t0": r["t0"], "t1": r["t1"]})

    def clips(self, cls, k=2):
        rows = sorted(self.by_cls.get(cls, []), key=lambda r: h(cls + r["key"]))
        out, seen = [], set()
        for r in rows:
            if r["speaker"] in seen:
                continue
            seen.add(r["speaker"])
            try:
                wav = self.M.load_exemplar_audio(r)
                mp3 = self.audio.tensor(wav, f"{cls}|{r['corpus']}|{r['key']}", r["t0"], r["t1"])
            except Exception as ex:  # noqa: BLE001
                print(f"  skip {cls} {r['key']}: {ex!r}")
                continue
            s, e = r["span"]
            out.append({"audio": mp3, "corpus": {"libritts": "LibriTTS", "granary": "Granary/YODAS"}[r["corpus"]],
                        "text": [r["text"][:s], r["text"][s:e], r["text"][e:]]})
            if len(out) == k:
                break
        return out


def judgments():
    """Listener verdicts by card id (assets/gop/listening_judgments.json); absent = not listened to."""
    p = os.path.join(A, "listening_judgments.json")
    j = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    return {k: v for k, v in j.items() if not k.startswith("_")}


def split(text, span):
    return [text[:span[0]], text[span[0]:span[1]], text[span[1]:]]


def pick(cands, n, salt):
    return sorted(cands, key=lambda c: h(salt + c["id"]))[:n]


# --------------------------------------------------------------------------------------------- heteronyms
def heteronyms(audio, humans):
    import csv
    from scripts.score import score_whd_forced_choice as W
    inv = W.load_inventory()
    so = W.stress_only_set(inv)
    prov = {i["uttid"]: i for i in json.load(open(os.path.join(REPO, "data", "homograph_clean", "en",
                                                               "provenance.json")))["items"]}
    ev = {s: {e["uttid"]: e for e in jl(os.path.join(REPO, "results", s, "homograph_clean", "en", "gop.jsonl"))}
          for s in SYSTEMS}
    cats = {k: [] for k in PER_CAT["heteronym"]}
    cats["_both_right"] = []                    # counted for context, never shown
    base = ev["zonos2_accurate"]
    for uid, p in prov.items():
        e = base.get(uid)
        if not e or e["instrument"] != "exc":
            continue
        gold, exc_ok = p["wordid"], e["pred"] == p["wordid"]
        if p["homograph"] in so:
            cats["stress_only"].append({"id": uid})
            continue
        ctc_ok = e.get("ctc_winner") == gold
        cats["exc_right_ctc_wrong" if exc_ok and not ctc_ok else "ctc_right_exc_wrong" if ctc_ok and not exc_ok
             else "both_wrong" if not exc_ok and not ctc_ok else "_both_right"].append({"id": uid})
    sizes = {k: len(v) for k, v in cats.items()}
    out, used = [], set()
    for cat, n in PER_CAT["heteronym"].items():
        chosen = []
        for c in pick(cats[cat], 50, "het" + cat):
            if prov[c["id"]]["homograph"] in used:
                continue
            used.add(prov[c["id"]]["homograph"])
            chosen.append(c)
            if len(chosen) == n:
                break
        for c in chosen:
            p = prov[c["id"]]
            gens = []
            for s in SYSTEMS:
                e = ev[s].get(c["id"])
                wav = os.path.join(REPO, "results", s, "homograph_clean", "en", "wavs", c["id"] + ".wav")
                if not e or not os.path.exists(wav):
                    continue
                gens.append({"system": label(s), "audio": audio.file(wav), "instrument": e["instrument"],
                             "exc": e.get("pred") if e["instrument"] == "exc" else None,
                             "ctc": e.get("ctc_winner") if e["instrument"] == "exc" else e.get("pred"),
                             "typ": e.get("typ")})
            senses = [{"wordid": x["wordid"], "label": x["label"], "ipa": x["ipa"]} for x in inv[p["homograph"]]]
            human = {x["wordid"]: humans.clips(f"hom:{x['wordid']}", 2) for x in senses}
            out.append({"id": c["id"], "category": cat, "homograph": p["homograph"], "gold": p["wordid"],
                        "text": split(p["text"], p["span"]), "senses": senses, "gens": gens, "human": human})
            print(f"  heteronym {cat}: {p['homograph']} ({c['id']})")
    return out, sizes


# ------------------------------------------------------------------------------------------------- phone
def phone(audio):
    from scripts.analysis import bench_gop as B
    from utils.pron import Calibration, IpaTokenizer, load_vocab, misaki_to_ipa
    cfg = json.load(open(os.path.join(A, "config_en.json")))
    cal = Calibration(os.path.join(REPO, cfg["calibration"]))
    tok = IpaTokenizer(load_vocab())
    raw = pickle.load(open(os.path.join(BENCH, "cache_inject.pkl"), "rb"))
    rows = [r for r in jl(os.path.join(A, "kokoro_inject_en.jsonl")) if r["split"] == "test" and r["uttid"] in raw
            and "error" not in raw[r["uttid"]]]
    canon = {}
    for r in rows:
        if r["sent_id"] not in canon:
            labels, ul = [], []
            for u in r["units"]:
                ids = tok(misaki_to_ipa(u))
                ul.append(list(range(len(labels), len(labels) + len(ids))))
                labels += ids
            canon[r["sent_id"]] = (labels, ul)
    pct = {}

    def unit_pct(r, u):
        if r["uttid"] not in pct:
            labels, ul = canon[r["sent_id"]]
            pct[r["uttid"]] = B.unit_method_scores(raw[r["uttid"]], labels, ul, cal, tok.inv, cfg, None)["gop_sf_pc"]
        return float(pct[r["uttid"]][u])

    faithful = {(r["sent_id"], r["voice"]): r for r in rows if r["kind"] == "c"}
    cats = {k: [] for k in PER_CAT["phone"]}
    for r in rows:
        if r["kind"] == "c" or r["target_unit"] is None or (r["sent_id"], r["voice"]) not in faithful:
            continue
        c = faithful[(r["sent_id"], r["voice"])]
        pe, pf = unit_pct(r, r["target_unit"]), unit_pct(c, r["target_unit"])
        if pe != pe or pf != pf:
            continue
        cat = "false_alarm" if pf < 0.01 else "flagged" if pe < 0.01 else "missed"
        cats[cat].append({"id": r["uttid"], "r": r, "c": c, "pe": pe, "pf": pf})
    sizes = {k: len(v) for k, v in cats.items()}
    out = []
    for cat, n in PER_CAT["phone"].items():
        for x in pick(cats[cat], n, "phone" + cat):
            r, c = x["r"], x["c"]
            wi = r["unit_word"][r["target_unit"]]
            text = os.path.join(REPO, "results", "_gop_bench", "kokoro_inject", "en")
            sent = open(os.path.join(text, "text"), encoding="utf-8").read().splitlines()
            sent = next(l.split(" ", 1)[1] for l in sent if l.startswith(r["uttid"] + " "))
            out.append({"id": r["uttid"], "category": cat, "voice": r["voice"], "kind": r["kind"],
                        "word": r["words"][wi], "edit": {"from": misaki_to_ipa(r["edit"]["from"]),
                                                          "to": misaki_to_ipa(r["edit"]["to"]) if r["edit"]["to"] else ""},
                        "phone": misaki_to_ipa(r["units"][r["target_unit"]]), "text": sent,
                        "faithful": {"audio": audio.file(os.path.join(REPO, c["wav"])), "pct": x["pf"]},
                        "edited": {"audio": audio.file(os.path.join(REPO, r["wav"])), "pct": x["pe"]}})
            print(f"  phone {cat}: {r['uttid']} {r['words'][wi]}")
    return out, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "gop_listen"))
    args = ap.parse_args()
    audio = Audio(args.out)
    humans = Humans(audio)
    het, s1 = heteronyms(audio, humans)
    ph, s3 = phone(audio)
    jd = judgments()
    for group in (het, ph):
        for c in group:
            if c["id"] in jd:
                c["judgment"] = jd[c["id"]]
    data = {"heteronym": het, "phone": ph,
            "category_sizes": {"heteronym": s1, "phone": s3},
            "notes": {"systems": [label(s) for s in SYSTEMS], "reference": "clean",
                      "human_sources": "LibriTTS (CC BY 4.0) and Granary/YODAS (CC BY); VoxBlink2/Emilia are never exported",
                      "selection": "sha256 of the item id within each category, independent of the result"}}
    with open(os.path.join(args.out, "examples.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    du = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out))
    print(f"[listening] {len(het)} heteronym, {len(ph)} phone cards; {audio.n} clips; {du / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
