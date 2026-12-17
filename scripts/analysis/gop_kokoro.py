#!/usr/bin/env python3
"""Kokoro-based ground truth for pronunciation scoring (run with ~/.venvs/kokoro).

Two subcommands:

``inject``  Synthesise every `sent_clean` sentence faithfully (`c`) and with three
            single-phone edits inside one word (`v` vowel substituted, `k` consonant
            substituted, `d` consonant deleted), in two voices. The edit is known by
            construction, so the audio is a labelled mispronunciation benchmark that
            no human annotator is needed for.

            ~/.venvs/kokoro/bin/python scripts/analysis/gop_kokoro.py inject \\
                --data data/sent_clean/en --out results/_gop_bench/kokoro_inject/en \\
                --manifest assets/gop/kokoro_inject_en.jsonl

``senses``  For every `homograph_clean` item, the sense Kokoro's own G2P committed to
            (the WHD candidate with strictly smaller token edit distance from
            Kokoro's phonemes), a known-answer key for the heteronym instrument.

            ~/.venvs/kokoro/bin/python scripts/analysis/gop_kokoro.py senses \\
                --data data/homograph_clean/en --out assets/gop/kokoro_homograph_senses_en.json
"""
import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils.pron import IpaTokenizer, load_vocab, misaki_to_ipa, normalize_ipa  # noqa: E402

SEED = "20261026"
VOICES = ["af_heart", "am_michael"]
REPLACEMENTS = list("iuæɑɛɪʊʌAIO")
_DROP = set("ˈˌ ;:,.!?—…\"“”()↓→↗↘-'")


def hash32(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big")


def read_scp(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        k, _, v = l.rstrip("\n").partition(" ")
        out[k] = v
    return out


def units_of(toks):
    """[(unit_char, token_index)] for every phone of the canonical (no stress/punctuation)."""
    return [(c, ti) for ti, t in enumerate(toks) if t.phonemes
            for c in t.phonemes if c not in _DROP]


def make_edit(toks, uttid, kind, vowels, consonants):
    """(edited_tokens, unit_index, from, to) or None; one phone inside one word token."""
    rng = np.random.default_rng(hash32(f"{SEED}:{uttid}:{kind}"))
    src = vowels if kind == "v" else consonants
    cands = []
    for ti, t in enumerate(toks):
        if not t.phonemes or not any(ch.isalpha() for ch in t.text):
            continue
        us = [(pi, c) for pi, c in enumerate(t.phonemes) if c not in _DROP]
        if len(us) < 3:
            continue
        for pi, c in us:
            if c in src:
                cands.append((ti, pi, c))
    if not cands:
        return None
    ti, pi, c = cands[int(rng.integers(len(cands)))]
    new = copy.deepcopy(toks)
    ph = new[ti].phonemes
    if kind == "d":
        new[ti].phonemes = ph[:pi] + ph[pi + 1:]
        to = ""
    else:
        pool = REPLACEMENTS if kind == "v" else sorted(consonants)
        base = misaki_to_ipa(c)
        pool = [q for q in pool if misaki_to_ipa(q) != base]
        to = pool[int(rng.integers(len(pool)))]
        new[ti].phonemes = ph[:pi] + to + ph[pi + 1:]
    # unit index of the edit in the canonical unit list
    n_before = sum(1 for u in toks[:ti] if u.phonemes for ch in u.phonemes if ch not in _DROP)
    n_in = sum(1 for ch in ph[:pi] if ch not in _DROP)
    return new, n_before + n_in, c, to


def cmd_inject(a):
    import soundfile as sf  # noqa: F401
    from kokoro import KPipeline
    from misaki.en import CONSONANTS, VOWELS
    from scripts.gen.generate_kokoro import REPO_ID, SR, _to_np
    from utils.genclient import save_wav_atomic

    texts = read_scp(Path(a.data) / "text")
    wav_dir = Path(a.out) / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    pipe = KPipeline(lang_code="a", repo_id=REPO_ID, device=a.device)
    rows, skipped = [], []
    wav_scp, text_out = [], []
    voices = list(VOICES)
    for uttid, text in texts.items():
        nnnn = uttid.split("_")[-1]
        _, toks = pipe.g2p(text)
        ps = KPipeline.tokens_to_ps(toks)
        if len(ps) > 510:
            skipped.append({"uttid": uttid, "reason": "len(ps) > 510"})
            continue
        us = units_of(toks)
        variants = {"c": (ps, None)}
        for kind in "vkd":
            e = make_edit(toks, uttid, kind, set(VOWELS), set(CONSONANTS))
            if e is None:
                skipped.append({"uttid": uttid, "reason": f"no eligible phone for {kind}"})
                continue
            new, ui, frm, to = e
            nps = KPipeline.tokens_to_ps(new)
            if len(nps) > 510:
                skipped.append({"uttid": uttid, "reason": f"edited len > 510 ({kind})"})
                continue
            variants[kind] = (nps, (ui, frm, to))
        for voice in voices:
            for kind, (vps, ed) in variants.items():
                name = f"inj_{nnnn}_{voice}_{kind}"
                path = wav_dir / f"{name}.wav"
                if a.overwrite or not path.exists():
                    chunks = [_to_np(r.audio) for r in pipe.generate_from_tokens(vps, voice=voice)
                              if r.audio is not None]
                    if not chunks:
                        skipped.append({"uttid": uttid, "reason": f"empty audio {name}"})
                        continue
                    save_wav_atomic(np.concatenate(chunks), SR, str(path))
                wav_scp.append(f"{name} {path}")
                text_out.append(f"{name} {text}")
                rows.append({
                    "uttid": name, "sent_id": uttid, "split": "dev" if int(nnnn) % 2 else "test",
                    "voice": voice, "kind": kind, "wav": str(path.relative_to(REPO)
                                                             if path.is_absolute() and REPO in path.parents else path),
                    "units": [c for c, _ in us], "unit_word": [ti for _, ti in us],
                    "words": [t.text for t in toks],
                    "target_unit": ed[0] if ed else None,
                    "edit": {"from": ed[1], "to": ed[2]} if ed else None})
        print(f"  {uttid}: {len(variants)} variants", flush=True)
    (Path(a.out) / "wav.scp").write_text("\n".join(wav_scp) + "\n", encoding="utf-8")
    (Path(a.out) / "text").write_text("\n".join(text_out) + "\n", encoding="utf-8")
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(a.manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if skipped:
        Path(a.manifest + ".skipped.json").write_text(json.dumps(skipped, indent=1))
    print(f"wrote {len(rows)} rows ({len(skipped)} skipped) -> {a.manifest}")


def _lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def zh_kokoro_reading(text: str, ch: str):
    """The pinyin Kokoro-82M's Chinese front end gives `ch` in `text` (misaki ZHG2P legacy path, which KPipeline uses
    for hexgrad/Kokoro-82M: cn2an, punctuation mapping, jieba words, pypinyin TONE3 citation tones), or None."""
    import re
    import cn2an
    import jieba
    from misaki.zh import ZHG2P
    from pypinyin import Style, lazy_pinyin
    t = ZHG2P.map_punctuation(cn2an.transform(text, "an2cn"))
    if t.count(ch) != 1:
        return None
    pos = t.index(ch)
    for m in re.finditer("[\u4E00-\u9FFF]+", t):
        if m.start() <= pos < m.end():
            off = m.start()
            for w in jieba.lcut(m.group(0), cut_all=False):
                if off <= pos < off + len(w):
                    return lazy_pinyin(w, style=Style.TONE3, neutral_tone_with_five=True)[pos - off]
                off += len(w)
    return None


def _py(p):
    return p.replace("u:", "v").replace("ü", "v") if p else p


def cmd_senses_zh(prov, out_path):
    out = {}
    for it in prov["items"]:
        py = zh_kokoro_reading(it["text"], it["homograph"])
        sense = next((s["wordid"] for s in it["senses"] if _py(s["pron"]) == _py(py)), None)
        out[it["uttid"]] = {"homograph": it["homograph"], "kokoro_pinyin": py, "sense": sense}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n = sum(1 for v in out.values() if v["sense"])
    agree = sum(1 for it in prov["items"] if out[it["uttid"]]["sense"] == it["wordid"])
    print(f"{n}/{len(out)} items where Kokoro reads one of the two readings; {agree} equal the gold")


def cmd_senses(a):
    prov = json.loads((Path(a.data) / "provenance.json").read_text())
    if prov["lang"] == "zh":
        return cmd_senses_zh(prov, a.out)
    from kokoro import KPipeline
    import csv
    pipe = KPipeline(lang_code="a", model=False)
    tok = IpaTokenizer(load_vocab())
    inv = {}
    with open(REPO / "vendor" / "whd" / "data" / "wordids.tsv", encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t", quotechar='"'):
            inv.setdefault(x["homograph"], []).append((x["wordid"], x["pronunciation"]))
    out = {}
    for it in prov["items"]:
        s, e = it["span"]
        target = it["text"][s:e].lower()
        _, toks = pipe.g2p(it["text"])
        hit = [t for t in toks if t.text.lower() == target and t.phonemes]
        if not hit:
            out[it["uttid"]] = {"homograph": it["homograph"], "misaki_ps": None,
                                "misaki_ipa": None, "sense": None, "dists": {}}
            continue
        ps = hit[0].phonemes
        ipa = misaki_to_ipa(ps)
        mt = tok(ipa)
        dists = {w: _lev(mt, tok(p)) for w, p in inv[it["homograph"]]}
        best = sorted(dists.values())
        sense = None
        if len(best) > 1 and best[0] < best[1]:
            sense = min(dists, key=dists.get)
        out[it["uttid"]] = {"homograph": it["homograph"], "misaki_ps": ps, "misaki_ipa": ipa,
                            "sense": sense, "dists": dists}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n = sum(1 for v in out.values() if v["sense"])
    agree = sum(1 for k, v in out.items() if v["sense"] and
                v["sense"] == next(i for i in prov["items"] if i["uttid"] == k)["wordid"])
    print(f"{n}/{len(out)} items with a determinable Kokoro sense; {agree} equal the WHD gold")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inject")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("senses")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"inject": cmd_inject, "senses": cmd_senses}[a.cmd](a)


if __name__ == "__main__":
    main()
