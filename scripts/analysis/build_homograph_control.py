#!/usr/bin/env python3
"""Control audio for the homograph grade: every sentence of the set with each reading of its word forced.

    HF_HUB_OFFLINE=1 ~/.venvs/kokoro/bin/python scripts/analysis/build_homograph_control.py \\
        --tag full --shard 0 --shards 6 --threads 8          # one of six parallel shards, CPU
    ~/.venvs/kokoro/bin/python scripts/analysis/build_homograph_control.py --tag full --merge

Each item of data/homograph_clean/en is rendered by Kokoro-82M once per reading its word is tested on, the target
word forced with the phoneme override `[word](/phonemes/)` (the reading's WHD pronunciation through
`build_lik_probes.ipa_to_misaki`), same voice and seed for all renderings of an item. So for every sentence there is
a clip that speaks the reading the sentence asks for and a clip that speaks another one, and which reading was
spoken is known by construction. `scripts/analysis/bench_exc_discriminative.py control-embed / control-report`
put the decision rules on these clips.

Gates, as in `scripts/prep/build_lik_probes.py` (an item is dropped whole when one fails): phonemes outside
Kokoro's vocabulary; a rendering split into several chunks; the forced phonemes missing from the token stream; two
readings with the same phonemes; audio outside the target differing by more than --max-context-drift seconds
between the renderings. Writes results/_gop_bench/hom_control/<tag>/{wavs/, manifest[.<shard>].jsonl}.

Chinese (`--lang zh`, data/homograph_clean/zh): Kokoro's Chinese front end has no override syntax, so the phoneme
string is built the way the front end builds it (misaki `ZHG2P.legacy_call`: cn2an, punctuation mapping, jieba
words, pypinyin citation tones, `py2ipa` per syllable) with the target character's pinyin replaced by the reading's,
and synthesised from phonemes (`KPipeline.infer`). Gates: the character occurs once; built with Kokoro's own pinyin
the string equals the front end's output; the two readings give different phonemes; one chunk (at most 510
phonemes); predicted duration outside the target syllable within --max-context-drift between the renderings.
Voices zf_xiaobei, zf_xiaoni, zm_yunxi, zm_yunjian by hash of the item.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.prep import build_lik_probes as L  # noqa: E402
from utils import kokoro_pairs as K  # noqa: E402  (the Kokoro helpers moved there from build_lik_probes)

ROOT = REPO / "results" / "_gop_bench" / "hom_control"
SEED = 20261208


ZH_VOICES = ("zf_xiaobei", "zf_xiaoni", "zm_yunxi", "zm_yunjian")


def zh_phonemes(text: str, ch: str, forced: str | None):
    """(prefix, target, suffix phonemes, Kokoro's own pinyin of `ch`) with `ch` read as `forced` (None: as Kokoro
    reads it); None when `ch` does not occur exactly once in the text the front end sees."""
    import re
    import cn2an
    import jieba
    from misaki.zh import ZHG2P
    from pypinyin import Style, lazy_pinyin
    t = ZHG2P.map_punctuation(cn2an.transform(text, "an2cn"))
    if t.count(ch) != 1:
        return None
    pos = t.index(ch)
    parts, natural, off = ["", "", ""], None, 0
    is_zh = bool(re.match("[\u4E00-\u9FFF]", t[0]))
    k = 0                                                # 0 before the target, 2 after it
    for segment in re.findall("[\u4E00-\u9FFF]+|[^\u4E00-\u9FFF]+", t):
        if not is_zh:
            parts[k] += segment
        else:
            o = off
            for j, w in enumerate(jieba.lcut(segment, cut_all=False)):
                if j:
                    parts[k] += " "
                pys = lazy_pinyin(w, style=Style.TONE3, neutral_tone_with_five=True)
                if o <= pos < o + len(w):
                    if len(pys) != len(w):
                        return None
                    i = pos - o
                    natural = pys[i]
                    parts[0] += "".join(ZHG2P.py2ipa(x) for x in pys[:i])
                    parts[1] = ZHG2P.py2ipa(forced or natural)
                    parts[2] += "".join(ZHG2P.py2ipa(x) for x in pys[i + 1:])
                    k = 2
                else:
                    parts[k] += "".join(ZHG2P.py2ipa(x) for x in pys)
                o += len(w)
        off += len(segment)
        is_zh = not is_zh
    return tuple(x.replace(chr(815), "") for x in parts) + (natural,)


def main_zh(a) -> int:
    import numpy as np
    import torch
    from kokoro import KPipeline
    from utils.genclient import save_wav_atomic
    out = ROOT / a.tag
    py = lambda x: x.replace("u:", "v").replace("ü", "v")  # noqa: E731
    items = [it for it in L._items("homograph_clean/zh") if not it.get("excluded")]
    mine = [it for k, it in enumerate(sorted(items, key=lambda x: x["uttid"])) if k % a.shards == a.shard]
    if a.limit:
        mine = mine[:a.limit]
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    pipe = KPipeline(lang_code="z", repo_id=K.KOKORO_REPO, device="cpu")
    packs = {v: pipe.load_voice(v) for v in ZH_VOICES}
    vocab = pipe.model.vocab
    rows, dropped = [], collections.Counter()
    for n, it in enumerate(mine, 1):
        ch = it["homograph"]
        base = zh_phonemes(it["text"], ch, None)
        if base is None:
            dropped["not_once"] += 1
            continue
        if "".join(base[:3]) != pipe.g2p(it["text"])[0]:
            dropped["front_end_mismatch"] += 1
            continue
        ps = {s["wordid"]: zh_phonemes(it["text"], ch, py(s["pron"])) for s in it["senses"]}
        if len({v[1] for v in ps.values()}) < len(ps):
            dropped["same_phonemes"] += 1
            continue
        if any(len("".join(v[:3])) > 510 for v in ps.values()):
            dropped["multi_chunk"] += 1
            continue
        voice = ZH_VOICES[K.hash_int(f"{SEED}:voice:{it['uttid']}") % len(ZH_VOICES)]
        seed = K.hash_int(f"{SEED}:{it['uttid']}")
        ren = {}
        for w, (pre, tgt, suf, _nat) in ps.items():
            torch.manual_seed(seed)
            o = KPipeline.infer(pipe.model, pre + tgt + suf, packs[voice], 1)
            d = o.pred_dur.numpy()
            a0 = 1 + sum(c in vocab for c in pre)                    # token 0 is the start token
            a1 = a0 + sum(c in vocab for c in tgt)
            audio = o.audio.detach().cpu().numpy().reshape(-1).astype(np.float32)
            unit = len(audio) / K.SR / max(int(d.sum()), 1)          # seconds per duration unit
            ren[w] = {"audio": audio, "ctx": float((d[:a0].sum() + d[a1:].sum()) * unit),
                      "span": [round(float(d[:a0].sum() * unit), 4), round(float(d[:a1].sum() * unit), 4)], "ps": tgt}
        if max(abs(r["ctx"] - ren[it["wordid"]]["ctx"]) for r in ren.values()) > a.max_context_drift:
            dropped["context_drift"] += 1
            continue
        for w, r in ren.items():
            name = f"{it['uttid']}.{w.split(':', 1)[1]}.wav"
            save_wav_atomic(r["audio"], K.SR, str(out / "wavs" / name))
            rows.append({"id": f"{it['uttid']}.{w.split(':', 1)[1]}", "uttid": it["uttid"], "homograph": ch, "gold": it["wordid"],
                         "spoken": w, "text": it["text"], "span": it["span"], "voice": voice,
                         "wav": str((out / "wavs" / name).relative_to(REPO)), "phonemes": r["ps"], "target_span_s": r["span"],
                         "kokoro_own_pinyin": base[3], "dur_s": round(len(r["audio"]) / K.SR, 3), "seed": seed})
        if n % 25 == 0 or n == len(mine):
            print(f"  shard {a.shard}: {n}/{len(mine)} items, {len(rows)} clips, dropped {dict(dropped)}", flush=True)
    (out / f"manifest.{a.shard:02d}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / f"dropped.{a.shard:02d}.json").write_text(json.dumps(dict(dropped)) + "\n")
    print(f"shard {a.shard}: {len(rows)} clips written, dropped items {dict(dropped)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N items of the shard (smoke test)")
    ap.add_argument("--max-context-drift", type=float, default=0.3)
    ap.add_argument("--merge", action="store_true", help="join the shard manifests")
    ap.add_argument("--voice-offset", type=int, default=0,
                    help="en: say each item in the voice this many places after its own in the voice list "
                         "(1-3 with a new --tag give every item in all four voices)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--voices", default="", help="en: comma-separated Kokoro voices instead of the four default ones")
    ap.add_argument("--words", default="", help="en: only these homographs (comma-separated), e.g. the words whose "
                                                "few sentences leave them short of control pairs")
    a = ap.parse_args()
    out = ROOT / a.tag
    if a.merge:
        rows, dropped = [], collections.Counter()
        for p in sorted(out.glob("manifest.*.jsonl")):
            rows += [json.loads(l) for l in open(p, encoding="utf-8")]
        for p in sorted(out.glob("dropped.*.json")):
            dropped.update(json.loads(p.read_text()))
        rows.sort(key=lambda r: r["id"])
        (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} clips of {len({r['uttid'] for r in rows})} items, {len({r['homograph'] for r in rows})} words; "
              f"dropped items: {dict(dropped)}")
        return 0
    if a.lang == "zh":
        return main_zh(a)

    from utils.genclient import save_wav_atomic
    items = [it for it in L._items("homograph_clean/en") if not it.get("excluded")]
    readings = collections.defaultdict(dict)              # homograph -> reading -> IPA, the readings the set tests
    for it in items:
        readings[it["homograph"]][it["wordid"]] = it["pron_ipa"]
    mine = [it for k, it in enumerate(sorted(items, key=lambda x: x["uttid"])) if k % a.shards == a.shard]
    if a.words:
        mine = [it for it in mine if it["homograph"] in set(a.words.split(","))]
    if a.limit:
        mine = mine[:a.limit]
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    synth = K.Synth(a.device, a.threads)
    voices = (a.voices or K.VOICES).split(",")
    rows, dropped = [], collections.Counter()
    for n, it in enumerate(mine, 1):
        rd = readings[it["homograph"]]
        ps = {w: K.ipa_to_misaki(ipa) for w, ipa in rd.items()}
        if len(rd) < 2 or len(set(ps.values())) < len(ps):
            dropped["same_phonemes"] += 1
            continue
        if any(c not in synth.vocab for p in ps.values() for c in p):
            dropped["vocab"] += 1
            continue
        voice = voices[(K.hash_int(f"{SEED}:voice:{it['uttid']}") + a.voice_offset) % len(voices)]
        seed = K.hash_int(f"{SEED}:{it['uttid']}")
        ren = {w: synth(K.override(it["text"], it["span"], p), voice, seed) for w, p in ps.items()}
        reason, spans = None, {}
        gold = ren[it["wordid"]]
        if any(r["chunks"] != 1 for r in ren.values()):
            reason = "multi_chunk"
        else:
            for w, r in ren.items():
                hit = [t for t in r["tokens"] if t["ps"] == ps[w] and t["start"] is not None and t["end"] is not None]
                if not hit:
                    reason = "override"
                    break
                spans[w] = [round(hit[0]["start"], 4), round(hit[0]["end"], 4)]
        if not reason:
            ctx = {w: r["dur"] - (spans[w][1] - spans[w][0]) for w, r in ren.items()}
            if max(abs(ctx[w] - ctx[it["wordid"]]) for w in ctx) > a.max_context_drift:
                reason = "context_drift"
        if reason:
            dropped[reason] += 1
            continue
        for w, r in ren.items():
            name = f"{it['uttid']}.{w}.wav"
            save_wav_atomic(r["audio"], K.SR, str(out / "wavs" / name))
            rows.append({"id": f"{it['uttid']}.{w}", "uttid": it["uttid"], "homograph": it["homograph"], "gold": it["wordid"],
                         "spoken": w, "text": it["text"], "span": it["span"], "voice": voice,
                         "wav": str((out / "wavs" / name).relative_to(REPO)), "phonemes": ps[w], "target_span_s": spans[w],
                         "dur_s": round(r["dur"], 3), "seed": seed})
        if n % 25 == 0 or n == len(mine):
            print(f"  shard {a.shard}: {n}/{len(mine)} items, {len(rows)} clips, dropped {dict(dropped)}", flush=True)
    (out / f"manifest.{a.shard:02d}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (out / f"dropped.{a.shard:02d}.json").write_text(json.dumps(dict(dropped)) + "\n")
    print(f"shard {a.shard}: {len(rows)} clips written, dropped items {dict(dropped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
