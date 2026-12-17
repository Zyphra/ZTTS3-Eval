#!/usr/bin/env python3
"""Mine in-the-wild human recordings of target words and build exemplar centroids (EXC).

Pipeline, one subcommand per stage; every output lives under results/_gop_bench/exc/:

  targets          heteronyms / benchmark words to look for                   -> targets.json
  scan-libritts    text scan of LibriTTS                                      -> scan/libritts.jsonl
  scan-voxblink2   text scan of the VoxBlink2 enriched pickle                 -> scan/voxblink2.jsonl
  scan-emilia      one array shard (--part I --parts 64) of the Emilia tars   -> scan/emilia_<I>.jsonl
  scan-granary     stream the Granary/YODAS manifest for one language         -> scan/granary_<L>.jsonl
  label            LLM text labels: heteronym sense                           -> labeled.jsonl
  select           caps per (class, corpus), <= 3 per speaker, Granary shards -> selected.jsonl
  fetch-granary    download the chosen shards, keep only the chosen clips     -> exemplars/granary/*.wav
  embed            AWEs of every selected exemplar for the candidate encoders -> awe_*.npz, index.jsonl
  embed-probe      AWEs of the frozen WHD probe utterances                    -> probe_awe_*.npz
  bank             geometric-median centroids + leave-one-speaker-out tables  -> assets/gop/exc_bank_en.npz

A scan keeps, per (target, class tag, corpus), the segments with the smallest
sha256(f"{target}|{corpus}|{key}") so a re-run selects the same ones; the pool is
bounded so a corpus-wide scan fits in memory.

Names are not mined: a pronunciation grade for names was built and dropped as too noisy
(docs/pronunciation_gop.md); the scan records keep their `tag` field (always None) so older scan files still load.

Chinese (`--target-lang zh`, everything under results/_gop_bench/exc_zh/): the targets are the heteronyms of
data/homograph_clean/zh with their two tested readings; transcripts stay verbatim and a target matches as a substring.

  targets, scan-voxblink2, scan-emilia (the ZH tars); Granary has no Chinese
  label-hetero     the validated two-labeler filter with the options of the validated sets: g2pM then Qwen3.8-27B
                   (reasoning), the second only where the first chose a tested reading; a clip is labelled only when
                   both pick the same option                                                          -> labeled.jsonl
  select, embed (candidate encoders incl. multilingual mHuBERT-147)
  validate         encoder:layer chosen on dev words, held-out-speaker accuracy on test words -> exc_config_<lang>.json,
                   instrument_<lang>.json (rule fixed in VALIDATE_RULE before any result)
  bank             -> assets/gop/exc_bank_<lang>.npz
  tts-check        Kokoro known answer (diagnostic) -> instrument_<lang>.json evidence.kokoro_known_answer
  revalidate       the chosen encoder:layer on the test words under the instrument file's `neither_gate` setting
                   and with the gate on (CPU, nothing selected) -> bench_exc_loso_<lang>.json; gate off: `evidence`
                   = the instrument as shipped, `evidence_with_gate` = what VALIDATE_RULE was decided on
"""
import argparse
import collections
import hashlib
import heapq
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

EXC = Path(os.environ.get("GOP_EXC_DIR", str(REPO / "results" / "_gop_bench" / "exc")))
LANG = "en"
ASSETS = REPO / "assets" / "gop"
SCAN = EXC / "scan"
TOKEN_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
GRANARY_REV = "0fe23a860e3570b111e79a05ebeefc53822161e2"
YODAS_REV = "969944574ea3f37890beaf67ea651e160cfaf043"
GRANARY_SHARD_BUDGET = 300
POOL_CAP = {"hom": 1200, "word": 100}        # per (target, tag, corpus) during scans
LABEL_CAP = {"hom": 400}                      # candidates sent to the LLM
LABEL_SPK_CAP = 5
SELECT_CAP = {"hom": 50, "word": 30}
SELECT_SPK_CAP = 3
CORPORA_HN = ["libritts", "voxblink2", "emilia", "granary"]
CORPORA_WORD = ["libritts", "voxblink2", "emilia"]
NC_CORPORA = {"voxblink2", "emilia"}
MIN_DUR, MAX_DUR = 1.0, 30.0


def set_lang(lang: str) -> None:
    """Point the stages at one target language: en keeps results/_gop_bench/exc (or $GOP_EXC_DIR), others exc_<lang>."""
    global LANG, EXC, SCAN
    LANG = lang
    if lang != "en" and "GOP_EXC_DIR" not in os.environ:
        EXC = REPO / "results" / "_gop_bench" / f"exc_{lang}"
    SCAN = EXC / "scan"


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower().replace("’", "'")


def h64(target: str, corpus: str, key: str) -> int:
    return int(hashlib.sha256(f"{target}|{corpus}|{key}".encode()).hexdigest()[:16], 16)


def texts_for(text: str):
    """(text stored with the record, text matched on). English lower-cases both (the WHD labeler read lower case);
    Chinese stays verbatim (g2pM was validated on full-width punctuation, which NFKC would rewrite)."""
    if LANG == "zh":
        t = text.strip()
        return t, t
    nt = norm(text)
    return nt, nt


# ------------------------------------------------------------------------ targets

def build_targets() -> dict:
    hp = json.loads((REPO / "data" / "homograph_clean" / "en" / "provenance.json").read_text())
    hom = {it["homograph"].lower() for it in hp["items"]}
    meta = json.loads((REPO.parent / "ZTTS2-Eval" / "assets" / "phase0" /
                       "whd_senses_2026-09-14.json").read_text())
    hom |= {h.lower() for h in meta["readable_homographs"]}
    # every WHD surface form is excluded from the benchmark-word list
    whd_all = set()
    import csv
    with open(REPO / "vendor" / "whd" / "data" / "wordids.tsv", encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t", quotechar='"'):
            whd_all.add(x["homograph"].lower())
    words = set()
    from scripts.analysis.bench_gop import so762_items
    for it in so762_items(with_audio=False):
        for w in it["words"]:
            words |= set(TOKEN_RE.findall(norm(w["text"])))
    man = ASSETS / "kokoro_inject_en.jsonl"
    if man.exists():
        for l in open(man, encoding="utf-8"):
            r = json.loads(l)
            if r["target_unit"] is not None:
                words |= set(TOKEN_RE.findall(norm(r["words"][r["unit_word"][r["target_unit"]]])))
    words = {w for w in words if len(w) >= 2 and w not in whd_all and w not in hom}
    return {"homographs": sorted(hom), "words": sorted(words)}


def build_targets_hetero(lang: str) -> dict:
    """The heteronyms of data/homograph_clean/<lang> and their tested readings (`senses`: wordid, pron, ipa)."""
    p = json.loads((REPO / "data" / "homograph_clean" / lang / "provenance.json").read_text())
    senses, surface = {}, {}
    for it in p["items"]:
        w = norm(it["homograph"])
        surface[w] = it["homograph"]
        senses[w] = [{"wordid": s["wordid"], "pron": s["pron"], "ipa": s["pron_ipa"]} for s in it["senses"]]
    return {"homographs": sorted(senses), "words": [], "senses": senses, "surface": surface}


class Matcher:
    """Finds exactly-once occurrences of heteronym surface forms and benchmark words in a normalised transcript."""

    def __init__(self, targets: dict, want_words=True):
        self.hom = set(targets["homographs"])
        self.words = set(targets["words"]) if want_words else set()

    def match(self, ntext: str):
        """[(kind, target, None, char_start, char_end)] with exactly one occurrence each."""
        if LANG == "zh":
            return [("hom", t, None, ntext.index(t), ntext.index(t) + len(t)) for t in sorted(self.hom)
                    if ntext.count(t) == 1]
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(ntext)]
        cnt = collections.Counter(t for t, _, _ in toks)
        out = []
        for t, c in cnt.items():
            if c != 1:
                continue
            kind = "hom" if t in self.hom else "word" if t in self.words else None
            if kind:
                s, e = next((s, e) for tt, s, e in toks if tt == t)
                out.append((kind, t, None, s, e))
        return out


class Pool:
    def __init__(self):
        self.h = collections.defaultdict(list)
        self.n = 0

    def admits(self, kind, target, tag, corpus, key) -> bool:
        heap = self.h[(kind, target, tag, corpus)]
        return len(heap) < POOL_CAP[kind] or -h64(target, corpus, key) > heap[0][0]

    def add(self, rec):
        k = (rec["kind"], rec["target"], rec["tag"], rec["corpus"])
        heap = self.h[k]
        self.n += 1
        heapq.heappush(heap, (-h64(rec["target"], rec["corpus"], rec["key"]), self.n, rec))
        if len(heap) > POOL_CAP[rec["kind"]]:
            heapq.heappop(heap)

    def dump(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(path, "w", encoding="utf-8") as f:
            for k in sorted(self.h, key=str):
                for _, _, rec in sorted(self.h[k], key=lambda x: -x[0]):
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
        print(f"wrote {n} records -> {path}", flush=True)


def load_targets():
    return json.loads((EXC / "targets.json").read_text())


def mk(kind, target, tag, corpus, key, speaker, lang, ntext, s, e, start, end, dur, audio):
    return {"kind": kind, "target": target, "tag": tag, "corpus": corpus, "key": key,
            "speaker": f"{corpus}:{speaker}", "lang": lang, "text": ntext, "span": [s, e],
            "start": start, "end": end, "dur": dur, "audio": audio}


# ------------------------------------------------------------------------ scanners

def scan_libritts(a):
    import soundfile as sf
    from scripts.prep.build_whd_probe import iter_utterances
    if LANG != "en":
        raise SystemExit("LibriTTS is English only")
    root = REPO / "vendor" / "libritts"
    m = Matcher(load_targets())
    pool = Pool()
    for i, (uid, split, spk, text, wav) in enumerate(iter_utterances(root)):
        if i % 50000 == 0:
            print(f"  libritts {i}", flush=True)
        nt = norm(text)
        for kind, target, tag, s, e in m.match(nt):
            if not pool.admits(kind, target, tag, "libritts", uid):
                continue
            dur = sf.info(str(wav)).duration
            if not MIN_DUR <= dur <= MAX_DUR:
                continue
            pool.add(mk(kind, target, tag, "libritts", uid, spk, "en", nt, s, e, 0.0, dur, dur,
                        {"path": str(wav.relative_to(root))}))
    pool.dump(SCAN / "libritts.jsonl")


VB_ROOT = os.environ.get("VOXBLINK2_AUDIO_ROOT", "")


def scan_voxblink2(a):
    import pickle
    vb_pkl = os.environ.get("VOXBLINK2_ENRICHED_PKL", "")
    if not vb_pkl:
        raise SystemExit("set VOXBLINK2_ENRICHED_PKL to your VoxBlink2 metadata pickle")
    rows, _ = pickle.load(open(vb_pkl, "rb"))
    m = Matcher(load_targets())
    pool = Pool()
    for i, (spk, vid, seg, st, en, dur, _x, lang, _lp, text) in enumerate(rows):
        if i % 500000 == 0:
            print(f"  voxblink2 {i}/{len(rows)}", flush=True)
        if not MIN_DUR <= dur <= MAX_DUR or lang != LANG:
            continue
        nt, mt = texts_for(text)
        key = f"{spk}/{vid}/{seg}"
        for kind, target, tag, s, e in m.match(mt):
            if pool.admits(kind, target, tag, "voxblink2", key):
                pool.add(mk(kind, target, tag, "voxblink2", key, spk, lang, nt, s, e, float(st),
                            float(en), float(dur), {"path": f"{VB_ROOT}/{key}.wav"}))
    pool.dump(SCAN / "voxblink2.jsonl")


EMILIA = Path(os.environ.get("EMILIA_ROOT", ""))  # HF snapshot of amphion/Emilia-Dataset
_EMILIA_UNUSED = (""
              "bcaad00d13e7c101485990a46e88f5884ffed3fc")


def scan_emilia(a):
    import tarfile
    tars = sorted((EMILIA / LANG.upper()).glob("*.tar"))
    mine = tars[a.part::a.parts]
    m = Matcher(load_targets())
    pool = Pool()
    for ti, tp in enumerate(mine):
        print(f"  emilia part {a.part}: {tp.name} ({ti + 1}/{len(mine)})", flush=True)
        try:
            tf = tarfile.open(tp, "r:")
            members = {mb.name: mb for mb in tf.getmembers()}
        except Exception as ex:  # noqa: BLE001
            print(f"  FAILED {tp}: {ex!r}", flush=True)
            continue
        for name, mb in members.items():
            if not name.endswith(".json"):
                continue
            try:
                j = json.loads(tf.extractfile(mb).read())
            except Exception:  # noqa: BLE001
                continue
            lang = j.get("language", "en")
            dur = float(j.get("duration", 0))
            if not MIN_DUR <= dur <= MAX_DUR or lang != LANG:
                continue
            nt, mt = texts_for(j["text"].strip())
            mp3 = members.get(name[:-5] + ".mp3")
            if mp3 is None:
                continue
            for kind, target, tag, s, e in m.match(mt):
                if pool.admits(kind, target, tag, "emilia", j["id"]):
                    pool.add(mk(kind, target, tag, "emilia", j["id"], j["speaker"], lang, nt, s, e,
                                0.0, dur, dur, {"tar": str(tp), "offset": mp3.offset_data,
                                                "size": mp3.size}))
    pool.dump(SCAN / f"emilia_{a.part:03d}.jsonl")


def scan_granary(a):
    import requests
    from huggingface_hub import hf_hub_url
    lang = a.lang
    url = hf_hub_url("nvidia/Granary", f"{lang}/yodas/{lang}_asr.jsonl", repo_type="dataset",
                     revision=GRANARY_REV)
    m = Matcher(load_targets(), want_words=False)
    pool = Pool()
    offset, n_lines, buf = 0, 0, b""
    while True:
        try:
            with requests.get(url, stream=True, timeout=120,
                              headers={"Range": f"bytes={offset}-"} if offset else {}) as r:
                r.raise_for_status()
                for chunk in r.iter_content(1 << 22):
                    buf += chunk
                    *lines, buf = buf.split(b"\n")
                    for ln in lines:
                        offset += len(ln) + 1
                        if not ln:
                            continue
                        n_lines += 1
                        if n_lines % 1000000 == 0:
                            print(f"  granary {lang} {n_lines} lines {offset / 1e9:.1f} GB", flush=True)
                        j = json.loads(ln)
                        dur = float(j["duration"])
                        if not MIN_DUR <= dur <= MAX_DUR:
                            continue
                        nt, mt = texts_for(j["text"])
                        for kind, target, tag, s, e in m.match(mt):
                            if kind == "word":
                                continue
                            if pool.admits(kind, target, tag, "granary", j["utt_id"]):
                                pool.add(mk(kind, target, tag, "granary", j["utt_id"],
                                            j["original_source_id"], lang, nt, s, e, 0.0, dur, dur,
                                            {"utt_id": j["utt_id"]}))
            break
        except (requests.RequestException, OSError) as ex:
            print(f"  stream error at byte {offset}: {ex!r}; resuming", flush=True)
            buf = b""
    pool.dump(SCAN / f"granary_{lang}.jsonl")


# ---------------------------------------------------------------------- label/select

def read_scans():
    """All scan records, re-capped globally (an Emilia array shard keeps its own pool per target)."""
    merged = EXC / "scan_merged.jsonl"
    files = sorted(SCAN.glob("*.jsonl"))
    if merged.exists() and merged.stat().st_mtime >= max(p.stat().st_mtime for p in files):
        return [json.loads(l) for l in open(merged, encoding="utf-8")]
    pool = Pool()
    n = 0
    for p in files:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["kind"] == "name":            # scan files written before names were dropped
                continue
            if pool.admits(r["kind"], r["target"], r["tag"], r["corpus"], r["key"]):
                pool.add(r)
            n += 1
        print(f"  merged {p.name} ({n} lines read)", flush=True)
    pool.dump(merged)
    return [json.loads(l) for l in open(merged, encoding="utf-8")]


def class_of(r, sense=None):
    if r["kind"] == "hom":
        return f"hom:{sense}" if sense else None
    return f"word:{r['target']}"


def cap_by_hash(recs, cap, spk_cap, keyfn):
    """Stable order by sha256 hash; at most `spk_cap` per speaker; at most `cap` total."""
    recs = sorted(recs, key=lambda r: h64(r["target"], r["corpus"], r["key"]))
    out, per = [], collections.Counter()
    for r in recs:
        k = keyfn(r)
        if per[(k, r["speaker"])] >= spk_cap:
            continue
        per[(k, r["speaker"])] += 1
        out.append(r)
        if len(out) >= cap:
            break
    return out


def cmd_label(a):
    """LLM-label the in-the-wild heteronym candidates (whd-sense-v1): up to LABEL_CAP per (homograph, corpus).

    --thinking labels with reasoning on (template-default effort xhigh, 5 sentences per prompt, unparsed replies asked
    once more alone) into --out (default labeled_think.jsonl), leaving labeled.jsonl untouched. That run is resumable:
    chunks are appended as they finish and a restart skips what is done; a reply still unparsed after the re-ask is not
    written, so a rerun asks it again. --base-url takes a comma list; batches go to the servers in turn and fail over
    to the others when one dies."""
    from utils.llm_client import DEFAULT_BASE_URL, FailoverLLM, LocalLLM
    from scripts.prep import prelabel_whd_senses as PS
    from scripts.prep.prelabel_whd_senses import MODEL_REV
    urls = (a.base_url or DEFAULT_BASE_URL).split(",")
    llm = FailoverLLM([LocalLLM(u, a.model, max_workers=4, thinking=a.thinking,
                                max_tokens=6000 if a.thinking else 400) for u in urls],
                      max_workers=48 * len(urls) if a.thinking else 32 * len(urls))
    inv = PS.sense_inventory()
    groups = collections.defaultdict(list)
    for r in read_scans():
        if r["kind"] == "hom":
            groups[(r["target"], r["corpus"])].append(r)
    cand = []
    for rs in groups.values():
        cand += cap_by_hash(rs, LABEL_CAP["hom"], LABEL_SPK_CAP, lambda r: 0)
    print(f"{len(cand)} heteronym candidates to label", flush=True)
    tag = f"{a.model}@{MODEL_REV.get(a.model, 'unpinned')}"

    def item(r):
        return {"homograph": r["target"], "sentence": r["text"], "start": r["span"][0], "end": r["span"][1]}

    def kernel(p, m):
        return llm.submit(p)
    if not a.thinking:
        senses = PS.run_batches([item(r) for r in cand], inv, a.model, kernel)
        with open(EXC / "labeled.jsonl", "w", encoding="utf-8") as f:
            for r, s in zip(cand, senses):
                f.write(json.dumps({**r, "label": s, "label_source": f"llm:whd-sense-v1:{tag}"},
                                   ensure_ascii=False) + "\n")
        print(f"labeled -> {EXC / 'labeled.jsonl'}")
        return
    out = EXC / (a.out or "labeled_think.jsonl")
    key = lambda r: (r["target"], r["corpus"], r["key"])  # noqa: E731
    done = {key(json.loads(l)) for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [r for r in cand if key(r) not in done]
    print(f"{len(done)} already labeled, {len(todo)} to go", flush=True)
    src = f"llm:whd-sense-v1:{tag}:reasoning-xhigh"
    for c in range(0, len(todo), a.chunk):
        chunk = todo[c:c + a.chunk]
        items = [item(r) for r in chunk]
        senses = PS.run_batches(items, inv, a.model, kernel, batch=5)
        redo = [(i, kernel(PS.build_prompt([items[i]], inv), a.model)) for i, s in enumerate(senses) if s is None]
        for i, h in redo:
            try:
                senses[i] = PS.parse_reply(h.wait(), [items[i]], inv)[0]
            except Exception:  # noqa: BLE001
                pass
        with open(out, "a", encoding="utf-8") as f:
            for r, s in zip(chunk, senses):
                if s is not None:
                    f.write(json.dumps({**r, "label": s, "label_source": src}, ensure_ascii=False) + "\n")
        print(f"  {c + len(chunk)}/{len(todo)} (unparsed after re-ask: {sum(s is None for s in senses)})", flush=True)
    # agreement with the reasoning-off labels that the shipped bank was built from
    off = {}
    if (EXC / "labeled.jsonl").exists():
        for l in open(EXC / "labeled.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["kind"] == "hom":
                off[key(r)] = r["label"]
    on = {key(r): r["label"] for r in map(json.loads, open(out, encoding="utf-8"))}
    both = [k for k in on if k in off]
    agree = sum(on[k] == off[k] for k in both)
    per = collections.defaultdict(lambda: [0, 0])
    for k in both:
        per[k[0]][0] += on[k] == off[k]
        per[k[0]][1] += 1
    summ = {"n_candidates": len(cand), "n_on": len(on), "still_unlabelled": len(cand) - len(on), "n_compared": len(both), "agreement": round(agree / max(len(both), 1), 4),
            "unlabelled_on": sum(v is None for v in on.values()), "unlabelled_off": sum(off[k] is None for k in both),
            "lowest_agreement": sorted(((h, round(x / n, 3), n) for h, (x, n) in per.items()), key=lambda t: t[1])[:20]}
    (EXC / "label_think_agreement.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "lowest_agreement"}))


# ------------------------------------------------------------------ zh labels

QWEN = "Qwen/Qwen3.8-27B"
SECOND_NAME = "g2pM 0.1.2.5"
SECOND_CAP = 80      # second-labeler requests per (reading, corpus), selection order: SELECT_CAP plus room for disagreement


def rkey(r) -> str:
    return f"{r['target']}|{r['corpus']}|{r['key']}"


def hetero_candidates():
    """Heteronym scan records to label: the whole scan pool (<= POOL_CAP per (word, corpus)), <= LABEL_SPK_CAP per
    speaker. Wider than English's LABEL_CAP because the first labeler is cheap and the second only sees its tested
    readings (cmd_label_hetero), which is what lets a minority reading reach a usable class."""
    groups = collections.defaultdict(list)
    for r in read_scans():
        if r["kind"] == "hom":
            groups[(r["target"], r["corpus"])].append(r)
    cand = []
    for k in sorted(groups):
        cand += cap_by_hash(groups[k], POOL_CAP["hom"], LABEL_SPK_CAP, lambda r: 0)
    return cand


def _second_pass(cand, first: dict, tested: dict) -> set:
    """Keys the second labeler is asked: candidates the first labeler gave a tested reading, <= SECOND_CAP per
    (reading, corpus) and <= SELECT_SPK_CAP per speaker, in selection order. Only clips both agree on are kept, so
    this selects the same clips as asking both labelers everything, up to the cap."""
    by = collections.defaultdict(list)
    for r in cand:
        wid = tested[r["target"]].get(first.get(rkey(r)))
        if wid:
            by[(wid, r["corpus"])].append(r)
    return {rkey(r) for k in sorted(by) for r in cap_by_hash(by[k], SECOND_CAP, SELECT_SPK_CAP, lambda r, k=k: k)}


def hetero_label_setup():
    """(targets, label options per word as in the validated sets, {word: {option id: wordid}} of the tested readings)."""
    from scripts.analysis import labeler_gold as L
    t = load_targets()
    by_surface = L.label_options(LANG, [t["surface"][w] for w in t["homographs"]])
    opts = {w: by_surface[t["surface"][w]] for w in t["homographs"]}
    tested = {}
    for w, ss in t["senses"].items():
        by_pron = {s["pron"]: s["wordid"] for s in ss}
        tested[w] = {o["id"]: by_pron[o["pron"]] for o in opts[w] if o["pron"] in by_pron}
        if set(tested[w].values()) != set(by_pron.values()):
            raise SystemExit(f"{w}: tested readings {sorted(by_pron)} are not all among the label options")
    return t, opts, tested


def _llm_label(llm, items: dict, out: Path, done: set):
    """wikt-sense-v1 prompts, 5 sentences each, unparsed ones asked once more alone (as labeler_gold.py validate with
    reasoning on). Every prompt is queued at once and each answer is appended to `out` as it returns, so no batch
    waits for its slowest reasoning trace; a restart skips `done` and re-asks what never parsed."""
    import concurrent.futures as cf
    from scripts.prep.wikt_heteronyms import build_prompt, parse_reply
    todo = [k for k in items if k not in done]
    print(f"{len(done)} already labelled, {len(todo)} to go -> {out.name}", flush=True)
    n_ok = n_redo = n_fail = 0
    with open(out, "a", encoding="utf-8") as f:
        def put(keys, reply):
            nonlocal n_ok
            preds = parse_reply(reply, [items[k] for k in keys])
            for k, p in zip(keys, preds):
                if p is not None:
                    f.write(json.dumps({"key": k, "pred": p}, ensure_ascii=False) + "\n")
                    n_ok += 1
            f.flush()
            return [k for k, p in zip(keys, preds) if p is None]
        first = {llm.submit(build_prompt([items[k] for k in todo[j:j + 5]]))._fut: todo[j:j + 5]
                 for j in range(0, len(todo), 5)}
        again = {}
        for i, fut in enumerate(cf.as_completed(first), 1):
            try:
                miss = put(first[fut], fut.result())
            except Exception:  # noqa: BLE001
                miss = first[fut]
            for k in miss:
                again[llm.submit(build_prompt([items[k]]))._fut] = [k]
            n_redo += len(miss)
            if i % 200 == 0:
                print(f"  {n_ok}/{len(todo)} labelled, {n_redo} re-asked", flush=True)
        for fut in cf.as_completed(again):
            try:
                n_fail += len(put(again[fut], fut.result()))
            except Exception:  # noqa: BLE001
                n_fail += 1
    print(f"  {n_ok}/{len(todo)} labelled; unparsed after re-ask: {n_fail}", flush=True)


def _g2pm_label(items: dict, out: Path):
    """g2pM's reading of the character in its sentence -> the option with that pinyin (labeler_second_opinion.second_zh)."""
    from g2pM import G2pM
    m = G2pM()
    with open(out, "w", encoding="utf-8") as f:
        for k, it in items.items():
            p = m(it["sentence"], tone=True, char_split=True)
            pron = p[it["start"]] if len(p) == len(it["sentence"]) else None
            pred = next((o["id"] for o in it["options"] if o["pron"] == pron), None)
            if pred is not None:
                f.write(json.dumps({"key": k, "pred": pred}, ensure_ascii=False) + "\n")


def _read_preds(*paths: Path) -> dict:
    out = {}
    for p in paths:
        if p.exists():
            out.update((j["key"], j["pred"]) for j in map(json.loads, open(p, encoding="utf-8")))
    return out


def _qwen_files() -> list:
    """Qwen labels: labels_qwen.jsonl and the per-shard files of a sharded run (--shard I/N)."""
    return sorted(EXC.glob("labels_qwen*.jsonl"))


def cmd_label_hetero(a):
    """zh labels with the validated two-labeler filter (labeler_second_opinion.json: Qwen ∧ g2pM). g2pM, the cheaper
    labeler, reads the whole pool first; Qwen is asked only where g2pM gave a tested reading (_second_pass).

    --labeler g2pm   g2pM on every candidate (PYTHONPATH must carry g2pM 0.1.2.5)
    --labeler qwen   Qwen3.8-27B, reasoning on (needs the model served; --base-url comma list), the _second_pass of
                     the g2pM labels
    --labeler merge  labeled.jsonl: label = the tested reading both labelers chose (same option id), else None
    """
    if LANG == "en":
        raise SystemExit("English heteronyms are labelled by `label`")
    t, opts, tested = hetero_label_setup()
    cand = hetero_candidates()
    items = {rkey(r): {"lang": LANG, "sentence": r["text"], "start": r["span"][0], "end": r["span"][1],
                       "word": t["surface"][r["target"]], "lemma": r["target"], "options": opts[r["target"]]}
             for r in cand}
    print(f"{len(cand)} heteronym candidates", flush=True)
    g2pm = EXC / "labels_g2pm.jsonl"
    if a.labeler == "qwen":
        from utils.llm_client import DEFAULT_BASE_URL, FailoverLLM, LocalLLM
        if not g2pm.exists():
            raise SystemExit(f"{g2pm} missing: run --labeler g2pm first")
        ask = _second_pass(cand, _read_preds(g2pm), tested)
        items = {k: v for k, v in items.items() if k in ask}
        out = EXC / "labels_qwen.jsonl"
        if a.shard:
            i, n = map(int, a.shard.split("/"))
            items = {k: v for k, v in items.items() if h64(k, "shard", "") % n == i}
            out = EXC / f"labels_qwen.shard{i}of{n}.jsonl"
        urls = (a.base_url or DEFAULT_BASE_URL).split(",")
        llm = FailoverLLM([LocalLLM(u, QWEN, max_workers=4, thinking=True, max_tokens=6000) for u in urls],
                          max_workers=48 * len(urls))
        _llm_label(llm, items, out, set(_read_preds(*_qwen_files())))
    elif a.labeler == "g2pm":
        _g2pm_label(items, g2pm)
    else:
        q = _read_preds(*_qwen_files())
        s = _read_preds(g2pm)
        src = f"Qwen3.8-27B reasoning ∧ {SECOND_NAME}, wikt-sense-v1 options"
        n, per = collections.Counter(), collections.defaultdict(collections.Counter)
        with open(EXC / "labeled.jsonl", "w", encoding="utf-8") as f:
            for r in cand:
                k = rkey(r)
                qp, sp = q.get(k), s.get(k)
                wid = tested[r["target"]].get(qp) if qp is not None and qp == sp else None
                n["qwen"] += qp is not None
                n["second"] += sp is not None
                n["both"] += qp is not None and sp is not None
                n["agree"] += qp is not None and qp == sp
                n["kept"] += wid is not None
                if wid:
                    per[wid][r["corpus"]] += 1
                f.write(json.dumps({**r, "label": wid, "label_source": src, "qwen": qp, "second": sp},
                                   ensure_ascii=False) + "\n")
        summ = {"n_candidates": len(cand), **n, "agreement_where_both": round(n["agree"] / max(n["both"], 1), 4),
                "labels": src, "per_reading": {w: dict(c) for w, c in sorted(per.items())}}
        (EXC / "label_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
        print(json.dumps({k: v for k, v in summ.items() if k != "per_reading"}, ensure_ascii=False))


def shard_of(utt_id: str) -> str:
    p = utt_id.split("_")
    return f"data/{p[0]}/asr_only/{p[1]}.parquet"


def cmd_select(a):
    recs = read_scans()
    labeled = {}
    if (EXC / "labeled.jsonl").exists():
        for l in open(EXC / "labeled.jsonl", encoding="utf-8"):
            r = json.loads(l)
            labeled[(r["kind"], r["target"], r["tag"], r["corpus"], r["key"])] = r
    by_class = collections.defaultdict(list)
    hom_mode = ((EXC / "hom_source.txt").read_text().strip() if (EXC / "hom_source.txt").exists()
                else "frozen" if LANG == "en" else "llm")
    if hom_mode == "frozen":
        t = load_targets()
        surf = set(t["homographs"])
        for l in open(PROBE_LABELS, encoding="utf-8"):
            j = json.loads(l)
            if not j.get("sense") or j["homograph"].lower() not in surf:
                continue
            by_class[(f"hom:{j['sense']}", "libritts")].append({
                "kind": "hom", "target": j["homograph"].lower(), "tag": None, "corpus": "libritts",
                "key": j["utt_id"], "speaker": f"libritts:{j['speaker']}", "lang": "en", "text": j["text"],
                "span": [j["char_start"], j["char_end"]], "start": 0.0, "end": 0.0,
                "audio": {"path": j["wav"]}, "label": j["sense"],
                "label_source": "frozen 2026-09 whd_senses (llm-authored, validated 0.9963)"})
    for r in recs:
        k = (r["kind"], r["target"], r["tag"], r["corpus"], r["key"])
        if r["kind"] == "hom" and hom_mode == "frozen":
            continue
        if r["kind"] == "word":
            r = {**r, "label": None, "label_source": None}
            by_class[(f"word:{r['target']}", r["corpus"])].append(r)
            continue
        lr = labeled.get(k)
        if lr is None or not lr["label"]:
            continue
        by_class[(f"hom:{lr['label']}", r["corpus"])].append(lr)
    sel = []
    for (cls, corpus), rs in by_class.items():
        kind = cls.split(":")[0]
        if kind == "word" and corpus == "granary":
            continue
        sel += [{**r, "cls": cls} for r in cap_by_hash(rs, SELECT_CAP[kind], SELECT_SPK_CAP, lambda r: cls)]
    # Granary: shards greedily by remaining needed slots, within the shard budget
    gran = [r for r in sel if r["corpus"] == "granary"]
    need = collections.defaultdict(list)
    for r in gran:
        need[shard_of(r["key"])].append(r)
    chosen, remaining, order = set(), set(id(r) for r in gran), []
    while len(chosen) < GRANARY_SHARD_BUDGET and remaining:
        best = max((s for s in need if s not in chosen),
                   key=lambda s: sum(id(r) in remaining for r in need[s]), default=None)
        if best is None:
            break
        gain = [id(r) for r in need[best] if id(r) in remaining]
        if not gain:
            break
        chosen.add(best)
        order.append(best)
        remaining -= set(gain)
    keep = [r for r in sel if r["corpus"] != "granary" or shard_of(r["key"]) in chosen]
    dropped = len(sel) - len(keep)
    with open(EXC / "selected.jsonl", "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps({k: r[k] for k in ("cls", "target", "corpus", "key", "speaker", "lang",
                                                  "text", "start", "end", "audio", "label", "label_source",
                                                  "span")}, ensure_ascii=False) + "\n")
    (EXC / "granary_shards.json").write_text(json.dumps(order))
    cnt = collections.defaultdict(lambda: [0, set(), collections.Counter()])
    for r in keep:
        c = cnt[r["cls"]]
        c[0] += 1
        c[1].add(r["speaker"])
        c[2][r["corpus"]] += 1
    usable = {c: v for c, v in cnt.items() if v[0] >= 8 and len(v[1]) >= 4}
    for kind in ("hom", "word"):
        ks = [c for c in cnt if c.startswith(kind + ":")]
        us = [c for c in usable if c.startswith(kind + ":")]
        print(f"{kind}: {len(ks)} classes, {len(us)} usable (>=8 exemplars, >=4 speakers); "
              f"{sum(cnt[c][0] for c in ks)} exemplars")
    print(f"granary shards chosen {len(chosen)} (budget {GRANARY_SHARD_BUDGET}); "
          f"{dropped} granary exemplars dropped for budget")
    summ = {c: {"n": v[0], "n_speakers": len(v[1]), "corpora": dict(v[2]), "usable": c in usable}
            for c, v in cnt.items()}
    (EXC / "select_summary.json").write_text(json.dumps(summ, indent=1))
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / f"exemplars_{LANG}.summary.json").write_text(json.dumps(
        {"n_classes": len(cnt), "n_usable": len(usable), "classes": summ}, indent=1))


def _fetch_one(shard, keys, out_dir, cache):
    """Download one yodas-granary shard, cut the wanted clips to 16 kHz wav, delete the shard."""
    import io
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import hf_hub_download
    todo = {k for k in keys if not (out_dir / f"{k}.wav").exists()}
    if not todo:
        return shard, 0, None
    try:
        p = hf_hub_download("espnet/yodas-granary", shard, repo_type="dataset",
                            revision=YODAS_REV, cache_dir=str(cache))
    except Exception as ex:  # noqa: BLE001
        return shard, 0, repr(ex)
    n = 0
    try:
        pf = pq.ParquetFile(p)
        for rg in range(pf.metadata.num_row_groups):
            ids = pf.read_row_group(rg, columns=["utt_id"]).column(0).to_pylist()
            hit = [k for k, u in enumerate(ids) if u in todo]
            if not hit:
                continue
            tb = pf.read_row_group(rg, columns=["utt_id", "audio"]).take(hit)
            for row in tb.to_pylist():
                audio = row["audio"]["bytes"]
                try:
                    data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
                    w = torch.from_numpy(data.mean(1))
                except Exception:  # noqa: BLE001
                    w, sr = torchaudio.load(io.BytesIO(audio))
                    w = w.mean(0)
                if sr != 16000:
                    w = torchaudio.functional.resample(w, sr, 16000)
                sf.write(str(out_dir / f"{row['utt_id']}.wav"), w.numpy(), 16000, subtype="PCM_16")
                todo.discard(row["utt_id"])
                n += 1
        return shard, n, None
    except Exception as ex:  # noqa: BLE001
        return shard, n, repr(ex)
    finally:
        blob = os.path.realpath(p)          # the snapshot entry is a symlink into blobs/
        os.remove(p)
        if os.path.exists(blob):
            os.remove(blob)


def cmd_fetch_granary(a):
    """Fetch the chosen shards in greedy-gain order, `--threads` at a time, until the time budget runs out."""
    import concurrent.futures as cf
    import time
    sel = [json.loads(l) for l in open(EXC / "selected.jsonl", encoding="utf-8")]
    gran = [r for r in sel if r["corpus"] == "granary"]
    by_shard = collections.defaultdict(set)
    for r in gran:
        by_shard[shard_of(r["key"])].add(r["key"])
    order = json.loads((EXC / "granary_shards.json").read_text())
    out_dir = EXC.parent / "exemplars" / "granary"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = EXC.parent / a.cache
    t0 = time.time()
    done, failed, skipped = 0, [], 0
    with cf.ThreadPoolExecutor(a.threads) as ex:
        futs = []
        for shard in order:
            futs.append(ex.submit(lambda s=shard: (_fetch_one(s, by_shard[s], out_dir, cache)
                                                    if time.time() - t0 < a.budget_min * 60 else (s, -1, "budget"))))
        for f in cf.as_completed(futs):
            shard, n, err = f.result()
            if err == "budget":
                skipped += 1
            elif err:
                failed.append((shard, err))
            else:
                done += 1
            if (done + len(failed) + skipped) % 10 == 0:
                print(f"  shards done {done} failed {len(failed)} skipped(budget) {skipped} "
                      f"[{(time.time() - t0) / 60:.0f} min]", flush=True)
    have = [r for r in gran if (out_dir / f"{r['key']}.wav").exists()]
    summ = {"shards_budget": GRANARY_SHARD_BUDGET, "shards_planned": len(order), "shards_fetched": done,
            "shards_failed": [f for f, _ in failed[:20]], "shards_skipped_time_budget": skipped,
            "clips_selected": len(gran), "clips_written": len(have), "time_budget_min": a.budget_min}
    (EXC / "granary_fetch_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


# ---------------------------------------------------------------------------- embed

PROBE_LABELS = REPO.parent / "ZTTS2-Eval" / "assets" / "phase0" / "whd_senses_2026-09-14.jsonl"
ALL_CONFIGS = "hubert_large:12,hubert_large:18,hubert_large:24,whisper_large_v3:16,whisper_large_v3:24,whisper_large_v3:32"
#: zh grid: the English one plus multilingual mHuBERT-147 (HuBERT-large is English-only pretraining).
HETERO_CONFIGS = ALL_CONFIGS + ",mhubert_147:6,mhubert_147:9,mhubert_147:12"
E = {}
QC_PMR = 0.8


def parse_configs(s):
    return [(c.split(":")[0], int(c.split(":")[1])) for c in s.split(",")]


def load_exemplar_audio(rec):
    from utils.pron import SR, load_audio_16k
    a, c = rec["audio"], rec["corpus"]
    if c == "libritts":
        return load_audio_16k(REPO / "vendor" / "libritts" / a["path"])
    if c == "voxblink2":
        w = load_audio_16k(a["path"])
        return w[int(rec["start"] * SR):int(rec["end"] * SR)]
    if c == "emilia":
        fd = os.open(a["tar"], os.O_RDONLY)
        try:
            b = os.pread(fd, a["size"], a["offset"])
        finally:
            os.close(fd)
        return load_audio_16k(b)
    if c == "granary":
        return load_audio_16k(EXC.parent / "exemplars" / "granary" / f"{a['utt_id']}.wav")
    raise ValueError(c)


def _embed_init(devq, cfgs, config_path, lang="en"):
    from utils.awe import AweEncoder
    from utils.pron import PronScorer
    set_lang(lang)
    dev = devq.get()
    E["sc"] = PronScorer(config_path, dev, lang=lang)
    by = collections.defaultdict(list)
    for enc, l in cfgs:
        by[enc].append(l)
    E["enc"] = {enc: AweEncoder(enc, ls, dev) for enc, ls in by.items()}
    E["cfgs"] = cfgs
    E["ipa"] = {}
    if lang != "en":
        E["ipa"] = {s["wordid"]: s["ipa"] for ss in load_targets()["senses"].values() for s in ss}
        return
    import csv
    with open(REPO / "vendor" / "whd" / "data" / "wordids.tsv", encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t", quotechar='"'):
            E["ipa"][x["wordid"]] = x["pronunciation"]


def _align(sc, lp, canon, dur):
    from utils.exc import align_span
    return align_span(lp, canon, dur)


def _embed_awes(wav, ts):
    from utils.awe import awe
    out = {}
    center = (ts[0] + ts[1]) / 2
    for enc, enc_obj in E["enc"].items():
        frames, off = enc_obj.frames(wav, center)
        for l, fr in frames.items():
            if (enc, l) in E["cfgs"]:
                out[f"{enc}:{l}"] = awe(fr, ts[0], ts[1], 4, off).astype(np.float16)
    return out


def _embed_job(task):
    i, rec = task
    sc = E["sc"]
    try:
        wav = load_exemplar_audio(rec)
        dur = wav.shape[0] / 16000
        z, lp = sc.posteriors(wav)
        kind = rec["cls"].split(":")[0]
        s, e = rec["span"]
        if kind == "hom":
            sense = rec["cls"].split(":", 1)[1]
            canon = sc.canonical(rec["text"], (s, e), E["ipa"][sense])
        else:
            canon = sc.canonical(rec["text"], (s, e))
        if not np.isfinite(sc.seq_score(lp, canon)):
            return i, {"qc": "infeasible"}
        ts, why = _align(sc, lp, canon, dur)
        if why:
            return i, {"qc": why}
        ps = sc.phone_scores(lp, canon)
        if ps["flags"] is not None and float(np.mean(ps["flags"][canon.span_idx])) >= QC_PMR:
            return i, {"qc": "absent", "t0": ts[0], "t1": ts[1]}
        return i, {"qc": "ok", "t0": ts[0], "t1": ts[1], "awe": _embed_awes(wav, ts)}
    except Exception as ex:  # noqa: BLE001
        return i, {"qc": f"error:{type(ex).__name__}:{ex}"[:120]}


def _probe_job(task):
    i, r = task
    sc = E["sc"]
    try:
        from utils.pron import load_audio_16k
        wav = load_audio_16k(REPO / "vendor" / "libritts" / r["wav"])
        dur = wav.shape[0] / 16000
        z, lp = sc.posteriors(wav)
        cands = E["inv"][r["homograph"]]
        d = sc.decide_sense(lp, r["text"], (r["char_start"], r["char_end"]), cands, gold=None)
        ts, why = _align(sc, lp, d["canon"], dur)
        if why:
            return i, {"qc": why, "pred": d["pred"], "winner": d["winner"]}
        return i, {"qc": "ok", "t0": ts[0], "t1": ts[1], "pred": d["pred"], "winner": d["winner"],
                   "awe": _embed_awes(wav, ts)}
    except Exception as ex:  # noqa: BLE001
        return i, {"qc": f"error:{type(ex).__name__}:{ex}"[:120]}


def _probe_init(devq, cfgs, config_path, lang="en"):
    _embed_init(devq, cfgs, config_path, lang)
    from scripts.score import score_whd_forced_choice as W
    E["inv"] = W.load_inventory()


def _run_pool(job, tasks, a, cfgs, probe=False):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    devs = a.devices.split(",")
    for d in devs:
        q.put(d)
    out = {}
    with ctx.Pool(len(devs), _probe_init if probe else _embed_init,
                  (q, cfgs, a.config, LANG)) as pool:
        for k, (i, r) in enumerate(pool.imap_unordered(job, tasks, chunksize=4)):
            out[i] = r
            if k % 500 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    return out


def _write_awes(prefix, index_name, rows, res, cfgs):
    import pickle
    pickle.dump(res, open(EXC / f"{index_name}.res.pkl", "wb"))       # never lose a long embed to a writer bug
    by = {f"{e}:{l}": [] for e, l in cfgs}
    dims = {}
    idx = []
    for i, r in enumerate(rows):
        out = res.get(i, {"qc": "missing"})
        idx.append({**{k: r[k] for k in r if k in ("cls", "speaker", "corpus", "key", "utt_id", "homograph",
                                                   "gold")},
                    "qc": out["qc"], "t0": out.get("t0"), "t1": out.get("t1"),
                    "pred": out.get("pred"), "winner": out.get("winner")})
        for k in by:
            v = out.get("awe", {}).get(k)
            if v is not None:
                dims.setdefault(k, v.shape[0])
            by[k].append(v)
    for k, vs in by.items():
        dim = dims.get(k, 4096)
        arr = np.stack([v if v is not None else np.zeros(dim, np.float16) for v in vs])
        enc, l = k.split(":")
        np.savez_compressed(EXC / f"{prefix}_{enc}_L{l}.npz", x=arr)
    with open(EXC / f"{index_name}.jsonl", "w", encoding="utf-8") as f:
        for r in idx:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    qc = collections.Counter(r["qc"].split(":")[0] for r in idx)
    print(f"{prefix}: qc {dict(qc)}", flush=True)


def cmd_embed(a):
    kinds = set(a.classes.split(","))
    sel = [json.loads(l) for l in open(EXC / "selected.jsonl", encoding="utf-8")]
    sel = [r for r in sel if r["cls"].split(":")[0] in kinds]
    only = set(a.only_corpora.split(",")) if a.only_corpora else None
    skip = set(a.skip_corpora.split(",")) if a.skip_corpora else set()
    sel = [r for r in sel if (only is None or r["corpus"] in only) and r["corpus"] not in skip]
    if a.round is not None:
        # rank within (class, corpus) is the selection order (sha256 hash); one round = `per_round` ranks
        seen = collections.Counter()
        keep = []
        for r in sel:
            k = (r["cls"], r["corpus"])
            if seen[k] // a.per_round == a.round:
                keep.append(r)
            seen[k] += 1
        sel = keep
    if a.limit:
        sel = sel[:a.limit]
    cfgs = parse_configs(a.configs or (ALL_CONFIGS if LANG == "en" else HETERO_CONFIGS))
    res = _run_pool(_embed_job, list(enumerate(sel)), a, cfgs)
    group = "word" if kinds == {"word"} else "hn"
    if only == {"granary"}:
        group += "_granary"
    if a.round is not None:
        group += f"_r{a.round}"
    if a.group:
        group = a.group
    _write_awes(f"awe_{group}", f"index_{group}", sel, res, cfgs)


def cmd_embed_probe(a):
    from scripts.score import score_whd_forced_choice as W
    if LANG != "en":
        raise SystemExit("the WHD probe is English; zh is validated by `validate`")
    rows, readable = W.probe_rows(a.labels)
    if a.limit:
        rows = rows[:a.limit]
    cfgs = parse_configs(a.configs or ALL_CONFIGS)
    res = _run_pool(_probe_job, list(enumerate(rows)), a, cfgs, probe=True)
    _write_awes("probe_awe", "probe_index",
                [{"utt_id": r["utt_id"], "speaker": r["speaker"], "homograph": r["homograph"],
                  "gold": r["sense"]} for r in rows], res, cfgs)


EXC_BAR = 0.85
VALIDATE_RULE = (
    "fixed 2026-10-31, before any fr/zh EXC result: heteronyms split by sorted word (even index dev, odd test); every "
    "embedded clip is read against the centroids of its word's two readings with its own speaker left out (geometric "
    "median of the other speakers' clips; typicality table without that speaker's rows); prediction = decide_from_typ "
    "(tie / neither count wrong); a word counts only if both readings are usable (>= 8 clips, >= 4 speakers); "
    "encoder:layer = highest dev accuracy (grid order breaks ties); EXC grades the language iff the 2.5th percentile "
    "of the test accuracy under a word-cluster bootstrap (10,000 draws, seed 0) is >= 0.85, else its items are NA")


def _loso_preds(idx, X, senses: dict, gate: bool = True):
    """[(word, gold wordid, held-out-speaker EXC prediction)] for every ok clip of a word with two usable readings.
    `gate` is the typicality `neither` gate; VALIDATE_RULE was fixed with it on."""
    from utils.exc import decide_from_typ
    return [(w, g, decide_from_typ(typ, gate)) for w, g, typ in _loso_typ(idx, X, senses)]


def _loso_typ(idx, X, senses: dict, with_rows: bool = False):
    """[(word, gold wordid, {reading: held-out-speaker typicality})], the evidence behind `_loso_preds`;
    `with_rows` appends the clip's position in `idx` to each tuple."""
    from utils.awe import MIN_EXEMPLARS, MIN_SPEAKERS, _cos_dist, geometric_median
    by = collections.defaultdict(list)
    for i, r in enumerate(idx):
        if r["qc"] == "ok":
            by[r["cls"]].append(i)
    info = {}
    for c, ii in by.items():
        Xc = X[ii].astype(np.float32)
        spk = np.array([idx[i]["speaker"] for i in ii])
        g_wo = {s: geometric_median(Xc[spk != s]) for s in np.unique(spk) if (spk != s).any()}
        d = np.array([_cos_dist(Xc[k], g_wo[spk[k]]) if spk[k] in g_wo else np.nan for k in range(len(ii))])
        info[c] = {"X": Xc, "spk": spk, "spk_set": set(spk.tolist()), "gm": geometric_median(Xc), "g_wo": g_wo,
                   "d": d, "usable": len(ii) >= MIN_EXEMPLARS and len(set(spk.tolist())) >= MIN_SPEAKERS}
    out = []
    for w, ss in sorted(senses.items()):
        cls = [f"hom:{s['wordid']}" for s in ss]
        if not all(c in info and info[c]["usable"] for c in cls):
            continue
        for c in cls:
            for k in range(len(by[c])):
                s, x = info[c]["spk"][k], info[c]["X"][k]
                typ = {}
                for c2 in cls:
                    I = info[c2]
                    gm = I["g_wo"][s] if s in I["spk_set"] else I["gm"]
                    D = I["d"][(I["spk"] != s) & np.isfinite(I["d"])]
                    typ[c2[4:]] = float((np.sum(D >= _cos_dist(x, gm)) + 1) / (len(D) + 1))
                out.append((w, c[4:], typ, by[c][k]) if with_rows else (w, c[4:], typ))
    return out


def _word_bootstrap(hits_by_word: dict, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    words = sorted(hits_by_word)
    sums = np.array([sum(hits_by_word[w]) for w in words], dtype=np.float64)
    lens = np.array([len(hits_by_word[w]) for w in words], dtype=np.float64)
    draws = rng.integers(0, len(words), size=(n, len(words)))
    accs = sums[draws].sum(1) / lens[draws].sum(1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def cmd_validate(a):
    """zh: choose encoder:layer and decide whether EXC grades the language, by VALIDATE_RULE."""
    import datetime
    from utils.awe import load_group
    if LANG == "en":
        raise SystemExit("English was validated on the WHD probe (bench_gop.py exc-select / exc-whd)")
    t = load_targets()
    words = sorted(t["homographs"])
    split = {w: "dev" if k % 2 == 0 else "test" for k, w in enumerate(words)}
    tone_only = {w: len({s["ipa"] for s in ss}) == 1 for w, ss in t["senses"].items()}
    grid, res = {}, {}
    for enc, layer in parse_configs(a.configs or HETERO_CONFIGS):
        idx, X = load_group(EXC, "hn", enc, layer)
        if not idx:
            continue
        res[f"{enc}:{layer}"] = preds = _loso_preds(idx, X, t["senses"])
        dev = [p == g for w, g, p in preds if split[w] == "dev"]
        grid[f"{enc}:{layer}"] = {"acc": round(sum(dev) / max(len(dev), 1), 4), "n": len(dev),
                                  "n_words": len({w for w, _, _ in preds if split[w] == "dev"})}
        print(f"  {enc}:{layer} dev {grid[f'{enc}:{layer}']}", flush=True)
    best = max(grid, key=lambda k: grid[k]["acc"])
    enc, layer = best.split(":")[0], int(best.split(":")[1])
    by_word = collections.defaultdict(list)
    for w, g, p in res[best]:
        if split[w] == "test":
            by_word[w].append(int(p == g))
    hits = [h for hs in by_word.values() for h in hs]
    lo, hi = _word_bootstrap(by_word)
    acc = sum(hits) / max(len(hits), 1)

    def part(sel):
        h = [x for w in by_word if sel(w) for x in by_word[w]]
        return {"n": len(h), "n_words": sum(1 for w in by_word if sel(w)),
                "acc": round(sum(h) / len(h), 4) if h else None}
    passes = bool(hits) and lo >= EXC_BAR
    today = datetime.date.today().isoformat()
    (ASSETS / f"exc_config_{LANG}.json").write_text(json.dumps(
        {"encoder": enc, "layer": layer, "K": 4, "dev_grid": grid,
         "selected_on": f"{LANG} dev heteronyms (even index of sorted words): held-out-speaker EXC accuracy on the "
                        "mined, labelled clips"}, indent=1) + "\n")
    inst = {"homograph_winner": "exc" if passes else "na", "stress_only_exc": False, "ctc_fallback": False,
            "exc_config": f"assets/gop/exc_config_{LANG}.json", "exc_bank": f"assets/gop/exc_bank_{LANG}.npz",
            "exc_bank_sha256": None,
            "evidence": {"encoder": enc, "layer": layer, "test_acc": round(acc, 4), "test_ci": [round(lo, 4), round(hi, 4)],
                         "bar": EXC_BAR, "test_n": len(hits), "test_words": len(by_word),
                         "words_total": len(words), "words_scorable": len({w for w, _, _ in res[best]}),
                         "tone_only": part(lambda w: tone_only[w]), "segmental": part(lambda w: not tone_only[w]),
                         "per_word": {w: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for w, v in sorted(by_word.items())},
                         "labels": f"Qwen3.8-27B reasoning ∧ {SECOND_NAME} (exc_{LANG}/label_summary.json)"},
            "rule": VALIDATE_RULE, "date": today}
    inst_p = ASSETS / f"instrument_{LANG}.json"
    if inst_p.exists():     # the `neither` gate switch is a later decision recorded in the same file: a rerun keeps it
        inst.update({k: v for k, v in json.loads(inst_p.read_text()).items() if k.startswith("neither_gate")})
    inst_p.write_text(json.dumps(inst, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in inst["evidence"].items() if k != "per_word"}, ensure_ascii=False))
    print(f"{LANG}: EXC {'grades' if passes else 'does NOT grade'} the language ({enc}:{layer})")
    if not inst.get("neither_gate", True):
        cmd_revalidate(a)


def _heldout_wccn(idx, X, senses: dict, alpha: float, folds: int = 10):
    """[(word, gold wordid, prediction)] of the whitened-centroid decision with speakers held out: every ok clip of
    a word with two usable readings is decided from a whitening and class directions fitted without its fold
    (10 folds by a hash of the speaker, so a speaker's clips are never on both sides)."""
    from utils.awe import MIN_EXEMPLARS, MIN_SPEAKERS, wccn_transform
    from utils.exc import decide_from_w
    ok = [i for i, r in enumerate(idx) if r["qc"] == "ok"]
    cls = np.array([idx[i]["cls"] for i in ok])
    spk = np.array([idx[i]["speaker"] for i in ok])
    Xo = X[ok].astype(np.float64)
    rows_of = {c: np.flatnonzero(cls == c) for c in dict.fromkeys(cls.tolist())}
    usable = {c for c, ii in rows_of.items() if len(ii) >= MIN_EXEMPLARS and len(set(spk[ii].tolist())) >= MIN_SPEAKERS}
    words = {w: [f"hom:{s['wordid']}" for s in ss] for w, ss in senses.items()}
    word_of = {c: w for w, cs in words.items() if all(c in usable for c in cs) for c in cs}
    fold = np.array([int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) % folds for s in spk])
    out = {}
    for fo in range(folds):
        tr = fold != fo
        T = wccn_transform(Xo[tr], cls[tr], alpha)
        Z = Xo @ T
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        mean = {}
        for i in np.flatnonzero(~tr):
            if cls[i] not in word_of:
                continue
            cs = words[word_of[cls[i]]]
            for c in cs:
                if c not in mean:
                    v = Z[rows_of[c][tr[rows_of[c]]]].sum(0)
                    mean[c] = v / np.linalg.norm(v)
            out[int(i)] = (word_of[cls[i]], cls[i][4:], decide_from_w({c[4:]: float(Z[i] @ mean[c]) for c in cs}))
    return [out[i] for i in sorted(out)]


def _test_block(rows, tone_only, gate):
    """Test-split accuracy block (the keys of `evidence`) of [(word, gold, typicalities)] under one gate setting;
    `gate=None`: the rows are [(word, gold, prediction)] already."""
    from utils.exc import decide_from_typ
    by_word = collections.defaultdict(list)
    for w, g, typ in rows:
        by_word[w].append(int((typ if gate is None else decide_from_typ(typ, gate)) == g))
    hits = [h for hs in by_word.values() for h in hs]
    lo, hi = _word_bootstrap(by_word)

    def part(sel):
        h = [x for w in by_word if sel(w) for x in by_word[w]]
        return {"n": len(h), "n_words": sum(1 for w in by_word if sel(w)),
                "acc": round(sum(h) / len(h), 4) if h else None}
    return by_word, {"test_acc": round(sum(hits) / max(len(hits), 1), 4), "test_ci": [round(lo, 4), round(hi, 4)],
                     "test_n": len(hits), "test_words": len(by_word),
                     "tone_only": part(lambda w: tone_only[w]), "segmental": part(lambda w: not tone_only[w]),
                     "per_word": {w: {"n": len(v), "acc": round(sum(v) / len(v), 4)}
                                  for w, v in sorted(by_word.items())}}


def cmd_revalidate(a):
    """The instrument's encoder:layer on the test heteronyms again, under the instrument file's `neither_gate` setting
    and with the gate on, from the same held-out-speaker typicalities (CPU). Nothing is selected and the instrument's
    choice is not revisited. Writes assets/gop/bench_exc_loso_<lang>.json; with the gate off, `evidence` of
    instrument_<lang>.json becomes the instrument as shipped and the numbers VALIDATE_RULE was decided on are kept
    under `evidence_with_gate`."""
    from utils.awe import load_group
    from utils.exc import decide_from_typ
    if LANG == "en":
        raise SystemExit("English is validated on the WHD probe (bench_gop.py exc-whd)")
    inst_p = ASSETS / f"instrument_{LANG}.json"
    inst = json.loads(inst_p.read_text())
    cfg = json.loads((ASSETS / f"exc_config_{LANG}.json").read_text())
    enc, layer = cfg["encoder"], int(cfg["layer"])
    gate = bool(inst.get("neither_gate", True))
    t = load_targets()
    words = sorted(t["homographs"])
    split = {w: "dev" if k % 2 == 0 else "test" for k, w in enumerate(words)}
    tone_only = {w: len({s["ipa"] for s in ss}) == 1 for w, ss in t["senses"].items()}
    idx, X = load_group(EXC, "hn", enc, layer)
    if inst.get("exc_decision", "typicality") == "wccn":
        # the whitened-centroid decision: its own held-out-speaker numbers; the typicality runs the rule was decided
        # on (`evidence_with_gate`) belong to the encoder and rule of that time and are left as they are
        if gate:
            raise SystemExit("exc_decision=wccn is not defined with the typicality neither gate on")
        with np.load(REPO / inst["exc_bank"], allow_pickle=False) as z:
            alpha = (json.loads(str(z["meta"])).get("wccn") or {}).get("alpha", 0.5)
        rows_all = _heldout_wccn(idx, X, t["senses"], alpha)
        bw, blk = _test_block([r for r in rows_all if split[r[0]] == "test"], tone_only, None)
        rule_ev = inst.get("evidence_with_gate") or inst["evidence"]
        out = {"bench": "loso_heldout_speaker_exc", "lang": LANG, "encoder": enc, "layer": layer, "neither_gate": False,
               "exc_decision": "wccn",
               "wccn": {"alpha": alpha, "held_out": "10 folds by speaker hash: whitening and class directions fitted "
                                                    "without the clip's fold"},
               **{k: v for k, v in blk.items() if k != "per_word"}, "bar": EXC_BAR,
               "words_total": len(words), "words_scorable": len({r[0] for r in rows_all}),
               "per_word": blk["per_word"], "labels": rule_ev.get("labels"),
               "split": "odd index of the sorted heteronyms (test), word-cluster bootstrap, 10,000 draws, seed 0"}
        (ASSETS / f"bench_exc_loso_{LANG}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k != "per_word"}, ensure_ascii=False))
        inst.setdefault("evidence_with_gate", inst["evidence"])
        inst["evidence"] = {"encoder": enc, "layer": layer, "exc_decision": "wccn", "test_acc": blk["test_acc"],
                            "test_ci": blk["test_ci"], "bar": EXC_BAR, "test_n": blk["test_n"],
                            "test_words": blk["test_words"], "words_total": out["words_total"],
                            "words_scorable": out["words_scorable"], "tone_only": blk["tone_only"],
                            "segmental": blk["segmental"], "per_word": blk["per_word"],
                            "labels": rule_ev.get("labels"), "neither_gate": False}
        inst_p.write_text(json.dumps(inst, ensure_ascii=False, indent=1) + "\n")
        print(f"{inst_p.name}: evidence = held-out speakers under the whitened-centroid decision")
        return
    rows_all = _loso_typ(idx, X, t["senses"])
    rows = [r for r in rows_all if split[r[0]] == "test"]
    bw_on, on = _test_block(rows, tone_only, True)
    bw, blk = _test_block(rows, tone_only, gate)
    neither = [(g, typ) for _, g, typ in rows if decide_from_typ(typ, True) == "neither"]
    ws = sorted(bw)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ws), size=(10000, len(ws)))
    d_sum = np.array([sum(bw[w]) - sum(bw_on[w]) for w in ws], dtype=np.float64)
    lens = np.array([len(bw[w]) for w in ws], dtype=np.float64)
    d = d_sum[draws].sum(1) / lens[draws].sum(1)
    rule_ev = inst.get("evidence_with_gate") or inst["evidence"]
    out = {"bench": "loso_heldout_speaker_exc", "lang": LANG, "encoder": enc, "layer": layer, "neither_gate": gate,
           **{k: v for k, v in blk.items() if k != "per_word"}, "bar": EXC_BAR,
           "words_total": len(words), "words_scorable": len({r[0] for r in rows_all}),
           "with_gate": {**{k: v for k, v in on.items() if k != "per_word"}, "n_neither": len(neither),
                         "neither_gold_would_have_won": sum(decide_from_typ(typ, False) == g for g, typ in neither),
                         "reproduces_rule_evidence": bool(on["test_acc"] == rule_ev["test_acc"]
                                                          and on["test_ci"] == rule_ev["test_ci"])},
           "minus_gated": {"delta": round(blk["test_acc"] - on["test_acc"], 4),
                           "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]},
           "per_word": blk["per_word"], "labels": rule_ev.get("labels"),
           "split": "odd index of the sorted heteronyms (test), word-cluster bootstrap, 10,000 draws, seed 0"}
    (ASSETS / f"bench_exc_loso_{LANG}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_word"}, ensure_ascii=False))
    if not gate:
        inst.setdefault("evidence_with_gate", inst["evidence"])
        keep = {k: v for k, v in inst["evidence"].items() if k == "kokoro_known_answer"
                and inst["evidence"] is not inst["evidence_with_gate"]}
        inst["evidence"] = {"encoder": enc, "layer": layer, "test_acc": blk["test_acc"], "test_ci": blk["test_ci"],
                            "bar": EXC_BAR, "test_n": blk["test_n"], "test_words": blk["test_words"],
                            "words_total": out["words_total"], "words_scorable": out["words_scorable"],
                            "tone_only": blk["tone_only"], "segmental": blk["segmental"], "per_word": blk["per_word"],
                            "labels": rule_ev.get("labels"), "neither_gate": False, **keep}
        order = []                # the rule's own numbers right after those of the instrument as shipped
        for k in inst:
            if k != "evidence_with_gate":
                order.append(k)
                if k == "evidence":
                    order.append("evidence_with_gate")
        inst = {k: inst[k] for k in order}
        inst_p.write_text(json.dumps(inst, ensure_ascii=False, indent=1) + "\n")
        print(f"{inst_p.name}: evidence = without the gate; evidence_with_gate = what VALIDATE_RULE was decided on")


def cmd_tts_check(a):
    """Known-answer check on synthetic speech (diagnostic, outside VALIDATE_RULE): Kokoro reads the heteronym the way
    its own front end decided (scripts/analysis/gop_kokoro.py senses -> kokoro_homograph_senses_<lang>.json), so EXC's reading
    of the scored Kokoro leaf can be compared with a known answer, as bench_kokoro_homograph_en.json does for English.
    Writes evidence.kokoro_known_answer into instrument_<lang>.json."""
    key = json.loads((ASSETS / f"kokoro_homograph_senses_{LANG}.json").read_text())
    rows = [json.loads(l) for l in open(Path(a.decode) / "gop.jsonl", encoding="utf-8")]
    ex = [r for r in rows if r["instrument"] == "exc" and key[r["uttid"]]["sense"]]
    com = [r for r in ex if r["pred"] not in ("neither", "tie")]
    res = {"leaf": str(a.decode), "n": len(ex),
           "agreement": round(sum(r["pred"] == key[r["uttid"]]["sense"] for r in ex) / max(len(ex), 1), 4),
           "neither": sum(r["pred"] == "neither" for r in ex),
           "no_alignment": sum(1 for r in ex if not r.get("typ")),
           "committed": len(com),
           "committed_acc": round(sum(r["pred"] == key[r["uttid"]]["sense"] for r in com) / max(len(com), 1), 4)}
    p = ASSETS / f"instrument_{LANG}.json"
    inst = json.loads(p.read_text())
    inst["evidence"]["kokoro_known_answer"] = res
    p.write_text(json.dumps(inst, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res))


def cmd_bank(a):
    """`--wccn-alpha A` also stores the whitened-centroid directions (`utils.awe.wccn_directions`, the decision
    rule behind the instrument switch `exc_decision: wccn`). Without the option, a bank that already holds them
    is rebuilt with them, at the alpha it records, so that a rebuild does not silently drop the rule."""
    from utils.awe import build_bank, save_bank, wccn_directions
    cfg = json.loads((ASSETS / f"exc_config_{LANG}.json").read_text()) if a.config_sel is None else None
    enc, layer = (cfg["encoder"], cfg["layer"]) if cfg else a.config_sel.split(":")
    layer = int(layer)
    group = "word" if a.group == "word" else "hn"
    from utils.awe import load_group
    idx, X = load_group(EXC, group, enc, layer)
    ok = [i for i, r in enumerate(idx) if r["qc"] == "ok"]
    classes = [idx[i]["cls"] for i in ok]
    spk = [idx[i]["speaker"] for i in ok]
    bank = build_bank(X[ok], classes, spk)
    corp = collections.defaultdict(collections.Counter)
    for i in ok:
        corp[idx[i]["cls"]][idx[i]["corpus"]] += 1
    for c, b in bank.items():
        b["extra"] = {"corpora": dict(corp[c]), "nc": bool(set(corp[c]) & NC_CORPORA)}
    if group == "word" and LANG != "en":
        raise SystemExit("word banks are English only")
    live = ASSETS / f"exc_bank_{LANG}.npz" if group == "hn" else EXC / "word_bank_en.npz"
    out = Path(a.out) if a.out else live
    alpha = a.wccn_alpha
    if alpha is None and live.exists():
        with np.load(live, allow_pickle=False) as z:
            alpha = (json.loads(str(z["meta"])).get("wccn") or {}).get("alpha")
    wccn = wccn_directions(X[ok], classes, alpha) if alpha is not None else None
    save_bank(out, bank, {"encoder": enc, "layer": layer, "K": 4, "group": group}, wccn, alpha)
    print(f"{out}: {len(bank)} classes, {sum(b['usable'] for b in bank.values())} usable"
          + (f", whitened-centroid directions at alpha {alpha}" if wccn else ""))
    inst_p = ASSETS / f"instrument_{LANG}.json"
    if a.out:
        return
    if LANG != "en" and group == "hn" and inst_p.exists():
        import hashlib as _h
        inst = json.loads(inst_p.read_text())
        inst["exc_bank_sha256"] = _h.sha256(out.read_bytes()).hexdigest()
        inst_p.write_text(json.dumps(inst, ensure_ascii=False, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-lang", default="en", choices=["en", "zh"],
                    help="language whose heteronyms are mined (scan-granary --lang is the manifest's language)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets")
    sub.add_parser("scan-libritts")
    sub.add_parser("scan-voxblink2")
    p = sub.add_parser("scan-emilia")
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--parts", type=int, default=64)
    p = sub.add_parser("scan-granary")
    p.add_argument("--lang", required=True)
    p = sub.add_parser("label")
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--base-url", default=None, help="one URL or a comma list (batches are spread over them)")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--out", default=None, help="--thinking output under the EXC dir (default labeled_think.jsonl)")
    p.add_argument("--chunk", type=int, default=2000)
    p = sub.add_parser("label-hetero")
    p.add_argument("--labeler", required=True, choices=["g2pm", "qwen", "merge"])
    p.add_argument("--base-url", default=None, help="qwen: one URL or a comma list")
    p.add_argument("--shard", default=None, help="qwen: I/N, label only this hash shard of the keys (own file)")
    sub.add_parser("select")
    p = sub.add_parser("fetch-granary")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--cache", default="hf_cache", help="HF cache dir under results/_gop_bench")
    p.add_argument("--budget-min", type=float, default=90.0,
                   help="stop starting new shard downloads after this many minutes")
    for nm in ("embed", "embed-probe"):
        p = sub.add_parser(nm)
        p.add_argument("--classes", default="hom")
        p.add_argument("--configs", default=None, help="enc:layer,... (default: ALL_CONFIGS; zh HETERO_CONFIGS)")
        p.add_argument("--config", default=None, help="GOP config (default assets/gop/config_<lang>.json)")
        p.add_argument("--labels", default=str(PROBE_LABELS))
        p.add_argument("--devices", default="cuda:0")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--only-corpora", default=None)
        p.add_argument("--skip-corpora", default=None)
        p.add_argument("--round", type=int, default=None,
                       help="embed only ranks [round*per_round, (round+1)*per_round) of every (class, corpus)")
        p.add_argument("--per-round", type=int, default=10)
        p.add_argument("--group", default=None,
                       help="output group name (hn, hn_<x>, word_<x>); hn_* files are merged with hn by load_group")
    p = sub.add_parser("bank")
    p.add_argument("--group", default="hn", choices=["hn", "word"])
    p.add_argument("--config-sel", default=None, help="enc:layer override (default exc_config_<lang>.json)")
    p.add_argument("--wccn-alpha", type=float, default=None,
                   help="also store the whitened-centroid directions, shrinkage alpha (default: as the bank on disk)")
    p.add_argument("--out", default=None, help="write the bank here instead of assets/gop (a staged bank)")
    p = sub.add_parser("validate")
    p.add_argument("--configs", default=None, help="enc:layer grid (default HETERO_CONFIGS)")
    sub.add_parser("revalidate")
    p = sub.add_parser("tts-check")
    p.add_argument("--decode", required=True, help="scored Kokoro leaf, results/kokoro/homograph_clean/<lang>")
    a = ap.parse_args()
    set_lang(a.target_lang)
    if getattr(a, "config", "") is None:
        a.config = str(ASSETS / f"config_{LANG}.json")
    EXC.mkdir(parents=True, exist_ok=True)
    SCAN.mkdir(parents=True, exist_ok=True)
    if a.cmd == "targets":
        t = build_targets() if LANG == "en" else build_targets_hetero(LANG)
        (EXC / "targets.json").write_text(json.dumps(t, ensure_ascii=False, indent=1))
        print(f"{len(t['homographs'])} homographs, {len(t['words'])} words")
    elif a.cmd == "scan-libritts":
        scan_libritts(a)
    elif a.cmd == "scan-voxblink2":
        scan_voxblink2(a)
    elif a.cmd == "scan-emilia":
        scan_emilia(a)
    elif a.cmd == "scan-granary":
        scan_granary(a)
    elif a.cmd == "label":
        if LANG != "en":
            raise SystemExit(f"{LANG} heteronyms are labelled by `label-hetero`")
        cmd_label(a)
    elif a.cmd == "label-hetero":
        cmd_label_hetero(a)
    elif a.cmd == "validate":
        cmd_validate(a)
    elif a.cmd == "revalidate":
        cmd_revalidate(a)
    elif a.cmd == "tts-check":
        cmd_tts_check(a)
    elif a.cmd == "select":
        cmd_select(a)
    elif a.cmd == "fetch-granary":
        cmd_fetch_granary(a)
    elif a.cmd == "embed":
        cmd_embed(a)
    elif a.cmd == "embed-probe":
        cmd_embed_probe(a)
    elif a.cmd == "bank":
        cmd_bank(a)
    else:
        raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
