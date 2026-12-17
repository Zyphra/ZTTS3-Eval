#!/usr/bin/env python3
"""Build the YODAS3 In-The-Wild set (data/in-the-wild) from espnet/yodas3.

Each item is a prompt clip, the target text, and the held-out real recording of that
text: two non-overlapping caption-aligned segments (>= 1 s apart) of one YouTube video,
speaker-verified. One item per video, up to --target-total per language, prompts
stratified over SOTA-MOS bins (pick_per_lang below). The set released 2026-11 was
gated and stratified on the previous predictor (MSR-UTMOS in [1, 4), manifest column
`msr_prompt`); a rebuild with this script gates and bins on SOTA-MOS (`mos_prompt`).

Subcommands, all incremental (rerun = resume) and per language under $YODAS3_WORK/<lang>/:

  select      metadata parquets -> caption utterances -> candidate pairs
              (candidates.tsv, shards.txt); CPU
  extract     audio tars -> 16 kHz mono prompt/target clips, boundaries snapped to the
              quietest 20 ms frame within +-250 ms (clips/, clips.tsv); CPU + network
  gate        MMS-LID top-2 on both clips, ReDimNet2 prompt/target cosine, SOTA-MOS of
              the prompt (gates.tsv); GPU. Lazy: only each video's lowest-rank pair
              still in play (see LangState)
  asr         --backend B --url U --model M: transcribe the clips still open for ASR
              backend B with the server at U (asr_gate.<B>.<n>.tsv);
              scripts/prep/prepare_yodas3_asr_gate.sh alternates gate and the backends
              (caption vs ASR) until nothing is open
  finalize    pass/sample/materialize data/in-the-wild/<lang>/ and
              data/in-the-wild/_selection/manifest.tsv

    export YODAS3_WORK=/scratch/yodas3          # >= 500 GB free
    python scripts/prep/prepare_yodas3.py select --langs "ne lv"
    python scripts/prep/prepare_yodas3.py extract --langs "ne lv" --workers 16
    YODAS3_GATE_GPU=0 bash scripts/prep/prepare_yodas3_asr_gate.sh --langs "ne lv"
    python scripts/prep/prepare_yodas3.py finalize --langs "ne lv"

Source: espnet/yodas3 @ YODAS3_REVISION, CC-BY-3.0 (see DATA_LICENSE.md).
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import shutil
import sys
import time

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from utils.text_norm import near_duplicate, prepare  # noqa: E402


# The 48 languages of the set: the YODAS3 languages with the most transcribed hours,
# except jv and km (fewer than 100 items survive the gates: too few videos / unusable
# caption timing), replaced by the next two by hours, ne and zh.
YODAS3_LANGS = ("en", "es", "hi", "fr", "pt", "ar", "ru", "id", "de", "it", "ja", "vi",
                "pl", "ko", "tr", "ro", "pa", "bn", "th", "nl", "el", "te", "uk", "ta",
                "cs", "mr", "fil", "fa", "he", "ml", "kn", "hu", "sw", "bg", "fi", "sv",
                "sk", "gu", "nb", "lt", "uz", "am", "da", "si", "ms", "lv", "ne", "zh")
# Speaker gate embedder: ReDimNet2-B6, the S2 scorer when the YODAS3 set was built
# (S2 now scores with MECT, utils/mect_embedder.py; the gate keeps the build's model)
SPK_HUB_REPO, SPK_VARIANT = "PalabraAI/redimnet2", ("b6", "lm", "vb2+vox2_v0")

TASK = "in-the-wild"
YODAS3_REPO = "espnet/yodas3"
YODAS3_REVISION = "81d802f45a1c1e1f5331260484dacf1fbea81981"
YODAS3_DIR = {"he": "iw", "nb": "no"}      # every other language: dir == code

MMS_LID = ("facebook/mms-lid-256", "edc73fd00996e671dfc59d16436a29b12b10588a")
MMS_LID_CODE = {
    "en": "eng", "es": "spa", "hi": "hin", "fr": "fra", "pt": "por", "ar": "ara",
    "ru": "rus", "id": "ind", "de": "deu", "it": "ita", "ja": "jpn", "vi": "vie",
    "pl": "pol", "ko": "kor", "tr": "tur", "ro": "ron", "pa": "pan", "bn": "ben",
    "th": "tha", "nl": "nld", "el": "ell", "te": "tel", "uk": "ukr", "ta": "tam",
    "cs": "ces", "mr": "mar", "fil": "tgl", "fa": "fas", "he": "heb", "ml": "mal",
    "kn": "kan", "hu": "hun", "sw": "swh", "bg": "bul", "fi": "fin", "sv": "swe",
    "sk": "slk", "gu": "guj", "nb": "nob", "lt": "lit", "uz": "uzb", "am": "amh",
    "da": "dan", "si": "sin", "ms": "zlm", "lv": "lav", "ne": "npi", "zh": "cmn",
}
# Accepted top-1 labels when the expected label is only top-2 (close neighbours MMS-LID
# confuses on short in-the-wild clips).
LID_CONFUSABLE = {
    "id": ("zlm",), "ms": ("ind",), "nb": ("dan", "swe"), "da": ("nob", "swe"),
    "sv": ("nob", "dan"), "cs": ("slk",), "sk": ("ces",), "hi": ("urd",),
}

SR = 16000
MIN_VIDEO_S = 30
MIN_BANDWIDTH_HZ = 16000
MIN_CLIP_MS, MAX_CLIP_MS = 3000, 15000
BLOCK_GAP_MS = 300          # caption gap that always starts a new utterance
PUNCT_FRAC = 0.2            # share of EOS-final units that makes a video "punctuated"
PAIR_GAP_MS = 1000          # prompt/target separation
MAX_PAIRS = 3               # candidate pairs per video
SNAP_MS, FRAME_MS, HOP_MS = 250, 20, 10
SPK_MIN = 0.60              # ReDimNet2 cosine(prompt, target)
MOS_MIN, MOS_MAX, N_BINS = 1.6, 3.4, 5   # SOTA-MOS prompt range, split into N_BINS strata
CER_MAX = 0.15
NO_SPACE_LANGS = ("ja", "th", "zh")

EOS = re.compile(r"[.!?。！？…।॥؟።۔។][\"'”’»)\]]*$")
_BRACKET = re.compile(r"\[[^\]]*\]")
_MUSIC = re.compile("[♪♫]")

CAND_COLS = ["pair_id", "lang", "video", "shard", "rank", "prompt_start_ms", "prompt_end_ms",
             "prompt_text", "target_start_ms", "target_end_ms", "target_text", "bandwidth_hz"]
CLIP_COLS = ["pair_id", "kind", "start_ms", "end_ms", "path"]
GATE_COLS = ["pair_id", "lid_prompt", "lid_target", "lid_ok", "spk_cos", "mos_prompt"]
MANIFEST_COLS = ["lang", "uid", "video", "shard", "prompt_start_ms", "prompt_end_ms",
                 "prompt_text", "target_start_ms", "target_end_ms", "target_text",
                 "mos_prompt", "spk_cos", "lid_prompt", "lid_target", "cer_prompt",
                 "cer_target", "bandwidth_hz"]

# --- caption ASR gate: every backend is forced to the language, for every language ---
# (independent of scripts/score/run_wer.py's scoring routing: a clip passes when ANY strong
# ASR agrees with its caption, so each backend is tried on languages it is not the
# benchmark scorer for)
GATE_QWEN_LANGS = ("zh", "ko", "th", "vi", "hi", "fa")   # Qwen3-ASR's strong YODAS3 langs
QWEN_LANG_HINT = {"en": "en", "zh": "zh", "de": "de", "es": "es", "fr": "fr",
                  "it": "it", "ja": "ja", "ko": "ko", "ru": "ru"}
WHISPER_CODE = {"nb": "no", "fil": "tl"}                 # every other language: same code
OMNIASR_CODE = {
    "en": "eng_Latn", "es": "spa_Latn", "hi": "hin_Deva", "fr": "fra_Latn",
    "pt": "por_Latn", "ar": "arb_Arab", "ru": "rus_Cyrl", "id": "ind_Latn",
    "de": "deu_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "vi": "vie_Latn",
    "pl": "pol_Latn", "ko": "kor_Hang", "tr": "tur_Latn", "ro": "ron_Latn",
    "pa": "pan_Guru", "bn": "ben_Beng", "th": "tha_Thai", "nl": "nld_Latn",
    "el": "ell_Grek", "te": "tel_Telu", "uk": "ukr_Cyrl", "ta": "tam_Taml",
    "cs": "ces_Latn", "mr": "mar_Deva", "fil": "tgl_Latn", "fa": "fas_Arab",
    "he": "heb_Hebr", "ml": "mal_Mlym", "kn": "kan_Knda", "hu": "hun_Latn",
    "sw": "swh_Latn", "bg": "bul_Cyrl", "fi": "fin_Latn", "sv": "swe_Latn",
    "sk": "slk_Latn", "gu": "guj_Gujr", "nb": "nob_Latn", "lt": "lit_Latn",
    "uz": "uzn_Latn", "am": "amh_Ethi", "da": "dan_Latn", "si": "sin_Sinh",
    "ms": "zsm_Latn", "lv": "lav_Latn", "ne": "nep_Deva", "zh": "cmn_Hans",
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --- captions -> utterances -> pairs (pure; tests/test_yodas3_prep.py) ---------------
def clean_caption(text):
    text = (text or "").replace("\n", " ")
    text = _MUSIC.sub(" ", _BRACKET.sub(" ", text))
    return " ".join(text.split())


def build_utterances(segments, lang):
    """Caption segments ({start, duration, text} in ms) -> candidate utterances
    [{start, end, text}] of 3-15 s.

    ASR caption tracks roll: a segment's nominal span overlaps the next one's, so a
    unit ends at the next segment's start. Punctuated tracks (>= 20 % of units end in
    sentence punctuation) yield whole sentences: blocks split at a >= 300 ms gap or
    after an EOS unit, kept when 3-15 s and ending on an EOS unit. Unpunctuated tracks
    yield greedy <= 15 s chunks of each gap-delimited block."""
    segs = sorted(segments, key=lambda s: s["start"])
    starts = [int(s["start"]) for s in segs]
    units = []
    for i, s in enumerate(segs):
        start = starts[i]
        end = start + int(s.get("duration") or 0)
        nxt = next((t for t in starts[i + 1:] if t > start), None)
        if nxt is not None:
            end = min(end, nxt)
        text = clean_caption(s.get("text"))
        if text and end > start:
            units.append({"start": start, "end": end, "text": text})
    if not units:
        return []

    punctuated = sum(bool(EOS.search(u["text"])) for u in units) >= PUNCT_FRAC * len(units)
    blocks = []
    for i, u in enumerate(units):
        if (i == 0 or u["start"] - units[i - 1]["end"] >= BLOCK_GAP_MS
                or (punctuated and EOS.search(units[i - 1]["text"]))):
            blocks.append([])
        blocks[-1].append(u)

    spans = []
    if punctuated:
        for b in blocks:
            if EOS.search(b[-1]["text"]):
                spans.append(b)
    else:
        for b in blocks:
            chunk = []
            for u in b:
                if chunk and u["end"] - chunk[0]["start"] > MAX_CLIP_MS:
                    spans.append(chunk)
                    chunk = []
                chunk.append(u)
            if chunk:
                spans.append(chunk)

    sep = "" if lang in NO_SPACE_LANGS else " "
    out = []
    for span in spans:
        start, end = span[0]["start"], span[-1]["end"]
        if not MIN_CLIP_MS <= end - start <= MAX_CLIP_MS:
            continue
        text = sep.join(u["text"] for u in span).strip()
        if "|" in text or len(text) < 3:
            continue
        out.append({"start": start, "end": end, "text": text})
    return out


def _apart(a, b, gap_ms=PAIR_GAP_MS):
    """Non-overlapping and at least gap_ms apart."""
    return b["start"] - a["end"] >= gap_ms or a["start"] - b["end"] >= gap_ms


def make_pairs(utts, lang, video_id, seed):
    """Up to MAX_PAIRS (prompt, target) pairs of distinct utterances of one video:
    non-overlapping, >= 1 s apart, not near-duplicate texts; each utterance used once.
    Returns [{pair_id, rank, prompt, target}], deterministic in (seed, lang, video)."""
    utts = list(utts)
    random.Random(f"{seed}:{lang}:{video_id}").shuffle(utts)
    used = set()
    pairs = []
    for i, p in enumerate(utts):
        if len(pairs) >= MAX_PAIRS:
            break
        if i in used:
            continue
        for j in range(i + 1, len(utts)):
            t = utts[j]
            if j in used or not _apart(p, t) or near_duplicate(p["text"], t["text"]):
                continue
            used.update((i, j))
            rank = len(pairs)
            pairs.append({"pair_id": f"{video_id}_{rank}", "rank": rank,
                          "prompt": p, "target": t})
            break
    return pairs


def gate_cer(ref, hyp, base):
    """Character error rate of hyp vs ref after the scorer's text prep, spaces
    removed (script-agnostic, so a re-segmented transcript is not penalised);
    1.0 when either side is empty, capped at 1.0."""
    import jiwer
    r = "".join(prepare(ref, base).split())
    h = "".join(prepare(hyp, base).split())
    if not r or not h:
        return 1.0
    return min(1.0, jiwer.cer(r, h))


def lid_ok(lang, top1, top2):
    exp = MMS_LID_CODE[lang]
    return top1 == exp or (top2 == exp and top1 in LID_CONFUSABLE.get(lang, ()))


# --- files ----------------------------------------------------------------------------
def work_root():
    w = os.environ.get("YODAS3_WORK")
    if not w:
        sys.exit("set YODAS3_WORK to a scratch dir with >= 500 GB free")
    return w


def lang_dir(lang):
    d = os.path.join(work_root(), lang)
    os.makedirs(d, exist_ok=True)
    return d


def read_tsv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def write_tsv(path, cols, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        # raw TSV: captions contain '"', which must stay
        # literal (texts never hold a tab or newline after clean_caption)
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", quoting=csv.QUOTE_NONE,
                           quotechar=None, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def append_tsv(path, cols, rows):
    new = not os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", quoting=csv.QUOTE_NONE,
                           quotechar=None, extrasaction="ignore", lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def read_lines(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def hub_dir(lang):
    return YODAS3_DIR.get(lang, lang)


def lang_shards(api, lang):
    files = api.list_repo_files(YODAS3_REPO, repo_type="dataset", revision=YODAS3_REVISION)
    prefix = f"data/{hub_dir(lang)}/metadata/"
    return sorted(f[len(prefix):-len(".parquet")] for f in files
                  if f.startswith(prefix) and f.endswith(".parquet"))


# --- select ---------------------------------------------------------------------------
def video_ok(row):
    bw = row.get("estimated_bandwidth_hz")
    if bw is not None and bw == bw and bw < MIN_BANDWIDTH_HZ:
        return False
    length = row.get("length")
    return length is not None and length == length and length >= MIN_VIDEO_S


def cmd_select(args):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    meta_dir = os.path.join(work_root(), "_meta")
    for lang in args.langs:
        shards = lang_shards(api, lang)
        need = args.video_factor * args.target_total
        rows, used, n_videos, n_eligible = [], [], 0, 0
        for shard in shards:
            path = hf_hub_download(YODAS3_REPO, f"data/{hub_dir(lang)}/metadata/{shard}.parquet",
                                   repo_type="dataset", revision=YODAS3_REVISION,
                                   local_dir=meta_dir)
            cols = ["id", "transcript", "length", "estimated_bandwidth_hz"]
            for r in pq.read_table(path, columns=cols).to_pylist():
                n_videos += 1
                if not r["transcript"] or not video_ok(r):
                    continue
                try:
                    segs = json.loads(r["transcript"])
                except ValueError:
                    continue
                if not isinstance(segs, list):
                    continue
                try:
                    utts = build_utterances(segs, lang)
                except (KeyError, TypeError, ValueError):
                    continue
                pairs = make_pairs(utts, lang, r["id"], args.seed)
                if not pairs:
                    continue
                n_eligible += 1
                bw = r["estimated_bandwidth_hz"]
                for p in pairs:
                    rows.append({
                        "pair_id": p["pair_id"], "lang": lang, "video": r["id"],
                        "shard": shard, "rank": p["rank"],
                        "prompt_start_ms": p["prompt"]["start"], "prompt_end_ms": p["prompt"]["end"],
                        "prompt_text": p["prompt"]["text"],
                        "target_start_ms": p["target"]["start"], "target_end_ms": p["target"]["end"],
                        "target_text": p["target"]["text"],
                        "bandwidth_hz": "" if bw is None or bw != bw else int(bw)})
            used.append(shard)
            if n_eligible >= need:
                break
        d = lang_dir(lang)
        write_tsv(os.path.join(d, "candidates.tsv"), CAND_COLS, rows)
        with open(os.path.join(d, "shards.txt"), "w") as f:
            f.write("".join(s + "\n" for s in used))
        log(f"[select] {lang}: {len(used)}/{len(shards)} shards, {n_videos} videos, "
            f"{n_eligible} eligible (need {need}), {len(rows)} pairs")


# --- extract --------------------------------------------------------------------------
REGION_PAD_MS = 1000        # decode margin around a clip: Opus pre-roll + the snap window


def decode_webm(b, sr=SR):
    """Opus-in-WebM bytes -> float32 mono at `sr` (the dataset card's PyAV recipe)."""
    import io

    import av
    import numpy as np
    with av.open(io.BytesIO(b)) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks = [f.to_ndarray().reshape(-1) for frame in c.decode(c.streams.audio[0])
                  for f in rs.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def decode_regions(b, regions_ms, sr=SR):
    """[(offset, wav)] per (start_ms, end_ms) region, decoded by seeking instead of
    decoding the whole video (a video averages ~16 min, a clip pair ~20 s): wav[i] is
    sample offset + i of decode_webm(b). Past the decoder's post-seek pre-roll the
    samples are identical to the full decode; `offset` comes from the container's
    millisecond timestamps, so it can be off by < 1 ms. Each region is decoded from
    REGION_PAD_MS before its start to REGION_PAD_MS after its end (clamped to the file)."""
    import io

    import av
    import numpy as np
    out = []
    with av.open(io.BytesIO(b)) as c:
        st = c.streams.audio[0]
        t0 = next(f.pts for f in c.decode(st) if f.pts is not None) * st.time_base
        for s_ms, e_ms in regions_ms:
            lo = max(0, s_ms - REGION_PAD_MS) / 1000
            c.seek(int(lo / st.time_base), stream=st, backward=True)
            rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
            first, chunks = None, []
            for frame in c.decode(st):
                if frame.pts is None:
                    continue
                t = frame.pts * st.time_base
                if first is None:
                    first = t
                chunks += [f.to_ndarray().reshape(-1) for f in rs.resample(frame)]
                if t * 1000 > e_ms + REGION_PAD_MS:
                    break
            chunks += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
            if first is None:
                out.append((0, np.zeros(0, dtype=np.float32)))
            else:
                out.append((int(round((first - t0) * sr)), np.concatenate(chunks)))
    return out


def snap_ms(wav, ms, offset=0):
    """Center (ms) of the lowest-RMS FRAME_MS frame within +-SNAP_MS of `ms`; `wav`
    starts at sample `offset` of the video."""
    import numpy as np
    frame, hop = SR * FRAME_MS // 1000, SR * HOP_MS // 1000
    lo = max(0, (ms - SNAP_MS) * SR // 1000 - offset)
    hi = min(len(wav), (ms + SNAP_MS) * SR // 1000 - offset)
    if hi - lo < frame:
        return ms
    seg = wav[lo:hi].astype(np.float64)
    starts = np.arange(0, len(seg) - frame + 1, hop)
    csum = np.concatenate([[0.0], np.cumsum(seg * seg)])
    energy = csum[starts + frame] - csum[starts]
    best = int(starts[int(np.argmin(energy))])
    return (offset + lo + best + frame // 2) * 1000 // SR


def extract_video(job):
    """Worker: decode one video's clip regions and write its pairs' clips.
    Returns (video, rows, msgs)."""
    video, data, pairs, clip_dir = job
    import soundfile as sf
    spans = [(int(p[k + "_start_ms"]), int(p[k + "_end_ms"]))
             for p in pairs for k in ("prompt", "target")]
    try:
        regions = decode_regions(data, spans)
    except Exception as e:  # noqa: BLE001
        return video, [], [f"[decode-fail] {video}: {type(e).__name__}: {e}"]
    rows, msgs = [], []
    for i, p in enumerate(pairs):
        clips = []
        for kind, (s, e), (off, wav) in zip(("prompt", "target"), spans[2 * i:2 * i + 2],
                                             regions[2 * i:2 * i + 2]):
            s, e = snap_ms(wav, s, off), snap_ms(wav, e, off)
            a, b = s * SR // 1000 - off, e * SR // 1000 - off
            clips.append((kind, s, e, wav[a:b] if 0 <= a < b <= len(wav) else None))
        (_, ps, pe, pw), (_, ts, te, tw) = clips
        if not (pw is not None and tw is not None
                and MIN_CLIP_MS <= pe - ps <= MAX_CLIP_MS and MIN_CLIP_MS <= te - ts <= MAX_CLIP_MS
                and _apart({"start": ps, "end": pe}, {"start": ts, "end": te})):
            msgs.append(f"[snap-reject] {p['pair_id']}")
            continue
        for kind, s, e, w in clips:
            path = os.path.join(clip_dir, f"{p['pair_id']}.{kind}.wav")
            sf.write(path, w, SR, subtype="PCM_16")
            rows.append({"pair_id": p["pair_id"], "kind": kind, "start_ms": s, "end_ms": e,
                         "path": path})
    return video, rows, msgs


def cmd_extract(args):
    import collections
    import multiprocessing
    import tarfile
    from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor,
                                    ThreadPoolExecutor, wait)

    from huggingface_hub import hf_hub_download

    tar_root = os.path.join(work_root(), "_tars")
    for lang in args.langs:
        d = lang_dir(lang)
        clip_dir = os.path.abspath(os.path.join(d, "clips"))
        os.makedirs(clip_dir, exist_ok=True)
        cands = read_tsv(os.path.join(d, "candidates.tsv"))
        done_pairs = {r["pair_id"] for r in read_tsv(os.path.join(d, "clips.tsv"))}
        done_shards = set(read_lines(os.path.join(d, "extracted_shards.txt")))
        todo = []
        for shard in read_lines(os.path.join(d, "shards.txt")):
            if shard in done_shards:
                continue
            by_video = {}
            for c in cands:
                if c["shard"] == shard and c["pair_id"] not in done_pairs:
                    by_video.setdefault(c["video"], []).append(c)
            todo.append((shard, by_video))

        def fetch(shard):
            return hf_hub_download(YODAS3_REPO, f"data/{hub_dir(lang)}/audio/{shard}.tar",
                                   repo_type="dataset", revision=YODAS3_REVISION,
                                   local_dir=tar_root)

        # Downloads run --prefetch deep ahead of the decoding, which is much cheaper. The
        # decode workers come from a forkserver: forking this process while download
        # threads hold locks left workers deadlocked and the pool hung on shutdown.
        ctx = multiprocessing.get_context("forkserver")
        with ThreadPoolExecutor(args.prefetch) as dl, \
                ProcessPoolExecutor(args.workers, mp_context=ctx) as ex:
            queue = collections.deque()
            it = iter(todo)

            def top_up():
                while len(queue) < args.prefetch:
                    nxt = next(it, None)
                    if nxt is None:
                        return
                    queue.append((nxt, dl.submit(fetch, nxt[0]) if nxt[1] else None))

            top_up()
            while queue:
                (shard, by_video), fut_path = queue.popleft()
                top_up()
                t0 = time.time()
                rel = f"data/{hub_dir(lang)}/audio/{shard}.tar"
                n_clip_pairs = 0

                def collect(fut):
                    nonlocal n_clip_pairs
                    _video, rows, msgs = fut.result()
                    for m in msgs:
                        log(m)
                    append_tsv(os.path.join(d, "clips.tsv"), CLIP_COLS, rows)
                    n_clip_pairs += len(rows) // 2

                if fut_path is not None:
                    path = fut_path.result()
                    t_dl = time.time() - t0
                    seen = set()
                    with tarfile.open(path, "r|") as tf:
                        pending = set()
                        for member in tf:
                            name = os.path.basename(member.name)
                            stem = name[:-len(".webm")]
                            if not member.isfile() or not name.endswith(".webm") \
                                    or stem not in by_video:
                                continue
                            seen.add(stem)
                            data = tf.extractfile(member).read()
                            pending.add(ex.submit(extract_video,
                                                  (stem, data, by_video[stem], clip_dir)))
                            if len(pending) >= 2 * args.workers:   # bound the bytes in flight
                                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                                for fut in done:
                                    collect(fut)
                        for fut in pending:
                            collect(fut)
                    for v in sorted(set(by_video) - seen):
                        log(f"[missing] {v} not in {rel}")
                    os.remove(path)
                else:
                    t_dl = 0.0
                with open(os.path.join(d, "extracted_shards.txt"), "a") as f:
                    f.write(shard + "\n")
                log(f"[extract] {lang} shard {shard}: {len(by_video)} videos -> {n_clip_pairs} "
                    f"pairs (waited {t_dl:.0f}s for the download, {time.time() - t0:.0f}s total)")


# --- gate -----------------------------------------------------------------------------
def clip_pairs(d):
    """{pair_id: {"prompt": path, "target": path}} for pairs with both clips."""
    out = {}
    for r in read_tsv(os.path.join(d, "clips.tsv")):
        out.setdefault(r["pair_id"], {})[r["kind"]] = r["path"]
    return {k: v for k, v in out.items() if "prompt" in v and "target" in v}


def sota_mos(clips, tmp_dir):
    """{uid: SOTA-MOS} for {uid: wav}, via scripts/score/score_sota_mos.py (it re-execs into its
    own venv, scripts/setup/setup_sotamos_env.sh); NaN where the scorer gave none."""
    import subprocess
    os.makedirs(tmp_dir, exist_ok=True)
    scp, out, mean = (os.path.join(tmp_dir, n) for n in ("mos.scp", "mos.txt", "mos_mean.txt"))
    with open(scp, "w", encoding="utf-8") as f:
        f.writelines(f"{u} {p}\n" for u, p in clips.items())
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "score", "score_sota_mos.py"),
                    "--wav-scp", scp, "--out", out, "--mean-out", mean], check=True)
    scores = {u: float("nan") for u in clips}
    with open(out, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3 and parts[0] in scores:
                scores[parts[0]] = float(parts[2])
    return scores


def cmd_gate(args):
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

    dev = args.device
    fe = AutoFeatureExtractor.from_pretrained(MMS_LID[0], revision=MMS_LID[1])
    lid = Wav2Vec2ForSequenceClassification.from_pretrained(
        MMS_LID[0], revision=MMS_LID[1]).to(dev).eval()
    id2label = lid.config.id2label
    spk = torch.hub.load(SPK_HUB_REPO, "redimnet2",
                         model_name=SPK_VARIANT[0], train_type=SPK_VARIANT[1],
                         dataset=SPK_VARIANT[2], pretrained=True, trust_repo=True,
                         skip_validation=True, verbose=False).to(dev).eval()

    @torch.no_grad()
    def lid_top2(wavs):
        inp = fe(wavs, sampling_rate=SR, padding=True, return_attention_mask=True,
                 return_tensors="pt")
        logits = lid(**{k: v.to(dev) for k, v in inp.items()}).logits
        top = logits.topk(2, dim=-1).indices.cpu().tolist()
        return [(id2label[a], id2label[b]) for a, b in top]

    @torch.no_grad()
    def embed(wav):
        return spk(torch.from_numpy(wav).unsqueeze(0).to(dev)).reshape(-1).cpu()

    for lang in args.langs:
        st = LangState(lang)
        gates_path = os.path.join(st.d, "gates.tsv")
        t0, n_gated = time.time(), 0
        while True:
            # each pass gates the videos' current next pairs; a pre-ASR failure moves
            # its video on to the next rank, gated by the following pass
            todo = sorted(pid for _v, pid, s in st.next_pairs() if s == "ungated")
            if not todo:
                break
            mos = sota_mos({pid: st.clips[pid]["prompt"] for pid in todo},
                           os.path.join(st.d, "_mos_tmp"))
            for b in range(0, len(todo), args.batch):
                batch = todo[b:b + args.batch]
                wavs = {}
                for pid in batch:
                    for kind in ("prompt", "target"):
                        wavs[(pid, kind)] = sf.read(st.clips[pid][kind], dtype="float32")[0]
                keys = list(wavs)
                tops = dict(zip(keys, lid_top2([wavs[k] for k in keys])))
                rows = []
                for pid in batch:
                    p, t = wavs[(pid, "prompt")], wavs[(pid, "target")]
                    cos = float(torch.nn.functional.cosine_similarity(embed(p), embed(t), dim=0))
                    lp, lt = tops[(pid, "prompt")], tops[(pid, "target")]
                    rows.append({"pair_id": pid, "lid_prompt": ",".join(lp),
                                 "lid_target": ",".join(lt),
                                 "lid_ok": str(int(lid_ok(lang, *lp) and lid_ok(lang, *lt))),
                                 "spk_cos": f"{cos:.4f}",
                                 "mos_prompt": (f"{mos[pid]:.4f}" if np.isfinite(mos[pid])
                                                else "nan")})
                append_tsv(gates_path, GATE_COLS, rows)
                st.gates.update((r["pair_id"], r) for r in rows)
            n_gated += len(todo)
        log(f"[gate] {lang}: gated {n_gated} pairs ({len(st.gates)} total) "
            f"in {time.time() - t0:.0f}s")


def pre_asr_ok(g):
    try:
        cos, mos = float(g["spk_cos"]), float(g["mos_prompt"])
    except (TypeError, ValueError):
        return False
    return g["lid_ok"] == "1" and cos >= SPK_MIN and MOS_MIN <= mos < MOS_MAX


# --- lazy, rank-ordered gating state ---------------------------------------------------
# finalize keeps, per video, the lowest-rank pair that passes every gate. Pairs are
# therefore gated in rank order and a video's next pair is only examined once all its
# lower-rank pairs have failed; likewise a clip is sent to the next ASR backend only while
# no backend has passed it. The selection is the same as gating everything (the lowest-
# rank passing pair), at a fraction of the GPU time; a passing clip's recorded CER is the
# best over the backends tried before it passed.
def gate_backends(lang):
    """ASR gate backends, cheapest first."""
    return ["whisper"] + (["qwen"] if lang in GATE_QWEN_LANGS else []) + ["omniasr"]


def read_asr_hyps(path):
    """{wav: hypothesis} from an asr_gate.<backend>.<n>.tsv (wav, failed, hypothesis);
    a request the server failed on the audio maps to None."""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3 or not parts[0]:
                continue
            out[parts[0]] = None if parts[1] == "1" else parts[2]
    return out


class LangState:
    """One language's candidates, clips, gate rows and ASR-gate CERs."""

    def __init__(self, lang):
        import glob
        self.lang, self.d = lang, lang_dir(lang)
        self.cands = {r["pair_id"]: r for r in read_tsv(os.path.join(self.d, "candidates.tsv"))}
        self.clips = clip_pairs(self.d)
        self.gates = {r["pair_id"]: r for r in read_tsv(os.path.join(self.d, "gates.tsv"))}
        self.by_video = {}
        for pid, c in self.cands.items():
            self.by_video.setdefault(c["video"], []).append(pid)
        for pids in self.by_video.values():
            pids.sort(key=lambda p: int(self.cands[p]["rank"]))
        wav2clip = {os.path.abspath(p): (pid, kind)
                    for pid, kp in self.clips.items() for kind, p in kp.items()}
        self.asr = {}            # (pid, kind) -> {backend: cer}
        for b in gate_backends(lang):
            for path in sorted(glob.glob(os.path.join(self.d, f"asr_gate.{b}.*.tsv"))):
                for wav, hyp in read_asr_hyps(path).items():
                    key = wav2clip.get(wav)
                    if key is None:
                        continue
                    ref = self.cands[key[0]][key[1] + "_text"]
                    self.asr.setdefault(key, {})[b] = (
                        1.0 if hyp is None else gate_cer(ref, hyp, lang))

    def clip_status(self, key):
        r = self.asr.get(key, {})
        if any(v <= CER_MAX for v in r.values()):
            return "pass"
        return "fail" if all(b in r for b in gate_backends(self.lang)) else "open"

    def pair_status(self, pid):
        if pid not in self.clips:
            return "absent"
        g = self.gates.get(pid)
        if g is None:
            return "ungated"
        if not pre_asr_ok(g):
            return "prefail"
        s = [self.clip_status((pid, k)) for k in ("prompt", "target")]
        if "fail" in s:
            return "asrfail"
        return "pass" if s == ["pass", "pass"] else "open"

    def next_pairs(self):
        """(video, pair_id, status) of each video's lowest-rank pair still in play."""
        for video, pids in self.by_video.items():
            for pid in pids:
                s = self.pair_status(pid)
                if s not in ("absent", "prefail", "asrfail"):
                    yield video, pid, s
                    break

    def best_cer(self, key):
        return min(self.asr.get(key, {}).values(), default=1.0)


# --- asr ------------------------------------------------------------------------------
def cmd_asr(args):
    """Transcribe the clips still open for --backend with the server at --url (forced to
    each language) into asr_gate.<backend>.<n>.tsv. Prints the number transcribed.
    A timeout or 400 is the audio's doing and counts as a failed transcription (CER 1);
    any other error aborts, leaving the rest open for the next run."""
    from concurrent.futures import ThreadPoolExecutor

    from openai import APITimeoutError, BadRequestError, OpenAI

    client = OpenAI(base_url=args.url, api_key="EMPTY", timeout=args.timeout, max_retries=0)
    b, total = args.backend, 0
    for lang in args.langs:
        if b not in gate_backends(lang):
            continue
        st = LangState(lang)
        todo = [(pid, kind) for _v, pid, s in st.next_pairs() if s == "open"
                for kind in ("prompt", "target")
                if st.clip_status((pid, kind)) == "open" and b not in st.asr.get((pid, kind), {})]
        if not todo:
            continue
        code = {"whisper": WHISPER_CODE.get(lang, lang), "qwen": QWEN_LANG_HINT.get(lang),
                "omniasr": OMNIASR_CODE[lang]}[b]

        def one(key):
            path = os.path.abspath(st.clips[key[0]][key[1]])
            for attempt in range(3):
                try:
                    with open(path, "rb") as f:
                        kw = {"model": args.model, "file": f}
                        if code:
                            kw["language"] = code
                        resp = client.audio.transcriptions.create(**kw)
                    text = (resp if isinstance(resp, str) else resp.text).strip()
                    if text.startswith("{"):
                        try:
                            text = json.loads(text).get("text", text)
                        except (ValueError, AttributeError):
                            pass
                    return path, " ".join(text.split())
                except (APITimeoutError, BadRequestError):
                    return path, None
                except Exception:  # noqa: BLE001 -- server trouble: retry, then abort
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))

        n = 1
        while os.path.exists(os.path.join(st.d, f"asr_gate.{b}.{n}.tsv")):
            n += 1
        out = os.path.join(st.d, f"asr_gate.{b}.{n}.tsv")
        with ThreadPoolExecutor(args.concurrency) as ex, open(out, "w", encoding="utf-8") as f:
            for path, text in ex.map(one, todo):
                f.write(f"{path}\t{int(text is None)}\t{text or ''}\n")
                f.flush()
                total += 1
        log(f"[asr] {lang}/{b}: {len(todo)} clips -> {out}")
    print(total)


# --- finalize -------------------------------------------------------------------------
def pick_per_lang(rows, n_bins, mos_min, mos_max, target_total, seed):
    """Round-robin MOS-stratified selection, one prompt per speaker, up to
    `target_total` prompts per language. Returns {lang: [(bin, row), ...]}.

    TTS error metrics (WER especially) are tail-driven — the mean is dominated by
    rare catastrophic generations — so per-language N matters for a stable
    estimate; we take as many prompts as the target/data allow. Round-robin across
    bins keeps the prompt quality distribution as even as the data supports while
    still filling the quota from the fuller (typically lower-MOS) bins once the
    sparse high-MOS bins are exhausted."""
    bin_w = (mos_max - mos_min) / n_bins
    rnd = random.Random(seed)
    by_lang = collections.defaultdict(list)
    for r in rows:
        if r["mos"] != r["mos"]:  # NaN
            continue
        by_lang[r["lang"]].append(r)

    chosen = {}
    for lang, cands in by_lang.items():
        rnd.shuffle(cands)
        bins = [[] for _ in range(n_bins)]
        for r in cands:
            b = int((r["mos"] - mos_min) / bin_w)
            if 0 <= b < n_bins:
                bins[b].append(r)

        used_speakers = set()
        sel = []
        ptr = [0] * n_bins
        active = True
        while len(sel) < target_total and active:
            active = False
            for bi in range(n_bins):
                if len(sel) >= target_total:
                    break
                # advance to the next unused-speaker candidate in this bin
                while ptr[bi] < len(bins[bi]):
                    r = bins[bi][ptr[bi]]
                    ptr[bi] += 1
                    if r["speaker"] in used_speakers:
                        continue
                    used_speakers.add(r["speaker"])
                    sel.append((bi, r))
                    active = True
                    break
        chosen[lang] = sel
        per_bin = collections.Counter(bi for bi, _ in sel)
        dist = " ".join(
            f"b{bi}({mos_min+bi*bin_w:.1f}-{mos_min+(bi+1)*bin_w:.1f})={per_bin.get(bi, 0)}"
            for bi in range(n_bins))
        print(f"  {lang}: {len(sel)}/{target_total} prompts  [{dist}]", file=sys.stderr)
    return chosen


def cmd_finalize(args):

    data_root = os.path.abspath(args.data_root)
    task_dir = os.path.join(data_root, TASK)

    def repo_rel(p):
        return os.path.relpath(p, REPO) if p.startswith(REPO + os.sep) else p

    selection = {}
    for lang in args.langs:
        st = LangState(lang)
        nxt = list(st.next_pairs())
        rows = []
        for video, pid, s in sorted(nxt):
            if s != "pass":
                continue
            c, g = st.cands[pid], st.gates[pid]
            rows.append({**c, "speaker": video, "mos": float(g["mos_prompt"]),
                         "mos_prompt": g["mos_prompt"], "spk_cos": g["spk_cos"],
                         "lid_prompt": g["lid_prompt"], "lid_target": g["lid_target"],
                         "cer_prompt": f"{st.best_cer((pid, 'prompt')):.4f}",
                         "cer_target": f"{st.best_cer((pid, 'target')):.4f}",
                         "paths": st.clips[pid]})
        gated = [p for p in st.gates if p in st.clips]
        n_lid = sum(st.gates[p]["lid_ok"] == "1" for p in gated)
        n_pre = sum(pre_asr_ok(st.gates[p]) for p in gated)
        n_open = sum(s in ("open", "ungated") for _v, _p, s in nxt)
        lid_pass = n_lid / len(gated) if gated else 0.0
        log(f"[finalize] {lang}: videos {len(st.by_video)} -> pairs {len(st.cands)} -> "
            f"extracted {len(st.clips)} -> gated {len(gated)} (LID ok {n_lid}, "
            f"{lid_pass:.0%}) -> pre-ASR {n_pre} -> ASR-passing videos {len(rows)}"
            + (f"; WARNING {n_open} videos not fully gated" if n_open else ""))
        chosen = pick_per_lang(rows, n_bins=N_BINS, mos_min=MOS_MIN, mos_max=MOS_MAX,
                               target_total=args.target_total, seed=args.seed)
        selection[lang] = [r for _bi, r in chosen.get(lang, [])]

    manifest_path = os.path.join(task_dir, "_selection", "manifest.tsv")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    manifest = [r for r in read_tsv(manifest_path) if r["lang"] not in selection]
    for lang, sel in selection.items():
        ldir = os.path.join(task_dir, lang)
        wav_dir, tgt_dir = os.path.join(ldir, "waveform"), os.path.join(ldir, "target_wav")
        for p in (wav_dir, tgt_dir):
            shutil.rmtree(p, ignore_errors=True)
            os.makedirs(p)
        with open(os.path.join(ldir, "text"), "w", encoding="utf-8") as ft, \
             open(os.path.join(ldir, "prompt_text"), "w", encoding="utf-8") as fp, \
             open(os.path.join(ldir, "prompt_wav.scp"), "w", encoding="utf-8") as fs, \
             open(os.path.join(ldir, "target_wav.scp"), "w", encoding="utf-8") as fg:
            for k, r in enumerate(sel, start=1):
                uid = f"uttid_{k}"
                pw = os.path.join(wav_dir, f"prompt_audio_{k}.wav")
                tw = os.path.join(tgt_dir, f"{uid}.wav")
                shutil.copyfile(r["paths"]["prompt"], pw)
                shutil.copyfile(r["paths"]["target"], tw)
                ft.write(f"{uid} {r['target_text']}\n")
                fp.write(f"{uid} {r['prompt_text']}\n")
                fs.write(f"{uid} {repo_rel(pw)}\n")
                fg.write(f"{uid} {repo_rel(tw)}\n")
                manifest.append({**r, "uid": uid})
        with open(os.path.join(ldir, "target_provenance.json"), "w", encoding="utf-8") as f:
            json.dump({"source_task": TASK, "lang": lang,
                       "reference": "real recording of the item's target text (same video as "
                                    "the prompt, non-overlapping segment >= 1 s away; "
                                    "speaker-verified ReDimNet2 cosine >= 0.60)",
                       "n_items": len(sel), "n_references": len(sel),
                       "n_videos": len({r["video"] for r in sel}), "excluded": {}},
                      f, indent=2)
            f.write("\n")
        log(f"[finalize] {lang}: wrote {len(sel)} items to {ldir}")
    manifest.sort(key=lambda r: (r["lang"], int(r["uid"].split("_")[1])))
    write_tsv(manifest_path, MANIFEST_COLS, manifest)
    log(f"[finalize] manifest: {len(manifest)} rows -> {manifest_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "extract", "gate", "asr", "finalize"])
    ap.add_argument("--langs", default=" ".join(YODAS3_LANGS),
                    help="space-separated languages (default: the 48 YODAS3_LANGS)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-total", type=int, default=1500)
    ap.add_argument("--video-factor", type=int, default=3,
                    help="select: read shards until eligible videos >= factor x target-total")
    ap.add_argument("--workers", type=int, default=8, help="extract: decode processes")
    ap.add_argument("--prefetch", type=int, default=3,
                    help="extract: audio tars downloaded concurrently ahead of decoding")
    ap.add_argument("--device", default="cuda", help="gate: torch device")
    ap.add_argument("--batch", type=int, default=4,
                    help="gate: pairs per MMS-LID batch (its conv front-end holds ~0.1 GB "
                         "per clip-second; the ASR servers share the GPU)")
    ap.add_argument("--backend", choices=["whisper", "qwen", "omniasr"],
                    help="asr: ASR gate backend")
    ap.add_argument("--url", help="asr: the backend's OpenAI-compatible base URL (.../v1)")
    ap.add_argument("--model", help="asr: served model name")
    ap.add_argument("--concurrency", type=int, default=64, help="asr: requests in flight")
    ap.add_argument("--timeout", type=float, default=120, help="asr: per-request seconds")
    ap.add_argument("--data-root", default="data", help="finalize: output data root")
    args = ap.parse_args(argv)
    args.langs = args.langs.split()
    bad = [l for l in args.langs if l not in MMS_LID_CODE]
    if bad:
        sys.exit(f"unknown YODAS3 language(s): {' '.join(bad)}")
    if args.cmd == "asr" and not (args.backend and args.url and args.model):
        sys.exit("asr needs --backend, --url and --model")
    work_root()
    {"select": cmd_select, "extract": cmd_extract, "gate": cmd_gate,
     "asr": cmd_asr, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
