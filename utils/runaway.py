"""Runaway generations: audio far longer than its text needs.

A runaway is a generation that does not stop when its text is done. On the
condition cross it is ZONOS2's dominant catastrophic failure: a fragment of the
sentence, then 20-40 s of non-speech the ASR hears as "嗯" -- sometimes until
the request's length cap. WER sees it only by its symptoms (an "early stop", a
filler transcript, or an `APITimeoutError` imputation when the ASR runs away on
the audio too), so it gets a label of its own, decided from the audio's length
against the text, never from the transcript.

Rule, per generation leaf (`RULE`):

    expected(item) = text_units(item) x median over the leaf of duration / text_units
    runaway        = duration >= RATIO x expected and duration >= MIN_S
                     or duration >= RATIO_LONG x expected and duration >= MIN_S_LONG
                     or the generation stopped at its length cap while its text
                        needed less than CAP_RUNAWAY of the cap
    truncated      = stopped at the length cap and not a runaway -- the text
                     genuinely needs more than the cap allows

Text units are letters, digits and CJK characters (`str.isalnum`), so the
leaf's own median speaking rate absorbs the language. Thresholds were set on
the condition cross (7,560 ZONOS2 + Kokoro items, 99th percentile 2.7x): at
>= 3.5x every item is a runaway on inspection (a fragment plus non-speech, or a
loop). In 2.5-3.5x the length separates the two cleanly: every item of >= 25 s
is a fragment plus non-speech (the ASR recovers 0-62% of the text), every item
under 17 s a complete or near-complete slow reading (e.g. Chinese with numbers
read out in English). Below 2.5x the rule abstains, which costs recall: at
2.0-2.5x and >= 25 s the cross holds 7 runaways but also correct readings of
number-heavy text (digits spoken as words make it legitimately ~2.3x long), and
length alone cannot tell them apart -- labelling a correct reading as a failure
is the worse error.

A harnessed leaf (`harness.json`: sentence units stitched into one item) is
judged unit by unit -- one runaway unit inside a five-minute speech is a
runaway, and its share of the item's length would hide it -- and the item
carries the runaway units' indices.

The report is written as `generation_report.json` into the generation leaf.
Leaves that hold no generation (no `gen_meta.json`, no `harness.json` -- e.g.
human ground-truth recordings) get no report.

Obvious runaways (`OBVIOUS_RULE`, `obvious()`) are a second, much stricter rule
that scripts/score/run_wer.py applies BEFORE it transcribes anything:

    expected(item) = text_units(item) x median over the set's HUMAN reference
                     recordings (data/<set>/<lang>: prompt_text + prompt_wav.scp)
                     of duration / text_units
    obvious        = duration >= OBVIOUS_MIN_S and duration >= OBVIOUS_RATIO x expected

Such a clip is scored as maximum error without being sent to the ASR. The
reference rate is the human one, not the leaf's own median, because the rule
has to hold on a leaf that is mostly runaways (qwen3-tts-0.6b Clean `te`: 248
of 388 clips at the 164 s length cap, so the leaf's median IS a runaway and
the rule above abstains on all of them). Measured 2026-12-04 on every scored
Clean / In-The-Wild leaf: 28,062 of 949,880 system clips are obvious runaways
and 0 of 125,775 human ground-truth recordings; of the flagged clips the ASR had
failed on 13.3% and scored 79.5% at WER >= 100%, 6.9% at 50-100%, and 54 clips
(0.2%) under 50% -- a complete sentence followed by minutes of non-speech that
the ASR ignored. The 60 s floor is what keeps humans out: the ratio alone
flags 208 short ground-truth clips. Why it exists: next to the ASR servers a
handful of these clips stalls every request in flight until the 60 s timeout
(German, 12 such clips: 60 s of transcription took 525 s).
"""
import functools
import json
import os
import statistics
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
RULE = "runaway-v1"
RATIO = 3.5
MIN_S = 10.0
RATIO_LONG = 2.5
MIN_S_LONG = 25.0
CAP_TOL_S = 0.5
CAP_RUNAWAY = 0.5
#: Codec samples per generated frame, by `gen_meta.json` model: `max_tokens`
#: frames -> seconds of audio. Sesame CSM-1B decodes Mimi frames (12.5 per
#: second at 24 kHz) and records its cap as `max_new_tokens`.
FRAME_SAMPLES = {"zonos2": 512, "zonos3": 2940, "sesame/csm-1b": 1920}
REPORT = "generation_report.json"
#: The `<UNSCOREABLE:...>` reason for an ASR failure on a runaway's audio.
RUNAWAY_REASON = "RunawayGeneration"


def text_units(text):
    return sum(ch.isalnum() for ch in text or "")


def _cap_s(meta, sr):
    """Seconds of audio at the request's length cap, or None if unknown."""
    if not meta or not sr:
        return None
    model = meta.get("model")
    max_tokens = meta.get("max_tokens") or meta.get("max_new_tokens")
    if model not in FRAME_SAMPLES or not max_tokens:
        return None
    return float(max_tokens) * FRAME_SAMPLES[model] / float(sr)


def _judge(entries, cap_s):
    """entries: [(uttid, k, text, duration_s, sr)] -> per-entry verdicts."""
    rates = [dur / text_units(t) for _, _, t, dur, _ in entries if text_units(t) > 0]
    rate = statistics.median(rates) if rates else None
    out = []
    for uid, k, text, dur, sr in entries:
        n = text_units(text)
        if rate is None or n == 0:
            continue
        exp = n * rate
        cap = cap_s(sr) if callable(cap_s) else cap_s
        hit_cap = cap is not None and dur >= cap - CAP_TOL_S
        runaway = ((dur >= RATIO * exp and dur >= MIN_S)
                   or (dur >= RATIO_LONG * exp and dur >= MIN_S_LONG)
                   or (hit_cap and exp < CAP_RUNAWAY * cap))
        out.append((uid, k, dur, exp, dur / exp, hit_cap, runaway, hit_cap and not runaway))
    return rate, out


def compute(decode_dir, refs):
    """Report for the generation behind `decode_dir`, or None if it holds none.

    `refs` maps uttid -> target text (the scorer's own references); a
    harnessed leaf uses its units' texts from `harness.json` instead.
    """
    gen = Path(decode_dir)
    harness = gen / "harness.json"
    gen_meta = gen / "gen_meta.json"
    entries = []
    if harness.is_file():
        h = json.loads(harness.read_text(encoding="utf-8"))
        meta = h.get("generator_meta") or {}
        for uid in refs:
            item = h.get("items", {}).get(uid)
            if not item:
                continue
            for u in item.get("units", []):
                entries.append((uid, u["k"], u["text"], float(u["duration_s"]), item.get("sr")))
    elif gen_meta.is_file():
        meta = json.loads(gen_meta.read_text(encoding="utf-8"))
        wav_dir = gen / "wavs"

        def info(uid):
            wav = wav_dir / f"{uid}.wav"
            return sf.info(str(wav)) if wav.is_file() else None
        # header reads in parallel: a leaf holds up to 13k wavs on a network filesystem,
        # where one read at a time takes hours when the filesystem is busy
        uids = list(refs)
        with ThreadPoolExecutor(16) as ex:
            infos = list(ex.map(info, uids))
        entries = [(uid, None, refs[uid], i.frames / i.samplerate, i.samplerate)
                   for uid, i in zip(uids, infos) if i is not None]
    else:
        return None
    rate, judged = _judge(entries, lambda sr: _cap_s(meta, sr))
    items = {}
    for uid, k, dur, exp, ratio, hit_cap, runaway, truncated in judged:
        rec = items.setdefault(uid, {"runaway": False, "truncated_at_cap": False,
                                     "duration_s": 0.0, "expected_s": 0.0, "max_ratio": 0.0})
        rec["duration_s"] = round(rec["duration_s"] + dur, 3)
        rec["expected_s"] = round(rec["expected_s"] + exp, 3)
        rec["max_ratio"] = round(max(rec["max_ratio"], ratio), 2)
        rec["runaway"] |= runaway
        rec["truncated_at_cap"] |= truncated
        if k is not None and (runaway or truncated):
            rec.setdefault("units", []).append(
                {"k": k, "duration_s": round(dur, 3), "ratio": round(ratio, 2),
                 "runaway": runaway, "truncated_at_cap": truncated})
    caps = sorted({c for c in (_cap_s(meta, e[4]) for e in entries) if c})
    return {
        "rule": RULE, "ratio": RATIO, "min_s": MIN_S, "ratio_long": RATIO_LONG,
        "min_s_long": MIN_S_LONG, "cap_runaway": CAP_RUNAWAY,
        "generation_leaf": os.path.relpath(gen, REPO),
        "unit": "harness sentence unit" if harness.is_file() else "item",
        "rate_s_per_text_unit": round(rate, 5) if rate else None,
        "cap_s": round(caps[0], 3) if caps else None,
        "n_items": len(items),
        "n_runaway": sum(r["runaway"] for r in items.values()),
        "n_truncated_at_cap": sum(r["truncated_at_cap"] for r in items.values()),
        "items": items,
    }


def write_report(decode_dir, refs):
    """Compute and write the report into the generation leaf; return it (or None)."""
    rep = compute(decode_dir, refs)
    if rep is not None:
        path = Path(decode_dir) / REPORT
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    return rep


# --- Obvious runaways: decided from length alone, before any ASR runs ------------
OBVIOUS_RULE = "obvious-runaway-v1"
OBVIOUS_MIN_S = 60.0
OBVIOUS_RATIO = 4.0
#: Fewest human reference clips a rate may be taken from; below it the rule abstains.
OBVIOUS_MIN_REF = 20


def script_of(texts):
    """Dominant Unicode script ('LATIN', 'CJK', 'DEVANAGARI', ...) of the letters
    in `texts` (a string or an iterable of strings), or None if they hold none."""
    counts = {}
    for text in ([texts] if isinstance(texts, str) else texts):
        for ch in text or "":
            if ch.isalpha():
                name = unicodedata.name(ch, "")
                if name:
                    script = name.split(" ", 1)[0]
                    counts[script] = counts.get(script, 0) + 1
    return max(counts, key=counts.get) if counts else None


def _durations(paths):
    def one(p):
        try:
            info = sf.info(str(p))
            return info.frames / info.samplerate
        except Exception:  # noqa: BLE001 -- an unreadable file has no length
            return None
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(one, paths))


def default_data_dir(decode_dir):
    """data/<set>/<lang> for a results/.../<set>/<lang> leaf (by path convention)."""
    gen = Path(decode_dir)
    return REPO / "data" / gen.parent.name / gen.name


@functools.lru_cache(maxsize=None)
def human_rate(data_dir):
    """(seconds per text unit, n clips, script) of the human reference recordings
    in `data_dir` (prompt_text + prompt_wav.scp), or (None, n, script) when it
    holds fewer than OBVIOUS_MIN_REF usable clips."""
    d = Path(data_dir)
    texts, wavs = {}, {}
    for name, into in (("prompt_text", texts), ("prompt_wav.scp", wavs)):
        path = d / name
        if not path.is_file():
            return None, 0, None
        with open(path, encoding="utf-8") as f:
            for line in f:
                uid, _, rest = line.rstrip("\n").partition(" ")
                if uid and rest.strip():
                    into[uid] = rest.strip()
    uids = [u for u in texts if u in wavs and text_units(texts[u]) > 0]
    paths = []
    for u in uids:
        p = Path(wavs[u])
        if not p.is_absolute():
            p = REPO / p if (REPO / p).is_file() else d / p
        paths.append(p)
    rates = [dur / text_units(texts[u]) for u, dur in zip(uids, _durations(paths)) if dur]
    script = script_of(texts[u] for u in uids)
    if len(rates) < OBVIOUS_MIN_REF:
        return None, len(rates), script
    return statistics.median(rates), len(rates), script


def obvious(decode_dir, refs, data_dir=None):
    """Obvious runaways of the generation leaf `decode_dir`, from length alone.

    `refs` maps uttid -> target text. Returns a report whose `items` holds the
    obvious runaways only ({uttid: duration_s, expected_s, ratio}); `abstained`
    names why the rule did not judge the leaf (then `items` is empty): it is not
    a plain generation leaf, the set has too few human reference recordings, or
    they are in another script than the target text (a cross-lingual set, where
    seconds per character do not transfer).
    """
    gen = Path(decode_dir)
    rep = {"rule": OBVIOUS_RULE, "min_s": OBVIOUS_MIN_S, "ratio": OBVIOUS_RATIO,
           "reference_s_per_text_unit": None, "n_reference": 0, "abstained": None,
           "items": {}}
    if not (gen / "gen_meta.json").is_file() or (gen / "harness.json").is_file():
        rep["abstained"] = "not a plain generation leaf"
        return rep
    data = Path(data_dir) if data_dir else default_data_dir(gen)
    rate, n_ref, script = human_rate(str(data))
    rep["n_reference"] = n_ref
    if rate is None:
        rep["abstained"] = (f"{n_ref} human reference clips in {data} "
                            f"(needs {OBVIOUS_MIN_REF})")
        return rep
    target_script = script_of(refs.values())
    if target_script != script:
        rep["abstained"] = (f"reference recordings are {script}, target text is "
                            f"{target_script}")
        return rep
    rep["reference_s_per_text_unit"] = round(rate, 5)
    uids = [u for u in refs if text_units(refs[u]) > 0]
    paths = [gen / "wavs" / f"{u}.wav" for u in uids]
    for uid, dur in zip(uids, _durations(paths)):
        if dur is None or dur < OBVIOUS_MIN_S:
            continue
        exp = text_units(refs[uid]) * rate
        if dur >= OBVIOUS_RATIO * exp:
            rep["items"][uid] = {"duration_s": round(dur, 3), "expected_s": round(exp, 3),
                                 "ratio": round(dur / exp, 2)}
    return rep


def refs_from_manifest(path):
    """{uttid: text} from a `wav|text` manifest (the scorers' wav_res_ref_text)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            wav, sep, text = line.rstrip("\n").partition("|")
            if sep:
                out[os.path.basename(wav)[:-4]] = text
    return out
