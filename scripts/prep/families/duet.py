"""Item-bank family `duet`: two-speaker dialogue, the multi-speaker TTS the Zonos3 final run trains on.

A Zonos3 multi-speaker draw carries one reference per speaker (`<speaker:k>` + audio) and voices either every turn
in one request with inline `[speaker:k]` labels, or (80% of such draws) one exchange per turn, earlier turns as
history. Here, `N_DIALOGUES` real two-party dialogues, each read in both forms with the same two voices:

  * `turns`: `gen.mode` "turns", one request per turn (`gen.turns`), each turn's audio the next turn's history;
  * `labels`: one request, `gen.text` = "[speaker:1]turn 1 [speaker:2]turn 2 ...".

Scripts: contiguous windows of `TURNS` turns (consecutive lines of one party merged into one turn) and
`DIALOGUE_S` seconds (at `LENGTHSWEEP_CHAR_RATE["en"]`) of Taskmaster self-dialogs (`SOURCES`: TM-1 and TM-3, a
crowd worker writing both parties of a task-oriented conversation; CC BY 4.0, Google), at most one window per
conversation (the longest from a seeded start), `PER_SOURCE` per source. The ASR and the attribution are not meant to
be the hard part, so every turn of a window holds `TURN_WORDS` words of plain letters and sentence punctuation (no
digit, symbol, acronym, ellipsis, filler or contraction written without its apostrophe), at most `MAX_NAMES`
capitalized word past a sentence start, and only words seen at least `COMMON_COUNT` times in the corpus_10pct English
table (which drops the self-dialogs' typos and rare names). Sentence starts and a lone "i" are capitalized
(`clean_turn`).

Voices: VCTK 0.92 (CC BY 4.0) speakers, two different ones per dialogue, each speaker in one dialogue only, paired
cross-gender (`PAIRS["cross"]`) and same-gender (`PAIRS["ff"]`, `PAIRS["mm"]`). A speaker's reference is its first
newspaper sentences (text ids past `SHARED_TEXT_IDS`, the paragraphs every speaker reads), each cut to its speech
(`trim_silence`: VCTK's "silence trimmed" files keep up to ~1 s of room noise at either end), joined with `REF_GAP_S`
of silence up to `REF_S` seconds; its next `HELDOUT_N` sentences are held out for the grader's calibration (real
dialogues of the same pair). The pairs, the reference and held-out sentence ids, and each pair's reference
similarity (MECT-B2 cosine) are frozen in `VOICES`, written once by `python -m scripts.prep.families.duet
--select-voices` (`select_voices`); a same-gender pair must sit at or under `SAME_MAX_COS`, so its voices are
clearly distinct. The builder renders the references into `VOICE_CACHE` from the VCTK audio (`VCTK_ROOT`).

scripts/score/score_duet.py grades every item `ok` = every turn long enough to embed sounds like its scripted
speaker's reference rather than the other one's, and the clip is intact.
"""
import json
import math
import os
import random
import re

from scripts.prep.suite_family_items import LENGTHSWEEP_CHAR_RATE
from utils.freq import prepare_tokens_fast

N_DIALOGUES = 36
FORMS = ("turns", "labels")
SOURCES = {"tm1_self": "vendor/taskmaster2/TM-1-2019/self-dialogs.json",
           "tm3": "vendor/taskmaster2/TM-3-2020/data"}
PER_SOURCE = {"tm1_self": 18, "tm3": 18}
SOURCE_LICENSE = "Taskmaster TM-1 / TM-3 (CC BY 4.0, Google LLC); VCTK 0.92 voices (CC BY 4.0, CSTR Edinburgh)"
TURNS = (6, 10)
TURN_WORDS = (5, 40)
DIALOGUE_S = (30.0, 60.0)
MAX_NAMES = 1
COMMON_COUNT = 500
PAIRS = {"cross": 18, "ff": 9, "mm": 9}
#: Same-gender pairs at or under this reference cosine (MECT-B2): about the median same-gender pair over all VCTK
#: speakers (FF 0.192, MM 0.162; cross-gender 0.116), so a same-gender pair is at least as distinct as a typical one.
SAME_MAX_COS = 0.2
VCTK_ROOT = os.environ.get("VCTK_ROOT", "")
SHARED_TEXT_IDS = 24
REF_S = (8.0, 12.0)
REF_GAP_S = 0.3
#: Speech trim of a VCTK recording (`trim_silence`): runs of `TRIM_RUN` `TRIM_FRAME_S` frames louder than the
#: `TRIM_FLOOR_Q` percentile frame (the room noise, ~30 dB under VCTK's speech peaks and not stationary) by
#: `TRIM_FLOOR_DB` and within `TRIM_DB` of the loudest, padded by `TRIM_PAD_S`.
TRIM_FRAME_S = 0.02
TRIM_RUN = 3
TRIM_FLOOR_Q = 5.0
TRIM_FLOOR_DB = 15.0
TRIM_DB = 35.0
TRIM_PAD_S = 0.08
HELDOUT_N = 40
VOICES = "assets/duet/voices.json"
VOICE_CACHE = "data/.cache/duet"
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

FAMILY_N = {"duet": N_DIALOGUES * len(FORMS)}

_PLAIN = re.compile(r"^[A-Za-z][A-Za-z ,.?!'\-]*[.?!]$")
_BAD = re.compile(r"--|\.\.|\s[-']|[-']\s|[-']$|,[^\s]|[.?!][^\s.?!]")
_FILLER = re.compile(r"\b(?:um+|uh+|hmm+|mm+|uh-huh|erm|ah|eh|huh)\b", re.I)
_BARE_CONTRACTION = re.compile(r"\b(?:dont|cant|wont|didnt|doesnt|isnt|wasnt|arent|werent|couldnt|wouldnt|shouldnt|"
                                r"havent|hasnt|im|ive|youre|theyre|thats|whats|theres|youll|youve|weve)\b", re.I)
_I_FORMS = {"I", "I'm", "I'll", "I'd", "I've", "OK", "Okay"}
_SENT_START = re.compile(r"(^|[.?!]\s+)([a-z])")


def text_units(s):
    return sum(c.isalnum() for c in s)


def clean_turn(text):
    """`text` with whitespace collapsed, every sentence start capitalized and a lone `i` (also in i'm, i'll, ...)
    upper-cased."""
    t = " ".join(text.split())
    t = re.sub(r"\bi\b", "I", t)
    return _SENT_START.sub(lambda m: m.group(1) + m.group(2).upper(), t)


def names_in(text):
    """The capitalized words of `text` past a sentence start, `_I_FORMS` aside."""
    out, start = [], True
    for w in text.split():
        core = w.strip(",.?!")
        if core and core[0].isupper() and not start and core not in _I_FORMS:
            out.append(core)
        start = w[-1] in ".?!"
    return out


def turn_ok(text, common):
    """Whether a (cleaned) turn may enter a script: `TURN_WORDS` words of letters and sentence punctuation, no
    ellipsis, dash, filler or acronym, at most `MAX_NAMES` name, every token `common`."""
    words = text.split()
    if not TURN_WORDS[0] <= len(words) <= TURN_WORDS[1]:
        return False
    if not _PLAIN.match(text) or _BAD.search(text) or _FILLER.search(text) or _BARE_CONTRACTION.search(text):
        return False
    if any(len(c) > 1 and c.isupper() and c != "OK" for c in (w.strip(",.?!") for w in words)):
        return False
    if len(names_in(text)) > MAX_NAMES:
        return False
    return all(common(t) for t in prepare_tokens_fast(text, "en"))


def merged_turns(utterances):
    """`[(party, text)]`: the conversation's utterances, consecutive lines of one party joined, each cleaned."""
    turns = []
    for u in utterances:
        party, text = u["speaker"].upper(), " ".join(u["text"].split())
        if not text:
            continue
        if turns and turns[-1][0] == party:
            turns[-1] = (party, turns[-1][1] + " " + text)
        else:
            turns.append((party, text))
    return [(p, clean_turn(t)) for p, t in turns]


def dialogue_windows(turns, ok):
    """Every `(start, end)` run of `turns` of `TURNS` turns, each `ok`, lasting `DIALOGUE_S` seconds."""
    rate = LENGTHSWEEP_CHAR_RATE["en"]
    good = [ok(t) for _, t in turns]
    out = []
    for st in range(len(turns)):
        units = 0
        for j in range(st, min(st + TURNS[1], len(turns))):
            if not good[j]:
                break
            units += text_units(turns[j][1])
            if j - st + 1 >= TURNS[0] and DIALOGUE_S[0] <= units / rate <= DIALOGUE_S[1]:
                out.append((st, j + 1))
    return out


def pick_dialogues(convs, ok, seed):
    """`PER_SOURCE` scripts per source of `convs` (`{source: [{conversation_id, utterances}]}`): conversations in a
    seeded order, each with a window contributing its longest window from a seeded window start."""
    rng = random.Random(seed)
    picked = []
    for source in sorted(convs):
        order = sorted(convs[source], key=lambda c: c["conversation_id"])
        rng.shuffle(order)
        got = 0
        for c in order:
            if got == PER_SOURCE[source]:
                break
            turns = merged_turns(c["utterances"])
            wins = dialogue_windows(turns, ok)
            if not wins:
                continue
            st = rng.choice(sorted({s for s, _ in wins}))
            en = max(e for s, e in wins if s == st)
            picked.append({"source": source, "conversation_id": c["conversation_id"], "turn_span": [st, en],
                           "turns": [t for _, t in turns[st:en]]})
            got += 1
        if got < PER_SOURCE[source]:
            raise ValueError(f"duet: {got} scripts in {source}, need {PER_SOURCE[source]}")
    return picked


def make_items(dialogues, pairs, voices, seed):
    """Both forms of every script in `dialogues` (`pick_dialogues`), the scripts in a seeded order, each with the
    next of the seeded `pairs` (`VOICES` pairs: `{speakers, gender_class, genders, ref_cos}`) as its two voices in a
    seeded order. `voices`: `{speaker: (abs reference wav, reference transcript)}`."""
    if len(pairs) < len(dialogues):
        raise ValueError(f"duet: {len(pairs)} voice pairs for {len(dialogues)} scripts")
    rng = random.Random(seed)
    dialogues, pairs = list(dialogues), list(pairs)
    rng.shuffle(dialogues)
    rng.shuffle(pairs)
    rate = LENGTHSWEEP_CHAR_RATE["en"]
    items = []
    for k, (d, p) in enumerate(zip(dialogues, pairs), start=1):
        order = [0, 1] if rng.random() < 0.5 else [1, 0]
        spk = [p["speakers"][i] for i in order]
        genders = "".join(p["genders"][i] for i in order)
        turns = d["turns"]
        turn_speakers = [1 + i % 2 for i in range(len(turns))]
        text = " ".join(turns)
        common = {"text": text, "dialogue_id": f"d{k:02d}", "n_turns": len(turns), "turn_texts": turns,
                  "turn_speakers": turn_speakers, "gender_class": "cross" if p["gender_class"] == "cross" else "same",
                  "pair_genders": genders, "voice_speakers": spk, "ref_similarity": p["ref_cos"],
                  "voice_wavs": [voices[s][0] for s in spk], "voice_texts": [voices[s][1] for s in spk],
                  "n_words": len(text.split()), "expected_s": round(text_units(text) / rate, 2),
                  "source_corpus": d["source"], "conversation_id": d["conversation_id"],
                  "turn_span": d["turn_span"]}
        for form in FORMS:
            if form == "turns":
                gen = {"mode": "turns", "turns": [{"speaker": s, "text": t} for s, t in zip(turn_speakers, turns)]}
            else:
                gen = {"mode": "speak", "text": " ".join(f"[speaker:{s}]{t}" for s, t in zip(turn_speakers, turns))}
            items.append({"uttid": f"uttid_{len(items) + 1}", "form": form, **common, "gen": gen})
    return items


# ---------------------------------------------------------------------------------------------------------- VCTK

def vctk_speakers(root=VCTK_ROOT):
    """`{speaker: {gender, age, accent}}` of the VCTK speakers with transcripts."""
    out = {}
    with open(os.path.join(root, "speaker-info.txt"), encoding="utf-8") as f:
        next(f)
        for line in f:
            c = line.split()
            if len(c) >= 4 and os.path.isdir(os.path.join(root, "txt", c[0])):
                out[c[0]] = {"gender": c[2], "age": c[1], "accent": c[3]}
    return out


def vctk_sentences(speaker, root=VCTK_ROOT):
    """`[(utt, text)]` of `speaker`'s own sentences (text id past `SHARED_TEXT_IDS`) with a mic1 recording and no
    digit, in id order."""
    out = []
    tdir = os.path.join(root, "txt", speaker)
    for name in sorted(os.listdir(tdir)):
        utt = name[:-4]
        if int(utt.split("_")[1]) <= SHARED_TEXT_IDS:
            continue
        if not os.path.isfile(vctk_flac(utt, root)):
            continue
        with open(os.path.join(tdir, name), encoding="utf-8", errors="replace") as f:
            text = " ".join(f.read().split())
        if text and not re.search(r"\d", text):
            out.append((utt, text))
    return out


def vctk_flac(utt, root=VCTK_ROOT):
    return os.path.join(root, "wav48_silence_trimmed", utt.split("_")[0], f"{utt}_mic1.flac")


def read_mono(path, sr=None):
    """`(float32 mono audio, sr)`, resampled to `sr` when given."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.mean(axis=1))
    if sr and fs != sr:
        g = math.gcd(sr, fs)
        x = resample_poly(x, sr // g, fs // g).astype(np.float32)
        fs = sr
    return x, fs


def trim_silence(x, sr):
    """`x` cut to its speech: from `TRIM_PAD_S` before the first to `TRIM_PAD_S` after the last run of `TRIM_RUN`
    `TRIM_FRAME_S` frames at least `TRIM_FLOOR_DB` over the noise floor (the `TRIM_FLOOR_Q` percentile frame) and
    within `TRIM_DB` of the loudest one; `x` itself without such a run."""
    import numpy as np
    hop = int(round(TRIM_FRAME_S * sr))
    n = len(x) // hop
    if n < TRIM_RUN:
        return x
    db = 10 * np.log10(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    loud = db >= max(np.percentile(db, TRIM_FLOOR_Q) + TRIM_FLOOR_DB, db.max() - TRIM_DB)
    runs = np.flatnonzero(np.convolve(loud.astype(int), np.ones(TRIM_RUN, dtype=int), "valid") == TRIM_RUN)
    if runs.size == 0:
        return x
    pad = int(round(TRIM_PAD_S * sr))
    return x[max(0, runs[0] * hop - pad):min(len(x), (runs[-1] + TRIM_RUN) * hop + pad)]


def utt_audio(utt, root=VCTK_ROOT, sr=None):
    """`(audio, sr)`: the mic1 recording of `utt`, mono, cut to its speech (`trim_silence`)."""
    x, fs = read_mono(vctk_flac(utt, root), sr)
    return trim_silence(x, fs), fs


def joined_audio(utts, gap_s, root=VCTK_ROOT, sr=None):
    """`(audio, sr)`: the speech of `utts` (`utt_audio`) joined with `gap_s` of silence."""
    import numpy as np
    parts, fs = [], None
    for u in utts:
        x, fs = utt_audio(u, root, sr)
        if parts:
            parts.append(np.zeros(int(round(gap_s * fs)), dtype=np.float32))
        parts.append(x)
    return np.concatenate(parts), fs


def plan_reference(sentences, durations):
    """`(reference utts, held-out utts)`: sentences taken in order while the joined reference stays within
    `REF_S[1]` until it reaches `REF_S[0]` (one that would overshoot is skipped and kept for neither), then the next
    `HELDOUT_N`; None when the reference cannot reach `REF_S[0]`."""
    ref, total, i = [], 0.0, 0
    while i < len(sentences) and total < REF_S[0]:
        u = sentences[i][0]
        add = durations[u] + (REF_GAP_S if ref else 0.0)
        if total + add <= REF_S[1]:
            ref.append(u)
            total += add
        i += 1
    if total < REF_S[0]:
        return None
    return ref, [u for u, _ in sentences[i:i + HELDOUT_N]]


def match_pairs(cos, speakers, genders, seed):
    """Disjoint voice pairs, `PAIRS[c]` per class: same-gender pairs drawn in a seeded order among pairs at or under
    `SAME_MAX_COS`, then cross-gender pairs from the speakers left. `cos[(a, b)]` is symmetric."""
    rng = random.Random(seed)
    used, out = set(), []

    def draw(cls, cands):
        rng.shuffle(cands)
        got = 0
        for a, b in cands:
            if got == PAIRS[cls]:
                break
            if a in used or b in used:
                continue
            used.update((a, b))
            out.append({"speakers": [a, b], "gender_class": cls, "genders": genders[a] + genders[b],
                        "ref_cos": round(cos[(a, b)], 4)})
            got += 1
        if got < PAIRS[cls]:
            raise ValueError(f"duet: {got} {cls} voice pairs, need {PAIRS[cls]}")

    for cls, g in (("ff", "F"), ("mm", "M")):
        same = [s for s in speakers if genders[s] == g]
        draw(cls, [(a, b) for i, a in enumerate(same) for b in same[i + 1:] if cos[(a, b)] <= SAME_MAX_COS])
    fem = [s for s in speakers if genders[s] == "F"]
    mal = [s for s in speakers if genders[s] == "M"]
    draw("cross", [(a, b) for a in fem for b in mal])
    return out


def select_voices(embed, seed=20261214, root=VCTK_ROOT):
    """The `VOICES` record: per speaker its reference and held-out sentences, the reference cosine of every pair
    (MECT `embed`, 16 kHz) summarized, and the `match_pairs` pairs."""
    import numpy as np
    import torch
    info = vctk_speakers(root)
    speakers, plan, emb = [], {}, {}
    for s in sorted(info):
        if info[s]["gender"] not in ("F", "M"):
            continue
        sents = vctk_sentences(s, root)
        dur = {u: len(x) / fs for u, _ in sents[:HELDOUT_N + 12] for x, fs in [utt_audio(u, root, 16000)]}
        p = plan_reference(sents[:HELDOUT_N + 12], dur)
        if p is None:
            continue
        x, _ = joined_audio(p[0], REF_GAP_S, root, sr=16000)
        e = embed(torch.from_numpy(x).unsqueeze(0)).flatten().double()
        emb[s] = (e / e.norm()).numpy()
        speakers.append(s)
        text = dict(sents)
        plan[s] = {**info[s], "ref_utts": p[0], "ref_text": " ".join(text[u] for u in p[0]),
                   "ref_s": round(sum(dur[u] for u in p[0]) + REF_GAP_S * (len(p[0]) - 1), 3),
                   "heldout_utts": p[1]}
    cos = {(a, b): float(emb[a] @ emb[b]) for a in speakers for b in speakers if a != b}
    genders = {s: plan[s]["gender"] for s in speakers}
    pairs = match_pairs(cos, speakers, genders, seed)

    def summary(sel):
        v = np.array([cos[(a, b)] for i, a in enumerate(speakers) for b in speakers[i + 1:] if sel(a, b)])
        return {"n": int(v.size), "median": round(float(np.median(v)), 4), "p90": round(float(np.quantile(v, 0.9)), 4),
                "max": round(float(v.max()), 4)}
    return {"vctk_root": root, "embedder": "mect_b2_vb2", "seed": seed, "same_max_cos": SAME_MAX_COS,
            "ref_s": list(REF_S), "ref_gap_s": REF_GAP_S,
            "all_pairs_cos": {"ff": summary(lambda a, b: genders[a] == genders[b] == "F"),
                              "mm": summary(lambda a, b: genders[a] == genders[b] == "M"),
                              "cross": summary(lambda a, b: genders[a] != genders[b])},
            "speakers": plan, "pairs": pairs}


def render_voices(voices, root=VCTK_ROOT, out_dir=None):
    """`{speaker: (abs wav, transcript)}`: every paired speaker's reference written under `out_dir` (default
    `VOICE_CACHE`) as 16 kHz PCM16, the rate of every voice prompt under data/."""
    import soundfile as sf
    out_dir = out_dir or os.path.join(_REPO, VOICE_CACHE)
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for p in voices["pairs"]:
        for s in p["speakers"]:
            sp = voices["speakers"][s]
            x, fs = joined_audio(sp["ref_utts"], REF_GAP_S, root, sr=16000)
            path = os.path.join(out_dir, f"{s}_ref.wav")
            sf.write(path + ".tmp.wav", x, fs, subtype="PCM_16")
            os.replace(path + ".tmp.wav", path)
            out[s] = (path, sp["ref_text"])
    return out


def load_sources():
    """`{source: [conversation]}` of `SOURCES` (a file or a directory of JSON files)."""
    out = {}
    for source, rel_path in SOURCES.items():
        path = os.path.join(_REPO, rel_path)
        files = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.endswith(".json")] \
            if os.path.isdir(path) else [path]
        convs = []
        for f in files:
            with open(f, encoding="utf-8") as fh:
                convs += json.load(fh)
        out[source] = convs
    return out


def load_voices():
    with open(os.path.join(_REPO, VOICES), encoding="utf-8") as f:
        return json.load(f)


def items_duet(freq_table, seed):
    """The family's items: `pick_dialogues` of `SOURCES` with words judged common by `freq_table`, the `VOICES`
    pairs rendered into `VOICE_CACHE`."""
    voices = load_voices()
    root = os.environ.get("VCTK_ROOT") or voices["vctk_root"]
    if not os.path.isdir(root):
        raise SystemExit(f"[build] duet: no VCTK corpus at {root} (set VCTK_ROOT)")

    def common(tok):
        return freq_table.lookup("en", tok)[2] >= COMMON_COUNT

    dialogues = pick_dialogues(load_sources(), lambda t: turn_ok(t, common), seed)
    return make_items(dialogues, voices["pairs"], render_voices(voices, root), seed)


def main():
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Freeze the duet voice pairs into " + VOICES + " (MECT on CPU).")
    ap.add_argument("--select-voices", action="store_true", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    sys.path.insert(0, _REPO)
    from utils import mect_embedder
    from utils.atomic import write_text_atomic
    rec = select_voices(mect_embedder.load(mect_embedder.PRIMARY, device=args.device))
    os.makedirs(os.path.dirname(os.path.join(_REPO, VOICES)), exist_ok=True)
    write_text_atomic(os.path.join(_REPO, VOICES), json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: rec[k] for k in ("all_pairs_cos",)}, indent=1))
    print(f"[duet] {len(rec['speakers'])} speakers, {len(rec['pairs'])} pairs -> {VOICES}")


if __name__ == "__main__":
    main()
