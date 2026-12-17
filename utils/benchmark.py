"""ZTTS3-Eval benchmark definition: language baskets, scorer pins, version stamps,
score-file footer readers, resume gates and the results/ leaf layout.

Stdlib only, so shell gates and light consumers (explorer/serve.py) can import it.

    python3 -m utils.benchmark version
    python3 -m utils.benchmark langs <task>
    python3 -m utils.benchmark problems <leaf_dir> <lang>     # exit 1 if stale
    python3 -m utils.benchmark mode <system>                  # system | codec
    python3 -m utils.benchmark stale <mode> <data_dir> <leaf_dir> <lang>
        # the score kinds (wer spk xutt mos) a leaf still needs; mode is
        # system | codec | gt_clean | gt_itw | gt_heldout

A score file is "current" when it carries the footer stamps written by the scorers
(average_wer.py, eval_speaker_similarity.py, score_sota_mos.py). build_results.py
refuses any input whose stamp does not match.
"""
import os
import random
import re
import sys

BENCHMARK_VERSION = "1"

CLEAN_LANGS = ("ar", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "et", "fa",
               "fi", "fil", "fr", "he", "hi", "hr", "hu", "id", "it", "ja", "ko", "lt",
               "lv", "mk", "mr", "ms", "nb", "nl", "pl", "pt", "ro", "ru", "sk", "sl",
               "sr", "sv", "sw", "ta", "te", "th", "tr", "uk", "ur", "vi", "yue", "zh")
ITW_LANGS = ("am", "ar", "bg", "bn", "cs", "da", "de", "el", "en", "es", "fa", "fi",
             "fil", "fr", "gu", "he", "hi", "hu", "id", "it", "ja", "kn", "ko", "lt",
             "lv", "ml", "mr", "ms", "nb", "ne", "nl", "pa", "pl", "pt", "ro", "ru",
             "si", "sk", "sv", "sw", "ta", "te", "th", "tr", "uk", "uz", "vi", "zh")
# The Clean panels (data/clean_mini, data/clean_delta) were selected on the 35 Clean
# languages the ZTTS2 systems they were fitted on cover.
CLEAN_PANEL_LANGS = ("ar", "bg", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi",
                     "fil", "fr", "he", "hi", "hr", "hu", "id", "it", "ja", "ko", "ms",
                     "nb", "nl", "pl", "pt", "ro", "ru", "sk", "sv", "th", "tr", "uk",
                     "vi", "zh")

SOURCE_TASK = {
    "clean": "clean",
    "clean_mini": "clean",
    "clean_delta": "clean",
    "in-the-wild": "in-the-wild",
    "in-the-wild_mini": "in-the-wild",
    "in-the-wild_delta": "in-the-wild",
}
FULL_TASKS = ("clean", "in-the-wild")


def langs_for(task):
    """The frozen language basket of a task (full set or one of its panels); KeyError
    for a task that is not a core set (a family set such as `entity_clean`)."""
    src = SOURCE_TASK[task]
    if src == "in-the-wild":
        return ITW_LANGS
    return CLEAN_LANGS if task == src else CLEAN_PANEL_LANGS


def is_panel_alias(system_dir, task):
    """True if results/<system>/<panel task> is a symlink to the system's own full-set
    dir. Such an alias only lets the explorer drawer browse a backfilled panel row
    (the server filters the leaf to the panel's items). It is not a panel run, so
    scoring and the results builders skip it."""
    src = SOURCE_TASK.get(task)
    path = os.path.join(system_dir, task)
    return (src is not None and task != src and os.path.islink(path)
            and os.path.realpath(path) == os.path.realpath(os.path.join(system_dir, src)))


# --- ASR routing -----------------------------------------------------------------
# omniASR first, then Qwen3-ASR, then fluid-speech-pro (English), then Whisper large-v3
# for every other language. A caller's qwen_langs override (run_wer.py QWEN_LANGS) wins
# over the English route, so the second-recogniser and scorer-swap controls still work.
QWEN_LANGS = frozenset({"zh", "ko", "th", "vi", "hi", "fa", "yue"})

# English is scored with FluidVoice-Labs/fluid-speech-pro (Parakeet-TDT 0.6B v3 fine-tune,
# scripts/score/serve_fluid.py). Against Whisper large-v3 on the same references it read
# the English GT 4.30 -> 2.95 (Clean) and 9.17 -> 8.21 (In-The-Wild) WER, dropped Whisper's
# hallucinated short outputs ("Thank you." for a spoken sentence), and kept the order of
# the seven systems compared (docs/asr_whisper_vs_qwen.md, "2026-11-17: English").
FLUID_LANGS = frozenset({"en"})
FLUID_MODEL = "FluidVoice-Labs/fluid-speech-pro"

# Languages scored with Meta Omnilingual ASR, and the data rules that go with it.
#
# Whisper large-v3 reads these languages poorly (GT floor 20-78 WER_CLIP on FLEURS-R);
# omniASR-LLM-7B reads them 1.8-3.6x better on held-out clips. But omniASR was TRAINED on
# FLEURS train: on our GT clips its macro WER_CLIP was 5.7-9.3 points lower on
# FLEURS-train clips than on unseen ones (the routed scorers show no such gap),
# and on TTS output it read train-split target sentences 1.9 points more favourably
# than test-split ones (35/35 languages, larger for better systems; see
# docs/asr_whisper_vs_qwen.md). So a language is scored with omniASR only if its Clean
# data is built from FLEURS-R splits omniASR never trained on (OMNIASR_SPLITS): every
# prompt clip and every target sentence is held out.
#
# One table for both sides of that rule: scripts/prep/prepare_fleurs_r.py builds these
# languages from OMNIASR_SPLITS only, scripts/score/run_wer.py routes them to the omniASR
# server, scripts/score/serve_asr.sh starts that server when a run includes one of them,
# and scripts/analysis/report_gt.py labels them. There is deliberately no env override:
# routing a FLEURS-train language to omniASR would score it on memorised transcripts.
#
# The YODAS3 In-The-Wild set (data/in-the-wild) adds eight languages with no Clean data
# at all: pa ml kn gu uz am si ne. On their YODAS3 GT recordings Whisper large-v3 reads
# 76-100 WER_CLIP and omniASR 22-39 (docs/asr_whisper_vs_qwen.md, "YODAS3 new
# languages"), so they are omniASR-scored too. No FLEURS split is involved; their data is
# YouTube audio from a crawl the dataset card describes as disjoint from YODAS v1/v2.

#: benchmark language code -> omniASR language id ({ISO 639-3}_{script})
OMNIASR_LANG_CODE = {
    "bn": "ben_Beng", "mr": "mar_Deva", "te": "tel_Telu", "ta": "tam_Taml",
    "sw": "swh_Latn", "et": "ekk_Latn", "lt": "lit_Latn", "lv": "lav_Latn",
    "sl": "slv_Latn",
    # YODAS3-only (no Clean data)
    "pa": "pan_Guru", "ml": "mal_Mlym", "kn": "kan_Knda", "gu": "guj_Gujr",
    "uz": "uzn_Latn", "am": "amh_Ethi", "si": "sin_Sinh", "ne": "nep_Deva",
}

#: FLEURS-R splits omniASR never trained on. Dev was only used to tune its
#: LM-fusion hyperparameters (2511.09690 Sec. 5.2), never as training data.
OMNIASR_SPLITS = ("dev", "test")
OMNIASR_MODEL = "omniASR_LLM_Unlimited_7B_v2"


def asr_backend(lang, qwen_langs=QWEN_LANGS):
    if lang in OMNIASR_LANG_CODE:
        return "omniasr"
    if lang in qwen_langs:
        return "qwen"
    return "fluid" if lang in FLUID_LANGS else "whisper"


# --- Pinned scorers --------------------------------------------------------------
# The omniASR "revision" is the package pin of scripts/setup/setup_omniasr_env.sh.
ASR_MODELS = {
    "qwen": ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5"),
    "whisper": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1"),
    "omniasr": (OMNIASR_MODEL, "omnilingual-asr==0.2.0"),
    "fluid": (FLUID_MODEL, "46027a3bffc5817ce8f9b29add0a062610134a90"),
}
# Speaker embedder: MECT-B2 (utils/mect_embedder.py), `embedder_id(PRIMARY)`.
EXPECTED_EMBEDDER_ID = "mect_b2_vb2@7384b15a8e7c"
# MOS: SOTA-MOS (scripts/score/score_sota_mos.py HF_REVISION).
SOTA_MOS_REPO = "Scicom-intl/SOTA-MOS"
SOTA_MOS_REVISION = "cef719f2f43870fce75d50bce80a934928505bbc"
SOTA_MOS_STAMP = f"{SOTA_MOS_REPO}@{SOTA_MOS_REVISION}"
MHUBERT = ("utter-project/mHuBERT-147", "7ad3fc0bc5106c58c9c13526abccad527150d135")
# Silero VAD v6.2.3 (utils/vad.py): paired ITW pauses (scripts/prosody/paired_itw.py) and the rhythm
# edge cut (scripts/prosody/rhythm_dist.py).
SILERO_VAD = ("snakers4/silero-vad", "5cd7945676eb32225748052e2e6a0580e4686a08")


def asr_stamp(backend, model, revision):
    return f"{backend} {model}@{revision}"


def asr_request(meta):
    """The request scripts/score/run_wer.py recorded in a WER `.meta` (backend, model,
    seed, ...): `asr_request`, or the dict-valued `asr` of metas written before `asr`
    became the stamp string above; {} when neither is recorded."""
    if isinstance(meta.get("asr_request"), dict):
        return meta["asr_request"]
    return meta["asr"] if isinstance(meta.get("asr"), dict) else {}


def expected_asr_stamp(lang):
    backend = asr_backend(lang)
    return asr_stamp(backend, *ASR_MODELS[backend])


# --- Footer readers --------------------------------------------------------------
# The footers grew (CI, N_IMPUTED, WER_TAIL50, BENCHMARK_VERSION, ASR; the speaker
# files carry trailing `#` lines), so every footer reader looks at a 4096-byte tail and
# takes the LAST matching line.
FOOTER_TAIL_BYTES = 4096
WER_RE = re.compile(r"WER:\s*([\-\d\.eN]+(?:nan|inf)?|nan|inf|[\d\.\-eE]+),\s*WER_L50:\s*([\d\.\-eEnan]+|nan),\s*WER_CLIP:\s*([\d\.\-eEnan]+|nan)")
# 95% CI footer line emitted by average_wer.py.
WER_CI_RE = re.compile(r"WER_CI95:\s*\[([\d\.\-eEnan]+),\s*([\d\.\-eEnan]+)\],\s*WER_CLIP_CI95:\s*\[([\d\.\-eEnan]+),\s*([\d\.\-eEnan]+)\]")
MOS_CI_RE = re.compile(r"CI95\s+([\d\.\-eEnan]+)\s+([\d\.\-eEnan]+)")


def read_tail(path, nbytes=FOOTER_TAIL_BYTES):
    """Last `nbytes` of a file as text, or None if unreadable."""
    try:
        with open(path, "rb") as f:
            try:
                f.seek(-nbytes, os.SEEK_END)
            except OSError:
                f.seek(0)
            return f.read().decode(errors="replace")
    except Exception:
        return None


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _last_line(path, prefix):
    """The last tail line starting with `prefix`, or None."""
    tail = read_tail(path)
    if tail is None:
        return None
    for line in reversed(tail.splitlines()):
        if line.startswith(prefix):
            return line
    return None


def footer_value(path, key):
    """Value of the LAST line `<key>: <value>` in the file's tail, else None."""
    line = _last_line(path, f"{key}: ")
    return None if line is None else line[len(key) + 2:].strip()


def wer_footer(path):
    """(wer, wer_l50, wer_clip) of the last `WER:` footer line of a .wer file, or None."""
    tail = read_tail(path)
    if tail is None:
        return None
    for line in reversed(tail.splitlines()):
        if line.startswith("WER:"):
            m = WER_RE.search(line)
            if m:
                return _float(m.group(1)), _float(m.group(2)), _float(m.group(3))
    return None


def wer_ci_footer(path):
    """(wer_lo, wer_hi, clip_lo, clip_hi) from the WER_CI95 footer, or None."""
    tail = read_tail(path)
    if tail is None:
        return None
    for line in reversed(tail.splitlines()):
        if line.startswith("WER_CI95:"):
            m = WER_CI_RE.search(line)
            if m:
                return tuple(_float(m.group(i)) for i in (1, 2, 3, 4))
    return None


def tail50_footer(path):
    """Share (%) of utterances with WER > 50%, from the `WER_TAIL50:` footer, or None."""
    line = _last_line(path, "WER_TAIL50:")
    if line is None:
        return None
    v = _float(line.split(":", 1)[1].strip())
    return v if v == v else None


def mos_ci_footer(path):
    """(lo, hi) from a sota_mos_ci.txt `CI95` line, or None."""
    try:
        with open(path) as f:
            m = MOS_CI_RE.search(f.read())
        if m:
            return float(m.group(1)), float(m.group(2))
    except Exception:
        return None
    return None


def spk_avg_footer(path):
    """Mean hyp score (cosine x100) from the last `avg` line of a speaker-score file."""
    line = _last_line(path, "avg")
    if line is None:
        return None
    try:
        return float(line.split()[2])
    except (IndexError, ValueError):
        return None


def mos_mean(path):
    """The SOTA-MOS mean of sota_mos_mean.txt, or None. A 0.0 mean is the scorer's
    crash stub (MOS scale is ~1-5, a real mean cannot be 0): unscored."""
    try:
        with open(path) as f:
            v = float(f.read().strip())
    except Exception:
        return None
    return v if v > 0.0 else None


# --- Resume gates ----------------------------------------------------------------
# Score file of each kind, relative to its leaf. "mos" is stamped in its CI file.
SCORE_FILES = {
    "wer": "wav_res_ref_text.wer",
    "spk": "spk_simi_scores.txt",
    "xutt": "spk_simi_scores.xutt.txt",
    "mos": "sota_mos_ci.txt",
}


def _stamps(kind, lang):
    """[(footer key, expected value)] a current score file of `kind` carries."""
    if kind == "wer":
        return [("BENCHMARK_VERSION", BENCHMARK_VERSION), ("ASR", expected_asr_stamp(lang))]
    if kind in ("spk", "xutt"):
        return [("#BENCHMARK_VERSION", BENCHMARK_VERSION), ("#EMBEDDER", EXPECTED_EMBEDDER_ID)]
    if kind == "mos":
        return [("BENCHMARK_VERSION", BENCHMARK_VERSION), ("SOTA_MOS", SOTA_MOS_STAMP)]
    raise ValueError(f"unknown score kind {kind!r}")


def stamp_problems(kind, path, lang):
    """Stamp mismatches of one score file (`path` is the stamped file of `kind`)."""
    out = []
    for key, want in _stamps(kind, lang):
        got = footer_value(path, key)
        if got != want:
            out.append(f"{path}: {key} is {got!r}, expected {want!r}")
    return out


def _coverage_problem(path, prefix):
    ns, ne = footer_value(path, f"{prefix}N_SCORED"), footer_value(path, f"{prefix}N_EXPECTED")
    if ns is None or ne is None:
        return None
    from utils.average_wer import MIN_COVERAGE  # lazy: average_wer needs numpy
    try:
        n_scored, n_expected = float(ns), float(ne)
    except ValueError:
        return f"{path}: unreadable coverage footer {ns!r}/{ne!r}"
    if n_expected > 0 and n_scored < MIN_COVERAGE * n_expected:
        return f"{path}: coverage {ns}/{ne} below {MIN_COVERAGE}"
    return None


def file_problems(kind, path, lang):
    """Why the score file of `kind` at `path` cannot be resumed from; [] if current.

    For "mos", `path` is the leaf's sota_mos_ci.txt and sota_mos_mean.txt beside it
    must be non-empty. A missing file is a problem."""
    if not os.path.isfile(path):
        return [f"{path}: missing"]
    out = stamp_problems(kind, path, lang)
    if kind == "wer":
        line = _last_line(path, "WER:")
        if line is None:
            out.append(f"{path}: no WER: line")
        elif line.split(":", 1)[1].split(",", 1)[0].strip() == "nan":
            out.append(f"{path}: WER is nan")
        cov = _coverage_problem(path, "")
    elif kind in ("spk", "xutt"):
        line = _last_line(path, "avg ")
        if line is None:
            out.append(f"{path}: no avg line")
        elif line.strip() == "avg 0.00 0.00":
            out.append(f"{path}: avg 0.00 0.00 (nothing scored)")
        cov = _coverage_problem(path, "#")
    else:
        mean = os.path.join(os.path.dirname(path), "sota_mos_mean.txt")
        if not (os.path.isfile(mean) and os.path.getsize(mean) > 0):
            out.append(f"{mean}: missing or empty")
        cov = _coverage_problem(path, "")
    if cov:
        out.append(cov)
    return out


def expected_kinds(mode, data_dir):
    """Score kinds a leaf of `mode` (system | codec | gt_clean | gt_itw | gt_heldout) must carry.

    A codec leaf is a resynthesis of the real recordings themselves (the held-out
    target when the set has target_wav.scp, else the prompt clip), so it has no
    held-out (xutt) pass: its prompt similarity already is that comparison."""
    if mode == "system":
        kinds = ["wer", "spk", "mos"]
        if os.path.isfile(os.path.join(data_dir, "target_wav.scp")):
            kinds.insert(2, "xutt")
        return kinds
    if mode in ("codec", "gt_itw"):
        return ["wer", "spk", "mos"]
    if mode == "gt_clean":
        return ["wer", "mos"]
    if mode == "gt_heldout":
        return ["wer"]
    raise ValueError(f"unknown scoring mode {mode!r}")


def stale_kinds(mode, data_dir, leaf, lang):
    """The expected score kinds of a leaf whose file fails file_problems()."""
    return [k for k in expected_kinds(mode, data_dir)
            if file_problems(k, os.path.join(leaf, SCORE_FILES[k]), lang)]


def leaf_problems(leaf_dir, lang):
    """Why a scored leaf is not current ZTTS3-Eval <BENCHMARK_VERSION>; [] if current.
    Only the score files present are checked (stamps only)."""
    out = []
    j = os.path.join
    for kind in ("wer", "spk", "xutt"):
        p = j(leaf_dir, SCORE_FILES[kind])
        if os.path.exists(p):
            out.extend(stamp_problems(kind, p, lang))
    if os.path.exists(j(leaf_dir, "sota_mos_mean.txt")):
        out.extend(stamp_problems("mos", j(leaf_dir, SCORE_FILES["mos"]), lang))
    return out


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- results/ layout -------------------------------------------------------------
# Systems nest the task (results/<system>/<task>/<lang>); the GT and Whisper baselines
# are one system per task with the task folded into the name (results/gt_clean/<lang>).
# Codec-resynthesis floors (results/codec_<id>/<task>/<lang>, written by
# scripts/gen/resynthesize_codec.py) nest like systems but are reference rows too.
FLAT_PREFIXES = ("gt_", "whisper_")
CODEC_PREFIX = "codec_"
REFERENCE_PREFIXES = FLAT_PREFIXES + (CODEC_PREFIX,)


# The real-speech WER floor of a task: the flat baseline whose leaves carry it. On the
# clean set it is every FLEURS-R dev+test recording (results/gt_clean_heldout, user
# decision 2026-12-13): the gt_clean prompts are partly FLEURS train, which fluid (en) has
# memorised. gt_clean stays the baseline of every other metric (MOS, rate, MPM, ...).
GT_WER_SYSTEM = {"clean": "gt_clean_heldout"}
NOT_A_SYSTEM = ("gt_clean_heldout",)   # folded into the gt_clean row, never a row of its own


def gt_wer_system(task):
    """results/ flat dir holding the real-speech WER floor of `task`."""
    return GT_WER_SYSTEM.get(task, f"gt_{task}")


def wer_leaf_dir(system, leaf):
    """Leaf whose WER files a row of `system` reads: the held-out floor for gt_clean."""
    for task, wsys in GT_WER_SYSTEM.items():
        if system == f"gt_{task}":
            alt = os.path.join(os.path.dirname(os.path.dirname(leaf)), wsys, os.path.basename(leaf))
            if os.path.isfile(os.path.join(alt, "wav_res_ref_text.wer")):
                return alt
    return leaf


def is_flat(system):
    return system.startswith(FLAT_PREFIXES)


def scoring_mode(system):
    """score_lang_dir mode of a nested results/ system: `codec` for a codec floor,
    else `system` (the flat gt_* baselines are scored by run_gt.sh)."""
    return "codec" if system.startswith(CODEC_PREFIX) else "system"


def leaf_dir(system, task, lang, root=_ROOT):
    """results/<system>/<lang> for a flat baseline, else results/<system>/<task>/<lang>."""
    if is_flat(system):
        return os.path.join(root, "results", system, lang)
    return os.path.join(root, "results", system, task, lang)


def iter_leaves(task, lang, marker, root=_ROOT):
    """{system: leaf dir} of every results/ system whose (task, lang) leaf holds
    `marker`: nested systems (name not starting with `_`), plus the flat baselines
    named <prefix><task>."""
    out = {}
    res = os.path.join(root, "results")
    try:
        names = sorted(os.listdir(res))
    except OSError:
        return out
    for name in names:
        if name.startswith("_"):
            continue
        if is_flat(name) and name not in {p + task for p in FLAT_PREFIXES}:
            continue
        leaf = leaf_dir(name, task, lang, root)
        if os.path.exists(os.path.join(leaf, marker)):
            out[name] = leaf
    return out


# --- Data helpers ----------------------------------------------------------------
def data_uids(task, lang, root=_ROOT):
    """uids of data/<task>/<lang>/text, in file order."""
    uids = []
    with open(os.path.join(root, "data", task, lang, "text"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                uids.append(line.split(None, 1)[0])
    return uids


def sample_uids(task, lang, n=500, seed=0, root=_ROOT):
    """Deterministic n-uid sample (sorted) shared by every sampled prosody metric."""
    uids = sorted(data_uids(task, lang, root))
    return sorted(random.Random(seed).sample(uids, min(n, len(uids))))


def main(argv):
    if len(argv) >= 1 and argv[0] == "version":
        print(BENCHMARK_VERSION)
        return 0
    if len(argv) == 2 and argv[0] == "langs":
        print(" ".join(langs_for(argv[1])))
        return 0
    if len(argv) == 3 and argv[0] == "problems":
        probs = leaf_problems(argv[1], argv[2])
        for p in probs:
            print(p)
        return 1 if probs else 0
    if len(argv) == 2 and argv[0] == "mode":
        print(scoring_mode(argv[1]))
        return 0
    if len(argv) == 5 and argv[0] == "stale":
        print(" ".join(stale_kinds(*argv[1:])))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
