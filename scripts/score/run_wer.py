import contextlib, sys, os, json, time, zlib
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from openai import OpenAI, BadRequestError

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

# Text prep is applied identically to REF and HYP, in utils/text_norm.py: apostrophes
# deleted, lowercase, Unicode punctuation -> space; zh/ja/ko/th/yue character-tokenized
# (CER); zh/yue fold traditional -> simplified on both sides. On top of that, the
# ar/fa/he/ur abjad folds and the sr Cyrillic→Latin fold (ORTHO_NORM_LANGS) apply a
# pronunciation-neutral orthographic fold -- strip Arabic harakat / Persian ZWNJ /
# Hebrew niqqud, unify hamza-carriers, ta-marbuta, Arabic<->Persian yeh/kaf -- since
# a large share of their GT WER tail is spelling convention, not mispronunciation
# (see docs/edit_nature.md). Apostrophes are deleted (not spaced) because
# contractions are orthography, not pronunciation.
from utils.text_norm import base_lang, prepare, process_one  # noqa: E402,F401
from utils.benchmark import (ASR_MODELS, BENCHMARK_VERSION, FLUID_MODEL,  # noqa: E402
                             OMNIASR_LANG_CODE, OMNIASR_MODEL, QWEN_LANGS as _QWEN_DEFAULT,
                             asr_backend, asr_stamp)

wav_res_text_path = sys.argv[1]
res_path = sys.argv[2]
lang = sys.argv[3]  # zh / en / hard_zh / to_en / ...
# Optional 4th argument `spoken`: transcribe with the spoken-form scorer (below)
# instead of the per-language routing. Per invocation, never from the environment,
# so a stray exported variable cannot reroute an ordinary WER run.
route = sys.argv[4] if len(sys.argv) > 4 else ""
if route not in ("", "spoken"):
    sys.exit(f"[wer] unknown route {route!r} (expected 'spoken' or nothing)")
base = base_lang(lang)

# ASR is served by vLLM via the OpenAI-compatible transcription endpoint. The
# server(s) are started/stopped by the driver (e.g. scripts/score/run_score.sh); here
# we are only a client. Qwen3-ASR is the default backend.
BASE_URL = os.environ.get("ASR_BASE_URL", "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
# MAX_WORKERS is set after routing (below): it depends on the backend.

# Transient-failure policy: a request that times out or errors is retried
# ASR_RETRIES more times (linear backoff) before the utterance is recorded as
# UNSCORED in the `<res_path>.meta` sidecar; average_wer.py folds that sidecar
# into the .wer N_SCORED:/N_EXPECTED: coverage footer and exits non-zero below
# SCORE_MIN_COVERAGE. Timeouts correlate with degenerate TTS audio, so silently
# dropping them biased the survivor mean in favor of the most broken systems.
ASR_RETRIES = int(os.environ.get("ASR_RETRIES", "2"))
ASR_RETRY_DELAY = float(os.environ.get("ASR_RETRY_DELAY", "2.0"))

# --- Unscoreable generations are scored as MAXIMUM ERROR, not excluded -----------
# 2026-09-01. Recording an utterance as UNSCORED still leaves it out of the mean,
# which makes every leaf mean a SURVIVOR mean: the more degenerate a system's
# output, the more of it disappears from its own score. Measured across the whole
# results tree before this change, all 4197 unscored utterances had their generated
# wav present on disk -- none was a missing-generation -- and the failure was always
# the transcriber running away on the audio (733 recorded APITimeoutError vs 9
# BadRequestError in the leaves that carried sidecars). Raising the timeout does not
# recover them: 60 s -> 300 s moved Hindi coverage 0.973 -> 0.971 (docs/controls_2026-08.md).
# So "the reference ASR cannot transcribe this at all" is a property of the
# generation, and the honest score for it is the worst score the metric can express.
#
# An imputed utterance is written into the .raw as a normal row with wer = 1.0
# (WER_CLIP 100) and every reference token deleted, but with the hypothesis column
# replaced by an `<UNSCOREABLE:Reason>` sentinel so that no consumer can mistake it
# for a transcript: average_wer.py counts them into the N_IMPUTED: footer, and
# analyses over hypothesis text (scripts/analysis/classify_edits.py) can filter them out.
#
# Only failures attributable to the AUDIO are imputed. Infrastructure failures --
# a dead engine, a refused connection -- are not the system's fault, so they stay
# unscored and keep counting against coverage, where SCORE_MIN_COVERAGE fails the
# leaf. That asymmetry is deliberate: imputing an infrastructure failure would
# silently publish a harness outage as a model result.
#
# WER_IMPUTE=0 restores pure exclusion (used to reproduce a pre-2026-09-01 number).
WER_IMPUTE = os.environ.get("WER_IMPUTE", "1") != "0"
IMPUTE_REASONS = ("missing wav", "APITimeoutError", "BadRequestError")
# A 400 whose detail is a request-parsing failure is the server failing to read
# the upload -- its multipart spool dir on a full disk, for one -- not a verdict
# on the audio. It is a harness fault: retried, never imputed, and never read as
# the backend rejecting the language code. Imputing it once published a node's
# full /tmp as 23% of an eval failing at maximum error.
UPLOAD_PARSE_ERROR = "error parsing the body"
# So is a 400 whose detail is a CUDA out-of-memory error: the ASR SERVER had no GPU
# memory left, next to the other ASR servers, a scorer or someone else's process on
# the same GPU. The omniASR and fluid servers answer 400 for a clip they cannot
# transcribe, and an OOM on a batch of one used to count as that clip's fault (a
# runaway-long generation). Found 2026-12-04: 25,695 clips in 8 result sets carried
# maximum error for it -- higgs-audio-v3 In-The-Wild 11,781 of the 13,913 clips of
# its 15 omniASR languages, qwen3-tts-0.6b Clean 4,686 of 4,828 with the GPU at
# 151 MiB free -- on ordinary 10 s audio. The runaway-long clips never reach a
# server now (the obvious-runaway pre-filter below), so an OOM is retried and then
# left UNSCORED: it counts against coverage and fails the leaf instead of
# publishing a full GPU as a model result.
SERVER_OOM = "OutOfMemoryError"


def harness_fault(detail):
    """Does this error detail name a fault of the scoring harness, not of the audio?"""
    return UPLOAD_PARSE_ERROR in detail or SERVER_OOM in detail


def imputable(reason):
    """Is this failure a property of the generated audio (vs of the harness)?"""
    return (bool(reason) and reason.split(":")[0].strip() in IMPUTE_REASONS
            and not harness_fault(reason))


def impute_row(wav_res_path, text_ref, reason):
    """A maximum-error .raw row for an utterance the reference ASR could not read.

    The edit decomposition comes from scoring the EMPTY hypothesis through the
    normal path, so the reference column is normalized exactly as a real row's is
    and ins/del/sub stay self-consistent (every reference token deleted, wer 1.0).
    A reference that normalizes to nothing cannot produce that, so it falls back to
    the same constants explicitly.
    """
    try:
        raw_truth, _, wer, subs, dele, inse = process_one("", text_ref, base)
    except Exception:  # noqa: BLE001 -- never let imputation break a scoring run
        raw_truth, wer, subs, dele, inse = text_ref, 1.0, 0.0, 1.0, 0.0
    if not (isinstance(wer, float) and wer > 0):
        wer, subs, dele, inse = 1.0, 0.0, 1.0, 0.0
    tag = f"<UNSCOREABLE:{reason.split(':')[0].strip().replace(' ', '_')}>"
    return f"{wav_res_path}\t{wer}\t{raw_truth}\t{tag}\t{inse}\t{dele}\t{subs}\n"

from utils.runaway import (RUNAWAY_REASON, compute as runaway_report,  # noqa: E402
                           obvious as obvious_runaways)

# --- Obvious runaways are scored without being transcribed ------------------------
# 2026-12-04. A generation that runs for minutes on a one-sentence text (a model
# that does not stop: audio up to its length cap) is the same maximum-error row
# whether or not the ASR is asked -- 92.8% of them already were one, by ASR failure
# or a WER >= 100% -- but asking is what makes a WER run slow: next to the ASR
# servers a handful of such clips fills the engine and every request in flight
# waits out the 60 s timeout (qwen3-tts-0.6b Clean `de`, 12 such clips: 60 s of
# transcription took 525 s). utils/runaway.py `obvious()` names them from length
# alone -- >= 60 s and >= 4x what the text needs at the human rate of the set's own
# reference recordings; 0 of 125,775 ground-truth recordings -- and they get the
# `<UNSCOREABLE:RunawayGeneration>` row without a request. The sidecar marks each
# as `prefiltered` and counts them (`n_prefiltered`, the N_PREFILTERED: footer).
#
# It IS a scoring change for the few such clips the ASR used to score below 100%
# (7.2% of them; 0.2% below 50%: a complete sentence followed by minutes of
# non-speech the ASR ignored): they now count as the failure they are. Measured on
# every scored leaf, the largest move is +0.16 WER_CLIP points (qwen3-tts-1.7b
# In-The-Wild), <= 0.05 elsewhere. Leaves scored before this date were not re-scored.
#
# WER_PREFILTER=0 transcribes everything as before; so does WER_IMPUTE=0, which
# reproduces pre-2026-09-01 numbers and must not drop clips. WER_REF_DIR names the
# data/<set>/<lang> directory holding the reference recordings (lib_infer_scoring.sh
# passes it); unset, it follows from the leaf's path.
WER_PREFILTER = WER_IMPUTE and os.environ.get("WER_PREFILTER", "1") != "0"
IMPUTE_REASONS += (RUNAWAY_REASON,)
_PREFILTERED = {}  # uttid -> {duration_s, expected_s, ratio}; filled by run_asr


def _prefilter(params):
    """The obvious-runaway report for `params` [(wav, ref)], or None when the
    pre-filter is off or cannot be built (it must never break a scoring run)."""
    if not (WER_PREFILTER and params):
        return None
    leaf = os.path.dirname(os.path.dirname(params[0][0]))
    refs = {os.path.basename(w)[:-4]: t for w, t in params}
    try:
        return obvious_runaways(leaf, refs, os.environ.get("WER_REF_DIR") or None)
    except Exception as e:  # noqa: BLE001
        print(f"[wer] obvious-runaway pre-filter unavailable for {leaf}: {e}",
              file=sys.stderr)
        return None


def _runaway_uttids(params):
    """Uttids of the runaway generations among `params` [(wav, ref)], or an
    empty set when the leaf holds no generation or the report cannot be built
    (labelling must never break a scoring run)."""
    if not params:
        return set()
    leaf = os.path.dirname(os.path.dirname(params[0][0]))
    refs = {os.path.basename(w)[:-4]: t for w, t in params}
    try:
        rep = runaway_report(leaf, refs)
    except Exception as e:  # noqa: BLE001
        print(f"[wer] runaway report unavailable for {leaf}: {e}", file=sys.stderr)
        return set()
    return {u for u, r in (rep or {}).get("items", {}).items() if r["runaway"]}

# --- Per-language ASR routing (see docs/asr_whisper_vs_qwen.md) ------------------
# Whisper large-v3 with forced language beats Qwen3-ASR on the European/Slavic/
# cross-script langs (the GT WER tail) by 8-72 WER points, while Qwen3-ASR wins CJK,
# Hindi, Thai, Vietnamese and ties the easy Western langs. Routing is ON by default
# (utils/benchmark.py: QWEN_LANGS stay on Qwen, English goes to fluid-speech-pro, everything
# else to Whisper) and it is a hard failure when a lang routes to a server that is not
# configured. ASR_ROUTING=0 sends everything but the omniASR langs to Qwen -- a diagnostic
# mode whose numbers are not benchmark-comparable (the stamp in the .wer footer says so).
WHISPER_BASE_URL = os.environ.get("WHISPER_BASE_URL", "")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3")

# Langs kept on Qwen3-ASR. zh/ko/th are near-ties (Qwen better on clean read speech,
# Whisper better on noisy in-the-wild audio) kept on Qwen.
# 2026-08-29 (scorer-swap control, scripts/analysis/control_scorer_swap.sh): `en` moved to
# Whisper. Qwen3-ASR measurably favored its own family on en -- both qwen3-tts
# systems got RELATIVELY better under Qwen than every cohort system, DiD +0.51
# [+0.28,+0.74] (1.7b) / +0.70 [+0.46,+0.96] (0.6b) WER_CLIP pts -- while the zh
# DiD was ns, so zh stays. Differential (between-system) bias outranks the
# slightly lower Qwen GT floor, which is common-mode. `yo` dropped from the set:
# the language was removed from the benchmark the same day (LID mislabel).
# 2026-11: yue added (GT WER_CLIP Qwen 4.56 vs Whisper 8.79).
# 2026-11-17: `en` moved from Whisper to fluid-speech-pro (utils/benchmark.py FLUID_LANGS).
QWEN_LANGS = set((os.environ.get("QWEN_LANGS")
                  or " ".join(sorted(_QWEN_DEFAULT))).split())
ASR_ROUTING = os.environ.get("ASR_ROUTING", "1") != "0"

# Qwen accepts an ISO hint only for these (its production config); others auto-detect.
QWEN_LANG_HINT = {"en": "en", "zh": "zh", "de": "de", "es": "es", "fr": "fr",
                  "it": "it", "ja": "ja", "ko": "ko", "ru": "ru"}
# Whisper forced-language code per benchmark lang (ISO-639-1 whisper codes; nb->no,
# fil->tl). Listed for every Whisper/Qwen-routed lang so an overridden routing still
# has a code (the omniASR langs never route here).
WHISPER_LANG_CODE = {
    "en": "en", "zh": "zh", "de": "de", "es": "es", "fr": "fr", "it": "it",
    "ja": "ja", "ko": "ko", "ru": "ru", "pt": "pt", "ar": "ar", "hi": "hi",
    "tr": "tr", "pl": "pl", "id": "id", "th": "th", "fil": "tl", "tl": "tl",
    "nl": "nl", "vi": "vi", "cs": "cs", "sv": "sv", "da": "da", "fi": "fi",
    "el": "el", "hu": "hu", "ro": "ro", "uk": "uk", "nb": "no", "he": "he",
    "bg": "bg", "hr": "hr", "sk": "sk", "ca": "ca", "ms": "ms", "fa": "fa",
    "yo": "yo",
    "yue": "yue", "ur": "ur", "sr": "sr", "mk": "mk",
}

# --- omniASR for the languages Whisper cannot read (utils/benchmark.py) -----------
# OMNIASR_LANG_CODE and OMNIASR_MODEL are fixed in code, not env-routable: their data is
# built only from FLEURS splits omniASR never trained on and their GT floor was scored
# with it, so no other ASR is comparable on them (and omniASR on a FLEURS-train
# language would read memorised transcripts).
# No server -> refuse, rather than silently fall back to Whisper/Qwen.
OMNIASR_BASE_URL = os.environ.get("OMNIASR_BASE_URL", "")

# --- fluid-speech-pro for English (utils/benchmark.py FLUID_LANGS) -----------------------
# Served by scripts/score/serve_fluid.py; it detects the language itself, so no hint is
# sent. A QWEN_LANGS override that lists `en` still takes it to Qwen3-ASR (asr_backend),
# which the scorer-swap and second-recogniser controls rely on.
FLUID_BASE_URL = os.environ.get("FLUID_BASE_URL", "")

# --- Spoken-form scorer: `run_wer.py <list> <out> en spoken` -------------------------
# Used by scripts/score/score_norm.py --asr spoken (docs/norm_eval.md, "Spoken-form ASR").
# The norm families ask HOW a written form was read, and Qwen3-ASR / Whisper answer
# in written form: "$100", "No. 1", "Main St.", which hide the reading. Parakeet-CTC
# (scripts/score/serve_parakeet.py) was trained on normalized lowercase English and writes
# words only: "one hundred dollars", "main saint". omniASR's spoken-form CTC cards
# were tried first and dropped: without an LM they misspell short tokens ("texax",
# "eiht", "dotor") often enough to swamp the reading errors.
SPOKEN_ASR_BASE_URL = os.environ.get("SPOKEN_ASR_BASE_URL", "")
SPOKEN_ASR_MODEL = os.environ.get("SPOKEN_ASR_MODEL", "nvidia/parakeet-ctc-1.1b")
SPOKEN_LANGS = {"en"}

expected = asr_backend(base, QWEN_LANGS)
if route == "spoken":
    if base not in SPOKEN_LANGS:
        sys.exit(f"[wer] {lang}: no spoken-form scorer for this language")
    if not SPOKEN_ASR_BASE_URL:
        sys.exit(f"[wer] {lang}: route 'spoken' needs SPOKEN_ASR_BASE_URL "
                 "(a scripts/score/serve_parakeet.py server)")
    BACKEND, _url, MODEL, iso = "parakeet", SPOKEN_ASR_BASE_URL, SPOKEN_ASR_MODEL, None
elif expected == "omniasr":
    if not OMNIASR_BASE_URL:
        sys.exit(f"[wer] {lang}: this language is scored only with omniASR "
                 "(utils/benchmark.py OMNIASR_LANG_CODE) but OMNIASR_BASE_URL is unset -- start the "
                 "server with maybe_start_omniasr (scripts/score/serve_asr.sh)")
    BACKEND, _url, MODEL, iso = ("omniasr", OMNIASR_BASE_URL, OMNIASR_MODEL,
                                 OMNIASR_LANG_CODE[base])
elif ASR_ROUTING and expected == "fluid" and not FLUID_BASE_URL:
    sys.exit(f"[wer] ERROR: {lang} routes to {FLUID_MODEL} but FLUID_BASE_URL is unset; "
             "start it via scripts/score/serve_asr.sh (maybe_start_fluid) or set ASR_ROUTING=0 "
             "(all-Qwen, not comparable to published numbers)")
elif ASR_ROUTING and expected == "fluid":
    BACKEND, _url, MODEL, iso = "fluid", FLUID_BASE_URL, FLUID_MODEL, None
elif ASR_ROUTING and expected == "whisper" and not WHISPER_BASE_URL:
    sys.exit(f"[wer] ERROR: {lang} routes to Whisper-large-v3 but WHISPER_BASE_URL is unset; "
             "start it via scripts/score/serve_asr.sh (maybe_start_whisper) or set ASR_ROUTING=0 "
             "(all-Qwen, not comparable to published numbers)")
elif ASR_ROUTING and expected == "whisper":
    BACKEND, _url, MODEL, iso = "whisper", WHISPER_BASE_URL, WHISPER_MODEL, WHISPER_LANG_CODE.get(base)
else:
    BACKEND, _url, iso = "qwen", BASE_URL, QWEN_LANG_HINT.get(base)


def _revision(backend):
    """Pinned revision when the served model is the pinned one, else 'unpinned'."""
    env = os.environ.get({"whisper": "WHISPER_REVISION", "omniasr": "OMNIASR_REVISION",
                          "fluid": "FLUID_REVISION"}.get(backend, "ASR_REVISION"))
    if env:
        return env
    if backend not in ASR_MODELS:
        return "unpinned"
    pinned_id, pinned_rev = ASR_MODELS[backend]
    return pinned_rev if MODEL == pinned_id else "unpinned"


ASR_STAMP = asr_stamp(BACKEND, MODEL, _revision(BACKEND))
print(f"[wer] {lang}: backend={BACKEND} model={MODEL} lang_force={iso or 'auto'}",
      file=sys.stderr)
# The omniASR and Parakeet servers length-sort what is in flight before batching, so
# they get more requests in flight by default (--max-gather). Qwen3-ASR's vLLM KV cache
# holds ~115k tokens at mem-util 0.22 (~290 normal requests), so on normal speech 64 in
# flight are admitted at once (GT In-The-Wild fa/hi/ko: same timeout count as 16, WER
# within run-to-run noise, 14-25% faster). Long clips are not: the server splits each
# into several engine requests, and on a leaf of long hallucinated generations the cache
# stays full and requests wait out the 60 s timeout in vLLM's queue (Voxtral th, 2026-11:
# 955 of 1,500 clips imputed; at 16, Voxtral ko still lost 110). Lower ASR_CONCURRENCY
# for such leaves. Whisper stays at 16: its KV cache holds ~10 full-length sequences, so
# more requests would only queue.
MAX_WORKERS = int(os.environ.get("ASR_CONCURRENCY")
                  or (64 if BACKEND in ("omniasr", "parakeet", "fluid", "qwen") else 16))

# A per-request timeout (no retries) bounds runaway transcriptions: degenerate
# TTS audio (or a Whisper repetition-hallucination) can make the model generate
# until its token cap, clogging the vLLM KV cache. On timeout the request is
# cancelled, freeing the server, and that utterance is skipped (score() catches it).
#
# ASR_TIMEOUT raises the bound for leaves whose audio is legitimately long. The
# default suits normal utterances (<20 s), but a system that OVER-GENERATES makes
# minutes-long files -- qwen3-tts-*-reftext on `hi` has a p95 of 164 s against 17 s
# for the same model without the reference transcript. Those requests time out,
# the utterances drop out of coverage, and the surviving mean would then flatter
# exactly the most broken system (the survivor bias run_wer.py already guards
# against elsewhere). Raise the timeout to SCORE the runaway audio instead.
#
# The omniASR, Parakeet and fluid-speech-pro servers are different: they take requests
# in arrival order and batch what is in flight, so a request's wall time is mostly
# QUEUEING behind the other MAX_WORKERS-1 requests, and a slow GPU or long (but
# normal) audio pushes that past 60 s for every request in a leaf. Measured
# 2026-11-22: zonos2_accurate in-the-wild ml (median clip 22.6 s) at ~2.2 s per clip
# timed out on 670 of 1500 clips, all imputed as maximum error. Those servers bound a
# runaway clip themselves (padded-length batches), so their default bound only has to
# catch a dead server.
ASR_TIMEOUT = float(os.environ.get("ASR_TIMEOUT")
                    or (1800 if BACKEND in ("omniasr", "parakeet", "fluid") else 60))
client = OpenAI(base_url=_url, api_key="EMPTY", timeout=ASR_TIMEOUT, max_retries=0)
_iso_ok = iso is not None  # flips off if the server rejects this code once

# --- Repetition-hallucination guard (surgical, retry-on-loop) --------------------
# On spontaneous / noisy in-the-wild audio the ASR decoder can spiral into a
# repeated n-gram, emitting hundreds of tokens of loop (e.g. a 207-char reference
# transcribed as 1530 chars). Greedy decoding has no defence, so a single clip can
# add 200+ edits and dominate a language's WER tail (see docs/asr_whisper_vs_qwen
# + the reliability plates). A *global* repetition_penalty fixes the loop but
# suppresses legitimate repeated words on every clean clip -- measured net-negative
# (on ZTTS2's in-the-wild set, 207 clips worsened vs 26 improved). So the guard is applied
# surgically: every clip is transcribed greedily first (byte-identical to an
# unguarded run), and ONLY a clip whose output trips a loop detector is re-decoded
# with the penalty. The >99% of clips that decode cleanly are untouched.
#
# Detector = Whisper's own hallucination signal: a repeated-ngram loop compresses
# far more than natural language (gzip ratio > ~2.4; a full sweep of the routed
# in-the-wild GT of ZTTS2 put every clean clip <= 2.26 and every loop at 6-22, a clean margin).
# The guard sampling params pass straight through to vLLM's transcription endpoint.
#
# DEFAULTS (best config, on by default so every run gets it -- override via env):
#   ASR_REPETITION_PENALTY  1.2   swept on the loop clips: 1.2 is optimal/tied on
#                                 all three; 1.5 over-penalizes (fr WER 0.02->0.26),
#                                 1.1 under-breaks a couple. Set 1.0 to disable.
#   ASR_MAX_COMPLETION_TOKENS 256 caps a runaway that still starts (only on the
#                                 retry; the greedy pass is uncapped so long clean
#                                 clips are never truncated).
#   ASR_LOOP_COMPRESSION_RATIO 2.4 loop-detector threshold.
#   ASR_SEED                  0    fixed seed on every request for reproducibility
#                                 (verified: same seed -> identical transcript).
# ASR_GUARD=0 turns the retry off entirely (pure greedy, seed still applied).
def _env_num(name, cast, default=None):
    v = os.environ.get(name, "").strip()
    return cast(v) if v else default


_SEED = _env_num("ASR_SEED", int, 0)
_LOOP_CR = _env_num("ASR_LOOP_COMPRESSION_RATIO", float, 2.4)
_rep = _env_num("ASR_REPETITION_PENALTY", float, 1.2)
_maxtok = _env_num("ASR_MAX_COMPLETION_TOKENS", int, 256)
# guard on by default; ASR_GUARD=0 or repetition_penalty<=1 disables the retry. The
# omniASR and Parakeet servers have no sampling knobs to re-decode with, so only the
# vLLM backends take the retry.
_GUARD = {}
if (os.environ.get("ASR_GUARD", "1") != "0" and _rep and _rep > 1.0
        and BACKEND in ("qwen", "whisper")):
    _GUARD = {"repetition_penalty": _rep, "max_completion_tokens": _maxtok}
print(f"[wer] {lang}: seed={_SEED}"
      + (f" | repetition guard {_GUARD} on loops (gzip ratio > {_LOOP_CR})"
         if _GUARD else " | guard OFF"), file=sys.stderr)


# --- Edge-dropout fallback (re-transcribe with silence padding) -------------------
# 2026-12-08 (scripts/analysis/fluid_pad_rescore.py, fluid_pad_compare.py,
# whisper_pad_test.py). fluid-speech-pro (and, offline, Whisper large-v3) return an
# empty or truncated transcript for many clips whose speech runs from the first to
# the last sample -- the audio of most TTS systems. On omni_omnivoice-reftext
# In-The-Wild en, 0.2 s of silence at both ends restored all 10 empty and 7
# truncated transcripts; gain and resampling changed nothing. Padding EVERY clip is
# not neutral (it hides real sentence-initial restarts, e.g. higgs "The ministry was
# the ministry responded" -> clean, and adds onset junk), so the padded transcript
# is used only as a FALLBACK: when the normal transcript holds fewer than
# EDGE_PAD_MIN_SHARE of the reference's tokens (normalized as for WER) and the
# padded one holds more. Measured on all English leaves: only dropouts change
# (port ITW 5.32 -> 4.62, GT ITW 8.20 -> 7.91, clean ~0, rankings unchanged).
# The .meta sidecar lists every clip the fallback changed (`edge_pad`).
#   WER_EDGE_PAD_BACKENDS  backends it applies to (default "fluid"; "" disables)
#   WER_EDGE_PAD_S         silence per side, seconds (default 0.2)
EDGE_PAD_BACKENDS = set(os.environ.get("WER_EDGE_PAD_BACKENDS", "fluid").split())
EDGE_PAD_S = _env_num("WER_EDGE_PAD_S", float, 0.2)
EDGE_PAD_MIN_SHARE = 0.5
EDGE_PAD = WER_IMPUTE and BACKEND in EDGE_PAD_BACKENDS and route != "spoken" and EDGE_PAD_S > 0
_EDGE_PADDED = {}  # uttid -> {n_ref, n_unpadded, n_padded}
if EDGE_PAD:
    print(f"[wer] {lang}: edge-dropout fallback on ({EDGE_PAD_S:g} s padding when the "
          f"transcript has < {EDGE_PAD_MIN_SHARE:g} of the reference tokens)", file=sys.stderr)


def _padded_wav(wav_path):
    """(name, WAV bytes) of the clip with EDGE_PAD_S of silence at both ends."""
    import io
    import numpy as np
    import soundfile as sf
    y, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    z = np.zeros((int(EDGE_PAD_S * sr), y.shape[1]), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, np.concatenate([z, y, z]), sr, format="WAV", subtype="PCM_16")
    return (os.path.basename(wav_path), buf.getvalue())


def _degenerate(text):
    """A repetition-hallucination loop: compresses far more than natural text.
    Short strings compress poorly, so require some length before trusting it."""
    b = text.encode("utf-8")
    if len(b) < 60:
        return False
    return len(b) / max(1, len(zlib.compress(b))) > _LOOP_CR


def transcribe(wav_path, pad=False):
    global _iso_ok

    def _call(language, guard):
        with (open(wav_path, "rb") if not pad else contextlib.nullcontext(_padded_wav(wav_path))) as f:
            kwargs = dict(model=MODEL, file=f)
            if language:
                kwargs["language"] = language
            # seed on every request (repro); guard params only on the retry
            kwargs["extra_body"] = {"seed": _SEED, **(guard or {})}
            resp = client.audio.transcriptions.create(**kwargs)
        text = (resp if isinstance(resp, str) else resp.text).strip()
        # vLLM's transcription endpoint may hand back a JSON body ({"text": "..."});
        # unwrap it so the hypothesis is the plain transcript, not serialized JSON.
        if text.startswith("{"):
            try:
                text = json.loads(text).get("text", text)
            except (ValueError, AttributeError):
                pass
        return text

    def _greedy_then_guard(language):
        text = _call(language, None)
        if _GUARD and _degenerate(text):
            retry = _call(language, _GUARD)
            # keep the retry only if it actually broke the loop / shortened the spiral
            if not _degenerate(retry) or len(retry) < len(text):
                print(f"[wer] {os.path.basename(wav_path)}: loop guarded "
                      f"({len(text)}->{len(retry)} ch)", file=sys.stderr)
                text = retry
        return text

    if _iso_ok:
        try:
            return _greedy_then_guard(iso)
        except BadRequestError as e:
            if harness_fault(str(e)):
                raise  # unreadable upload / server out of GPU memory: harness, not language
            # omniASR and fluid-speech-pro answer 400 only for audio they cannot transcribe
            # (omniASR's bad language id is a 422): the clip's failure, scored as maximum error.
            if BACKEND in ("omniasr", "fluid"):
                raise
            # Unsupported language code for this backend (e.g. Whisper rejects some
            # ISO codes) -- stop forcing it and auto-detect for the rest of the lang.
            _iso_ok = False
            print(f"[wer] {lang}: language '{iso}' rejected by {BACKEND}; auto-detecting",
                  file=sys.stderr)
    return _greedy_then_guard(None)


def score(item):
    """Return (row, None) on success, or (None, reason) for an utterance that
    could not be scored -- run_asr records the reason in the .meta sidecar."""
    wav_res_path, text_ref = item
    if not os.path.exists(wav_res_path):
        return None, "missing wav"
    rec = _PREFILTERED.get(os.path.basename(wav_res_path)[:-4])
    if rec:  # an obvious runaway: maximum error, no request
        return None, (f"{RUNAWAY_REASON}: not transcribed -- {rec['duration_s']:.1f} s of "
                      f"audio for a text that needs {rec['expected_s']:.1f} s")
    transcription = None
    last_err = None
    for attempt in range(ASR_RETRIES + 1):
        try:
            transcription = transcribe(wav_res_path).strip()
            break
        except BadRequestError as e:
            last_err = e
            if not harness_fault(str(e)):
                break  # permanent (bad audio/params) -- retrying cannot help
            if attempt < ASR_RETRIES:
                print(f"[wer] {wav_res_path}: "
                      + ("server out of GPU memory" if SERVER_OOM in str(e)
                         else "server could not read the upload")
                      + f" -- retry {attempt + 1}/{ASR_RETRIES}")
                time.sleep(ASR_RETRY_DELAY * (attempt + 1))
        except Exception as e:
            last_err = e
            if attempt < ASR_RETRIES:
                print(f"[wer] {wav_res_path}: {type(e).__name__}: {e} "
                      f"-- retry {attempt + 1}/{ASR_RETRIES}")
                time.sleep(ASR_RETRY_DELAY * (attempt + 1))
    if transcription is None:
        print(f"[wer] {wav_res_path}: {type(last_err).__name__}: {last_err}")
        return None, f"{type(last_err).__name__}: {last_err}"

    if EDGE_PAD:
        n_ref = len(prepare(text_ref, base).split())
        n_hyp = len(prepare(transcription, base).split())
        if n_ref and n_hyp < EDGE_PAD_MIN_SHARE * n_ref:
            try:
                padded = transcribe(wav_res_path, pad=True).strip()
            except Exception as e:  # noqa: BLE001 -- the fallback never fails a clip
                print(f"[wer] {wav_res_path}: edge-pad retry failed: {type(e).__name__}: {e}",
                      file=sys.stderr)
            else:
                n_pad = len(prepare(padded, base).split())
                if n_pad > n_hyp:
                    _EDGE_PADDED[os.path.basename(wav_res_path)[:-4]] = {
                        "n_ref": n_ref, "n_unpadded": n_hyp, "n_padded": n_pad,
                        "unpadded": transcription}
                    transcription = padded

    # NB: the zh traditional->simplified fold happens inside process_one/prepare
    # now, applied to reference AND hypothesis (utils/text_norm.py).
    raw_truth, raw_hypo, wer, subs, dele, inse = process_one(transcription, text_ref, base)
    return f"{wav_res_path}\t{wer}\t{raw_truth}\t{raw_hypo}\t{inse}\t{dele}\t{subs}\n", None


def run_asr(wav_res_text_path, res_path):
    params = []
    with open(wav_res_text_path) as fin:
        for lineno, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split('|')
            if len(parts) == 2:
                wav_res_path, text_ref = parts
            elif len(parts) == 3:
                wav_res_path, _, text_ref = parts
            elif len(parts) == 4:  # for edit
                wav_res_path, _, text_ref, _ = parts
            else:
                raise ValueError(f"{wav_res_text_path}:{lineno}: expected 2-4 |-separated fields, got {len(parts)}")
            params.append((wav_res_path, text_ref))

    prefilter = _prefilter(params)
    _PREFILTERED.clear()
    _EDGE_PADDED.clear()
    if prefilter:
        _PREFILTERED.update(prefilter["items"])
        print(f"[wer] {lang}: obvious-runaway pre-filter "
              + (f"abstained ({prefilter['abstained']})" if prefilter["abstained"] else
                 f"{len(_PREFILTERED)}/{len(params)} clips not sent to the ASR "
                 f"(>= {prefilter['min_s']:.0f} s and >= {prefilter['ratio']:g}x the human "
                 f"rate, {prefilter['n_reference']} reference clips)"), file=sys.stderr)

    n_scored = 0
    failed = []
    with open(res_path, "w") as fout, ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for (wav_res_path, text_ref), (row, reason) in zip(
                params, tqdm(ex.map(score, params), total=len(params))):
            if row:
                n_scored += 1
                fout.write(row)
                fout.flush()
            else:
                failed.append((wav_res_path, text_ref, reason))

        # Maximum-error rows for the failures the audio is responsible for. They go
        # after the transcribed rows rather than in manifest order so that a .raw
        # diff shows them as a block; aggregation is order-independent.
        imputed = [f for f in failed if WER_IMPUTE and imputable(f[2])]
        # An ASR failure on a runaway generation (utils/runaway.py: audio far
        # longer than its text, judged on length, not on the transcript) is
        # labelled as the generation's failure, not as the transcriber's
        # timeout it caused. The row is the same maximum error either way.
        runaways = _runaway_uttids(params) if imputed else set()
        for wav_res_path, text_ref, reason in imputed:
            if os.path.basename(wav_res_path)[:-4] in runaways:
                reason = RUNAWAY_REASON
            fout.write(impute_row(wav_res_path, text_ref, reason))
        fout.flush()

    # Explicit coverage record: the sidecar names every utterance that produced no
    # transcript and says whether it was imputed, and average_wer.py folds
    # n_expected into the .wer N_SCORED:/N_EXPECTED: footer (failing the leaf below
    # SCORE_MIN_COVERAGE). The .raw format itself is untouched -- its parsers
    # (utils/per_uid.py) see rows only.
    with open(res_path + ".meta", "w") as f:
        json.dump({"benchmark_version": BENCHMARK_VERSION, "asr": ASR_STAMP,
                   "n_expected": len(params), "n_transcribed": n_scored,
                   "n_imputed": len(imputed), "n_rows": n_scored + len(imputed),
                   "impute_policy": bool(WER_IMPUTE),
                   # Obvious runaways scored without a request (a subset of
                   # n_imputed), and the rule that named them; None = filter off.
                   "n_prefiltered": len(_PREFILTERED),
                   "prefilter": ({k: v for k, v in prefilter.items() if k != "items"}
                                 if prefilter else None),
                   "asr_request": {"backend": BACKEND, "model": MODEL, "seed": _SEED,
                                   "language": iso},
                   # Clips whose transcript came from the edge-dropout fallback
                   # (silence-padded re-transcription; see EDGE_PAD); None = off.
                   "edge_pad": ({"pad_s": EDGE_PAD_S, "min_share": EDGE_PAD_MIN_SHARE,
                                 "n": len(_EDGE_PADDED), "items": _EDGE_PADDED}
                                if EDGE_PAD else None),
                   "unscored": [{"wav": os.path.basename(w), "reason": r,
                                 "imputed": bool(WER_IMPUTE and imputable(r)),
                                 "runaway": (os.path.basename(w)[:-4] in runaways
                                             or os.path.basename(w)[:-4] in _PREFILTERED),
                                 "prefiltered": os.path.basename(w)[:-4] in _PREFILTERED}
                                for w, _, r in failed]},
                  f, indent=1)

    # Always surface both numbers: how much of the leaf the ASR could actually read
    # (n_scored) and how much is only in the mean as maximum error (len(imputed)).
    # A model that crashes on 30% of utterances should not look good, and one whose
    # output is untranscribable should not look good *by disappearing*.
    n_dropped = len(failed) - len(imputed)
    print(f"[wer] transcribed {n_scored}/{len(params)} utterances"
          + (f" -- {len(imputed)} scored as maximum error (unscoreable audio)" if imputed else "")
          + (f", {len(_PREFILTERED)} of them obvious runaways not sent to the ASR"
             if _PREFILTERED else "")
          + (f" -- {len(_EDGE_PADDED)} transcribed from silence-padded audio (edge dropout)"
             if _EDGE_PADDED else "")
          + (f" -- WARNING: {n_dropped} dropped (harness failure, not imputed)" if n_dropped else ""))


if __name__ == "__main__":
    run_asr(wav_res_text_path, res_path)
