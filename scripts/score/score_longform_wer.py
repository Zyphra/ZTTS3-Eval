#!/usr/bin/env python
"""Chunked WER for multi-minute items (the `oration` family).

    python scripts/score/score_longform_wer.py --data data/<set>/<lang> \
        --decode results/<sys>/<set>/<lang>

`scripts/score/run_wer.py` sends each wav whole to the ASR server, which suits the
<30 s clips of every other set but truncates or times out on 4-7 minute
recordings. This scorer cuts each recording at silence into <= SEG_MAX_S
segments, transcribes every segment through the same server with the same
request settings as run_wer.py, joins the segment transcripts in order and
scores the joined hypothesis against the item's full reference.

Comparability with every other set is the point, so nothing here re-implements
scoring:
  * text prep + per-utterance WER: `utils.text_norm.process_one` -- the exact
    function run_wer.py calls;
  * the `.wer` footer (WER:, WER_L50, WER_CLIP, WER_CI95, N_SCORED:,
    N_EXPECTED:, N_IMPUTED:): `utils.average_wer.main`, the step score_wer runs
    after run_wer.py.
Port of ZTTS1-Eval's scripts/wer_longform.py (segmenter) without its private
copy of the text prep, which predates text_norm's zh traditional->simplified
fold and abjad orthographic fold (identical for `en`).

Outputs, in --decode (the standard names, so every downstream reader works):
  wav_res_ref_text                 scorer input list (`<wav>|<ref>`), as score_wer
  wav_res_ref_text.wer.raw         7-column rows, byte-format of run_wer.py
  wav_res_ref_text.wer.raw.meta    coverage sidecar, schema of run_wer.py
  wav_res_ref_text.wer             average_wer.py output
  wav_res_ref_text.segments.jsonl  per item: segment bounds + per-segment transcript

Failure policy (run_wer.py's, applied per segment): a segment the ASR cannot
read because of the AUDIO (timeout / permanent 400) contributes an empty
transcript, i.e. its words count as deletions; if no segment of an item is
readable the item gets run_wer.py's maximum-error `<UNSCOREABLE:...>` row. An
INFRASTRUCTURE failure (refused connection, upload-parse 400) leaves the item
unscored, so average_wer.py's coverage gate fails the leaf instead of
publishing a harness outage as a model result.

Environment (same names and defaults as run_wer.py): ASR_BASE_URL, ASR_MODEL,
ASR_CONCURRENCY, ASR_RETRIES, ASR_RETRY_DELAY, ASR_TIMEOUT, ASR_SEED,
ASR_REPETITION_PENALTY, ASR_MAX_COMPLETION_TOKENS, ASR_LOOP_COMPRESSION_RATIO,
ASR_GUARD, WHISPER_BASE_URL, WHISPER_MODEL, FLUID_BASE_URL, QWEN_LANGS, WER_IMPUTE.
"""
import argparse
import io
import json
import os
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from openai import BadRequestError, OpenAI

REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)

from utils.average_wer import main as average_wer  # noqa: E402
from utils.runaway import RUNAWAY_REASON, compute as runaway_report  # noqa: E402
from utils.scp import load_scp_items  # noqa: E402
from utils.text_norm import KNOWN_LANGS, base_lang, process_one  # noqa: E402
from utils.benchmark import (ASR_MODELS, BENCHMARK_VERSION, FLUID_MODEL,  # noqa: E402
                             QWEN_LANGS as _QWEN_DEFAULT, asr_backend, asr_stamp)

# --- segmentation (ZTTS1 wer_longform.split_on_silence) ------------------------
SEG_TARGET_S = 25.0   # preferred cut point
SEG_MAX_S = 28.0      # hard ceiling per request
SEG_MIN_S = 15.0      # never cut before this far into a segment
HOP_S = 0.02
SIL_FLOOR_DB = -40.0  # frame RMS relative to the loudest frame
SCORER_VERSION = "longform-wer-chunked-v1"


def split_on_silence(wav, sr, target_s=SEG_TARGET_S, max_s=SEG_MAX_S, min_s=SEG_MIN_S,
                     hop_s=HOP_S, sil_floor_db=SIL_FLOOR_DB):
    """(start, end) sample spans covering `wav`, each <= max_s, cut at quiet frames.

    Within [start + min_s, start + max_s] the silent frame closest to
    start + target_s is the cut; with no silent frame there, cut at max_s.
    """
    hop = max(1, int(sr * hop_s))
    n = len(wav)
    if n == 0:
        return []
    nfr = -(-n // hop)
    padded = np.zeros(nfr * hop, dtype=np.float64)
    padded[:n] = wav
    rms = np.sqrt((padded.reshape(nfr, hop) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms / max(rms.max(), 1e-6) + 1e-12)
    silent = np.flatnonzero(db < sil_floor_db)

    spans, start = [], 0
    while start < n:
        hard = start + int(max_s * sr)
        if hard >= n:
            spans.append((start, n))
            break
        ideal = start + int(target_s * sr)
        lo, hi = (start + int(min_s * sr)) // hop, hard // hop
        cand = silent[(silent >= lo) & (silent < hi)]
        cut = int(cand[np.argmin(np.abs(cand * hop - ideal))]) * hop if cand.size else hard
        spans.append((start, cut))
        start = cut
    return spans


# --- ASR client: the request settings of scripts/score/run_wer.py ----------------------
# run_wer.py is a script (argv + run at import), so its client cannot be
# imported; these mirror its routing, language hint, seed, loop guard, retry and
# imputation rules one for one. Keep them in step with run_wer.py.
WER_IMPUTE = os.environ.get("WER_IMPUTE", "1") != "0"
IMPUTE_REASONS = ("missing wav", "APITimeoutError", "BadRequestError")
UPLOAD_PARSE_ERROR = "error parsing the body"
QWEN_LANG_HINT = {"en": "en", "zh": "zh", "de": "de", "es": "es", "fr": "fr",
                  "it": "it", "ja": "ja", "ko": "ko", "ru": "ru"}
QWEN_LANGS = set((os.environ.get("QWEN_LANGS") or " ".join(sorted(_QWEN_DEFAULT))).split())
ASR_ROUTING = os.environ.get("ASR_ROUTING", "1") != "0"
# run_wer.py lists every KNOWN_LANGS code; all map to themselves except these two.
WHISPER_LANG_ALIAS = {"fil": "tl", "nb": "no"}


def _env_num(name, cast, default=None):
    v = os.environ.get(name, "").strip()
    return cast(v) if v else default


def imputable(reason):
    """Is this failure a property of the generated audio (vs of the harness)?"""
    return (bool(reason) and reason.split(":")[0].strip() in IMPUTE_REASONS
            and UPLOAD_PARSE_ERROR not in reason)


def _revision(backend, model):
    """run_wer.py's: the pinned revision when the served model is the pinned one."""
    env = os.environ.get({"whisper": "WHISPER_REVISION", "fluid": "FLUID_REVISION"}
                         .get(backend, "ASR_REVISION"))
    if env:
        return env
    pinned_id, pinned_rev = ASR_MODELS[backend]
    return pinned_rev if model == pinned_id else "unpinned"


class Transcriber:
    def __init__(self, base):
        whisper_url = os.environ.get("WHISPER_BASE_URL", "")
        expected = asr_backend(base, QWEN_LANGS)
        if expected == "omniasr":
            sys.exit(f"[lfwer] {base}: an omniASR language; the chunked scorer serves "
                     "Qwen3-ASR / Whisper / fluid-speech-pro only")
        fluid_url = os.environ.get("FLUID_BASE_URL", "")
        if ASR_ROUTING and expected == "fluid" and not fluid_url:
            sys.exit(f"[lfwer] ERROR: {base} routes to {FLUID_MODEL} but FLUID_BASE_URL is "
                     "unset; start it via scripts/score/serve_asr.sh (maybe_start_fluid) "
                     "or set ASR_ROUTING=0 (all-Qwen, not comparable to published numbers)")
        if ASR_ROUTING and expected == "whisper" and not whisper_url:
            sys.exit(f"[lfwer] ERROR: {base} routes to Whisper-large-v3 but WHISPER_BASE_URL "
                     "is unset; start it via scripts/score/serve_asr.sh (maybe_start_whisper) "
                     "or set ASR_ROUTING=0 (all-Qwen, not comparable to published numbers)")
        if ASR_ROUTING and expected == "fluid":
            # language-detecting and without sampling knobs: no hint, no loop-guard retry
            self.backend, url, self.model, self.iso = "fluid", fluid_url, FLUID_MODEL, None
        elif ASR_ROUTING and expected == "whisper":
            self.backend, url = "whisper", whisper_url
            self.model = os.environ.get("WHISPER_MODEL", "openai/whisper-large-v3")
            self.iso = (WHISPER_LANG_ALIAS.get(base, base) if base in KNOWN_LANGS
                        else None)
        else:
            self.backend = "qwen"
            url = os.environ.get("ASR_BASE_URL", "http://127.0.0.1:8000/v1")
            self.model = os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
            self.iso = QWEN_LANG_HINT.get(base)
        self.stamp = asr_stamp(self.backend, self.model, _revision(self.backend, self.model))
        self.iso_ok = self.iso is not None
        self.retries = int(os.environ.get("ASR_RETRIES", "2"))
        self.retry_delay = float(os.environ.get("ASR_RETRY_DELAY", "2.0"))
        self.seed = _env_num("ASR_SEED", int, 0)
        self.loop_cr = _env_num("ASR_LOOP_COMPRESSION_RATIO", float, 2.4)
        rep = _env_num("ASR_REPETITION_PENALTY", float, 1.2)
        maxtok = _env_num("ASR_MAX_COMPLETION_TOKENS", int, 256)
        self.guard = ({"repetition_penalty": rep, "max_completion_tokens": maxtok}
                      if (os.environ.get("ASR_GUARD", "1") != "0" and rep and rep > 1.0
                          and self.backend in ("qwen", "whisper"))
                      else {})
        # run_wer.py's default: the in-order fluid server's wall time is mostly queueing
        self.client = OpenAI(base_url=url, api_key="EMPTY",
                             timeout=float(os.environ.get("ASR_TIMEOUT")
                                           or (1800 if self.backend == "fluid" else 60)),
                             max_retries=0)
        print(f"[lfwer] backend={self.backend} url={url} model={self.model} "
              f"lang_force={self.iso or 'auto'} seed={self.seed} guard={self.guard or 'OFF'}",
              file=sys.stderr)

    def _degenerate(self, text):
        b = text.encode("utf-8")
        return len(b) >= 60 and len(b) / max(1, len(zlib.compress(b))) > self.loop_cr

    def _call(self, audio, language, guard):
        kwargs = dict(model=self.model, file=("segment.wav", audio, "audio/wav"),
                      extra_body={"seed": self.seed, **(guard or {})})
        if language:
            kwargs["language"] = language
        resp = self.client.audio.transcriptions.create(**kwargs)
        text = (resp if isinstance(resp, str) else resp.text).strip()
        if text.startswith("{"):
            try:
                text = json.loads(text).get("text", text)
            except (ValueError, AttributeError):
                pass
        return text

    def _greedy_then_guard(self, audio, language):
        text = self._call(audio, language, None)
        if self.guard and self._degenerate(text):
            retry = self._call(audio, language, self.guard)
            if not self._degenerate(retry) or len(retry) < len(text):
                text = retry
        return text

    def _transcribe(self, audio):
        if self.iso_ok:
            try:
                return self._greedy_then_guard(audio, self.iso)
            except BadRequestError as e:
                if UPLOAD_PARSE_ERROR in str(e):
                    raise
                self.iso_ok = False
                print(f"[lfwer] language '{self.iso}' rejected by {self.backend}; "
                      "auto-detecting", file=sys.stderr)
        return self._greedy_then_guard(audio, None)

    def __call__(self, audio):
        """(transcript, None) or (None, reason) after run_wer.py's retry policy."""
        last = None
        for attempt in range(self.retries + 1):
            try:
                return self._transcribe(audio).strip(), None
            except BadRequestError as e:
                last = e
                if UPLOAD_PARSE_ERROR not in str(e):
                    break
            except Exception as e:  # noqa: BLE001 -- recorded, then classified
                last = e
            if attempt < self.retries:
                time.sleep(self.retry_delay * (attempt + 1))
        return None, f"{type(last).__name__}: {last}"


# --- rows ------------------------------------------------------------------------
def raw_row(wav_path, ref, hyp, base):
    """One `.wer.raw` row, the format scripts/score/run_wer.py's score() writes."""
    raw_truth, raw_hypo, wer, subs, dele, inse = process_one(hyp, ref, base)
    return f"{wav_path}\t{wer}\t{raw_truth}\t{raw_hypo}\t{inse}\t{dele}\t{subs}\n"


def impute_row(wav_path, ref, reason, base):
    """run_wer.py's maximum-error row for an item the ASR could not read at all."""
    try:
        raw_truth, _, wer, subs, dele, inse = process_one("", ref, base)
    except Exception:  # noqa: BLE001 -- never let imputation break a scoring run
        raw_truth, wer, subs, dele, inse = ref, 1.0, 0.0, 1.0, 0.0
    if not (isinstance(wer, float) and wer > 0):
        wer, subs, dele, inse = 1.0, 0.0, 1.0, 0.0
    tag = f"<UNSCOREABLE:{reason.split(':')[0].strip().replace(' ', '_')}>"
    return f"{wav_path}\t{wer}\t{raw_truth}\t{tag}\t{inse}\t{dele}\t{subs}\n"


def transcribe_item(asr, wav_path):
    """(sr, duration_s, segments) for one recording, segments transcribed in order.

    Each segment record is {k, start_s, end_s, hyp, error}; `hyp` is None and
    `error` the failure reason when the ASR could not read it.
    """
    wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    segs = []
    for k, (a, b) in enumerate(split_on_silence(wav, sr)):
        buf = io.BytesIO()
        sf.write(buf, wav[a:b], sr, format="WAV", subtype="PCM_16")
        text, reason = asr(buf.getvalue())
        segs.append({"k": k, "start_s": round(a / sr, 3), "end_s": round(b / sr, 3),
                     "hyp": text, "error": reason})
    return sr, len(wav) / sr, segs


def score_leaf(data_dir, decode_dir):
    data_dir, decode_dir = str(data_dir), str(decode_dir)
    leaf = os.path.basename(os.path.normpath(data_dir))
    base = base_lang(leaf)
    refs = load_scp_items(os.path.join(data_dir, "text"))
    wav_dir = os.path.join(decode_dir, "wavs")

    # Scorer input list, built exactly as scripts/score/get_wav_res_ref_text.py does
    # (missing wavs are dropped here and reported, as in the standard pipeline).
    manifest = os.path.join(decode_dir, "wav_res_ref_text")
    items = [(os.path.join(wav_dir, u + ".wav"), u, t) for u, t in refs
             if os.path.exists(os.path.join(wav_dir, u + ".wav"))]
    with open(manifest, "w") as f:
        for wav_path, _, text in items:
            f.write(f"{wav_path}|{text}\n")
    n_missing = len(refs) - len(items)
    print(f"[wav_res_ref_text] kept {len(items)}/{len(refs)} utterances"
          + (f" -- WARNING: {n_missing} missing wavs in {wav_dir}" if n_missing else ""))

    asr = Transcriber(base)
    # Items in parallel (ASR_CONCURRENCY, as run_wer.py), segments of one item in
    # order, so at most one recording per worker is held in memory.
    workers = int(os.environ.get("ASR_CONCURRENCY", "16"))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        transcribed = list(ex.map(lambda it: transcribe_item(asr, it[0]), items))

    res_path = os.path.join(decode_dir, "wav_res_ref_text.wer.raw")
    seg_path = os.path.join(decode_dir, "wav_res_ref_text.segments.jsonl")
    rows, failed, audit = [], [], []
    for (wav_path, uid, ref), (sr, dur, segs) in zip(items, transcribed):
        bad = [s["error"] for s in segs if s["hyp"] is None]
        infra = next((r for r in bad if not imputable(r)), None)
        hyp = " ".join(s["hyp"] for s in segs if s["hyp"])
        if infra is not None:
            status = "unscored"
            failed.append((wav_path, ref, infra))
        elif segs and len(bad) == len(segs):
            status = "imputed" if WER_IMPUTE else "unscored"
            failed.append((wav_path, ref, bad[0]))
        else:
            status = "scored"
            rows.append(raw_row(wav_path, ref, hyp, base))
        audit.append({"uttid": uid, "wav": wav_path, "sr": sr, "duration_s": round(dur, 3),
                      "n_segments": len(segs), "n_failed_segments": len(bad),
                      "status": status, "hyp": hyp, "segments": segs})
        print(f"[lfwer] {uid}: {dur:.1f}s {len(segs)} segs bad={len(bad)} {status}",
              file=sys.stderr)

    imputed = [f for f in failed if WER_IMPUTE and imputable(f[2])]
    # As in run_wer.py: an ASR failure on a runaway generation (utils/runaway.py,
    # judged per harness unit) is labelled as the generation's failure.
    runaways = set()
    if imputed:
        try:
            rep = runaway_report(decode_dir, {uid: ref for _, uid, ref in items})
            runaways = {u for u, r in (rep or {}).get("items", {}).items() if r["runaway"]}
        except Exception as e:  # noqa: BLE001 -- labelling never breaks a scoring run
            print(f"[lfwer] runaway report unavailable: {e}", file=sys.stderr)
    with open(res_path, "w") as fout:
        fout.writelines(rows)
        for wav_path, ref, reason in imputed:
            if os.path.basename(wav_path)[:-4] in runaways:
                reason = RUNAWAY_REASON
            fout.write(impute_row(wav_path, ref, reason, base))
    with open(res_path + ".meta", "w") as f:
        json.dump({"benchmark_version": BENCHMARK_VERSION, "asr": asr.stamp,
                   "n_expected": len(items), "n_transcribed": len(rows),
                   "n_imputed": len(imputed), "n_rows": len(rows) + len(imputed),
                   "impute_policy": bool(WER_IMPUTE),
                   "unscored": [{"wav": os.path.basename(w), "reason": r,
                                 "imputed": bool(WER_IMPUTE and imputable(r)),
                                 "runaway": os.path.basename(w)[:-4] in runaways}
                                for w, _, r in failed],
                   "scorer": SCORER_VERSION,
                   "segmenter": {"target_s": SEG_TARGET_S, "max_s": SEG_MAX_S,
                                 "min_s": SEG_MIN_S, "hop_s": HOP_S,
                                 "sil_floor_db": SIL_FLOOR_DB}},
                  f, indent=1)
    with open(seg_path, "w") as f:
        for rec in audit:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_dropped = len(failed) - len(imputed)
    print(f"[lfwer] transcribed {len(rows)}/{len(items)} items"
          + (f" -- {len(imputed)} scored as maximum error" if imputed else "")
          + (f" -- WARNING: {n_dropped} dropped (harness failure, not imputed)"
             if n_dropped else ""))
    if not rows and not imputed:
        sys.exit(f"error: nothing scored in {decode_dir}")
    average_wer(res_path, os.path.join(decode_dir, "wav_res_ref_text.wer"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="set dir data/<set>/<lang> (needs 'text')")
    ap.add_argument("--decode", required=True,
                    help="decode leaf results/<sys>/<set>/<lang> (needs wavs/)")
    args = ap.parse_args(argv)
    if not os.path.isfile(os.path.join(args.data, "text")):
        ap.error(f"no 'text' in {args.data}")
    if not os.path.isdir(os.path.join(args.decode, "wavs")):
        ap.error(f"no wavs/ in {args.decode}")
    score_leaf(args.data, args.decode)


if __name__ == "__main__":
    main()
