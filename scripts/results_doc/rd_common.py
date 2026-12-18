#!/usr/bin/env python3
"""Shared constants + helpers for the results_doc builders and plots.

One place for the things that used to drift as per-file copies:

  - the model display-label map (`MODEL_LABEL` / `label()`), previously
    diverging variants across gen_md.py, build_mpm_dist.py,
    build_reliability.py, and the scripts/plot_* files;
  - system discovery from the results tree (`discover_systems()`):
    hard-coded model lists are how caches came to silently hold only stale
    baselines;
  - the language display order (`ordered_langs()`), derived from the frozen
    baskets in utils/benchmark.py, previously seven diverging hard-coded lists;
  - the reference-row test (`is_reference()`: gt_*, whisper_*, codec_*) and which
    reference rows' prompt similarity is the held-out one (`spk_is_heldout()`).
  Atomic JSON writes live in utils/atomic.py.
"""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
RESULTS_ROOT = os.path.join(REPO, "results")

from utils.benchmark import CLEAN_LANGS, CODEC_PREFIX, ITW_LANGS, REFERENCE_PREFIXES  # noqa: E402

# --- model labels -----------------------------------------------------------
# Optional pretty labels for well-known public models; any other model is shown
# with its results/ directory name minus the omni_ engine prefix. The zonos2_
# prefix is deliberately NOT stripped: the variant name alone ("accurate",
# "expressive", ...) is meaningless out of context. The two ground-truth
# baselines get distinct labels so tables that show both stay unambiguous.
MODEL_LABEL = {
    "omni_fish-s2-pro": "fish-s2-pro",
    "omni_qwen3-tts-1.7b": "qwen3-1.7b",
    "omni_qwen3-tts-0.6b": "qwen3-0.6b",
    "omni_voxcpm2": "voxcpm2",
    "omni_voxtral-tts": "voxtral",
    "omni_moss-tts-nano": "moss-nano",
    # The native upstream recipe keeps its transcript; without a label of its own it would
    # read as the no-transcript twin of `omnivoice-reftext` (and collide with
    # `omni_omnivoice`, whose label is also "omnivoice").
    "omnivoice": "omnivoice-native",
    "gemini_3.1-flash": "gemini-3.1-flash",
    "cartesia_sonic-3.5": "cartesia-sonic-3.5",
    "elevenlabs_v3": "elevenlabs-v3",
    "inworld_2": "inworld",
    "elevenlabs_v4_clone": "elevenlabs-v4",
    "cartesia_sonic-3.6_clone": "cartesia-sonic-3.6",
    "inworld_2_clone": "inworld-tts-2",
    "fish_s3-pro_clone": "fish-s3-pro",
    "gemini_3.8-flash": "gemini-3.8-flash",
    "gt_clean": "gt (clean)",
    "gt_in-the-wild": "gt (in-the-wild)",
    "whisper_clean": "whisper (clean)",
    "whisper_in-the-wild": "whisper (in-the-wild)",
}


def label(model_dir):
    """Display label for a results/ model directory name."""
    if model_dir in MODEL_LABEL:
        return MODEL_LABEL[model_dir]
    if model_dir.startswith(CODEC_PREFIX):
        return "codec:" + model_dir[len(CODEC_PREFIX):].replace("_", "-")
    for pre in ("omni_", "gt_"):
        if model_dir.startswith(pre):
            return model_dir[len(pre):]
    return model_dir


# --- reference rows -----------------------------------------------------------
# gt_<task> (the real recordings), whisper_<task> (ASR diagnostics) and codec_<id> (the
# real recordings through an audio codec, scripts/gen/resynthesize_codec.py) are
# references: shown beside the systems as marked rows or rules, never ranked, indexed or
# fitted as a system. One test, so every builder and the explorer agree on the set.
def is_reference(model_dir):
    """True for a gt_*, whisper_* or codec_* results/ dir."""
    return model_dir.startswith(REFERENCE_PREFIXES)


def spk_is_heldout(model_dir, task):
    """True when a row's audio IS the speaker's held-out recording: the real ITW target
    (gt_in-the-wild) or a codec resynthesis of it (codec_* on an in-the-wild* task, which
    resynthesizes target_wav.scp). Its similarity to the prompt (`spk`) is then the
    held-out similarity (`spk_xutt`); such leaves have no separate xutt pass."""
    if model_dir == "gt_in-the-wild":
        return True
    return model_dir.startswith(CODEC_PREFIX) and task.startswith("in-the-wild")


# --- conditioning classes ---------------------------------------------------
# What each system is actually conditioned on. This is HARNESS POLICY, not a
# model property alone, and it differs per system — derived from the generation
# code, not from model cards:
#   - scripts/gen/omni_models.sh reftext_policy(): which vLLM-Omni clone models get
#     `--no-ref-text` (audio-only) vs keep the reference transcript;
#   - scripts/gen/generate_omni.py: `--x-vector-only` sets x_vector_only_mode=True
#     (the qwen3-tts Base task requires it to accept --no-ref-text);
#   - scripts/gen/generate_zonos2.py: audio-only clone via speaker_audio_base64,
#     fixed --seed 0, vendor sampling temperature 1.15;
#   - the native generate_*.py recipes (kokoro/neutts/vibevoice/moss/cosyvoice).
#
# Classes:
#   with-transcript : clone conditioned on ref wav + its transcript
#   no-transcript   : clone conditioned on ref wav audio only
#   x-vector        : clone via speaker embedding only (x_vector_only_mode)
#   preset          : fixed built-in voice — NOT cloning the prompt speaker
#
# Seeding note: zonos2_* and zonos3-mini_* run with a fixed seed (0); the vLLM-Omni-served
# systems pass no seed/temperature (generate_omni.py defaults are None), i.e.
# unseeded server-default sampling; native recipes note their own defaults. Hosted APIs:
# elevenlabs_* send seed 0 (provider best-effort); the other hosted APIs expose no seed.
CONDITIONS = {
    # zonos2 server (scripts/gen/generate_zonos2.py): audio-only clone.
    "zonos2_accurate": ("no-transcript",
                        "audio-only clone; accurate_mode=true, which is also the server default: the "
                        "reading-family sets (filed under `zonos2` until 2026-12-07) leave the field "
                        "unset; seed 0, temp 1.15 vendor sampling"),
    "zonos2_expressive": ("no-transcript",
                          "audio-only clone; accurate_mode=false; seed 0, temp 1.15 vendor sampling"),
    # ZONOS3 Mini = the round-2 GRPO checkpoint (ZONOS3 Mini release checkpoint), via a
    # minisgl server (scripts/gen/generate_zonos3.py -> /tts/generate): audio-only clone. The sets once
    # filed under zonos3-rate30-20k-rl-stage1{,-notn}_<mode> are these systems (unified 2026-12-07).
    "zonos3-mini_reference": ("no-transcript",
                              "round-2 GRPO checkpoint (zonos3-rate30-20k-rl-stage1); "
                              "minisgl server, raw reference prefix (speaker_mode=reference), no transcript; seed 0, "
                              "T 0.75 top-k 80 top-p 0.69, rep 96×2.4, CFG 1, 0.2 s silence prefill, "
                              "server TN for en zh de es fr it pt ja ko"),
    "zonos3-mini_embedding": ("x-vector",
                              "minisgl server, ownmect_s2 speaker embedding only (speaker_mode=embedding), "
                              "no transcript; checkpoint and sampling as zonos3-mini_reference"),
    "zonos3-mini-notn_reference": ("no-transcript",
                                   "as zonos3-mini_reference with the server's text normalizer off (text sent raw)"),
    "zonos3-mini-notn_embedding": ("x-vector",
                                   "as zonos3-mini_embedding with the server's text normalizer off (text sent raw)"),
    "zonos3-small_reference": ("no-transcript",
                               "ZONOS3-Small (step 280.5k, 61.4B MoE / 4.1B active) via zonos3.Engine q8 "
                               "(commit 1b2dd06): chat_format v1 TTS turn, refcomp reference prefix "
                               "(prompt <=30 s), no transcript; seed 0, T 0.75 top-k 80 top-p 0.69, "
                               "rep 96x2.4 on 6 cb, CFG 1, no TN"),
    # NOT the ZONOS3 Mini weights: the 60k-step checkpoint of the fine-tune run (lm/mect_60k of the
    # 2026-10-22 release package), the last point of the zonos3-mini-step<N>k series. Its leaves were
    # filed under zonos3-mini_<mode> until 2026-12-07.
    "zonos3-mini-step60k_reference": ("no-transcript",
                                      "the 60k-step fine-tune checkpoint (lm/mect_60k), not the ZONOS3 Mini "
                                      "weights; in-process, raw reference prefix, no transcript; seed 0, "
                                      "T 0.75 top-k 80 top-p 0.69, rep 96×2.4 on 6 cb, 0.2 s silence prefill, "
                                      "runtime TN"),
    "zonos3-mini-step60k-notn_reference": ("no-transcript",
                                           "as zonos3-mini-step60k_reference with the runtime text normalizer "
                                           "off (the roster system `zonos3_notn` until 2026-12-07)"),
    "zonos3-mini-step60k_embedding": ("x-vector",
                                      "the 60k-step fine-tune checkpoint (lm/mect_60k), ownmect_s2 speaker "
                                      "embedding only; teacher-forced likelihood only, no generated audio"),
    # Continuation in-process (no server: /tts/generate cannot prefill the prompt's frames).
    "zonos3-mini-reftext_embedding": ("with-transcript",
                                      "in-process TTSLLM (scripts/gen/generate_zonos3_reftext.py): prompt "
                                      "transcript + target text, the prompt's codec frames (edge "
                                      "silence trimmed, top_db 35; last 2 frames, the clip's end-of-file "
                                      "edge, dropped) prefilled after the 0.2 s silence "
                                      "prefill (output = audio after the prefill), plus the ownmect_s2 "
                                      "speaker embedding of the untrimmed prompt; checkpoint and sampling "
                                      "as zonos3-mini_reference"),
    # vLLM-Omni served (scripts/gen/omni_models.sh reftext_policy + generate_omni.py);
    # all unseeded, server-default sampling.
    "omni_voxcpm2": ("no-transcript", "--no-ref-text (reftext_policy); unseeded server defaults"),
    "omni_omnivoice": ("no-transcript", "--no-ref-text (reftext_policy); unseeded server defaults"),
    "omni_qwen3-tts-0.6b": ("x-vector",
                            "--no-ref-text --x-vector-only → x_vector_only_mode=True; unseeded server defaults"),
    "omni_qwen3-tts-1.7b": ("x-vector",
                            "--no-ref-text --x-vector-only → x_vector_only_mode=True; unseeded server defaults"),
    "omni_omnivoice-reftext": ("with-transcript",
                               "vLLM-Omni port, ref_text kept; unseeded server defaults. Not upstream's "
                               "conditioning: the language tag is the request string ('English' for every "
                               "language outside a 12-name table, 'Chinese' for Cantonese; upstream uses "
                               "its language ID), clip length is set from the text alone at a fixed rate "
                               "per character (upstream paces it on the reference), no silence handling of "
                               "the reference or the output; float32; the 16 kHz reference is upsampled "
                               "with torchaudio's default filter (upstream: librosa), which alone accounts "
                               "for +1.2 speaker similarity and +0.05 SOTA-MOS against the native recipe on "
                               "Clean hu (300 matched clips). Cantonese is the outlier: 26.7% WER against "
                               "10.9% for the native recipe on the same 300 clips (about 4 points from the "
                               "clip-length rule, none from the tag, the rest not isolated)"),
    "omni_qwen3-tts-0.6b-reftext": ("with-transcript",
                                    "same weights as qwen3-tts-0.6b, ref_text kept (separate key); unseeded server defaults"),
    "omni_qwen3-tts-1.7b-reftext": ("with-transcript",
                                    "same weights as qwen3-tts-1.7b, ref_text kept (separate key); unseeded server defaults"),
    "omni_voxcpm2-reftext": ("with-transcript",
                             "same weights as voxcpm2, ref_text kept (separate key); unseeded server defaults"),
    "omni_fish-s2-pro": ("with-transcript",
                         "ref_text kept (server rejects no-ref-text); no seed sent, server defaults (T 0.8 "
                         "top-k 30 top-p 0.9). The deploy config's default seed 42 reaches only the "
                         "semantic-token sampler and does not fix the audio: the same 12 clips generated "
                         "twice share no waveform (correlation 0.00). Clean was served at 32 concurrent "
                         "sequences, in-the-wild at the shipped 4 (same WER, similarity and MOS on 240 "
                         "matched clips)"),
    "omni_glm-tts": ("with-transcript",
                     "ref_text kept (default policy, no-ref-text unverified); unseeded server defaults"),
    "omni_higgs-audio-v3": ("with-transcript",
                            "ref_text kept (upstream prescribes ref_audio + ref_text); unseeded server defaults"),
    "omni_drama-3": ("with-transcript",
                     "ref_text kept (server requires ref_audio + ref_text); vllm-omni 0.32.0 on vllm "
                     "0.32.0; unseeded server defaults (T 1.0 top-k 30 top-p 0.9)"),
    "omni_breeze-tts-2": ("with-transcript",
                          "ref_text kept (server requires it); vllm-omni 0.32.0 breeze_tts_2_throughput "
                          "profile (32 concurrent); server sampling T 0.9 top-k 50 rep 1.1, CFG 1, seed 42 "
                          "per request; en zh only"),
    "omni_voxtral-tts": ("preset", "preset mode (task_type=CustomVoice); unseeded server defaults"),
    # Upstream SGLang-Omni adapter server (scripts/gen/generate_audio8.py -> /v1/audio/speech).
    "audio8-tts-realistic-0.6b": ("with-transcript",
                                  "SGLang-Omni adapter (Audio8_TTS@4eb54a6, sglang-omni@68a5723); prompt wav + "
                                  "transcript; T 0.8 top-p 0.95 top-k 50, ≤1024 frames; unseeded server sampling"),
    # Native in-process recipes.
    "omnivoice": ("with-transcript",
                  "native upstream (omnivoice==0.1.4, generate_omnivoice.py), as omnivoice-infer-batch: "
                  "prompt wav + transcript, upstream language ID, float16, length-sorted batches of up "
                  "to 1000 s; upstream defaults (32 steps, guidance 2.0, reference and output silence "
                  "handling, reference resampled with librosa); unseeded"),
    "cosyvoice3": ("with-transcript",
                   "native upstream; prompt wav + transcript (endofprompt-terminated system prompt; ja→katakana)"),
    "ming-3.0-tts-0.5b": ("with-transcript",
                          "native upstream (Ming-3.0-tts@a39b806, generate_ming3.py); prompt wav + transcript + "
                          "CAM++ speaker embedding, raw text; greedy text decoding, CFG 2.0, sigma 0.25, seed "
                          "1895 per utt; zh en de es fr ja ko only"),
    "ming-3.0-tts-tiny": ("with-transcript",
                          "native upstream (Ming-3.0-tts@a39b806, generate_ming3.py; seed / multilingual "
                          "tasks); prompt wav + transcript, raw text; formal settings CFG 2.0, temp 0, 10 flow "
                          "steps, sigma 0.25, seed 1234 per utt; zh en de es fr ja ko only"),
    # Same runs on prompts with edge silence trimmed (librosa top_db 35, generate_ming3.py
    # --trim-prompt): Ming continues from the prompt's tail and mostly emits ~0.3 s of
    # silence on the FLEURS-R prompts' trailing silence. Harness change for Ming only.
    "ming-3.0-tts-0.5b-trim": ("with-transcript",
                               "as ming-3.0-tts-0.5b, prompt wav edge silence trimmed (top_db 35) before "
                               "encoding"),
    "ming-3.0-tts-tiny-trim": ("with-transcript",
                               "as ming-3.0-tts-tiny, prompt wav edge silence trimmed (top_db 35) before "
                               "encoding"),
    "moss-tts": ("no-transcript",
                 "audio-only clone (generate_moss_tts.py, no transcript); temp 0.9 reference-app sampling"),
    "moss-tts-v1.5": ("no-transcript",
                      "audio-only clone (generate_moss_tts.py, no transcript); temp 0.9 reference-app sampling"),
    "moss-tts-local": ("no-transcript",
                       "audio-only clone (generate_moss_tts.py, no transcript); temp 0.9 reference-app sampling"),
    "moss-tts-local-v1.5": ("no-transcript",
                            "audio-only clone (generate_moss_tts.py, no transcript); temp 0.9 reference-app sampling"),
    "vibevoice-1.5b": ("no-transcript",
                       "voice-prompt clone (voice_samples=[ref wav], no transcript); cfg 1.3, 10 DDPM steps"),
    "vibevoice-7b": ("no-transcript",
                     "voice-prompt clone (voice_samples=[ref wav], no transcript); cfg 1.3, 10 DDPM steps"),
    "pocket-tts": ("no-transcript",
                   "official pocket-tts 4.0.1 on CPU, kyutai/pocket-tts@db04f0e6 default model per language "
                   "(6-layer); audio-only clone of the prompt wav; temp 0.3, EOS -4, torch seed 42 per utt; "
                   "en fr de pt it es only"),
    "kokoro": ("preset", "built-in voice per language; prompt wav ignored"),
    "phonon-40m-multilingual": ("preset",
                                "ptts 0.6.0 Rust runtime, q8 GGUF, CPU; gradium/phonon-voices catalog voice of "
                                "the utterance's language, deterministic per-utt rotation (no local cloning); "
                                "runtime text normalization; temp 0.3, default seed; en fr de es pt only"),
    "neutts-2e": ("preset", "4 fixed speakers, deterministic per-utt rotation; prompt wav ignored"),
    "vibevoice-rt-0.5b": ("preset", "preset speaker embeddings, per-utt rotation; prompt wav ignored"),
    # Hosted APIs (scripts/gen/generate_{elevenlabs_clone,cartesia,inworld,fish,gemini}.py)
    "elevenlabs_v4_clone": ("no-transcript",
                            "hosted API eleven_v4 via /v1/text-to-dialogue; per-utterance instant voice clone "
                            "of the prompt wav (no transcript, no denoise), deleted after use; language_code "
                            "sent (nb→no, tl→fil); seed 0 (provider best-effort); wav_24000"),
    "cartesia_sonic-3.6_clone": ("no-transcript",
                                 "hosted API sonic-3.6-2026-08-27 (/tts/bytes, Cartesia-Version 2026-08-14); "
                                 "per-utterance instant clone of the prompt wav (no transcript), deleted after "
                                 "use; language sent where supported (nb→no, fil→tl; ca/fa unsupported: clone "
                                 "language en, none sent); provider-default sampling"),
    "inworld_2_clone": ("no-transcript",
                        "hosted API inworld-tts-2 (/tts/v1/voice); per-utterance instant voice clone of the "
                        "prompt wav (no transcription; TTS-2 cloning ignores it), deleted after use; language "
                        "+ clone languageCode sent (tl→fil); deliveryMode default (BALANCED); LINEAR16"),
    "fish_s3-pro_clone": ("with-transcript",
                          "hosted API s3-pro (POST /v1/tts, MessagePack); the prompt wav and its "
                          "transcript sent inline with every request (the API requires both; no voice "
                          "stored on the account); `language` sent for text normalization where S3 Pro "
                          "has a normalizer (en zh ja ko es fr de pt ru ar hi); service-set sampling, "
                          "default latency mode (balanced), no seed exposed; wav 44.1 kHz"),
    "gemini_3.8-flash": ("preset",
                         "hosted API gemini-3.8-flash-tts (generateContent); 30 prebuilt voices, deterministic "
                         "per-utt rotation; prompt wav ignored (voice replication requires a consent "
                         "recording from the same speaker); language auto-detected"),
}

# Result-table markers per class (with-transcript is the unmarked default).
COND_MARKER = {"no-transcript": "†", "x-vector": "◇", "preset": "‡"}
COND_LEGEND = ("† = no-transcript clone (audio-only) · ◇ = x-vector-only clone · "
               "‡ = preset voice (not cloning the prompt) · unmarked = ref transcript given. "
               "See §1b.")


def condition(model_dir):
    """(class, provenance) for a results/ model dir, or None (reference rows: gt_*,
    whisper_*, codec_*).

    Prefix fallbacks cover experiment variants that share a base recipe
    (zonos2_*/spkcfg_* request-field variants, jdit-tts* internal checkpoints,
    moss-tts variants without an explicit entry).
    """
    if model_dir in CONDITIONS:
        return CONDITIONS[model_dir]
    if is_reference(model_dir):
        return None
    if model_dir.startswith(("zonos2_", "spkcfg_")):
        return ("no-transcript",
                "zonos2 experiment variant: audio-only clone, seed 0; variant request fields differ")
    if model_dir.startswith("jdit-tts"):
        return ("internal", "internal checkpoint; conditioning not recorded in this repo")
    if model_dir.startswith("moss-tts"):
        return ("no-transcript", "audio-only clone (generate_moss_tts.py, no transcript)")
    if model_dir.startswith("zonos3-final-step"):
        return ("no-transcript",
                "ZONOS3-Large pretraining run (61.4B MoE / 4.1B active) training checkpoint via the ZONOS3 runtime (zonos3.Engine on "
                "one GPU, artifact from zonos3.convert: dense bf16, experts int8 per-row; step 48400 via the training "
                "LMTransformer, legacy training-forward runtime, retired): chat_format v1 TTS turn, refcomp "
                "reference prefix (x_tts 2, prompt ≤30 s), no transcript; seed 0, T 0.75 top-k 80 top-p 0.69, "
                "rep 96×2.4 on 6 cb, CFG 1, no silence prefill, no TN")
    return None


def marked_label(model_dir):
    """Display label plus the conditioning-class marker (†/◇/‡) — use this in
    every ranking table so no-transcript / x-vector / preset systems are never
    read against with-transcript ones undisclosed."""
    cond = condition(model_dir)
    if cond is None:
        return label(model_dir)
    return label(model_dir) + COND_MARKER.get(cond[0], "")


# --- release dates ------------------------------------------------------------
# Release of the weights each results/ dir was generated from: (YYYY-MM-DD, source).
# Used to plot the capability index over time. Dates come from
# the project's own announcement or dated news log, not Hugging Face `createdAt`: repos
# are often created privately weeks before launch (Voxtral-4B-TTS-2603: created
# 2025-11-17, released 2026-03-23). Variants of one checkpoint (-reftext, _embedding,
# -laci, accurate/expressive) share its date. A system without an entry is undated
# and left out of the time plot. Hosted API systems (no released weights) are dated by
# the vendor's public API launch.
RELEASES = {
    "kokoro": ("2025-01-27", "hexgrad/Kokoro-82M model card, Releases table (v1.0)"),
    "vibevoice-1.5b": ("2025-08-25", "microsoft/VibeVoice README news (VibeVoice-TTS open-sourced)"),
    "vibevoice-7b": ("2025-08-25", "microsoft/VibeVoice README news (VibeVoice-TTS; Large = 7B)"),
    "vibevoice-rt-0.5b": ("2025-12-03", "microsoft/VibeVoice README news (VibeVoice-Realtime-0.5B)"),
    "omni_glm-tts": ("2025-12-11", "zai-org/GLM-TTS README news (open-sourced)"),
    "cosyvoice3": ("2025-12-11", "HF FunAudioLLM/Fun-CosyVoice3-0.5B-2512 first commit (README undated)"),
    "omni_qwen3-tts-0.6b": ("2026-01-22", "QwenLM/Qwen3-TTS README news"),
    "omni_qwen3-tts-0.6b-reftext": ("2026-01-22", "QwenLM/Qwen3-TTS README news"),
    "omni_qwen3-tts-1.7b": ("2026-01-22", "QwenLM/Qwen3-TTS README news"),
    "omni_qwen3-tts-1.7b-reftext": ("2026-01-22", "QwenLM/Qwen3-TTS README news"),
    "moss-tts": ("2026-02-10", "OpenMOSS/MOSS-TTS README news (MOSS-TTS Family)"),
    "moss-tts-local": ("2026-02-10", "OpenMOSS/MOSS-TTS README news (MOSS-TTS Family)"),
    "omni_fish-s2-pro": ("2026-03-09", "Fish Audio blog, 'Fish Audio Open-Sources S2'"),
    "omni_voxtral-tts": ("2026-03-23", "Mistral blog, 'Speaking of Voxtral'"),
    "omni_omnivoice": ("2026-04-01", "arXiv 2604.00688 v1 (OmniVoice)"),
    "omni_omnivoice-reftext": ("2026-04-01", "arXiv 2604.00688 v1 (OmniVoice)"),
    "omnivoice": ("2026-04-01", "arXiv 2604.00688 v1 (OmniVoice)"),
    "omni_voxcpm2": ("2026-04-03", "HF openbmb/VoxCPM2 first commit (README news: 2026.04)"),
    "omni_voxcpm2-reftext": ("2026-04-03", "HF openbmb/VoxCPM2 first commit (README news: 2026.04)"),
    "inworld_2_clone": ("2026-05-05", "Inworld TTS release notes, 'Realtime TTS-2'"),
    "moss-tts-v1.5": ("2026-05-26", "OpenMOSS/MOSS-TTS README news"),
    "omni_higgs-audio-v3": ("2026-06-04", "Boson AI blog, 'Higgs Audio v3 TTS'"),
    "zonos2_accurate": ("2026-06-12", "Zyphra blog, 'ZONOS2'"),
    "zonos2_expressive": ("2026-06-12", "Zyphra blog, 'ZONOS2'"),
    "moss-tts-local-v1.5": ("2026-06-18", "OpenMOSS/MOSS-TTS README news"),
    "neutts-2e": ("2026-07-30", "Neuphonic blog, 'Introducing NeuTTS-2E'"),
    "omni_breeze-tts-2": ("2026-08-25", "BreezeBlue/Breeze-TTS-2 card news (weights + PyTorch inference code)"),
    "cartesia_sonic-3.6_clone": ("2026-08-27", "Cartesia docs, Sonic 3.6 dated snapshot sonic-3.6-2026-08-27 (Stable)"),
    "gemini_3.8-flash": ("2026-09-23", "Google blog, 'Gemini 3.8 text-to-speech says hello'"),
    "elevenlabs_v4_clone": ("2026-09-28", "ElevenLabs blog, 'Eleven v4'"),
    "pocket-tts": ("2026-10-11", "HF kyutai/pocket-tts commit c54c3637 (default english refreshed; other "
                   "languages 2026-10-01)"),
    "omni_drama-3": ("2026-10-13", "Fish Audio blog, 'Fish Audio Drama 3' (HF fishaudio/drama-3 public 2026-10-13)"),
    "ming-3.0-tts-0.5b": ("2026-10-19", "inclusionAI/Ming-3.0-tts GitHub, 'Initial release of Ming-3.0-tts'"),
    "ming-3.0-tts-tiny": ("2026-10-19", "inclusionAI/Ming-3.0-tts GitHub, 'Initial release of Ming-3.0-tts'"),
    "ming-3.0-tts-0.5b-trim": ("2026-10-19", "inclusionAI/Ming-3.0-tts GitHub, 'Initial release of Ming-3.0-tts'"),
    "ming-3.0-tts-tiny-trim": ("2026-10-19", "inclusionAI/Ming-3.0-tts GitHub, 'Initial release of Ming-3.0-tts'"),
    "phonon-40m-multilingual": ("2026-10-20", "Gradium blog, 'Open-Sourcing Phonon'"),
    "audio8-tts-realistic-0.6b": ("2026-10-29", "Edge0 launch post on X, 'Introducing Audio8-TTS-Realistic' (HF repo created 2026-10-14)"),
    "zonos3-mini_reference": ("2026-11-06", "Zyphra release"),
    "zonos3-mini_embedding": ("2026-11-06", "Zyphra release"),
    "zonos3-mini-reftext_embedding": ("2026-11-06", "Zyphra release"),
    "zonos3-small_reference": ("2026-12-18", "Zyphra (step 280.5k)"),
    "fish_s3-pro_clone": ("2026-12-02", "Fish Audio blog, 'Fish Audio S3 Pro'"),
}

# --- parameter counts -----------------------------------------------------------
# Published size of each system's main generative model (LM / backbone), in billions:
# (total, active or None, source). Codecs and vocoders are excluded unless the
# developer's own headline number includes them, so this is the size a model is known
# by, not every weight it loads (Hugging Face repo totals mix both: VibeVoice-1.5B's
# repo holds 2.7B with its tokenizers). For mixture-of-experts models `active` is the
# per-token count; the chart plots `total`. Variants of one checkpoint share an entry.
# Hosted API systems publish no size and have no entry.
_Z3M = (0.886, 0.155, "ZONOS3 Mini model.pth tensor count (64 experts, top-2 routed)")
PARAMS = {
    "kokoro": (0.082, None, "model name (Kokoro-82M)"),
    "phonon-40m-multilingual": (0.04, None, "gradium/phonon-40m-multilingual card: 40M excluding the audio tokenizer"),
    "pocket-tts": (0.1, None, "kyutai/pocket-tts card: '100M parameters'"),
    "neutts-2e": (0.125, None, "Neuphonic blog, '125M-parameter'"),
    "cosyvoice3": (0.5, None, "model name (Fun-CosyVoice3-0.5B)"),
    "vibevoice-rt-0.5b": (0.5, None, "model name (VibeVoice-Realtime-0.5B)"),
    "vibevoice-1.5b": (1.5, None, "model name (VibeVoice-1.5B)"),
    "vibevoice-7b": (7.0, None, "model name (VibeVoice-7B / Large)"),
    "omni_glm-tts": (1.55, None, "zai-org/GLM-TTS llm/ weights: 6.2 GB fp32 Llama (28 L, d 2048)"),
    "omni_qwen3-tts-0.6b": (0.6, None, "model name (Qwen3-TTS-12Hz-0.6B)"),
    "omni_qwen3-tts-0.6b-reftext": (0.6, None, "model name (Qwen3-TTS-12Hz-0.6B)"),
    "omni_qwen3-tts-1.7b": (1.7, None, "model name (Qwen3-TTS-12Hz-1.7B)"),
    "omni_qwen3-tts-1.7b-reftext": (1.7, None, "model name (Qwen3-TTS-12Hz-1.7B)"),
    "moss-tts": (8.0, None, "OpenMOSS/MOSS-TTS README (MossTTSDelay 8B)"),
    "moss-tts-v1.5": (8.0, None, "OpenMOSS/MOSS-TTS README (MossTTSDelay 8B)"),
    "moss-tts-local": (1.7, None, "OpenMOSS/MOSS-TTS README (MossTTSLocal 1.7B)"),
    "moss-tts-local-v1.5": (4.0, None, "OpenMOSS/MOSS-TTS README news (4B MossTTSLocal)"),
    "omni_fish-s2-pro": (4.4, None, "fishaudio/s2-pro card: slow AR 4B + fast AR 0.4B"),
    "omni_voxtral-tts": (4.0, None, "model name (Voxtral-4B-TTS-2603)"),
    "omni_omnivoice": (0.6, None, "k2-fsa/OmniVoice card: Qwen3-0.6B backbone"),
    "omni_omnivoice-reftext": (0.6, None, "k2-fsa/OmniVoice card: Qwen3-0.6B backbone"),
    "omnivoice": (0.6, None, "k2-fsa/OmniVoice card: Qwen3-0.6B backbone"),
    "omni_voxcpm2": (2.0, None, "openbmb/VoxCPM2 card: '2B parameters'"),
    "omni_voxcpm2-reftext": (2.0, None, "openbmb/VoxCPM2 card: '2B parameters'"),
    "omni_higgs-audio-v3": (4.0, None, "model name (higgs-audio-v3-tts-4b)"),
    "omni_drama-3": (35.0, 3.0, "fishaudio/drama-3 card: 35B MoE, 3B active per token"),
    "omni_breeze-tts-2": (3.48, None, "BreezeBlue/Breeze-TTS-2 checkpoint: 6.97 GB bf16 (Qwen3 backbone, T5Gemma2 text encoder, depth decoder); no published size"),
    "ming-3.0-tts-0.5b": (0.5, None, "inclusionAI/Ming-3.0-tts README: 0.5b dense"),
    "ming-3.0-tts-tiny": (7.9, 1.3, "inclusionAI/Ming-3.0-tts README: tiny MoE, 7.9B total, 1.3B active"),
    "ming-3.0-tts-0.5b-trim": (0.5, None, "inclusionAI/Ming-3.0-tts README: 0.5b dense"),
    "ming-3.0-tts-tiny-trim": (7.9, 1.3, "inclusionAI/Ming-3.0-tts README: tiny MoE, 7.9B total, 1.3B active"),
    "audio8-tts-realistic-0.6b": (0.601, None, "Edge0/Audio8-TTS-Realistic-0.6b card: 601,159,424 main-model params, codec excluded"),
    "zonos2_accurate": (8.0, 0.9, "Zyphra blog, 'ZONOS2'"),
    "zonos2_expressive": (8.0, 0.9, "Zyphra blog, 'ZONOS2'"),
    "zonos3-mini_reference": _Z3M,
    "zonos3-mini_embedding": _Z3M,
    "zonos3-mini-reftext_embedding": _Z3M,
    "zonos3-small_reference": (61.4, 4.1, "ZONOS3-Small (61.4B MoE, 4.1B active)"),
}

# --- system discovery -------------------------------------------------------
def discover_systems(task, root=RESULTS_ROOT):
    """{label: results-dir} for every model with a `<root>/<model>/<task>/` leaf.

    First directory wins on a label collision (sorted order).
    """
    out = {}
    if not os.path.isdir(root):
        return out
    for mdir in sorted(os.listdir(root)):
        if not os.path.isdir(os.path.join(root, mdir, task)):
            continue
        out.setdefault(label(mdir), mdir)
    return out


# --- language baskets -------------------------------------------------------
# Display order: the ITW basket first (it contains the core-9), then the Clean-only
# languages in basket order. Both baskets are frozen in utils/benchmark.py. Languages
# outside both sort alphabetically after these.
CANON_LANG_ORDER = list(ITW_LANGS) + [l for l in CLEAN_LANGS if l not in ITW_LANGS]


def ordered_langs(langs):
    """Sort a language collection into the canonical display order."""
    order = {l: i for i, l in enumerate(CANON_LANG_ORDER)}
    return sorted(langs, key=lambda l: (order.get(l, len(order)), l))


def data_langs(root_data):
    """Languages present under a data/<task>/ dir (those with a `text` file),
    in canonical display order — the language basket auto-grows with the data."""
    if not os.path.isdir(root_data):
        return []
    return ordered_langs(
        d for d in os.listdir(root_data)
        if os.path.isfile(os.path.join(root_data, d, "text")))

# --- snapshot access + the macro rule ---------------------------------------
# One loader for the snapshot build_results.py writes, shared by gen_md.py and
# plot_tradeoff.py so the published table and the published figure can never
# disagree on what a "macro" is.
SNAPSHOT_PATH = os.path.join(SCRIPT_DIR, "_cache", "results_snapshot.json")


def load_snapshot(path=SNAPSHOT_PATH):
    """The record list written by build_results.py."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def index_records(recs):
    """{(model, task, set): record}. gt_* baselines carry task == "" (flat dirs)."""
    return {(r["model"], r["task"], r["set"]): r for r in recs}


def rec_value(rec, field):
    """Scalar of a snapshot field, or None: WER_CLIP for `wer`; NaN counts as missing."""
    if rec is None:
        return None
    v = rec.get(field)
    if field == "wer":
        v = v[2] if v else None
    if v is None or v != v:
        return None
    return v


def lang_values(idx, model, task, field, langs):
    """Per-language values of `field` for a system, None where missing."""
    t = "" if model.startswith("gt_") else task
    return [rec_value(idx.get((model, t, l)), field) for l in langs]


def macro(idx, model, task, field, langs):
    """Unweighted mean over `langs` (the task's frozen basket, utils.benchmark.langs_for),
    defined ONLY when every basket language has the value: a mean over a different
    language subset is a different quantity and must not share a column with the full one."""
    vals = lang_values(idx, model, task, field, langs)
    if not vals or any(v is None for v in vals):
        return None
    return sum(vals) / len(vals)


def n_covered(idx, model, task, field, langs):
    """How many basket languages have a value for `field`."""
    return sum(v is not None for v in lang_values(idx, model, task, field, langs))
