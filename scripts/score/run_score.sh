#!/usr/bin/env bash
# Score generated audio: WER (omniASR / Qwen3-ASR / Whisper, routed per language),
# speaker similarity and SOTA-MOS for every language leaf of one system's task
# directory. Any task works (clean, in-the-wild, the coreset panels, a family set such
# as entity_clean); it is read from the --decode-dir basename unless --task is given,
# and data/<task>/<lang> supplies the references. The scoring mode follows the system
# name (utils.benchmark.scoring_mode): a codec-resynthesis floor (results/codec_<id>/,
# scripts/gen/resynthesize_codec.py) is scored in lib_infer_scoring.sh's `codec` mode.
#
#   bash scripts/score/run_score.sh --decode-dir results/<system>/clean              # its whole basket
#   bash scripts/score/run_score.sh --decode-dir results/<system>/in-the-wild --test-set "en zh ja"
#   bash scripts/score/run_score.sh --decode-dir /tmp/runs/x --task clean_mini --test-set en
#   bash scripts/score/run_score.sh --decode-dir results/codec_qwen3_12hz/clean_mini --test-set en
#
# Options (Kaldi-style "--name value", parsed by utils/parse_options.sh):
#   --decode-dir  <system results>/<task>, holding <lang>/wavs/       (required)
#   --task        task name (default: basename of --decode-dir)
#   --test-set    languages to score (default: the task's frozen basket,
#                 `python3 -m utils.benchmark langs <task>`; for a family set, the
#                 language dirs built under data/<task>/)
#
# GPU placement is handled by scripts/score/serve_asr.sh -- if ASR_GPU is unset it
# auto-picks a GPU with enough free memory. Override with: export ASR_GPU=N.
# Speaker-sim / SOTA-MOS pick their own GPU the same way (override: SCORE_GPU=N).
# No ASR server starts when every requested leaf's WER is already current.
#
# Exits non-zero when any language's scoring step failed (after attempting the
# remaining languages), so SLURM jobs surface scoring failures instead of
# silently exiting 0 with broken score files.
#
# -u is deliberately omitted: the sourced helpers (serve_asr.sh,
# parse_options.sh) probe optionally-unset environment variables.
set -eo pipefail

decode_dir=""
task=""
test_set=""

help_message="usage: bash scripts/score/run_score.sh --decode-dir <system results>/<task> [--task T] [--test-set \"...\"]"
. utils/parse_options.sh || exit 1

# All validation happens before the ASR servers start.
if [ -z "${decode_dir}" ]; then
    echo "error: --decode-dir is required (<system results>/<task>)" 1>&2
    exit 1
fi
[ -n "${task}" ] || task=$(basename "${decode_dir%/}")
# A family set (entity_clean, ...) is not a core task: its languages are its data dirs.
langs=$(python3 -m utils.benchmark langs "${task}" 2>/dev/null) || langs=""
if [ -z "${langs}" ]; then
    langs=$(ls -d data/"${task}"/*/ 2>/dev/null | xargs -r -n1 basename | grep -v '^_' | tr '\n' ' ') || true
fi
if [ -z "${langs// }" ]; then
    echo "error: unknown task '${task}' (from --decode-dir basename; pass --task)" 1>&2
    exit 1
fi
[ -n "${test_set}" ] || test_set=${langs}
dumpdir=data/${task}

. utils/lib_common.sh || { echo "error: run from the repo root" 1>&2; exit 1; }
repo_py
# results/<system>/<task>: the system dir names the leaf kind (system | codec)
mode=$("${PY}" -m utils.benchmark mode "$(basename "$(dirname "${decode_dir%/}")")")

# Start the ASR servers only when some leaf's WER is stale; the trap stops them on
# success, error, or Ctrl-C. maybe_start_whisper starts the Whisper server that
# per-language routing needs (ASR_ROUTING=0 is a diagnostic all-Qwen mode whose results
# build_results.py refuses); maybe_start_omniasr / maybe_start_fluid start omniASR /
# fluid-speech-pro only when the test set holds a language scored with them.
need_asr=0
for lang in ${test_set}; do
    [ -f "${dumpdir}/${lang}/text" ] || continue
    case " $("${PY}" -m utils.benchmark stale "${mode}" "${dumpdir}/${lang}" "${decode_dir}/${lang}" "${lang}") " in
        *" wer "*) need_asr=1; break ;;
    esac
done
if [ "${need_asr}" = 1 ]; then
    . scripts/score/serve_asr.sh
    trap 'stop_asr_server; stop_whisper_server; stop_omniasr_server; stop_fluid_server' EXIT INT TERM
    make_room_for_omniasr ${test_set}   # shrink co-located vLLM mem-util if omniASR will join
    start_asr_server || exit 1
    maybe_start_whisper || exit 1
    maybe_start_omniasr ${test_set} || exit 1
    maybe_start_fluid ${test_set} || exit 1
else
    echo "[score] WER already current for: ${test_set}; no ASR server"
fi

# Shared scoring loop (resume gates, SCORE_GPU pinning, per-leaf fail tracking).
. scripts/score/lib_infer_scoring.sh
pick_score_gpu

for lang in ${test_set}; do
    [ -f "${dumpdir}/${lang}/text" ] || { echo "[skip] ${dumpdir}/${lang}: no data"; continue; }
    score_lang_dir "${dumpdir}/${lang}" "${decode_dir}/${lang}" "${lang}" "${mode}"
done

if [ "${SCORE_FAILS}" -gt 0 ]; then
    echo "[score] ERROR: ${SCORE_FAILS} language(s) had failed scoring steps" 1>&2
    exit 1
fi
