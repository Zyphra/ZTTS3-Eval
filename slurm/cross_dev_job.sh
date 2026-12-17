#!/usr/bin/env bash
#SBATCH --job-name=cross-dev
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm/cross-dev-%j.out
# slurm/cross_dev_job.sh -- run the condition cross serially on ONE GPU (the
# `dev` partition), instead of whole-node blocks on `gpu`.
#
#   CROSS_SETS="names_clean names_tel ..." sbatch slurm/cross_dev_job.sh
#
# Phases, in the order that makes audio audible soonest:
#   1. generate, one system at a time  (a server-backed system's TTS server is
#                                        started ONCE; every unit -- harness
#                                        units included -- is pointed at it
#                                        (ZONOS2_SERVER_READY / R2_SERVER_READY /
#                                        OMNI_PID_FILE) and reuses it)
#   2. score every decode dir          (ASR servers started ONCE, reused; not
#                                        started when every set is graded without
#                                        an ASR pass, see below)
# The TTS server and the ASR server cannot share one H100 (the TTS KV cache
# takes most of it), so they run in separate phases. Every unit is idempotent:
# if the 10 h limit cuts the job, resubmitting the same command continues.
#
#   CROSS_SETS         sets                             (default: every built set)
#   CROSS_SYSTEMS      systems, space-separated (default: the roster,
#                      utils/roster.py names). What a system runs (its
#                      languages; a preset voice skips the clone families) and
#                      its draws come from utils/roster.py.
#   CROSS_SCORE        0 = stop after generation (phase 2 skipped)   (default 1)
#   CROSS_GENERATE     0 = skip generation (phase 1); score only what exists
#                                                                    (default 1)
#   ZONOS2_WORKERS / OMNI_WORKERS
#                      concurrent requests to the one TTS server (default 16;
#                      the server batches, so this is the single-GPU speed knob)
# Ports: slot 0 of slurm/lib_slurm.sh's per-job window, the ports the units compute
# (CROSS_GPU=0); a held port moves the server to a free window (utils/lib_serve.sh)
# and the exported *_BASE_URL follows it.
# -u is deliberately omitted: this job sources serve_zonos2.sh and
# serve_asr.sh, which probe optionally-unset variables (ZONOS2_SERVE_ARGS,
# ASR_EXTRA_ARGS) -- the same reason scripts/score/run_score.sh omits it.
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
repo="$(pwd -P)"
job="${SLURM_JOB_ID:-local}"
mkdir -p logs/slurm
. slurm/lib_slurm.sh

systems="${CROSS_SYSTEMS:-$(.venv/bin/python utils/roster.py names | tr '\n' ' ')}"
sets="${CROSS_SETS:-}"

# Inside a 1-GPU allocation the cgroup-visible GPU is index 0.
port_base=$(slurm_port_base 0)
tts_port=$(slurm_role_port "${port_base}" tts)
export SERVE_LOG_DIR="$(slurm_server_log_dir "cross-dev-${job}")"
export CROSS_LOCAL=1 CROSS_GPU=0
export ZONOS2_WORKERS="${ZONOS2_WORKERS:-16}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== cross-dev job=${job} node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} port window ${port_base} ==="
echo "systems=${systems} sets=${sets:-<all>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cross() {   # <mode> <sets> <systems...>
    local mode="$1" s="$2"; shift 2
    CROSS_SETS="${s}" bash slurm/submit_condition_cross.sh "${mode}" "$@"
}
pending() {  # <sets> <system>: 0 iff something is left to generate
    ! CROSS_LOCAL=0 CROSS_DRYRUN=1 CROSS_SETS="$1" \
        bash slurm/submit_condition_cross.sh generate "$2" | grep -q 'nothing to do'
}

rc=0
phase() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }

# 1. generation, one system at a time; a server-backed system's server once
if [ "${CROSS_GENERATE:-1}" = 0 ]; then
    phase "generation skipped (CROSS_GENERATE=0)"
else
for sys in ${systems}; do
    if ! pending "${sets}" "${sys}"; then phase "generate ${sys}: nothing left"; continue; fi
    phase "generate ${sys}"
    if [ "${sys}" = zonos2_accurate ] || [ "${sys}" = zonos2_notn ]; then
        export ZONOS2_PORT="${tts_port}" ZONOS2_GPU=0
        . scripts/gen/serve_zonos2.sh
        start_zonos2_server || { echo "TTS server failed to start" >&2; rc=4; continue; }
        ZONOS2_SERVER_READY=1 cross generate "${sets}" "${sys}" || rc=$?
        stop_zonos2_server
    elif [[ "${sys}" == zonos3-mini_* || "${sys}" == zonos3-mini-notn_* ]]; then
        [ -n "${ZONOS3_ENV:-}" ] && . "${ZONOS3_ENV}"
        export ZONOS3_GPU=0 ZONOS3_PORT="${tts_port}" ZONOS3_MAX_RUNNING=64
        . scripts/gen/serve_zonos3.sh
        start_zonos3_server || { echo "TTS server failed to start" >&2; rc=4; continue; }
        R2_SERVER_READY=1 cross generate "${sets}" "${sys}" || rc=$?
        stop_zonos3_server
    elif [ "${sys#omni_}" != "${sys}" ]; then
        # vLLM-Omni: the first unit starts the server and leaves it running
        # (OMNI_KEEP_SERVER), every later unit reuses it; stop it once here,
        # before the next system or scoring needs the GPU.
        export OMNI_KEEP_SERVER=1 OMNI_PID_FILE="${repo}/logs/slurm/cross-dev-${job}-omni.pid"
        export OMNI_WORKERS="${OMNI_WORKERS:-16}"
        rm -f "${OMNI_PID_FILE}"
        cross generate "${sets}" "${sys}" || rc=$?
        if [ -s "${OMNI_PID_FILE}" ]; then
            . scripts/gen/serve_omni.sh
            read -r OMNI_PID _ < "${OMNI_PID_FILE}"
            stop_omni_server
        fi
        unset OMNI_KEEP_SERVER
    else
        # in-process (kokoro, zonos3*)
        cross generate "${sets}" "${sys}" || rc=$?
    fi
done
fi

if [ "${CROSS_SCORE:-1}" = 0 ]; then
    phase "scoring skipped (CROSS_SCORE=0); done rc=${rc}"
    exit "${rc}"
fi

# 2. one ASR server for every scoring unit -- unless no set needs one: joyo_* (its own
#    toolkit and Whisper models, scripts/score/score_joyo.py), homograph_* (GOP only),
#    emotion_* (emotion2vec only), names_* (not scored), and irregular_*, pseudoword_*,
#    phoneseq_* (PhoneticXeus only) and punctprosody_* (Praat only) run no ASR pass
#    (slurm/submit_condition_cross.sh)
needs_asr=0
for s in ${sets:-all}; do
    case "${s}" in
        joyo_*|homograph_*|emotion_*|names_*) ;;
        irregular_*|pseudoword_*|phoneseq_*|punctprosody_*) ;;
        *) needs_asr=1 ;;
    esac
done
if [ "${needs_asr}" = 1 ]; then
    # Qwen3-ASR, Whisper and fluid-speech-pro (English) once for every unit (their
    # *_BASE_URL make them external to the units); a unit with an omniASR language starts
    # that server itself.
    export ASR_GPU=0 WHISPER_GPU=0 OMNIASR_GPU=0 FLUID_GPU=0
    export ASR_PORT=$(slurm_role_port "${port_base}" asr) \
        WHISPER_PORT=$(slurm_role_port "${port_base}" whisper) \
        OMNIASR_PORT=$(slurm_role_port "${port_base}" omniasr) \
        FLUID_PORT=$(slurm_role_port "${port_base}" fluid)
    . scripts/score/serve_asr.sh
    trap 'stop_asr_server; stop_whisper_server; stop_fluid_server' EXIT INT TERM
    start_asr_server || { echo "ASR server failed to start" >&2; exit 5; }
    maybe_start_whisper || { echo "Whisper server failed to start" >&2; exit 5; }
    maybe_start_fluid en || { echo "fluid-speech-pro server failed to start" >&2; exit 5; }
fi

phase "score decode dirs"
cross score "${sets}" ${systems} || rc=$?

phase "done rc=${rc}"
exit "${rc}"
