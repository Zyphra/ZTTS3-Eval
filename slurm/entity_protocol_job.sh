#!/usr/bin/env bash
#SBATCH --job-name=entity-protocol
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm/entity-protocol-%j.out
# slurm/entity_protocol_job.sh -- the GPU work behind RESULTS_ENTITY.md, on ONE GPU
# (`dev` partition). See docs/entity_eval.md for what each phase is for.
#
#   sbatch slurm/entity_protocol_job.sh
#   ENTITY_PHASES="score" sbatch --export=ALL slurm/entity_protocol_job.sh
#
# Phases, in the order the single GPU can serve them (a TTS server and the ASR
# server do not fit together, so each runs alone):
#   ceiling  Kokoro reads data/ceiling_entity/en (every entity spelled out) -> the
#            recogniser's ceiling (scripts/prep/build_entity_ceiling.py builds the set)
#   publish  ENTITY_NEW_SYSTEMS (vLLM-Omni): the published entity_clean leaf into
#            results/<system>/, the same call the condition cross makes -- a system
#            new to the benchmark enters here
#   score    Qwen3-ASR grades the repeated draws (results/_draws/run<N>/<system>/
#            entity_clean/en; draw N was sampled with seed N-1), both ceilings and
#            every published entity and entityx clean leaf; then the second
#            recogniser, Cohere Transcribe
#            (ENTITY_SECOND_ASR, scripts/score/score_entity_match.py SECOND_ASR), gets the
#            same vLLM port to itself and grades both ceilings and every published
#            leaf (entity_match.cohere.*). Needs the gated Cohere model in the HF
#            cache and the SNuC human ceiling built
#            (scripts/prep/build_entity_ceiling.py --source snuc).
#
#   ENTITY_PHASES   phases to run                       (default "ceiling score")
#   ENTITY_SECOND_ASR  second recogniser(s) for the score phase    (default "cohere")
#   ENTITY_NEW_SYSTEMS  omni_<key> systems the publish phase generates   (default none)
#   ZONOS2_WORKERS / OMNI_WORKERS  concurrent requests to the one TTS server (default 16)
#
# Every step is idempotent (finished wavs and scored files are skipped), so
# resubmitting the same command continues a cut or preempted job. Exit status is
# nonzero if any leaf is still incomplete at the end.
# -u is omitted for the same reason as in slurm/cross_dev_job.sh: the sourced
# serve_*.sh helpers probe optionally-unset variables.
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
repo="$(pwd -P)"
job="${SLURM_JOB_ID:-local}"
mkdir -p logs/slurm

phases="${ENTITY_PHASES:-ceiling score}"
newsys="${ENTITY_NEW_SYSTEMS:-}"
PY=.venv/bin/python
want_items="$(grep -c '' data/entity_clean/en/text)"
want_ceiling="$(grep -c '' data/ceiling_entity/en/text 2>/dev/null || echo 0)"

# Ports: slot 0 of slurm/lib_slurm.sh's per-job window (TTS server on its tts port,
# Qwen3-ASR on its asr port); a held port moves the server (utils/lib_serve.sh).
. slurm/lib_slurm.sh
port_base=$(slurm_port_base 0)
base=$(slurm_role_port "${port_base}" tts)
export SERVE_LOG_DIR="$(slurm_server_log_dir "entity-protocol-${job}")"
# The scorers and Kokoro run from the local cache. The TTS weights (zonos2,
# qwen3-tts, voxcpm2) do not: the HF cache was reset on 2026-10-25, and the
# cross's own jobs used to find them there. The publish phase therefore fetches
# them (the same revisions the published leaves were generated with: ZONOS2
# 65f1e80f, Qwen3-TTS-12Hz-1.7B-Base fd4b2543, VoxCPM2 32279eff).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ZONOS2_WORKERS="${ZONOS2_WORKERS:-16}" OMNI_WORKERS="${OMNI_WORKERS:-16}"

echo "=== entity-protocol job=${job} node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} port window ${port_base} ==="
echo "phases=${phases}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

rc=0
phase() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }
n_wavs() { find "$1/wavs" -name '*.wav' 2>/dev/null | grep -c ''; }
leaf_done() { [ "$(n_wavs "$1")" -ge "$2" ]; }   # <leaf> <expected wavs>
ceiling_leaf=results/_entity_ceiling/kokoro/ceiling_entity/en
snuc_leaf=results/_entity_ceiling/snuc_human/ceiling_snuc/en   # built, not generated

# --- 1. ceiling ----------------------------------------------------------------
if [[ " ${phases} " == *" ceiling "* ]]; then
    [ "${want_ceiling}" -gt 0 ] || { echo "data/ceiling_entity/en missing: run scripts/prep/build_entity_ceiling.py" >&2; exit 2; }
    if leaf_done "${ceiling_leaf}" "${want_ceiling}"; then
        phase "ceiling: audio present"
    else
        phase "ceiling: kokoro reads data/ceiling_entity/en"
        CUDA_VISIBLE_DEVICES=0 bash scripts/gen/run_kokoro.sh --task ceiling_entity --test-set en \
            --device cuda --out-root results/_entity_ceiling/kokoro || rc=$?
    fi
fi

# --- 2. publish ----------------------------------------------------------------
omni_start() {   # a kept-alive vLLM-Omni server: the first scripts/gen/run_omni.sh call starts it
    export OMNI_KEEP_SERVER=1 OMNI_PID_FILE="${repo}/logs/slurm/entity-protocol-${job}-omni.pid"
    rm -f "${OMNI_PID_FILE}"
}
omni_stop() {
    if [ -s "${OMNI_PID_FILE}" ]; then
        . scripts/gen/serve_omni.sh
        read -r OMNI_PID _ < "${OMNI_PID_FILE}"
        stop_omni_server
    fi
    unset OMNI_KEEP_SERVER
}
publish_omni() {   # <system>: the published entity leaf, one server for all
    local sys="$1" todo="" ref
    for ref in clean; do
        leaf_done "results/${sys}/entity_${ref}/en" "${want_items}" || todo+=" ${ref}"
    done
    [ -n "${todo}" ] || { phase "publish: ${sys} complete"; return 0; }
    phase "publish: ${sys} entity_{${todo# }}"
    omni_start
    for ref in ${todo}; do
        # the cross's own call (slurm/set_generate_job.sh): the registry's clone policy
        bash scripts/gen/run_omni.sh --model "${sys#omni_}" --task "entity_${ref}" --test-set en \
            --gpu 0 --port "${base}" --out-root "results/${sys}" \
            --workers "${OMNI_WORKERS}" || rc=$?
    done
    omni_stop
}
if [[ " ${phases} " == *" publish "* ]]; then
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
    for s in ${newsys}; do
        case "${s}" in
            omni_*)  publish_omni "${s}" ;;
            *)       echo "publish: only omni_<key> systems are wired, not '${s}'" >&2; rc=2 ;;
        esac
        for ref in clean; do
            leaf_done "results/${s}/entity_${ref}/en" "${want_items}" \
                || { echo "[publish] INCOMPLETE: results/${s}/entity_${ref}/en" >&2; rc=6; }
        done
    done
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

# --- 3. score ------------------------------------------------------------------
if [[ " ${phases} " == *" score "* ]]; then
    # Qwen3-ASR as a vLLM server first; each second recogniser then gets the same
    # port to itself, Qwen stopped first.
    export ASR_GPU=0 ASR_PORT=$(slurm_role_port "${port_base}" asr) ASR_GPU_MEM_UTIL=0.5
    export ASR_EXTRA_ARGS="${ASR_EXTRA_ARGS:-}"
    . scripts/score/serve_asr.sh
    trap 'stop_asr_server' EXIT INT TERM
    start_asr_server || { echo "Qwen3-ASR server failed to start" >&2; exit 5; }

    score() {   # <asr> <data dir> <leaf>
        [ -d "$3/wavs" ] || { echo "[score] no audio at $3" >&2; rc=1; return; }
        ${PY} scripts/score/score_entity_match.py --data "$2" --decode "$3" --asr "$1" || rc=$?
    }
    score_published() {   # <asr>
        phase "score: published entity and entityx leaves (${1})"
        for leaf in results/*/entity{,x}_clean/en; do
            [ -d "${leaf}/wavs" ] || continue
            score "${1}" "data/$(basename "$(dirname "${leaf}")")/en" "${leaf}"
        done
    }
    second_model() {   # <asr>: its model id (scripts/score/score_entity_match.py SECOND_ASR)
        ${PY} -c "from scripts.score.score_entity_match import SECOND_ASR; print(SECOND_ASR['$1'])"
    }

    phase "score: ceilings (Qwen3-ASR)"
    score qwen data/ceiling_entity/en "${ceiling_leaf}"
    score qwen data/ceiling_snuc/en "${snuc_leaf}"

    phase "score: repeated draws (Qwen3-ASR)"
    for leaf in results/_draws/run*/*/entity_clean/en; do
        [ -d "${leaf}/wavs" ] && score qwen data/entity_clean/en "${leaf}"
    done

    score_published qwen

    for a in ${ENTITY_SECOND_ASR:-cohere}; do
        model="$(second_model "${a}")" || { echo "unknown second recogniser '${a}'" >&2; rc=2; continue; }
        stop_asr_server
        export ASR_MODEL="${model}" ASR_EXTRA_ARGS="--trust-remote-code"
        phase "serve ${ASR_MODEL} for ${a}"
        start_asr_server || { echo "${a} server failed to start" >&2; rc=5; continue; }
        score "${a}" data/ceiling_entity/en "${ceiling_leaf}"
        score "${a}" data/ceiling_snuc/en "${snuc_leaf}"
        score_published "${a}"
    done
fi

phase "done rc=${rc}"
exit "${rc}"
