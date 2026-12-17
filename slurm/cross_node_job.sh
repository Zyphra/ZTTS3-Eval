#!/usr/bin/env bash
#SBATCH --job-name=cross-node
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=6:00:00
#SBATCH --output=logs/slurm/cross-node-%j.out
# slurm/cross_node_job.sh -- run the condition cross on ONE whole 8-GPU node
# (the `gpu` partition): generate, score, end to end.
#
#   CROSS_SYSTEMS="omni_voxcpm2" CROSS_SETS="vbsent_clean ..." \
#     sbatch --export=ALL slurm/cross_node_job.sh
#
# Each GPU phase is a work queue (slurm/node_pack_job.sh PACK_QUEUE=1): eight
# workers, one per GPU, pull units until none is left, so a long harness set
# never idles the other seven GPUs. A worker starts its server once
# (slurm/slot_hooks/) and every unit it runs reuses it.
#   1. generate, one system at a time  (a TTS server per GPU)
#   2. score every decode dir          (an ASR server per GPU)
# The TTS and ASR servers never share a GPU: phase 1 stops every TTS server
# before phase 2 starts the ASR ones. Every unit is idempotent: resubmitting
# the same command continues a cut or preempted job.
#
#   CROSS_SETS         sets                             (default: every built set)
#   CROSS_SYSTEMS      systems, space-separated; one generate queue each
#                      (default: the roster, utils/roster.py names). What a
#                      system runs (its languages; a preset voice skips the
#                      clone families) and its draws come from utils/roster.py.
#   ZONOS2_WORKERS / OMNI_WORKERS
#                      concurrent requests per TTS server         (default 16)
#
# Exit status: nonzero if any unit failed or any leaf is still missing audio
# after generation (a server that never came up skips its units with rc 0, so
# completeness is checked, not inferred from unit exit codes).
# -u is omitted for the same reason as in slurm/cross_dev_job.sh.
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
repo="$(pwd -P)"
job="${SLURM_JOB_ID:-local}"
mkdir -p logs/slurm

systems="${CROSS_SYSTEMS:-$(.venv/bin/python utils/roster.py names | tr '\n' ' ')}"
sets="${CROSS_SETS:-}"

# Ports: every slot's servers take that slot's slurm/lib_slurm.sh window (the units and
# the slot hooks compute it from this job's id); a held port moves its server.
export ZONOS2_WORKERS="${ZONOS2_WORKERS:-16}" OMNI_WORKERS="${OMNI_WORKERS:-16}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== cross-node job=${job} node=$(hostname) port window $(. slurm/lib_slurm.sh; slurm_port_base 0)+8s ==="
echo "systems=${systems} sets=${sets:-<all>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

rc=0
phase() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }
units_for() {  # <mode> <sets> <systems...>: path of the unit TSV, empty if none
    local mode="$1" s="$2"; shift 2
    CROSS_EMIT_UNITS=1 CROSS_SETS="${s}" bash slurm/submit_condition_cross.sh "${mode}" "$@"
}
queue() {  # <log tag> <inner job> <slot hook> <unit TSV>
    PACK_QUEUE=1 PACK_SLOTS=8 PACK_REPO="${repo}" PACK_LOG_TAG="$1" \
        PACK_INNER="$2" PACK_SLOT_HOOK="$3" PACK_UNITS="$4" \
        bash slurm/node_pack_job.sh
}
generate() {  # <sets> <system>
    local u
    u="$(units_for generate "$1" "$2")"
    if [ -z "${u}" ]; then phase "generate $2: nothing left"; return 0; fi
    phase "generate $2: $(grep -c '' "${u}") units"
    CROSS_SYS="$2" queue "gen-$2" slurm/set_generate_job.sh slurm/slot_hooks/generate.sh "${u}"
}

# 1. generation
for s in ${systems}; do generate "${sets}" "${s}" || rc=$?; done

missing=""
for s in ${systems}; do [ -n "$(units_for generate "${sets}" "${s}")" ] && missing+=" ${s}"; done
if [ -n "${missing}" ]; then
    echo "[cross-node] still missing audio after generation:${missing} (see logs/slurm/nodeblocks/${job}-gen-*)" >&2
    rc=6
fi

# 2. scoring, one queue over every decode dir
score_units="logs/slurm/cross-node-${job}_score_units.tsv"
: > "${score_units}"
u="$(units_for score "${sets}" ${systems})"; [ -n "${u}" ] && cat "${u}" >> "${score_units}"
phase "score: $(grep -c '' "${score_units}") decode dirs"
if [ -s "${score_units}" ]; then
    queue score slurm/set_score_job.sh slurm/slot_hooks/score.sh "${repo}/${score_units}" || rc=$?
fi

phase "done rc=${rc}"
exit "${rc}"
