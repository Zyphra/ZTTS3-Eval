#!/usr/bin/env bash
# YODAS3 data build, GPU half: one scripts/prep/prepare_yodas3_asr_gate.sh lane per GPU
# (MMS-LID / ReDimNet2 / SOTA-MOS gate + the caption ASR gate, with Qwen3-ASR, Whisper
# and omniASR co-located on that GPU). Run after `prepare_yodas3.py select` and
# `extract`; follow with `prepare_yodas3.py finalize`. Always submit with --array.
#
#   YODAS3_WORK=/scratch/yodas3 sbatch --array=0-1 --chdir="$(pwd -P)" --export=ALL \
#       slurm/yodas3_gate_job.sh
#
# Languages (Y3_LANGS, default the 48 of in-the-wild) are dealt round-robin over
# array tasks x GPUs in the given order. Every step is incremental, so a requeue or a
# resubmit resumes. Partition / account / QoS come from the submitter.
#SBATCH --job-name=ztts-yodas3-gate
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=800G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -o pipefail

[ -f scripts/prep/prepare_yodas3_asr_gate.sh ] || { echo "submit with --chdir=<repo root>" >&2; exit 1; }
[ -n "${YODAS3_WORK:-}" ] || { echo "set YODAS3_WORK" >&2; exit 1; }
langs=(${Y3_LANGS:-$(.venv/bin/python -c 'from scripts.prep import prepare_yodas3 as y; print(" ".join(y.YODAS3_LANGS))')})
task=${SLURM_ARRAY_TASK_ID:-0}
n_tasks=${SLURM_ARRAY_TASK_COUNT:-1}
n_gpu=$(nvidia-smi -L | wc -l)
lanes=$((n_tasks * n_gpu))
job=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$$}}
srv="logs/slurm/servers/yodas3-gate-${job}_${task}"
mkdir -p "${srv}"

. slurm/lib_slurm.sh
pids=""
for ((g = 0; g < n_gpu; g++)); do
    lane=$((task * n_gpu + g))
    mine=""
    for ((i = lane; i < ${#langs[@]}; i += lanes)); do mine="${mine} ${langs[i]}"; done
    [ -n "${mine}" ] || continue
    (
        base=$(slurm_port_base "${g}")
        export ASR_GPU=${g} WHISPER_GPU=${g} OMNIASR_GPU=${g} YODAS3_GATE_GPU=${g}
        export ASR_PORT=$(slurm_role_port "${base}" asr) WHISPER_PORT=$(slurm_role_port "${base}" whisper) \
               OMNIASR_PORT=$(slurm_role_port "${base}" omniasr)
        # three ASR servers + the gate models on one GPU: Qwen3-ASR needs 0.18 for its
        # 64k context, Whisper fits in 0.15, omniASR takes ~17 GiB
        export ASR_GPU_MEM_UTIL=0.18 WHISPER_GPU_MEM_UTIL=0.15
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export SERVE_LOG_DIR="${srv}/g${g}"
        echo "[yodas3-gate] task ${task} gpu ${g}:${mine}"
        bash scripts/prep/prepare_yodas3_asr_gate.sh --langs "${mine# }"
    ) > "logs/slurm/yodas3-gate-${job}_${task}-g${g}.log" 2>&1 &
    pids="${pids} $!"
done
fails=0
for p in ${pids}; do wait "${p}" || fails=$((fails + 1)); done
echo "[yodas3-gate] task ${task}: ${fails} lane(s) failed (logs/slurm/yodas3-gate-${job}_${task}-g*.log)"
[ "${fails}" -eq 0 ]
