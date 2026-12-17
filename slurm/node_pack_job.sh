#!/usr/bin/env bash
# slurm/node_pack_job.sh -- run one block of eval units on a whole GPU node,
# one unit per GPU.
#
# Why a node job at all: the submit plugin routes any allocation asking for
# fewer than 5 GPUs to the small `dev` partition, so a 1-GPU-per-unit array
# queues behind every interactive job on two nodes. A full 8-GPU node lands on
# `gpu`, where the capacity is. The inner unit scripts are unchanged and still
# runnable alone; this only packs them.
#
#   PACK_INNER  inner unit script (generate / score)       (required)
#   PACK_UNITS  unit TSV read by that script               (required)
#   PACK_SLOTS  units per node, one per GPU                (default 8)
#   PACK_REPO   repo root, passed through to the inner job (default $PWD)
#   PACK_QUEUE  1 = work queue (below) instead of one block per array task
#   PACK_SLOT_HOOK  queue mode: file defining slot_start / slot_stop, sourced
#               in each worker around its units (e.g. one server per GPU)
#   PACK_LOG_TAG    suffix for the log dir, so several runs under one job id
#               (generate, then score) keep separate unit logs
#   PACK_WORKERS    queue mode: units run at once per slot, sharing the slot's
#               hook servers and splitting its cores (default 1)
#
# The array task id selects the *block*: task t runs units
# [t*slots, t*slots+slots). A slot owns GPU index `slot` and passes it down as
# PACK_SLOT; the inner job uses it to pick its GPU, ports and server logs.
# CUDA_VISIBLE_DEVICES is deliberately NOT set here: the server helpers *assign*
# that variable from their own index, which would be read against the physical
# device list and put every slot on GPU 0.
#
# Exit status is the worst inner status: a block (or the queue) fails if any
# unit failed.
#
#   PACK_REPO=$PWD PACK_INNER=slurm/set_generate_job.sh \
#   PACK_UNITS=$PWD/logs/slurm/gen_units.tsv PACK_SLOTS=8 \
#     sbatch --partition gpu --gres gpu:8 --cpus-per-task 96 --mem 0 \
#            --array 0-3 slurm/node_pack_job.sh
set -uo pipefail

repo="${PACK_REPO:-$PWD}"
inner="${PACK_INNER:?PACK_INNER is required}"
units="${PACK_UNITS:?PACK_UNITS is required}"
slots="${PACK_SLOTS:-8}"
task="${SLURM_ARRAY_TASK_ID:-0}"
job_id="${SLURM_JOB_ID:-local}"
cd "${repo}" || exit 1

total="$(grep -c '' "${units}")"
log_dir="logs/slurm/nodeblocks/${job_id}${PACK_LOG_TAG:+-${PACK_LOG_TAG}}"
mkdir -p "${log_dir}"

echo "=== node block task=${task} slots=${slots} units=${total} node=$(hostname) ==="
nvidia-smi --query-gpu=index,memory.total --format=csv,noheader | tr '\n' ';'
echo

# Thread and core budget. Without this each unit's BLAS/torch pool sizes itself
# to the whole node (torch defaults to 112 threads here), so eight units
# oversubscribe the CPUs eightfold and the CPU-bound scorers crawl. One disjoint
# core slice per slot, taken from the real affinity mask: under a cgroup the
# allowed CPU ids are not 0..n-1, so `taskset -c 0-11` can name cores this job
# may not touch.
mapfile -t cpus < <(.venv/bin/python -c \
    "import os; print('\n'.join(str(c) for c in sorted(os.sched_getaffinity(0))))")
per_slot=$(( ${#cpus[@]} / slots )); [ "${per_slot}" -ge 1 ] || per_slot=1
export OMP_NUM_THREADS="${per_slot}" MKL_NUM_THREADS="${per_slot}" \
       OPENBLAS_NUM_THREADS="${per_slot}" NUMEXPR_NUM_THREADS="${per_slot}" \
       TORCH_NUM_THREADS="${per_slot}"
echo "cpu budget: ${#cpus[@]} allowed cores, ${per_slot} per slot"

if [ "${PACK_QUEUE:-0}" = 1 ]; then
    # Work queue: one worker per slot pulls the next unit of the WHOLE TSV until
    # none is left, so uneven units (a 1,000-sentence harness set next to a
    # 120-item set) never leave a GPU idle, and the array task id plays no part.
    # PACK_SLOT_HOOK is sourced in each worker and must define slot_start /
    # slot_stop: they bracket the worker's units, so a server the worker
    # starts once (TTS for generation, ASR for scoring) serves all of them.
    qdir="${log_dir}/queue"
    mkdir -p "${qdir}"
    echo 0 > "${qdir}/next"
    claim() {  # prints the next unit index, nothing once the queue is empty
        (
            flock 9
            local n
            n="$(cat "${qdir}/next")"
            if [ "${n}" -lt "${total}" ]; then
                echo $((n + 1)) > "${qdir}/next"
                echo "${n}"
            fi
        ) 9>"${qdir}/lock"
    }
    run_units() {  # <slot> <core slice> <log tag>: claim and run units until none is left
        local slot="$1" slice="$2" tag="$3" idx unit_rc wrc=0
        while idx="$(claim)" && [ -n "${idx}" ]; do
            SLURM_ARRAY_TASK_ID="${idx}" taskset -c "${slice}" bash "${inner}" \
                > "${log_dir}/unit${idx}_slot${tag}.log" 2>&1
            unit_rc=$?
            echo "=== unit ${idx} slot ${tag} rc=${unit_rc} ==="
            [ "${unit_rc}" = 0 ] || wrc="${unit_rc}"
        done
        return "${wrc}"
    }
    worker() {  # <slot> <core slice>
        local slot="$1" slice="$2" n_run="${PACK_WORKERS:-1}" w per sub wrc=0
        export PACK_SLOT="${slot}" PACK_REPO="${repo}" PACK_UNITS="${units}" PACK_LOG_DIR="${log_dir}"
        if [ -n "${PACK_SLOT_HOOK:-}" ]; then
            # The server helpers the hooks source probe optionally-unset
            # variables, so this worker drops -u (as scripts/score/run_score.sh does).
            set +u
            . "${PACK_SLOT_HOOK}"
            trap 'slot_stop' EXIT
            slot_start || { echo "slot ${slot}: slot_start failed"; return 9; }
        fi
        [ "${n_run}" -gt 1 ] || { run_units "${slot}" "${slice}" "${slot}"; return $?; }
        # PACK_WORKERS runners share the slot's servers; each gets its own core slice
        local cores runners=()
        IFS=, read -ra cores <<< "${slice}"
        per=$(( ${#cores[@]} / n_run )); [ "${per}" -ge 1 ] || per=1
        for w in $(seq 0 $((n_run - 1))); do
            sub="$(IFS=,; echo "${cores[*]:$(( (w * per) % ${#cores[@]} )):${per}}")"
            ( export OMP_NUM_THREADS="${per}" MKL_NUM_THREADS="${per}" OPENBLAS_NUM_THREADS="${per}" \
                  NUMEXPR_NUM_THREADS="${per}" TORCH_NUM_THREADS="${per}" PACK_RUNNER="${w}"
              run_units "${slot}" "${sub}" "${slot}.${w}" ) &
            runners+=("$!")
        done
        for p in "${runners[@]}"; do wait "${p}" || wrc=$?; done
        return "${wrc}"
    }
    pids=()
    for slot in $(seq 0 $((slots - 1))); do
        slice="$(IFS=,; echo "${cpus[*]:$(( slot * per_slot )):${per_slot}}")"
        echo "  worker ${slot} (cores ${slice}, ${log_dir}/worker${slot}.log)"
        ( worker "${slot}" "${slice}" ) > "${log_dir}/worker${slot}.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for p in "${pids[@]}"; do wait "${p}" || rc=$?; done
    cat "${log_dir}"/worker*.log | grep '^=== unit' | sort -t' ' -k3 -n
    echo "=== node queue units=${total} rc=${rc} ==="
    exit "${rc}"
fi

pids=(); idxs=(); slot_of=()
for slot in $(seq 0 $((slots - 1))); do
    idx=$(( task * slots + slot ))
    [ "${idx}" -lt "${total}" ] || continue
    log="${log_dir}/unit${idx}_slot${slot}.log"
    slice="$(IFS=,; echo "${cpus[*]:$(( slot * per_slot )):${per_slot}}")"
    echo "  slot ${slot} -> unit ${idx} (cores ${slice}, ${log})"
    PACK_SLOT="${slot}" SLURM_ARRAY_TASK_ID="${idx}" \
        PACK_REPO="${repo}" PACK_UNITS="${units}" \
        taskset -c "${slice}" bash "${inner}" > "${log}" 2>&1 &
    pids+=("$!"); idxs+=("${idx}"); slot_of+=("${slot}")
done

rc=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; unit_rc=$?
    echo "=== unit ${idxs[$i]} rc=${unit_rc} ==="
    tail -n 3 "${log_dir}/unit${idxs[$i]}_slot${slot_of[$i]}.log" 2>/dev/null
    [ "${unit_rc}" = 0 ] || rc="${unit_rc}"
done

echo "=== node block task=${task} rc=${rc} ==="
exit "${rc}"
