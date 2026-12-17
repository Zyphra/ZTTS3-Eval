#!/usr/bin/env bash
# slurm/set_generate_job.sh -- generate one (system, set, language, draw) unit of
# the condition cross. One unit per GPU; pack whole nodes with slurm/node_pack_job.sh.
#
#   PACK_REPO   repo root                                   (default $PWD)
#   PACK_UNITS  unit TSV: system, set, lang[, draw]         (required; draw default 1)
#   PACK_SLOT   GPU index / slot when packed                (default 0)
#
# The TTS server port is the slot's tts port of slurm/lib_slurm.sh's per-job window
# (the port slurm/slot_hooks/generate.sh starts its per-GPU server on).
#
# The array task id (or PACK_SLOT under the packer) selects the TSV line.
# Draw 1 is the published leaf results/<sys>/<set>/<lang>; draw k >= 2 lives at
# results/_draws/run<k>/<sys>/<set>/<lang> and samples with seed k-1.
# scripts/gen/run_system.sh maps the system onto its generator.
set -uo pipefail

repo="${PACK_REPO:-$PWD}"
units="${PACK_UNITS:?PACK_UNITS is required}"
task="${SLURM_ARRAY_TASK_ID:-0}"
slot="${PACK_SLOT:-0}"
cd "${repo}" || exit 1
. scripts/gen/cross_rules.sh
. slurm/lib_slurm.sh
port=$(slurm_role_port "$(slurm_port_base "${slot}")" tts)

line="$(sed -n "$((task + 1))p" "${units}")"
[ -n "${line}" ] || { echo "no unit at index ${task} in ${units}" >&2; exit 2; }
IFS=$'\t' read -r sys set lang draw <<<"${line}"
draw="${draw:-1}"
if [ "${draw}" = 1 ]; then out_root="results/${sys}"; else out_root="results/_draws/run${draw}/${sys}"; fi
seed=$(( draw - 1 ))
[ -d "data/${set}/${lang}" ] || { echo "no set at data/${set}/${lang}" >&2; exit 3; }

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_MPS_PIPE_DIRECTORY="$(slurm_mps_dir "${SLURM_JOB_ID:-local}-${slot}")"

echo "=== generate sys=${sys} set=${set} lang=${lang} draw=${draw} slot=${slot} node=$(hostname) ==="
# Units the shared rule marks (scripts/gen/cross_rules.sh: multi-minute speeches)
# go through the system-neutral default harness: sentence
# units, one request each, stitched with a fixed pause, identical for every
# system (scripts/gen/generate_longform_harness.py drives scripts/gen/run_system.sh
# on the units). Same per-slot GPU and port. Harness families run one draw.
if uses_harness "${set}" "${lang}"; then
    [ "${draw}" = 1 ] || { echo "harness unit ${set}/${lang} has only draw 1 (got ${draw})" >&2; exit 2; }
    .venv/bin/python scripts/gen/generate_longform_harness.py --sys "${sys}" \
        --set "${set}" --lang "${lang}" --gpu "${slot}" --port "${port}"
    rc=$?
    echo "=== generate sys=${sys} set=${set} lang=${lang} rc=${rc} ==="
    exit "${rc}"
fi
bash scripts/gen/run_system.sh --sys "${sys}" --task "${set}" --test-set "${lang}" \
    --out-root "${out_root}" --gpu "${slot}" --port "${port}" --seed "${seed}"
rc=$?

echo "=== generate sys=${sys} set=${set} lang=${lang} rc=${rc} ==="
exit "${rc}"
