#!/usr/bin/env bash
# Generate with Sesame CSM-1B (scripts/gen/generate_sesame.py), in-process on one GPU,
# offline from the HF cache (slurm/dialogue_job.sh's `fetch` phase downloads the
# pinned revision once). Batch size, dtype and compilation are the generator's
# defaults.
#
#   bash scripts/gen/run_sesame.sh --task dialogue_clean --test-set en --limit 8
#
# Options (Kaldi-style "--name value", parsed by utils/parse_options.sh):
#   --task        data/<task>                                   (default dialogue_clean)
#   --test-set    languages within --task (default: every language built for it)
#   --list-langs  true = print the languages that would run and exit (default false)
#   --gpu         GPU index                                     (default 0)
#   --context     real | none | mismatched: dialogue.jsonl, nothing, or
#                 dialogue_mismatch.jsonl before the target line (default real)
#   --out-root    results root (default: gen_default_out_root; sesame row:
#                 results/sesame_csm1b, sesamenoctx_csm1b or sesamemismatch_csm1b)
#   --limit       only the first N utterances per set           (default 0 = all)
#   --overwrite   regenerate existing wavs                      (default false)
#   --seed        sampling seed                                 (default 0)
set -e

. scripts/gen/lib_gen.sh || { echo "error: run this from the repo root" 1>&2; exit 1; }

task=dialogue_clean
test_set=
list_langs=false
gpu=0
out_root=
context=real
limit=0
overwrite=false
seed=0

help_message="usage: bash scripts/gen/run_sesame.sh [--task T] [--test-set \"...\"] [--list-langs true] [--gpu N] [--out-root D] [--context real|none|mismatched] [--limit N] [--overwrite true] [--seed N]"
. utils/parse_options.sh || exit 1

GEN_NAME=sesame
names=$(gen_langs "${task}" "${test_set}") || exit 1
gen_maybe_list "${list_langs}" "${names}"
gen_nothing_to_do "${names}"

case "${context}" in
    real)       ctx_opt="" ;;
    none)       ctx_opt="--no-context" ;;
    mismatched) ctx_opt="--mismatched-context" ;;
    *) echo "error: --context must be real, none or mismatched" 1>&2; exit 1 ;;
esac
[ -n "${out_root}" ] || out_root=$(gen_default_out_root sesame csm1b "${context}")

ow_opt=""; [ "${overwrite}" = true ] && ow_opt="--overwrite"
ran=0
for nm in ${names}; do
    data_dir="data/${task}/${nm}"
    out_dir="${out_root}/${task}/${nm}"
    [ -f "${data_dir}/text" ] || { echo "[skip] ${data_dir}: no 'text' file" 1>&2; continue; }
    echo "=== [sesame] ${data_dir} -> ${out_dir} ${ctx_opt} ==="
    CUDA_VISIBLE_DEVICES="${gpu}" HF_HUB_OFFLINE=1 .venv/bin/python scripts/gen/generate_sesame.py \
        --data-dir "${data_dir}" --out-dir "${out_dir}" \
        --limit "${limit}" --seed "${seed}" ${ctx_opt} ${ow_opt}
    ran=$((ran + 1))
done

gen_require_ran "${ran}" "${names}" "${task}"
gen_done "${out_root}" "${task}" "${names}"
