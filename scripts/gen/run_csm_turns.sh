#!/usr/bin/env bash
# Generate with a ZONOS3 Mini CSM-turns fine-tune, starting/stopping its server
# (scripts/gen/serve_csm_turns.sh) unless --server names a running one.
#
# For each language of --test-set this calls scripts/gen/generate_csm_turns.py on
# data/<task>/<lang> and writes <out-root>/<task>/<lang>/wavs/. --context picks what
# precedes the target line on a dialogue set: `real` (dialogue.jsonl, the
# csmturns_<key> system), `none` (the line alone, csmturnsnoctx_<key>) or
# `mismatched` (dialogue_mismatch.jsonl: same speakers, another conversation,
# csmturnsmismatch_<key>).
#
#   bash scripts/gen/run_csm_turns.sh --checkpoint zonos3mini-mect60k-lead32-step-25000 \
#       --task dialogue_clean --test-set en --limit 8
#
# Options (Kaldi-style "--name value", parsed by utils/parse_options.sh):
#   --checkpoint  key: $CSMT_CKPT_ROOT/csm-turns-<key>              (required)
#   --task        data/<task>                                       (default dialogue_clean)
#   --test-set    languages within --task (default: every language built for it)
#   --list-langs  true = print the languages that would run and exit (default false)
#   --server      external server URL; EMPTY = launch our own       (default '')
#   --gpu         GPU index for the launched server                 (default 0)
#   --port        port for the launched server (+1, +2 used too)    (default 1919)
#   --out-root    results root (default: gen_default_out_root; csm_turns row:
#                 results/csmturns_<key>, csmturnsnoctx_<key> or csmturnsmismatch_<key>)
#   --workers     concurrent requests                               (default 4)
#   --limit       only the first N utterances per set               (default 0 = all)
#   --overwrite   regenerate existing wavs                          (default false)
#   --context     real | none | mismatched                          (default real)
#   --seed        sampling seed                                     (default 0)
#
#   CSMT_CKPT_ROOT  (required: path to csm-turns checkpoints root)
set -e

. scripts/gen/lib_gen.sh || { echo "error: run this from the repo root" 1>&2; exit 1; }

checkpoint=
task=dialogue_clean
test_set=
list_langs=false
server=""
gpu=0
port=1919
out_root=
workers=4
limit=0
overwrite=false
context=real
seed=0

help_message="usage: bash scripts/gen/run_csm_turns.sh --checkpoint KEY [--task T] [--test-set \"...\"] [--list-langs true] [--server URL] [--gpu N] [--port N] [--out-root D] [--workers N] [--limit N] [--overwrite true] [--context real|none|mismatched] [--seed N]"
. utils/parse_options.sh || exit 1

GEN_NAME=csm_turns
names=$(gen_langs "${task}" "${test_set}") || exit 1
gen_maybe_list "${list_langs}" "${names}"
gen_nothing_to_do "${names}"

if [ -z "${checkpoint}" ]; then
    echo "error: --checkpoint is required" 1>&2
    echo "${help_message}" 1>&2
    exit 1
fi
ckpt_dir="${CSMT_CKPT_ROOT:?set CSMT_CKPT_ROOT}/csm-turns-${checkpoint}"
if [ ! -d "${ckpt_dir}" ]; then
    echo "error: no checkpoint dir ${ckpt_dir}" 1>&2
    exit 1
fi
case "${context}" in
    real)       ctx_opt="" ;;
    none)       ctx_opt="--no-context" ;;
    mismatched) ctx_opt="--mismatched-context" ;;
    *) echo "error: --context must be real, none or mismatched" 1>&2; exit 1 ;;
esac
[ -n "${out_root}" ] || out_root=$(gen_default_out_root csm_turns "${checkpoint}" "${context}")
repo_py

if [ -z "${server}" ]; then
    export CSMT_MODEL="${ckpt_dir}" CSMT_PORT="${port}" CSMT_GPU="${gpu}"
    . scripts/gen/serve_csm_turns.sh
    trap stop_csmt_server EXIT INT TERM
    if ! start_csmt_server; then
        echo "error: failed to launch the CSM-turns server (see log above)" 1>&2
        exit 1
    fi
    server="${CSMT_BASE_URL}"
else
    echo "[csmturns] using external server ${server} (not managed here)"
fi

ow_opt=""; [ "${overwrite}" = true ] && ow_opt="--overwrite"
ran=0
for nm in ${names}; do
    data_dir="data/${task}/${nm}"
    out_dir="${out_root}/${task}/${nm}"
    [ -f "${data_dir}/text" ] || { echo "[skip] ${data_dir}: no 'text' file" 1>&2; continue; }
    echo "=== [csmturns] ${data_dir} -> ${out_dir} ${ctx_opt} ==="
    "${PY}" scripts/gen/generate_csm_turns.py --server "${server}" \
        --data-dir "${data_dir}" --out-dir "${out_dir}" \
        --workers "${workers}" --limit "${limit}" --seed "${seed}" \
        ${ctx_opt} ${ow_opt}
    ran=$((ran + 1))
done

gen_require_ran "${ran}" "${names}" "${task}"
gen_done "${out_root}" "${task}" "${names}"
