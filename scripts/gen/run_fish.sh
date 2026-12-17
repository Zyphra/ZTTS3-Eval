#!/usr/bin/env bash
# Generate zero-shot cloned audio with Fish Audio's hosted API (POST /v1/tts):
# every request carries its prompt wav and that wav's transcript as an inline
# reference, so no voice is stored on the account.
# HTTP client only (no GPU); loops every language of --task through
# scripts/gen/generate_fish.py.
#
#   uv sync --inexact --extra fish   # one-time; --inexact keeps the scorer extras
#   export FISH_API_KEY=...
#   bash scripts/gen/run_fish.sh --task clean_mini --test-set "en ja" --limit 4
#   bash scripts/gen/run_fish.sh --task in-the-wild
#
# The benchmark language is each data dir's basename; the client sends it as the
# text-normalization `language` where S3 Pro has a normalizer. Writes wavs to
# <out_root>/<task>/<lang>/wavs/ and skips existing wavs, so re-running retries
# failures. Each language prints the list-price cost of what it is about to
# send. Score with the command printed at the end (scripts/score/run_score.sh).
#
# Run it directly (it picks up .venv/bin/python); a bare `uv run` re-syncs and
# drops the optional extra.
#
# The account's plan caps CONCURRENT requests (pay-as-you-go 5, Starter 10,
# Growth 15, Scale 50); keep --workers, summed over every instance running on
# the account, under it. Past the cap the API answers 429 and the client backs
# off. A bad key, an empty balance or a forbidden request stops the whole run.
#
# Options (Kaldi-style "--name value", parsed by utils/parse_options.sh):
#   --model      s3-pro | s3-pro-free                         (default s3-pro)
#   --task       task group                                   (default clean)
#   --test-set   languages within --task   (default: every language of the task)
#   --out-root   results root (default: gen_default_out_root; fish row:
#                results/fish_<model>_clone)
#   --workers    concurrent requests per language             (default 4)
#   --latency    low | normal | balanced; '' = provider default (default '')
#   --limit      only the first N utterances per set          (default 0 = all)
#   --overwrite  regenerate existing wavs                     (default false)
#   --list-langs print the languages that would run and exit  (default false)
set -e

. scripts/gen/lib_gen.sh || { echo "error: run this from the repo root" 1>&2; exit 1; }

model=s3-pro
task=clean
test_set=
out_root=
workers=4
latency=
limit=0
overwrite=false
list_langs=false

help_message="usage: bash scripts/gen/run_fish.sh [--model s3-pro|s3-pro-free] [--task T] [--test-set \"...\"] [--out-root D] [--workers N] [--latency M] [--limit N] [--overwrite true] [--list-langs true]"
. utils/parse_options.sh || exit 1

case "${model}" in
    s3-pro|s3-pro-free) ;;
    *) echo "${help_message}" 1>&2; exit 1 ;;
esac
[ -n "${out_root}" ] || out_root=$(gen_default_out_root fish "${model}")

GEN_NAME=fish
names=$(gen_langs "${task}" "${test_set}") || exit 1
gen_maybe_list "${list_langs}" "${names}"
gen_nothing_to_do "${names}"

repo_py

ow_opt=""; [ "${overwrite}" = "true" ] && ow_opt="--overwrite"
lat_opt=(); [ -n "${latency}" ] && lat_opt=(--latency "${latency}")

ran=0
for nm in ${names}; do
    data_dir="data/${task}/${nm}"
    out_dir="${out_root}/${task}/${nm}"
    if [ ! -f "${data_dir}/text" ]; then
        echo "[skip] ${data_dir}: no 'text' file" 1>&2
        continue
    fi
    echo "=== [fish:${model}] ${data_dir} -> ${out_dir} ==="
    "${PY}" scripts/gen/generate_fish.py \
        --model "${model}" \
        --data-dir "${data_dir}" \
        --out-dir "${out_dir}" \
        --workers "${workers}" \
        "${lat_opt[@]}" \
        --limit "${limit}" \
        ${ow_opt}
    ran=$((ran + 1))
done

gen_require_ran "${ran}" "${names}" "${task}"

gen_done "${out_root}" "${task}" "${names}"
