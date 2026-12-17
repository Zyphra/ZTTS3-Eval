#!/usr/bin/env bash
# Generate OmniVoice audio (native upstream) for the zero-shot benchmark. Runs the
# authors' `omnivoice` package IN-PROCESS via the dedicated venv from
# scripts/setup/setup_omnivoice_env.sh, the way their omnivoice-infer-batch tool does:
# float16, batches packed by length, voice cloning from the reference wav + transcript,
# the language passed as upstream's language ID, upstream generation defaults.
#
# This is NOT the vLLM-Omni port (run_omni.sh --model omnivoice-reftext ->
# results/omni_omnivoice-reftext). The port inserts the request's language string
# verbatim ("English" for most languages), fixes the clip length from the text alone
# instead of pacing it on the reference, skips upstream's silence handling of the
# reference and the output, and runs float32 one clip at a time.
#
# OmniVoice (k2-fsa/OmniVoice, 0.6B) declares 646 languages, so it covers every
# benchmark language. Writes <out-root>/<task>/<lang>/wavs/. Score with the command
# printed at the end (scripts/score/run_score.sh).
#
#   bash scripts/gen/run_omnivoice.sh                          # clean, the whole basket
#   bash scripts/gen/run_omnivoice.sh --test-set "en hu" --limit 8   # smoke test
#   bash scripts/gen/run_omnivoice.sh --task in-the-wild
#
# Options (Kaldi-style "--name value"):
#   --model       omnivoice (the only variant; accepted for slurm/gen_job.sh)
#   --model-dir   explicit HF id / path                      (default k2-fsa/OmniVoice)
#   --task        clean | in-the-wild | a family set         (default clean)
#   --test-set    langs to run (quote); '' = task default    (default '')
#   --list-langs  print the languages that would run, then exit (default false)
#   --seed        seed every RNG before each batch           (default '' = unseeded)
#   --out-root    results root    (default: gen_default_out_root -> results/omnivoice)
#   --limit       only the first N utterances per set        (default 0 = all)
#   --overwrite   regenerate existing wavs                   (default false)
#   --batch-duration  max (reference + generated) seconds per batch (default 1000,
#                 upstream's default; lower it if the GPU is shared)
#   --ref-resampler   librosa | torchaudio: how a 16 kHz reference is upsampled to the
#                 model's 24 kHz (default librosa = upstream; torchaudio = the vLLM-Omni
#                 port's, which scores higher on speaker similarity and SOTA-MOS: see
#                 scripts/gen/generate_omnivoice.py --help). Not upstream: give such a run
#                 its own --out-root.
# Venv: OMNIVOICE_VENV (default ~/.venvs/omnivoice).
set -e

. scripts/gen/lib_gen.sh || { echo "error: run this from the repo root" 1>&2; exit 1; }

model=omnivoice
model_dir=k2-fsa/OmniVoice
task=clean
test_set=
list_langs=false
seed=
out_root=
limit=0
overwrite=false
batch_duration=1000
ref_resampler=librosa

help_message="usage: bash scripts/gen/run_omnivoice.sh [--model omnivoice] [--model-dir D] [--task T] [--test-set \"...\"] [--list-langs true] [--seed N] [--out-root D] [--limit N] [--overwrite true] [--batch-duration S] [--ref-resampler librosa|torchaudio]"
. utils/parse_options.sh || exit 1
[ "${model}" = omnivoice ] || { echo "error: unknown model '${model}' (omnivoice)" 1>&2; exit 1; }
GEN_NAME=${model}
names=$(gen_langs "${task}" "${test_set}" "") || exit 1
gen_maybe_list "${list_langs}" "${names}"
gen_nothing_to_do "${names}"
[ -n "${out_root}" ] || out_root=$(gen_default_out_root omnivoice "${model}")

# The model is pre-downloaded; force HF offline so loading never stalls on a flaky hub
# connection. OMNIVOICE_ALLOW_DOWNLOAD=1 re-enables network fetches (first run).
if [ "${OMNIVOICE_ALLOW_DOWNLOAD:-0}" != 1 ]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
# transformers >= 5.2x swaps layers for "hub kernels" fetched from the Hugging Face Hub
# at load time whenever the `kernels` package is installed; offline that is an error
# ("kernels-community/rotary is not available in the local cache"). Keep the plain
# PyTorch layers: nothing to download, and the code path upstream released against.
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-NO}

gen_venv_py OMNIVOICE_VENV "$HOME/.venvs/omnivoice" "run 'bash scripts/setup/setup_omnivoice_env.sh' first"
seed_opt=""; [ -n "${seed}" ] && seed_opt="--seed ${seed}"

ran=0
for nm in ${names}; do
    data_dir="data/${task}/${nm}"
    out_dir="${out_root}/${task}/${nm}"
    if [ ! -f "${data_dir}/text" ]; then
        echo "[skip] ${data_dir}: no 'text' file" 1>&2; continue
    fi
    ow_opt=""; [ "${overwrite}" = "true" ] && ow_opt="--overwrite"
    echo "=== [${model}] ${data_dir} -> ${out_dir}  (${model_dir}) ==="
    "${PY}" scripts/gen/generate_omnivoice.py \
        --data-dir "${data_dir}" \
        --out-dir "${out_dir}" \
        --model-dir "${model_dir}" \
        --batch-duration "${batch_duration}" \
        --ref-resampler "${ref_resampler}" \
        --limit "${limit}" \
        ${seed_opt} ${ow_opt}
    ran=$((ran + 1))
done

gen_require_ran "${ran}" "${names}" "${task}"

gen_done "${out_root}" "${task}" "${names}"
