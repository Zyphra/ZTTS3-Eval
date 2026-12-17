#!/usr/bin/env bash
# Generate ZONOS3 Mini audio in-process (zonos2.tts.llm.TTSLLM from the bingua2-z3m-laci
# worktree; no server). One request per item with the release ZTTS2 eval policy (see
# scripts/gen/generate_zonos3_inproc.py). Optionally with the LACI guardrail (--laci true),
# which needs the alignment-head file from scripts/prep/laci_discover_heads.py.
#
# Writes <out-root>/<task>/<lang>/{wavs,codes,gen_meta.json[,laci]}. Score afterwards with
# scripts/score/run_score.sh / scripts/score/score_longform_wer.py.
#
#   bash scripts/gen/run_zonos3_inproc.sh --limit 2                 # smoke test, whole-speech requests
#   bash scripts/gen/run_zonos3_inproc.sh --laci true --seed 1      # LACI arm
#
# Options (Kaldi-style "--name value", parsed by utils/parse_options.sh):
#   --task        eval set                                     (default oration_clean)
#   --test-set    languages within --task; en and zh are supported (default: both, where built)
#   --list-langs  true = print the languages that would run and exit (default false)
#   --out-root    results root (default: gen_default_out_root; zonos3_inproc row:
#                 results/zonos3-inproc, results/zonos3-inproc_laci with --laci true)
#   --gpu         CUDA device index                            (default 0)
#   --seed        sampling seed (LACI retries use seed+1000*k) (default 0)
#   --laci        true = LACI guardrail                        (default false)
#   --heads       alignment-head JSON for --laci     (default assets/laci/zonos3_mini_mect60k_heads[_<lang>].json)
#   --max-tokens  per-request frame cap (15 frames = 1 s)      (default 9000)
#   --batch       requests per scheduler call                  (default 64)
#   --limit       only the first N utterances                  (default 0 = all)
#   --overwrite   regenerate existing wavs                     (default false)
#   --eager       decode without CUDA graphs (token-identical) (default false)
#   --text-norm   the runtime's NeMo text normalization before synthesis (default true)
set -e

. scripts/gen/lib_gen.sh || { echo "error: run this from the repo root" 1>&2; exit 1; }

task=oration_clean
test_set=
list_langs=false
out_root=
gpu=0
seed=0
laci=false
heads=
max_tokens=9000
batch=64
limit=0
overwrite=false
eager=false
text_norm=true

help_message="usage: bash scripts/gen/run_zonos3_inproc.sh [--task T] [--test-set \"en zh\"] [--list-langs true] [--out-root D] [--gpu N] [--seed S] [--laci true] [--heads F] [--max-tokens N] [--batch N] [--limit N] [--overwrite true] [--eager true] [--text-norm false]"
. utils/parse_options.sh || exit 1

GEN_NAME=zonos3_inproc
names=$(gen_langs "${task}" "${test_set}" "en zh") || exit 1
gen_maybe_list "${list_langs}" "${names}"
gen_nothing_to_do "${names}"
[ -n "${out_root}" ] || out_root=$(gen_default_out_root zonos3_inproc "" "${laci}")

[ -n "${ZONOS3_ENV:-}" ] && . "${ZONOS3_ENV}"

extra=()
[ "${laci}" = "true" ] && extra+=(--laci)
[ -n "${heads}" ] && extra+=(--heads "${heads}")
[ "${overwrite}" = "true" ] && extra+=(--overwrite)
[ "${eager}" = "true" ] && extra+=(--eager)
[ "${text_norm}" = "false" ] && extra+=(--no-text-norm)

ran=0
for nm in ${names}; do
    data_dir="data/${task}/${nm}"
    out_dir="${out_root}/${task}/${nm}"
    [ -f "${data_dir}/text" ] || { echo "[skip] ${data_dir}: no 'text' file" 1>&2; continue; }
    echo "=== [zonos3] ${data_dir} -> ${out_dir}  (seed=${seed} laci=${laci} text_norm=${text_norm} gpu=${gpu}) ==="
    CUDA_VISIBLE_DEVICES="${gpu}" ZONOS2_AUDIO_CODEC_DEVICE=cuda:0 ZONOS2_SPEAKER_EMBEDDER_DEVICE=cuda:0 \
        "${ZONOS3_PY}" scripts/gen/generate_zonos3_inproc.py \
        --data-dir "${data_dir}" --out-dir "${out_dir}" \
        --seed "${seed}" --max-tokens "${max_tokens}" --batch "${batch}" --limit "${limit}" "${extra[@]}"
    ran=$((ran + 1))
done

gen_require_ran "${ran}" "${names}" "${task}"
gen_done "${out_root}" "${task}" "${names}"
