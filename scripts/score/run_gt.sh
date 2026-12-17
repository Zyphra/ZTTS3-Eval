#!/usr/bin/env bash
# Ground-truth baselines: score REAL human audio with the same pipeline as the systems.
# Output is results/gt_<task>/<lang>/ (default; --out-root overrides), one leaf per language:
#
#   --task clean            (Clean, FLEURS-R)  the real PROMPT clips scored against
#       prompt_text. WER = the ASR error floor on genuine human speech; SOTA-MOS = the
#       real-audio quality ceiling. Speaker similarity is omitted (prompt vs itself is
#       degenerate ~100). The clean set retains prompt audio but not target audio, so
#       the GT is measured on the prompt clips rather than the target text.
#   --task clean_heldout  (Clean WER baseline)  every FLEURS-R dev+test recording
#       (data/clean_heldout, scripts/prep/prepare_fleurs_r_heldout.py) scored against its own
#       transcript, WER only, into results/gt_clean_heldout. The prompts above come partly
#       from FLEURS train, which fluid (en) has memorised (2026-12-13 checks, scripts/analysis/
#       cohere2_memorisation_split.py and heldout_gt_analyze.py); dev+test showed no such
#       sign. These are the WER floor the results docs compare systems against; gt_clean
#       keeps every other metric.
#   --task in-the-wild   (ITW, YODAS3)  the real TARGET recordings
#       (data/in-the-wild/<lang>/target_wav.scp) scored against `text`. WER and
#       SOTA-MOS as above; speaker similarity is prompt vs. real target -- the
#       held-out ceiling of the primary ITW speaker-similarity score.
#
#   bash scripts/score/run_gt.sh                                  # all Clean langs
#   bash scripts/score/run_gt.sh --test-set "en zh"
#   bash scripts/score/run_gt.sh --task in-the-wild        # all ITW langs
#
# Scoring is scripts/score/lib_infer_scoring.sh score_lang_dir in its gt_clean / gt_itw
# mode: each score kind of a leaf is rescored only when it is not current
# (utils/benchmark.py stale_kinds). Exits non-zero when any leaf had a failed step.
set +u

task=clean
test_set=""   # empty -> the task's basket, resolved after option parsing
out_root=""   # empty -> results/gt_<task>
help_message="usage: bash scripts/score/run_gt.sh [--task clean|clean_heldout|in-the-wild] [--test-set \"...\"] [--out-root D]"
. utils/parse_options.sh || { echo "error: run from the repo root" 1>&2; exit 1; }
case "${task}" in
    clean) mode=gt_clean ;;
    clean_heldout) mode=gt_heldout ;;
    in-the-wild) mode=gt_itw ;;
    *) echo "error: --task must be clean, clean_heldout or in-the-wild (got '${task}')" 1>&2; exit 1 ;;
esac
. utils/lib_common.sh || { echo "error: run from the repo root" 1>&2; exit 1; }
repo_py
[ -n "${test_set}" ] || test_set=$(python3 -m utils.benchmark langs "${task%_heldout}")
[ -n "${out_root}" ] || out_root=results/gt_${task}

. scripts/score/serve_asr.sh
trap 'stop_asr_server; stop_whisper_server; stop_omniasr_server; stop_fluid_server' EXIT INT TERM
make_room_for_omniasr ${test_set}   # shrink co-located vLLM mem-util if omniASR will join
start_asr_server || exit 1
maybe_start_whisper || exit 1
maybe_start_omniasr ${test_set} || exit 1
maybe_start_fluid ${test_set} || exit 1

. scripts/score/lib_infer_scoring.sh
pick_score_gpu

for lang in ${test_set}; do
    data=data/${task}/${lang}
    sd=${out_root}/${lang}
    if [ "${task}" = clean_heldout ]; then
        [ -f "${data}/target_wav.scp" ] || { echo "[skip] ${lang} (no target_wav.scp; run scripts/prep/prepare_fleurs_r_heldout.py)"; continue; }
    else
        [ -f "${data}/prompt_wav.scp" ] || { echo "[skip] ${lang} (no prompt_wav.scp)"; continue; }
    fi
    if [ "${task}" = "in-the-wild" ]; then
        [ -f "${data}/target_wav.scp" ] \
            || { echo "[skip] ${lang} (no target_wav.scp; run scripts/prep/prepare_yodas3.py finalize)"; continue; }
    fi
    echo "=== GT ${task}/${lang} ==="
    score_lang_dir "${data}" "${sd}" "${lang}" "${mode}"
    echo "  ${lang}: $(grep -h '^WER:' ${sd}/wav_res_ref_text.wer 2>/dev/null) | MOS=$(cat ${sd}/sota_mos_mean.txt 2>/dev/null)"
done
stop_asr_server; stop_whisper_server; stop_omniasr_server; stop_fluid_server; trap - EXIT INT TERM
echo "=== GT_${task} DONE -> ${out_root} (${SCORE_FAILS} failed step(s)) ==="
[ "${SCORE_FAILS}" -eq 0 ]
