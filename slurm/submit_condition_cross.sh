#!/usr/bin/env bash
# slurm/submit_condition_cross.sh -- write the unit TSV for the condition
# cross and submit it as whole-node Slurm blocks.
#
#   bash slurm/submit_condition_cross.sh generate zonos2 kokoro
#   bash slurm/submit_condition_cross.sh score zonos2
#   bash slurm/submit_condition_cross.sh generate        # every roster system
#
# `generate` enumerates every (system, set, language, draw) that has a built
# set, that the system supports (utils/roster.py supports: its languages; a
# preset voice skips the clone families) and no finished wav directory. Draw
# counts come from utils/roster.py draws; draw 1 is results/<sys>/<set>,
# draw k >= 2 is results/_draws/run<k>/<sys>/<set> (seed k-1). `score`
# enumerates the same units' decode dirs that exist and scores each against its
# *data* set. Units are idempotent: a finished unit re-runs as a resume no-op,
# so a preempted block costs only its unfinished units.
#
# Environment:
#   CROSS_SETS    space-separated set names     (default: every data/<text>_<ref>)
#   CROSS_LANGS   space-separated languages     (default: whatever each set has)
#   CROSS_DRAWS   cap on draws per unit         (default: utils/roster.py draws)
#   CROSS_SLOTS   units packed per node         (default 8)
#   CROSS_DRYRUN  1 = write the TSV, print the sbatch line, do not submit
#   CROSS_LOCAL   1 = run the units one after another in this process, on GPU
#                 CROSS_GPU (default 0), instead of submitting node blocks. Used
#                 inside a single-GPU job (slurm/cross_dev_job.sh), where the
#                 job starts the TTS / ASR server once and every unit reuses it.
#   CROSS_EMIT_UNITS  1 = write the TSV and print only its path; the caller runs
#                 the units (slurm/cross_node_job.sh's 8-GPU work queue)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
. scripts/gen/cross_rules.sh

mode="${1:?usage: submit_condition_cross.sh <generate|score> [systems...]}"
shift
systems=("$@")
[ "${#systems[@]}" -gt 0 ] || mapfile -t systems < <(.venv/bin/python utils/roster.py names)

# Left out of the default list on purpose (name their sets in CROSS_SETS to run
# them): `entity` (the 120-item instrument-validation set behind
# RESULTS_ENTITY.md), `nonverbal` (drama3, not the roster), the archived
# dialogue families `dialogue multidialog` and their analysis samples
# `multidialogroll`, `dialogueroll` and `cottts`.
TEXT_FAMILIES="vbsent emotionx nsw entityx norm normcase homograph names longform oration joyo emotion
irregular pseudoword phoneseq repetition lengthsweep punctprosody stylechan"
# `whisper` / `shout`: stylechan's style prompts (scripts/prep/build_eval_sets.py FAMILY_REFS)
REF_CONDS="clean tel gsm short room xling whisper shout"
slots="${CROSS_SLOTS:-8}"
mkdir -p logs/slurm

all_sets() {
    if [ -n "${CROSS_SETS:-}" ]; then echo "${CROSS_SETS}"; return; fi
    local out=()
    for t in ${TEXT_FAMILIES}; do
        for r in ${REF_CONDS}; do
            [ -d "data/${t}_${r}" ] && out+=("${t}_${r}")
        done
    done
    echo "${out[@]}"
}

set_langs() {  # <set>
    if [ -n "${CROSS_LANGS:-}" ]; then echo "${CROSS_LANGS}"; return; fi
    local out=()
    for d in "data/${1}"/*/; do
        [ -s "${d}/text" ] && out+=("$(basename "${d}")")
    done
    echo "${out[@]}"
}

# A unit is finished when every uttid in the set's `text` has a wav.
wavs_complete() {  # <decode dir> <set> <lang>
    local dec="$1" set="$2" lg="$3"
    local want have
    # `grep -c` already prints 0 on no match (and exits 1); `|| echo 0` would
    # append a second 0 and break the comparison, so default only when empty.
    want="$(grep -c '' "data/${set}/${lg}/text" 2>/dev/null)"
    have="$(find "${dec}/${lg}/wavs" -name '*.wav' 2>/dev/null | grep -c '')"
    [ "${want:-0}" -gt 0 ] && [ "${have:-0}" -ge "${want:-0}" ]
}

# Draw directories of one (system, set, language), one per line:
# "<draw> <decode dir>". Nothing when a roster system does not support it. A
# system off the roster (the archived dialogue systems, drama3) runs what it is
# given, one draw.
unit_draws() {  # <system> <set> <lang>
    local sys="$1" set="$2" lg="$3" nd=1 d rc
    .venv/bin/python utils/roster.py supports "${sys}" "${set}" "${lg}" 2>/dev/null
    rc=$?
    [ "${rc}" = 1 ] && return 0
    [ "${rc}" = 0 ] && nd="$(.venv/bin/python utils/roster.py draws "${sys}" "${set%_*}")"
    if [ -n "${CROSS_DRAWS:-}" ] && [ "${nd}" -gt "${CROSS_DRAWS}" ]; then nd="${CROSS_DRAWS}"; fi
    for d in $(seq 1 "${nd}"); do
        if [ "${d}" = 1 ]; then echo "1 results/${sys}/${set}"; else echo "${d} results/_draws/run${d}/${sys}/${set}"; fi
    done
}

# One TSV per submission, named after the systems in it: a second submission
# must not overwrite the file a queued array is still waiting to read. The job
# id and PID keep two jobs of the same system that start in the same second
# (one per text family, say) from sharing -- and truncating -- one file.
# More than three systems (the whole roster) would overrun a file name: "roster<N>".
tag="$(IFS=-; echo "${systems[*]}")"
[ "${#systems[@]}" -gt 3 ] && tag="roster${#systems[@]}"
units="logs/slurm/cross_${mode}_${tag}_$(date +%Y%m%d-%H%M%S)_${SLURM_JOB_ID:-local}-$$_units.tsv"
: > "${units}"

case "${mode}" in
generate)
    for sys in "${systems[@]}"; do
        for set in $(all_sets); do
            for lg in $(set_langs "${set}"); do
                while read -r d dec; do
                    wavs_complete "${dec}" "${set}" "${lg}" && continue
                    printf '%s\t%s\t%s\t%s\n' "${sys}" "${set}" "${lg}" "${d}" >> "${units}"
                done < <(unit_draws "${sys}" "${set}" "${lg}")
            done
        done
    done
    inner=slurm/set_generate_job.sh
    ;;
score)
    for sys in "${systems[@]}"; do
        for set in $(all_sets); do
            for lg in $(set_langs "${set}"); do
                # What each family is graded by (slurm/set_score_job.sh), and nothing
                # more: a reading family's units skip speaker similarity and SOTA-MOS,
                # and run the ASR pass alone (`wer`) only where the grade is read off
                # its transcript (nsw, entityx, norm) or is WER itself (longform,
                # oration). `names` is graded on one token of each name that has an authored,
                # Kokoro-checked reading (`namepron`: scripts/score/score_irregular.py on the
                # item's `pron` contract; WER is not a pronunciation grade). A unit generated through the harness
                # (scripts/gen/cross_rules.sh) is multi-segment audio, so its WER (and,
                # for a `core` set, similarity and MOS) come from the long-audio scorers.
                # The item-bank families: irregular / pseudoword / phoneseq are graded on
                # the audio (PhoneticXeus), repetition / lengthsweep on the ASR transcript,
                # punctprosody on paired prosody; stylechan_clean is the neutral control
                # (core only) the other stylechan conditions are graded against.
                case "${set}" in
                    vbsent_*)  metrics=core+xrec ;;
                    emotionx_*) metrics=core+emotion ;;
                    nsw_*)     metrics=wer+nsw ;;
                    entity_*)  metrics=core+entity ;;
                    entityx_*) metrics=wer+entity ;;
                    norm_*|normcase_*) metrics=wer+norm ;;
                    emotion_*) metrics=emotion ;;
                    dialogue_*|multidialog_*|multidialogroll_*|dialogueroll_*) metrics=core+emotion ;;
                    # `cottts` has no gold emotion: WER, similarity, MOS only
                    cottts_*)  metrics=core ;;
                    nonverbal_*) metrics=core+nvmos ;;
                    homograph_*) metrics=gop ;;
                    names_*)   metrics=namepron ;;
                    longform_*|oration_*) metrics=wer ;;
                    # Joyo Kanji Yomi Benchmark: its own Kana-CER / Sent-Kana-CER / CER (scripts/score/score_joyo.py)
                    joyo_*)    metrics=joyo ;;
                    irregular_*)    metrics=irregular ;;
                    pseudoword_*)   metrics=pseudoword ;;
                    phoneseq_*)     metrics=phoneseq ;;
                    repetition_*)   metrics=wer+repetition ;;
                    lengthsweep_*)  metrics=wer+lengthsweep ;;
                    punctprosody_*) metrics=punctprosody ;;
                    stylechan_clean) metrics=core ;;
                    stylechan_*)    metrics=core+stylechan ;;
                    # the controls the model is trained on (2026-12-14): streamed chunks, two-speaker turns,
                    # style instructions, pause marks; each graded on the transcript plus its own measure
                    stream_*)       metrics=wer+stream ;;
                    duet_*)         metrics=wer+duet ;;
                    instruct_*)     metrics=wer+instruct ;;
                    pauses_*)       metrics=wer+pauses ;;
                    *)         metrics=core ;;
                esac
                if uses_harness "${set}" "${lg}"; then
                    if [ "${metrics}" = wer ]; then metrics=longwer; else metrics=long; fi
                fi
                while read -r d dec; do
                    [ -d "${dec}/${lg}/wavs" ] || continue
                    printf '%s\t%s\t%s\t%s\n' "${dec}" "${set}" "${lg}" "${metrics}" >> "${units}"
                done < <(unit_draws "${sys}" "${set}" "${lg}")
            done
        done
    done
    inner=slurm/set_score_job.sh
    ;;
*)
    echo "unknown mode '${mode}'" >&2; exit 2 ;;
esac

n="$(grep -c '' "${units}")"
# CROSS_EMIT_UNITS=1: write the unit TSV and print only its path (nothing when
# empty) -- for a caller that runs the units itself (slurm/cross_node_job.sh).
if [ "${CROSS_EMIT_UNITS:-0}" = 1 ]; then
    [ "${n}" -gt 0 ] && echo "$(pwd -P)/${units}" || rm -f "${units}"
    exit 0
fi
[ "${n}" -gt 0 ] || { echo "[cross] nothing to do for mode=${mode}"; exit 0; }
if [ "${CROSS_LOCAL:-0}" = 1 ]; then
    echo "[cross] ${n} units, run serially on GPU ${CROSS_GPU:-0} from ${units}"
    rc=0
    for i in $(seq 0 $((n - 1))); do
        PACK_REPO="$(pwd -P)" PACK_UNITS="$(pwd -P)/${units}" PACK_SLOT="${CROSS_GPU:-0}" \
            SLURM_ARRAY_TASK_ID="${i}" bash "${inner}"
        unit_rc=$?
        echo "[cross] unit ${i}/${n} rc=${unit_rc}"
        [ "${unit_rc}" = 0 ] || rc="${unit_rc}"
    done
    exit "${rc}"
fi
blocks=$(( (n + slots - 1) / slots ))
echo "[cross] ${n} units -> ${blocks} node block(s) in ${units}"

cmd=(sbatch --gres "${CROSS_GRES:-gpu:8}" --cpus-per-task "${CROSS_CPUS:-96}" --mem "${CROSS_MEM:-0}"
     --array "0-$((blocks - 1))" --chdir "$(pwd -P)"
     --output "logs/slurm/cross-${mode}-%A_%a.out")
[ -n "${CROSS_PARTITION:-}" ] && cmd+=(--partition "${CROSS_PARTITION}")
[ -n "${CROSS_ACCOUNT:-}" ] && cmd+=(--account "${CROSS_ACCOUNT}")
[ -n "${CROSS_QOS:-}" ] && cmd+=(--qos "${CROSS_QOS}")
cmd+=(slurm/node_pack_job.sh)
export PACK_REPO="$(pwd -P)" PACK_INNER="${inner}" PACK_UNITS="$(pwd -P)/${units}" PACK_SLOTS="${slots}"
if [ "${CROSS_DRYRUN:-0}" = 1 ]; then
    echo "[cross] dry run: PACK_INNER=${PACK_INNER} PACK_UNITS=${PACK_UNITS} ${cmd[*]}"
    exit 0
fi
"${cmd[@]}"
