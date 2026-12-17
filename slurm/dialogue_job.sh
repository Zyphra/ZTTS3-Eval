#!/usr/bin/env bash
#SBATCH --job-name=dialogue
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=logs/slurm/dialogue-%j.out
# slurm/dialogue_job.sh -- the `dialogue` text family end to end on ONE GPU
# (`dev` partition): MELD in, the five sets built and verified, the two
# conversational systems smoke-tested with and without context.
#
#   sbatch slurm/dialogue_job.sh
#   DIALOGUE_PHASES=report sbatch --export=ALL slurm/dialogue_job.sh
#
# Phases:
#   prep      fetch MELD and MultiDialog (scripts/acquire_{meld,multidialog}.py;
#             sha256-pinned, skipped when cached), build data/{dialogue,multidialog}_<ref>/en
#             unless they already verify, run the set / scorer / results-table unit tests
#   emocheck  rebuild the emotion family and require it byte-identical (the
#             imported-prompt plumbing the dialogue family shares)
#   fetch     download Sesame CSM-1B at its pinned revision, then load it
#             offline and refuse any newly initialized weight
#   ceiling   emotion2vec+ on the real target turns of both families (human_emotion.txt)
#   smoke     DIALOGUE_SMOKE_N items of dialogue_clean/en through all four arms
#             (CSM-turns / Sesame, with / without context) into results/_smoke_*,
#             checked: wav counts, the server's given-turn log lines, context
#             changes the audio, emotion2vec+ scores every wav
#   report    regenerate RESULTS_CONDITIONS.md and print its dialogue section
#
#   DIALOGUE_PHASES   phases to run          (default "prep emocheck fetch ceiling smoke")
#   DIALOGUE_CKPT     CSM-turns checkpoint key (default zonos3mini-mect60k-lead32-step-25000)
#   DIALOGUE_SMOKE_N  smoke items per arm    (default 8)
#   EMO_PY            emotion2vec+ interpreter (default ~/.venvs/emotion2vec/bin/python)
#
# Every phase is idempotent. Exit status is nonzero if anything is incomplete.
# -u is omitted: the sourced serve_*.sh helpers probe optionally-unset variables.
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
job="${SLURM_JOB_ID:-local}"
mkdir -p logs/slurm

phases="${DIALOGUE_PHASES:-prep emocheck fetch ceiling smoke}"
ckpt="${DIALOGUE_CKPT:-zonos3mini-mect60k-lead32-step-25000}"
smoke_n="${DIALOGUE_SMOKE_N:-8}"
PY=.venv/bin/python
EMO_PY="${EMO_PY:-$HOME/.venvs/emotion2vec/bin/python}"
SESAME_REV=c92a71e1c419772e25be7dc14d952c2521a740ab

# The CSM-turns server prefers slot 0's tts port of slurm/lib_slurm.sh's per-job window
# (its IPC socket and rendezvous take the next two); a held port moves it (utils/lib_serve.sh).
. slurm/lib_slurm.sh
base=$(slurm_role_port "$(slurm_port_base 0)" tts)
export SERVE_LOG_DIR="$(slurm_server_log_dir "dialogue-${job}")"
# Everything runs from the local caches; phases that need the network set
# HF_HUB_OFFLINE=0 on their own command only.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== dialogue job=${job} node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} port=${base} ==="
echo "phases=${phases} ckpt=${ckpt} smoke_n=${smoke_n}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

rc=0
phase() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }
n_wavs() { find "$1/wavs" -name '*.wav' 2>/dev/null | grep -c ''; }
fail() { echo "[smoke] FAIL: $*"; rc=1; }

# --- prep ----------------------------------------------------------------------
if [[ " ${phases} " == *" prep "* ]]; then
    phase "prep: MELD + MultiDialog"
    HF_HUB_OFFLINE=0 ${PY} scripts/prep/acquire_meld.py || { echo "MELD acquisition failed" >&2; exit 2; }
    HF_HUB_OFFLINE=0 ${PY} scripts/prep/acquire_multidialog.py \
        || { echo "MultiDialog acquisition failed" >&2; exit 2; }
    for fam in dialogue multidialog; do
        phase "prep: build ${fam} sets"
        if ! ${PY} scripts/prep/build_eval_sets.py --all --text "${fam}" --verify-only; then
            ${PY} scripts/prep/build_eval_sets.py --all --text "${fam}" --overwrite \
                || { echo "${fam} build failed" >&2; exit 2; }
        fi
    done
    phase "prep: unit tests"
    ${PY} -m unittest tests.test_eval_sets tests.test_emotion_scorer tests.test_conditions \
        || { echo "unit tests failed" >&2; exit 2; }
fi

# --- emocheck ------------------------------------------------------------------
if [[ " ${phases} " == *" emocheck "* ]]; then
    phase "emocheck: emotion family rebuilds byte-identical"
    sums="logs/slurm/dialogue-${job}-emotion.sha256"
    sha256sum data/emotion_*/*/provenance.json data/emotion_clean/*/waveform/*.wav > "${sums}" \
        || { echo "cannot hash the emotion sets" >&2; exit 3; }
    ${PY} scripts/prep/build_eval_sets.py --all --text emotion --overwrite \
        || { echo "emotion rebuild failed" >&2; exit 3; }
    sha256sum --quiet -c "${sums}" || { echo "emotion family changed bytes" >&2; exit 3; }
    echo "emotion family unchanged ($(grep -c '' "${sums}") files)"
fi

# --- fetch ---------------------------------------------------------------------
if [[ " ${phases} " == *" fetch "* ]]; then
    phase "fetch: sesame/csm-1b@${SESAME_REV}"
    HF_HUB_OFFLINE=0 ${PY} -c "
from huggingface_hub import snapshot_download
print(snapshot_download('sesame/csm-1b', revision='${SESAME_REV}',
      allow_patterns=['*.json', '*.jinja', 'transformers-*.safetensors']))" \
        || { echo "CSM-1B download failed" >&2; exit 4; }
    load_log="logs/slurm/dialogue-${job}-sesame-load.log"
    CUDA_VISIBLE_DEVICES=0 ${PY} -c "
from transformers import AutoProcessor, CsmForConditionalGeneration
AutoProcessor.from_pretrained('sesame/csm-1b', revision='${SESAME_REV}')
CsmForConditionalGeneration.from_pretrained('sesame/csm-1b', revision='${SESAME_REV}', device_map='cuda')
print('ok')" > "${load_log}" 2>&1 || { cat "${load_log}"; echo "CSM-1B offline load failed" >&2; exit 4; }
    if grep -qi 'newly initialized\|not initialized' "${load_log}"; then
        cat "${load_log}"; echo "CSM-1B loaded with uninitialized weights" >&2; exit 4
    fi
    tail -n 1 "${load_log}"
fi

# --- ceiling -------------------------------------------------------------------
if [[ " ${phases} " == *" ceiling "* ]]; then
    for fam in dialogue multidialog; do
        for r in clean; do
            phase "ceiling: ${fam}_${r}"
            CUDA_VISIBLE_DEVICES=0 "${EMO_PY}" scripts/score/score_emotion.py --human "data/${fam}_${r}/en" || rc=$?
        done
    done
fi

# --- smoke ---------------------------------------------------------------------
if [[ " ${phases} " == *" smoke "* ]]; then
    rm -rf results/_smoke_{csmturns,csmturnsnoctx,sesame,sesamenoctx}
    for arm in csmturns csmturnsnoctx; do
        phase "smoke: ${arm}_${ckpt}"
        ctx=real; [ "${arm}" = csmturnsnoctx ] && ctx=none
        bash scripts/gen/run_csm_turns.sh \
            --checkpoint "${ckpt}" --task dialogue_clean --test-set en \
            --limit "${smoke_n}" --port "${base}" --gpu 0 --context "${ctx}" \
            --out-root "results/_smoke_${arm}" || fail "${arm} generation exited nonzero"
    done
    for arm in sesame sesamenoctx; do
        phase "smoke: ${arm}"
        ctx=real; [ "${arm}" = sesamenoctx ] && ctx=none
        bash scripts/gen/run_sesame.sh --task dialogue_clean --test-set en \
            --limit "${smoke_n}" --gpu 0 --context "${ctx}" \
            --out-root "results/_smoke_${arm}" || fail "${arm} generation exited nonzero"
    done

    phase "smoke: checks"
    for arm in csmturns csmturnsnoctx sesame sesamenoctx; do
        n="$(n_wavs "results/_smoke_${arm}/dialogue_clean/en")"
        [ "${n}" -eq "${smoke_n}" ] || fail "${arm}: ${n} wavs, expected ${smoke_n}"
    done
    grep -Eq 'Conversation dialogue_en_0001: [0-9]+ lines, [1-9][0-9]* given' \
        "logs/slurm/dialogue-${job}-csmturns.log" || fail "csmturns: no given context turns logged"
    grep -q 'Conversation dialogue_en_0001: 1 lines, 0 given' \
        "logs/slurm/dialogue-${job}-csmturnsnoctx.log" || fail "csmturnsnoctx: not a single-line conversation"
    grep -E 'Conversation dialogue_en_0001: ' "logs/slurm/dialogue-${job}-csmturns.log" \
        "logs/slurm/dialogue-${job}-csmturnsnoctx.log"
    for pair in "csmturns csmturnsnoctx" "sesame sesamenoctx"; do
        set -- ${pair}
        a="results/_smoke_$1/dialogue_clean/en/wavs/dialogue_en_0001.wav"
        b="results/_smoke_$2/dialogue_clean/en/wavs/dialogue_en_0001.wav"
        if [ ! -f "${a}" ] || [ ! -f "${b}" ]; then
            fail "$1/$2: dialogue_en_0001.wav missing"
        elif cmp -s "${a}" "${b}"; then
            fail "$1/$2: context did not change dialogue_en_0001.wav"
        fi
    done
    for arm in csmturns csmturnsnoctx sesame sesamenoctx; do
        dec="results/_smoke_${arm}/dialogue_clean/en"
        CUDA_VISIBLE_DEVICES=0 "${EMO_PY}" scripts/score/score_emotion.py --data data/dialogue_clean/en \
            --decode "${dec}" --min-coverage 0 || fail "${arm}: emotion scoring exited nonzero"
        grep -q "^#N_SCORED: ${smoke_n}\$" "${dec}/emotion_match.txt" 2>/dev/null \
            || fail "${arm}: emotion_match.txt does not score ${smoke_n} items"
    done
fi

# --- report --------------------------------------------------------------------
if [[ " ${phases} " == *" report "* ]]; then
    phase "report"
    ${PY} scripts/results_doc/build_conditions.py || rc=$?
    if grep -q '^## dialogue' RESULTS_CONDITIONS.md; then
        awk '/^## dialogue/,0' RESULTS_CONDITIONS.md
    else
        echo "RESULTS_CONDITIONS.md has no dialogue section" >&2; rc=1
    fi
fi

phase "done rc=${rc}"
exit "${rc}"
