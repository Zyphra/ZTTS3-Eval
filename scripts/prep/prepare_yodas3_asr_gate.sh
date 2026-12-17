#!/usr/bin/env bash
# YODAS3 gate loop: per language, alternate the GPU gate (`prepare_yodas3.py gate`:
# MMS-LID, ReDimNet2 cosine, SOTA-MOS) and the caption ASR gate until no video has a pair
# left to examine. The ASR backends run cheapest first -- Whisper large-v3, Qwen3-ASR
# (prepare_yodas3.GATE_QWEN_LANGS only), omniASR -- each forced to the language and each
# on the clips no earlier backend passed (`prepare_yodas3.py asr` ->
# asr_gate.<B>.<n>.tsv). `prepare_yodas3.py finalize` keeps a clip when a backend's CER vs
# the caption is <= 0.15, i.e. when ANY strong ASR agrees with its caption, and per video
# the lowest-rank pair that passes every gate.
#
#   YODAS3_WORK=/scratch/yodas3 YODAS3_GATE_GPU=0 \
#       bash scripts/prep/prepare_yodas3_asr_gate.sh --langs "ne lv"
#
# The three ASR servers start once (healthy ones on ASR_PORT / WHISPER_PORT /
# OMNIASR_PORT are reused). Parallel instances need disjoint GPUs and ports. Rerun = resume.
set +u
cd "$(dirname "$0")/../.." || exit 1

langs=""
max_rounds=6     # a video has <= 3 pairs: 3 gate+ASR rounds, plus slack for retries
. utils/parse_options.sh || exit 1
[ -n "${YODAS3_WORK}" ] || { echo "set YODAS3_WORK" >&2; exit 1; }
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python; fi
[ -n "${langs}" ] || langs=$("${PY}" -c 'from scripts.prep import prepare_yodas3 as y; print(" ".join(y.YODAS3_LANGS))')
gate_gpu=${YODAS3_GATE_GPU:-${ASR_GPU:-0}}

. scripts/score/serve_asr.sh
trap 'stop_asr_server; stop_whisper_server; stop_omniasr_server' EXIT INT TERM
start_asr_server || exit 1
start_whisper_server || exit 1
start_omniasr_server || exit 1

fails=0
for lang in ${langs}; do
    for ((round = 1; round <= max_rounds; round++)); do
        CUDA_VISIBLE_DEVICES=${gate_gpu} "${PY}" scripts/prep/prepare_yodas3.py gate --langs "${lang}" \
            || { fails=$((fails + 1)); break; }
        ran=0
        for b in whisper qwen omniasr; do
            case "${b}" in
                whisper) url=${WHISPER_BASE_URL} model=${WHISPER_MODEL} ;;
                qwen)    url=${ASR_BASE_URL} model=${ASR_MODEL} ;;
                omniasr) url=${OMNIASR_BASE_URL} model=${OMNIASR_MODEL} ;;
            esac
            n=$("${PY}" scripts/prep/prepare_yodas3.py asr --langs "${lang}" --backend "${b}" \
                    --url "${url}" --model "${model}") || { fails=$((fails + 1)); continue; }
            [ "${n:-0}" -gt 0 ] && ran=1
        done
        [ "${ran}" -eq 1 ] || break
    done
    echo "[asr-gate] ${lang}: done after ${round} round(s)"
done
echo "[asr-gate] done (${fails} failed step(s))"
[ "${fails}" -eq 0 ]
