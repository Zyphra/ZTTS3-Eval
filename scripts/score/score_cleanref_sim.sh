#!/usr/bin/env bash
# Speaker similarity against the CLEAN ORIGINAL prompt, for the degraded-reference
# condition sets (data/<textfamily>_{tel,gsm,short,room}/<lang>/).
#
# Those sets condition the model on a degraded copy of the prompt, and
# `spk_simi_scores.txt` scores the generation against exactly that copy -- the
# as-heard number. It cannot say whether the degradation moved the voice: the
# reference moved with it. The set therefore also carries `ref_wav.scp` pointing
# at the clean original, and this script rescores the SAME generations against
# that, writing `spk_simi_scores.cleanref.txt` beside the published
# `spk_simi_scores.txt`, which stays untouched.
#
# Same embedder, same output format, same footer: the work is done by
# scripts/score/eval_speaker_similarity.py; only the reference list changes.
#
#   bash scripts/score/score_cleanref_sim.sh \
#       --data   data/<set>/<lang> \
#       --decode results/<sys>/<set>/<lang> \
#       [--ref-scp data/<set>/<lang>/ref_wav.scp] \
#       [--out spk_simi_scores.cleanref.txt] [--device cuda] [--overwrite true]
#
# --ref-scp defaults to <data>/ref_wav.scp and --out to spk_simi_scores.cleanref.txt.
# A file that passes the speaker-score resume gate (utils/benchmark.py file_problems
# "spk": stamps, an `avg` line that is not the n=0 stub, coverage) is kept unless
# --overwrite true. SCORE_GPU pins the GPU (as in scripts/score/lib_infer_scoring.sh).
set -eo pipefail
. utils/lib_common.sh || { echo "error: run from the repo root" 1>&2; exit 1; }
repo_py

data=""
decode=""
ref_scp=""
out="spk_simi_scores.cleanref.txt"
device="${SIM_DEVICE:-cuda}"
overwrite=false
help_message="usage: bash scripts/score/score_cleanref_sim.sh --data DATA --decode DECODE [--ref-scp SCP] [--out NAME] [--device D] [--overwrite true]"
. utils/parse_options.sh || exit 1

[ -n "${data}" ] && [ -n "${decode}" ] || {
    echo "[cleanref] ERROR: --data and --decode are required" 1>&2; exit 2; }
[ -d "${decode}/wavs" ] || {
    echo "[cleanref] ERROR: ${decode}/wavs does not exist" 1>&2; exit 1; }
ref_scp="${ref_scp:-${data}/ref_wav.scp}"
[ -s "${ref_scp}" ] || {
    echo "[cleanref] ERROR: ${ref_scp} missing -- only degraded-reference sets" \
         "carry a clean-reference list; a *_clean set has nothing to rescore" 1>&2
    exit 1; }

log="${decode}/${out}"
lang=$(basename "${decode%/}")
if [ "${overwrite}" != true ] && "${PY}" - "${log}" "${lang}" <<'PYEOF'
import sys
from utils.benchmark import file_problems
sys.exit(1 if file_problems("spk", sys.argv[1], sys.argv[2]) else 0)
PYEOF
then
    echo "[skip] ${log} already scored (--overwrite true to redo)"
    exit 0
fi

# wav.scp over the generations (the same construction lib_infer_scoring.sh uses),
# rebuilt here so this script also works on a decode dir that was never scored.
rm -f "${decode}/wav.scp"
find "${decode}/wavs" -name '*.wav' \
    | awk -F '/' '{print $NF, $0}' | sed 's@\.wav @ @g' > "${decode}/wav.scp"
[ -s "${decode}/wav.scp" ] || {
    echo "[cleanref] ERROR: no wavs under ${decode}/wavs" 1>&2; exit 1; }

echo "[cleanref] ${decode} vs ${ref_scp} -> ${log}"
if [ -n "${SCORE_GPU:-}" ]; then
    export CUDA_VISIBLE_DEVICES="${SCORE_GPU}"
fi
exec "${PY}" scripts/score/eval_speaker_similarity.py \
    --prompt-wavs "${ref_scp}" \
    --hyp-wavs "${decode}/wav.scp" \
    --log-file "${log}" \
    --device "${device}"
