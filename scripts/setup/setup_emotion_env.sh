#!/usr/bin/env bash
# One-shot reproducible install for the emotion2vec+ scorer venv.
#
# scripts/score/score_emotion.py replicates CV3-Eval's scripts/eval_emotation.py: the
# ModelScope emotion_recognition pipeline over iic/emotion2vec_plus_large (FunASR).
# modelscope/funasr are not in the main .venv (they would fight its vLLM pins), so the
# scorer gets its own venv, like the Kokoro / Echo / TTSDS venvs. Versions are pinned
# to match the CV3-Eval reference environment, so scores are comparable:
#   python 3.12, torch/torchaudio 2.11.0, modelscope 1.37.0, funasr 1.3.1,
#   librosa 0.11.0, scikit-learn 1.8.0, numpy 2.2.6, scipy 1.17.1, soundfile 0.13.1.
#
# The model is read from the ModelScope cache (~/.cache/modelscope/hub/models/iic/
# emotion2vec_plus_large); step 3 downloads it once if it is missing, so compute nodes
# can score offline afterwards.
#
# Idempotent: re-running re-checks each step. Pass --force to nuke the venv.
#
#   bash scripts/setup/setup_emotion_env.sh
#   VENV=/some/path bash scripts/setup/setup_emotion_env.sh   # override venv location
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${VENV:-$HOME/.venvs/emotion2vec}"
PY_VER="${PY_VER:-3.12}"
CUDA_TAG="${CUDA_TAG:-cu128}"
MODEL_ID="iic/emotion2vec_plus_large"
MODEL_DIR="${MODELSCOPE_CACHE:-$HOME/.cache/modelscope/hub}/models/${MODEL_ID}"

. "${REPO_ROOT}/scripts/setup/lib_setup.sh"
setup_force_from_args "$@"

setup_step "1. uv venv ${VENV} (python ${PY_VER})"
setup_venv "${VENV}" "${PY_VER}"
PY="${VENV}/bin/python"

setup_step "2. install torch/torchaudio 2.11.0 (${CUDA_TAG})"
uv pip install --python "${PY}" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
    --index-strategy unsafe-best-match \
    "torch==2.11.0" "torchaudio==2.11.0"

setup_step "3. install modelscope + funasr + scoring deps (CV3-Eval pins)"
# addict/simplejson/sortedcontainers/datasets/oss2/pillow are modelscope's imports on
# the pipeline path (modelscope.pipeline_inputs imports PIL); hydra/omegaconf/kaldiio/
# sentencepiece/jieba/... come in via funasr. numba/llvmlite are pinned because
# librosa.load's resampling path runs through them.
uv pip install --python "${PY}" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
    --index-strategy unsafe-best-match \
    "torch==2.11.0" "torchaudio==2.11.0" \
    "modelscope==1.37.0" "funasr==1.3.1" \
    "librosa==0.11.0" "scikit-learn==1.8.0" "numpy==2.2.6" "scipy==1.17.1" \
    "soundfile==0.13.1" "numba==0.65.0" "llvmlite==0.47.0" \
    "hydra-core==1.3.2" "omegaconf==2.3.0" "pillow==12.2.0" \
    "addict==2.4.0" "simplejson==4.1.1" "sortedcontainers==2.4.0" \
    "datasets==3.6.0" "oss2==2.19.1" tqdm

setup_step "4. model cache: ${MODEL_ID}"
if [ ! -f "${MODEL_DIR}/model.pt" ]; then
    "${PY}" -c "from modelscope import snapshot_download; print(snapshot_download('${MODEL_ID}'))"
fi

setup_step "5. warmup: load the pipeline offline and classify 1 s of silence"
"${PY}" - "${MODEL_DIR}" <<'PY'
import sys
import numpy as np
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

p = pipeline(task=Tasks.emotion_recognition, model=sys.argv[1])
r = p(np.zeros(16000, dtype=np.float32), granularity="utterance", extract_embedding=False)
assert len(r[0]["scores"]) == 9, r
print("  emotion2vec+ OK:", [lab.split("/")[-1] for lab in r[0]["labels"]])
PY

cat <<EOF

emotion2vec venv ready at ${VENV}.
Score with:
  ${PY} scripts/score/score_emotion.py --data data/emotion_clean/en --decode results/<sys>/emotion_clean/en
  ${PY} scripts/score/score_emotion.py --prompts data/emotion_clean/en
EOF
