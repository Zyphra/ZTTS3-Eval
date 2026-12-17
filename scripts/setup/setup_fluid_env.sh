#!/usr/bin/env bash
# One-shot reproducible install for the English ASR venv (FluidVoice-Labs/fluid-speech-pro).
#
# scripts/score/serve_fluid.py serves fluid-speech-pro (a Parakeet-TDT 0.6B v3 fine-tune,
# transformers ParakeetForTDT), the ASR for utils/benchmark.py FLUID_LANGS. It needs
# transformers >= 5.22; the shared main .venv pins an older one for vLLM, so the server gets
# its own venv, like the omniASR / SOTA-MOS venvs. torch is the CUDA 12.8 build (the cluster
# driver is CUDA 12.8). scripts/score/serve_asr.sh launches the server with $FLUID_PY
# (default ~/.venvs/fluidspeech/bin/python).
#
# Step 3 downloads the pinned model revision (utils/benchmark.py ASR_MODELS["fluid"]) into
# the HF cache once, so compute nodes can serve it with HF_HUB_OFFLINE=1, and transcribes
# one Clean GT clip on CPU: GPUs are used only via Slurm.
#
# Idempotent: re-running re-checks each step. Pass --force to nuke the venv.
#
#   bash scripts/setup/setup_fluid_env.sh
#   VENV=/some/path bash scripts/setup/setup_fluid_env.sh   # override venv location
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"

VENV="${VENV:-$HOME/.venvs/fluidspeech}"
PY_VER="${PY_VER:-3.12}"
CUDA_TAG="${CUDA_TAG:-cu128}"

. "${REPO_ROOT}/scripts/setup/lib_setup.sh"
setup_force_from_args "$@"

setup_step "1. uv venv ${VENV} (python ${PY_VER})"
setup_venv "${VENV}" "${PY_VER}"
PY="${VENV}/bin/python"

setup_step "2. install torch 2.11.0 (${CUDA_TAG}), transformers 5.23.0, server deps"
uv pip install --python "${PY}" "torch==2.11.0" --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
uv pip install --python "${PY}" "transformers==5.23.0" accelerate soundfile librosa \
    fastapi uvicorn python-multipart

setup_step "3. model cache + warmup: transcribe 1 s of synthetic audio (CPU)"
CUDA_VISIBLE_DEVICES= "${PY}" - <<'PY'
import sys
import numpy as np
sys.path.insert(0, ".")
from huggingface_hub import snapshot_download
from transformers import pipeline
from utils.benchmark import ASR_MODELS

model, rev = ASR_MODELS["fluid"]
snapshot_download(model, revision=rev)
asr = pipeline("automatic-speech-recognition", model=model, revision=rev, device=-1)
out = asr({"array": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000})
print(f"fluid-speech-pro OK: {out['text'][:80]!r}")
PY

cat <<EOF

fluid-speech-pro venv ready at ${VENV}.
scripts/score/serve_asr.sh (maybe_start_fluid) starts the server when a run includes English; run
GPU scoring inside a Slurm job:
  sbatch --chdir="\$(pwd -P)" --export=ALL slurm/score_job.sh bash scripts/score/run_score.sh --decode-dir <dir> --test-set en
EOF
