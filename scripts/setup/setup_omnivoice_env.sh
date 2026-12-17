#!/usr/bin/env bash
# One-shot reproducible install for the OmniVoice (native upstream) generation venv.
#
# We run the authors' own `omnivoice` package IN-PROCESS (scripts/gen/generate_omnivoice.py)
# instead of the vLLM-Omni port, because the port does not condition the model the way
# upstream does: it inserts the request's language string verbatim (upstream uses its
# language ID), sets the clip length from a fixed placeholder (upstream paces it on the
# reference clip), skips the reference/output silence handling, and runs float32 one clip
# at a time (upstream: float16, batched). Model k2-fsa/OmniVoice, HF-cached.
#
# torch is pinned to the version upstream's README installs (2.8.0, cu128: the cluster
# driver is CUDA 12.8, and an unpinned torch pulls cu130 wheels that fall back to CPU).
#
# Idempotent; pass --force to nuke the venv.
#
#   bash scripts/setup/setup_omnivoice_env.sh
#   OMNIVOICE_VENV=/some/path bash scripts/setup/setup_omnivoice_env.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OMNIVOICE_VENV="${OMNIVOICE_VENV:-$HOME/.venvs/omnivoice}"
PY_VER="${PY_VER:-3.12}"
CUDA_TAG="${CUDA_TAG:-cu128}"
TORCH_VER="${TORCH_VER:-2.8.0}"
OMNIVOICE_SPEC="${OMNIVOICE_SPEC:-omnivoice==0.1.4}"
# omnivoice only asks for transformers>=5.3.0; pin the version the recipe was validated with.
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-transformers==5.26.0}"

. "${REPO_ROOT}/scripts/setup/lib_setup.sh"
setup_force_from_args "$@"

setup_step "1. uv venv ${OMNIVOICE_VENV} (python ${PY_VER})"
setup_venv "${OMNIVOICE_VENV}" "${PY_VER}"

setup_step "2. install torch/torchaudio ${TORCH_VER}+${CUDA_TAG}"
uv pip install --python "${OMNIVOICE_VENV}/bin/python" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
    "torch==${TORCH_VER}+${CUDA_TAG}" "torchaudio==${TORCH_VER}+${CUDA_TAG}"

setup_step "3. install ${OMNIVOICE_SPEC} + ${TRANSFORMERS_SPEC} + soundfile + tqdm"
uv pip install --python "${OMNIVOICE_VENV}/bin/python" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
    --index-strategy unsafe-best-match \
    "${OMNIVOICE_SPEC}" "${TRANSFORMERS_SPEC}" \
    "torch==${TORCH_VER}+${CUDA_TAG}" "torchaudio==${TORCH_VER}+${CUDA_TAG}" \
    soundfile tqdm

setup_step "4. smoke check: import omnivoice + torch CUDA"
"${OMNIVOICE_VENV}/bin/python" - <<'PY'
import importlib.metadata as md
import torch
from omnivoice import OmniVoice  # noqa: F401
from omnivoice.utils.lang_map import LANG_IDS
print("omnivoice", md.version("omnivoice"), "| torch", torch.__version__,
      "cuda?", torch.cuda.is_available(), "|", len(LANG_IDS), "language ids")
PY

cat <<EOF

OmniVoice venv ready at ${OMNIVOICE_VENV}.
Model k2-fsa/OmniVoice downloads to the HF cache on first run. Generate with:
  bash scripts/gen/run_omnivoice.sh                          # clean, the whole basket
  bash scripts/gen/run_omnivoice.sh --test-set hu --limit 8  # smoke test
EOF
