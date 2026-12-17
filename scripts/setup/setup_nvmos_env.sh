#!/usr/bin/env bash
# One-shot reproducible install for the NVMOS scorer venv (scripts/score/score_nvmos.py).
#
# NVMOS (github.com/yongaifadian1/NVMOS, code MIT; weights maimai11/NVMOS, Apache-2.0)
# scores the quality of one tagged non-verbal vocalization: SPEAR-L9 audio frames,
# an XLM-R large query over the `[tag]` span, a cross-attention regression head (0-5).
# It pins torch 2.5.1, which the main .venv cannot take, so it gets its own venv like
# the emotion2vec / Kokoro / TTSDS venvs. Everything is pinned:
#   python 3.10, torch/torchaudio 2.5.1+cu124, transformers 4.50.1,
#   huggingface_hub 0.30.2, safetensors 0.5.3, sentencepiece 0.2.0, numpy 1.26.4,
#   soundfile 0.13.1 (all inside NVMOS's requirements.txt ranges);
#   NVMOS code at commit NVMOS_COMMIT (no setup.py: the scorer adds it to sys.path);
#   model snapshots at the revisions in scripts/score/score_nvmos.py's PINS.
#
# Step 4 downloads the three model snapshots once into the Hugging Face cache, so
# compute nodes score offline afterwards (the scorer passes local_files_only=True).
#
# Idempotent: re-running re-checks each step. Pass --force to nuke the venv.
#
#   bash scripts/setup/setup_nvmos_env.sh
#   VENV=/some/path bash scripts/setup/setup_nvmos_env.sh   # override venv location
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${VENV:-$HOME/.venvs/nvmos}"
PY_VER=3.10
CUDA_TAG=cu124
NVMOS_HOME="${NVMOS_HOME:-$VENV/src/NVMOS}"
NVMOS_COMMIT=14c7f03e26b8a17d47fa36f97535b2f3134d099c

. "${REPO_ROOT}/scripts/setup/lib_setup.sh"
setup_force_from_args "$@"

setup_step "1. uv venv ${VENV} (python ${PY_VER})"
setup_venv "${VENV}" "${PY_VER}"
PY="${VENV}/bin/python"

setup_step "2. install torch/torchaudio 2.5.1 (${CUDA_TAG}) + NVMOS deps"
uv pip install --python "${PY}" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_TAG}" \
    --index-strategy unsafe-best-match \
    "torch==2.5.1" "torchaudio==2.5.1" "transformers==4.50.1" \
    "huggingface_hub==0.30.2" "safetensors==0.5.3" "sentencepiece==0.2.0" \
    "numpy==1.26.4" "soundfile==0.13.1"

setup_step "3. NVMOS code at ${NVMOS_COMMIT} -> ${NVMOS_HOME}"
setup_checkout https://github.com/yongaifadian1/NVMOS "${NVMOS_HOME}" "${NVMOS_COMMIT}"

setup_step "4. model snapshots (NVMOS scorer, SPEAR, XLM-R large)"
"${PY}" - "${REPO_ROOT}" <<'PY'
import importlib.util
import os
import sys

from huggingface_hub import snapshot_download

spec = importlib.util.spec_from_file_location("score_nvmos", os.path.join(sys.argv[1], "scripts", "score", "score_nvmos.py"))
sn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sn)

for repo in sn.BY_ID:          # loaded by id at `main`: main must be the pin
    got = snapshot_download(repo)
    if os.path.basename(got) != sn.PINS[repo]:
        sys.exit(f"{repo} main is {os.path.basename(got)}, pinned {sn.PINS[repo]}: "
                 f"upstream moved; re-pin")
    print(f"  {repo}@{sn.PINS[repo]}")
print("  " + snapshot_download(sn.XLMR_REPO, revision=sn.PINS[sn.XLMR_REPO],
                               allow_patterns=list(sn.XLMR_FILES)))
PY

setup_step "5. warmup: score the two NVMOS examples offline"
HF_HUB_OFFLINE=1 NVMOS_HOME="${NVMOS_HOME}" "${PY}" - "${REPO_ROOT}" "${NVMOS_HOME}" <<'PY'
import importlib.util
import os
import sys

repo, home = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
sys.path.insert(0, home)
spec = importlib.util.spec_from_file_location("score_nvmos", os.path.join(repo, "scripts", "score", "score_nvmos.py"))
sn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sn)

import torch

pipe = sn.build_pipeline("cuda" if torch.cuda.is_available() else "cpu")
bad = []
for name, want in (("example_low_cry_pred0.82", 0.82), ("example_high_cough_pred4.15", 4.15)):
    wav = os.path.join(home, "examples", name + ".wav")
    text = open(os.path.join(home, "examples", name + ".txt"), encoding="utf-8").read().strip()
    got = pipe.predict(wav, text)["score"]
    ok = abs(got - want) <= 0.05
    print(f"  {name}: {got:.4f} (want {want} +- 0.05) {'OK' if ok else 'MISS'}")
    bad += [] if ok else [name]
if bad:
    sys.exit(f"warmup missed on {', '.join(bad)}: stop and report; do not re-pin or widen")
PY

cat <<EOF

NVMOS venv ready at ${VENV}.
Score with:
  ${PY} scripts/score/score_nvmos.py --data data/nonverbal_clean/en --decode results/<sys>/nonverbal_clean/en
  ${PY} scripts/score/score_nvmos.py --human data/nonverbal_clean/en
EOF
