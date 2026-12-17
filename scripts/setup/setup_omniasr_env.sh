#!/usr/bin/env bash
# One-shot reproducible install for the omniASR scorer venv (scripts/score/serve_omniasr.py).
#
# Meta Omnilingual ASR (github.com/facebookresearch/omnilingual-asr, Apache-2.0) scores
# the Clean-set languages in utils/benchmark.py OMNIASR_LANG_CODE. It is built on fairseq2 0.6 and
# torch 2.8, which the main .venv (vLLM) cannot take, so it gets its own venv like the
# NVMOS / TTSDS ones. Pinned: python 3.12, omnilingual-asr 0.2.0 (fairseq2 0.6,
# torch/torchaudio 2.8.0+cu128), fastapi 0.162.0, uvicorn 0.54.0,
# python-multipart 0.0.33, soundfile 0.14.0.
#
# Step 3 downloads the model checkpoint (30 GB) and tokenizer once into the fairseq2
# asset cache (~/.cache/fairseq2/assets), so the server's first start on a compute
# node does not spend its startup timeout downloading.
#
# Idempotent: re-running re-checks each step. Pass --force to nuke the venv.
#
#   bash scripts/setup/setup_omniasr_env.sh
#   VENV=/some/path bash scripts/setup/setup_omniasr_env.sh   # then export OMNIASR_PY=/some/path/bin/python
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="${VENV:-$HOME/.venvs/omniasr}"
PY_VER=3.12
MODEL_CARD="${OMNIASR_MODEL:-omniASR_LLM_Unlimited_7B_v2}"

. "${REPO_ROOT}/scripts/setup/lib_setup.sh"
setup_force_from_args "$@"

setup_step "1. uv venv ${VENV} (python ${PY_VER})"
setup_venv "${VENV}" "${PY_VER}"

setup_step "2. packages"
uv pip install --python "${VENV}/bin/python" \
    omnilingual-asr==0.2.0 torch==2.8.0 torchaudio==2.8.0 \
    fastapi==0.162.0 uvicorn==0.54.0 python-multipart==0.0.33 soundfile==0.14.0

setup_step "3. ${MODEL_CARD} checkpoint + tokenizer -> fairseq2 asset cache"
"${VENV}/bin/python" - "${MODEL_CARD}" <<'EOF'
import sys
from pathlib import Path

import omnilingual_asr
import yaml
from fairseq2.assets.download_manager import StandardAssetDownloadManager
from fairseq2.utils.uri import Uri

cards = {}
for f in (Path(omnilingual_asr.__file__).parent / "cards").rglob("*.yaml"):
    for d in yaml.safe_load_all(f.read_text()):
        if d and "name" in d:
            cards[d["name"]] = d
model = cards[sys.argv[1]]
tok = cards[model["tokenizer_ref"]]
mgr = StandardAssetDownloadManager(Path.home() / ".cache" / "fairseq2" / "assets")
print(mgr.download_model(Uri.maybe_parse(model["checkpoint"]), model["name"]))
print(mgr.download_tokenizer(Uri.maybe_parse(tok["tokenizer"]), tok["name"]))
EOF

setup_step "4. import check"
"${VENV}/bin/python" -c "
from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs
import sys; sys.path.insert(0, '${REPO_ROOT}')
from utils.benchmark import OMNIASR_LANG_CODE
missing = [c for c in OMNIASR_LANG_CODE.values() if c not in set(supported_langs)]
assert not missing, missing
print('omniASR ok:', len(supported_langs), 'languages; all', len(OMNIASR_LANG_CODE), 'benchmark ids supported')"
echo "done: OMNIASR_PY=${VENV}/bin/python"
