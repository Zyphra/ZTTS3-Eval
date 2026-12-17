#!/usr/bin/env bash
# One-shot reproducible install for the SOTA-MOS scorer venv.
#
# scripts/score/score_sota_mos.py scores audio quality with SOTA-MOS
# (https://github.com/Scicom-AI-Enterprise-Organization/SOTA-MOS, HF Scicom-intl/SOTA-MOS).
# sotamos pins torch==2.8.0 / transformers<5 / numpy<2.3 / python<3.13, which fight the
# shared main .venv (vLLM: torch 2.11, transformers 5), so the scorer gets its own venv,
# like the emotion2vec / Kokoro / TTSDS venvs. The scorer re-execs itself into this venv
# ($SOTAMOS_PY, default ~/.venvs/sotamos/bin/python) when sotamos is not importable.
#
# Step 3 downloads the pinned model (system.json + 41 MB of fold checkpoints, into
# ~/.cache/sotamos/<revision>) and the three SSL backbones (data2vec-audio-large,
# XLS-R 300M, XLS-R 1B, into the HF cache) once, so compute nodes can score with
# HF_HUB_OFFLINE=1 afterwards. The warmup runs on CPU: GPUs are used only via Slurm.
#
# Idempotent: re-running re-checks each step. Pass --force to nuke the venv.
#
#   bash scripts/setup/setup_sotamos_env.sh
#   VENV=/some/path bash scripts/setup/setup_sotamos_env.sh   # override venv location
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"

VENV="${VENV:-$HOME/.venvs/sotamos}"
PY_VER="${PY_VER:-3.12}"
SOTAMOS_REF=72771fbc157afca19f89c9f5c03a36e6039cde41

. "${REPO_ROOT}/scripts/setup/lib_setup.sh"
setup_force_from_args "$@"

setup_step "1. uv venv ${VENV} (python ${PY_VER})"
setup_venv "${VENV}" "${PY_VER}"
PY="${VENV}/bin/python"

setup_step "2. install sotamos@${SOTAMOS_REF:0:9} (its own pins: torch 2.8.0, transformers<5)"
uv pip install --python "${PY}" \
    "sotamos @ git+https://github.com/Scicom-AI-Enterprise-Organization/SOTA-MOS@${SOTAMOS_REF}"

setup_step "3. model cache + warmup: score 2 s of low noise (CPU)"
"${PY}" - <<'PY'
import sys
sys.path.insert(0, ".")
import numpy as np
from scripts.score.score_sota_mos import load_model, score_wave

model = load_model("cpu")
s = score_wave(model, np.random.default_rng(0).standard_normal(32000).astype("float32") * 0.01,
               16000)
assert 1.0 < s < 5.0, s
print(f"SOTA-MOS OK: {s}")
PY

cat <<EOF

SOTA-MOS venv ready at ${VENV}.
Score with (any interpreter; the scorer re-execs into ${PY}); run GPU scoring inside a Slurm job:
  .venv/bin/python scripts/score/score_sota_mos.py --wav-scp <leaf>/wav.scp --out <leaf>/sota_mos_scores.txt --mean-out <leaf>/sota_mos_mean.txt
  sbatch --array=0-3 --chdir="\$(pwd -P)" --export=ALL scripts/score/rescore_all.sh   # every stale results/ leaf
EOF
