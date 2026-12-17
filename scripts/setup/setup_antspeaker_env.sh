#!/usr/bin/env bash
# One-shot install of the S2 speaker-similarity embedder, MECT-B2 (AntSpeaker).
#
# Code: github.com/ant-research/AntSpeaker at utils/mect_embedder.py's CODE_COMMIT,
# cloned into third_party/AntSpeaker (gitignored; override with ANTSPEAKER_HOME).
# Its code files carry Apache-2.0 headers; the repository LICENSE and the weights
# (HF AntResearch/AntSpeaker at HF_REVISION: mect_b2_vb2.pt, mect_b2_vc2.pt) are
# CC-BY-NC-SA-4.0 (non-commercial).
#
# Run once on a node with GitHub + Hugging Face egress. Compute nodes score offline
# afterwards: utils/mect_embedder.load passes local_files_only=True.
#
#   bash scripts/setup/setup_antspeaker_env.sh
#   PY=/other/python bash scripts/setup/setup_antspeaker_env.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${REPO_ROOT}"
. "${REPO_ROOT}/scripts/setup/lib_setup.sh"

PY="${PY:-.venv/bin/python}"

setup_step "1. AntSpeaker code + MECT-B2 weights"
"$PY" utils/mect_embedder.py --fetch
setup_step "2. self-test both checkpoints"
"$PY" utils/mect_embedder.py --selftest --checkpoint mect_b2_vb2.pt
"$PY" utils/mect_embedder.py --selftest --checkpoint mect_b2_vc2.pt
