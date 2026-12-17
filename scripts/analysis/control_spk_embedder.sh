#!/usr/bin/env bash
# CONTROL (2026-08 methodology review): seen-speaker embedder contamination.
#
# The shipped speaker-similarity embedder (MECT-B2 `mect_b2_vb2.pt`) is trained on
# VoxCeleb2 + VoxBlink2 (YouTube speakers), the same kind of audio as the In-The-Wild
# (YODAS3) eval set, so an ITW spk score may be computed in a seen-domain regime. This
# control rescores an In-The-Wild language sample with `mect_b2_vc2.pt` (VoxCeleb2
# only) into ALTERNATE filenames (spk_simi_scores.vc2.txt); published scores are
# untouched.
# Readout: per-lang system rank agreement (Kendall tau) + adjacent-rank flips vs the
# published MECT-vb2 scores.
#
# Prereq: bash scripts/setup/setup_antspeaker_env.sh (on a login node; GPU nodes may lack
# GitHub/HF egress -- scoring is offline afterwards).
#
#   sbatch --job-name=ztts-ctl-spk --gpus=1 \
#          --cpus-per-task=14 --mem=100G --time=8:00:00 --chdir="$(pwd)" \
#          --output=logs/slurm/ztts-ctl-spk-%j.out scripts/analysis/control_spk_embedder.sh
set -euo pipefail
[ -f scripts/score/eval_speaker_similarity.py ] || cd "$(dirname "$0")/../.." || exit 1

LANGS="${CTL_LANGS:-en zh de th}"
PY="${PY:-.venv/bin/python}"
CTL_ID="$("${PY}" utils/mect_embedder.py --id --checkpoint mect_b2_vc2.pt)"

"${PY}" utils/mect_embedder.py --selftest --checkpoint mect_b2_vc2.pt || {
  echo "[ctl-spk] ERROR: MECT vc2 not installed (bash scripts/setup/setup_antspeaker_env.sh)"; exit 1; }

n_ok=0; n_fail=0; n_skip=0
for lg in ${LANGS}; do
  pscp="data/in-the-wild/${lg}/prompt_wav.scp"
  [ -f "${pscp}" ] || { echo "[skip] ${lg}: no prompt scp"; continue; }
  for d in results/*/in-the-wild/"${lg}" results/gt_in-the-wild/"${lg}"; do
    [ -d "${d}" ] || continue
    [ -s "${d}/wav.scp" ] || { echo "[skip] ${d} (no wav.scp)"; n_skip=$((n_skip+1)); continue; }
    out="${d}/spk_simi_scores.vc2.txt"
    if [ -s "${out}" ] && grep -q '^avg ' "${out}" && ! grep -q '^avg 0.00 0.00$' "${out}" \
       && grep -qxF "#EMBEDDER: ${CTL_ID}" "${out}"; then
      echo "[skip] ${d} (already scored)"; n_ok=$((n_ok+1)); continue
    fi
    echo "=== ctl-spk ${d} ==="
    if "${PY}" scripts/score/eval_speaker_similarity.py \
        --prompt-wavs "${pscp}" --hyp-wavs "${d}/wav.scp" \
        --log-file "${out}" --device cuda --checkpoint mect_b2_vc2.pt; then
      n_ok=$((n_ok+1))
    else
      echo "[ctl-spk] FAIL ${d}"; n_fail=$((n_fail+1))
    fi
  done
done
echo "[ctl-spk] done: ${n_ok} ok, ${n_fail} failed, ${n_skip} skipped"
[ "${n_fail}" -eq 0 ] && echo "CTL-SPK-OK"
