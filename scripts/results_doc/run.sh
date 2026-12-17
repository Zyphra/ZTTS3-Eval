#!/usr/bin/env bash
# Regenerate RESULTS_CURRENT.md end-to-end.
#
# Build steps fill scripts/results_doc/_cache/ with JSON intermediates;
# plot steps emit PNGs into assets/plots/; gen_md.py writes RESULTS_CURRENT.md
# at the repo root. Each step is idempotent — safe to re-run.
# Interpreter: $PYTHON, else .venv/bin/python, else python3 (utils/lib_common.sh).

set -euo pipefail
cd "$(dirname "$0")/../.."
. utils/lib_common.sh
repo_py
echo "Using interpreter: $PY"

echo "[build_results]     snapshot results/ → _cache/results_snapshot.json"
$PY scripts/results_doc/build_results.py
echo "[build_speaking_rate] speaking-rate (char/s) payload (explorer view + prosody index items)"
$PY scripts/results_doc/build_speaking_rate.py
echo "[build_families]    reading-family payload (families view + the capability index's family items)"
$PY scripts/results_doc/build_families.py
echo "[build_capability_index] ECI-style capability, reading and prosody indices (IRT fit + bootstrap CIs)"
$PY scripts/results_doc/build_capability_index.py
echo "[plot_capability_time] capability index vs public release date"
$PY scripts/results_doc/plot_capability_time.py
echo "[plot_tradeoff]     WER vs rhythm / pitch-range tradeoff plots"
$PY scripts/results_doc/plot_tradeoff.py
echo "[gen_md]            write RESULTS_CURRENT.md"
$PY scripts/results_doc/gen_md.py
echo "[run_reliability]   reliability plates + gallery from GT .wer.raw"
PYTHON="$PY" bash scripts/plots/run_reliability.sh
echo "[build_reliability] interactive reliability payload for the explorer"
$PY scripts/results_doc/build_reliability.py
if [ -n "${ZTTS3_FREQ_TABLE:-}" ] || [ -f scripts/results_doc/_cache/corpus_10pct_freq.tsv.gz ] || [ -f assets/freq/corpus_10pct_eval_vocab.tsv.gz ]; then
    echo "[build_frequency]   training/corpus frequency payload (f50, e50, tail mass)"
    $PY scripts/results_doc/build_frequency.py
fi
if [ -f scripts/results_doc/_cache/speaker_rarity.tsv.gz ]; then
    echo "[build_voice_rarity] speaker-rarity stratified voice & WER payload"
    $PY scripts/results_doc/build_voice_rarity.py
fi
echo "[build_mpm_dist]    MPM GT-vs-system distribution overlap for the explorer"
$PY scripts/results_doc/build_mpm_dist.py
echo "[build_likelihood]  teacher-forced NLL, minimal pairs & codec-floor summary"
$PY scripts/results_doc/build_likelihood.py
echo "[build_quanta]      quanta probe acquisition curves along the training-step arm"
$PY scripts/results_doc/build_quanta.py
echo "[build_scaling]     same-recipe scaling arms & codec-floor comparison"
$PY scripts/results_doc/build_scaling.py
echo "[publish_snapshot]  copy shareable aggregates → explorer/snapshot/ (committed)"
$PY scripts/results_doc/publish_snapshot.py
