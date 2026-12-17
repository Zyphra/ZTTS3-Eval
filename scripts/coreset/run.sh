#!/usr/bin/env bash
# End-to-end coreset pipeline: matrix -> fingerprints -> validation sweep -> panels.
#
# Everything here is offline and CPU-only. It reads the per-utterance scores already in
# results/ and never regenerates audio, so the whole selection and validation loop runs
# without a GPU.
#
#   bash scripts/coreset/run.sh              # full rebuild of the In-The-Wild set
#   CORESET_SETS="clean itw" bash scripts/coreset/run.sh  # both sets (see below)
#   CORESET_SKIP_MATRIX=1 bash scripts/coreset/run.sh   # reuse matrix_*.npz
#   CORESET_SKIP_VALIDATE=1 bash scripts/coreset/run.sh # skip the (slow) sweep
#
# Shipped panel sizes are the knee of the error-vs-k curve in RESULTS_CORESET.md, not
# round numbers: see docs/coreset.md for how they were chosen.
#
# The Clean coreset is frozen: its matrix, fingerprints, validation CSV and panels were
# built on the 35-language MSR-UTMOS-scored runs and index prompt/target near-duplicates
# that scripts/prep/drop_near_duplicates.py has since removed from data/clean, so
# re-selecting or re-exporting the Clean panels fails (docs/coreset.md). CORESET_SETS
# therefore defaults to `itw`. Step 7 writes only the sets in CORESET_SETS: carry the
# Clean sections of the previous RESULTS_CORESET.md over verbatim.
#
# RESULTS_CORESET.md is regenerated as the final step (step 7), for the sets in
# CORESET_SETS. It needs the validation CSVs from step 4 (skipping the sweep reuses the
# committed CSVs), the matrix and fingerprints from steps 2-3 for the live CI-coverage
# and delta-power sections, and the shipped mini panels from step 5 -- so regenerate it
# only via this pipeline, never by hand-editing the .md.
set -euo pipefail
cd "$(dirname "$0")/../.."

. utils/lib_common.sh
repo_py

CORESET_SETS=${CORESET_SETS:-itw}
MINI_SELECTOR=${MINI_SELECTOR:-strat_meta}
CLEAN_MINI_K=${CLEAN_MINI_K:-3500}
ITW_MINI_K=${ITW_MINI_K:-2000}
CLEAN_DELTA_K=${CLEAN_DELTA_K:-200}
ITW_DELTA_K=${ITW_DELTA_K:-200}

set_args=()
for s in ${CORESET_SETS}; do
    case "${s}" in
        clean|itw) set_args+=(--set "${s}") ;;
        *) echo "error: CORESET_SETS entries must be clean or itw (got '${s}')" 1>&2; exit 1 ;;
    esac
done

echo "=== 1. repair any tab/newline-corrupted .wer.raw records ==="
"${PY}" scripts/score/repair_wer_raw.py --apply

if [ -z "${CORESET_SKIP_MATRIX:-}" ]; then
    echo "=== 2. build the system x item matrix (+ reproduction gate) ==="
    "${PY}" scripts/coreset/build_matrix.py "${set_args[@]}" --verify
else
    echo "=== 2. skipped (CORESET_SKIP_MATRIX) ==="
fi

echo "=== 3. denoise item fingerprints ==="
"${PY}" scripts/coreset/denoise.py "${set_args[@]}"

if [ -z "${CORESET_SKIP_VALIDATE:-}" ]; then
    echo "=== 4. leave-family-out validation sweep (slow) ==="
    # One shared selector list for both sets (this is what produced the shipped CSVs).
    # itw additionally sweeps greedy; it is left off the clean set, where its O(k*N*M)
    # cost dominates the sweep for no new insight (validation_clean.csv has no greedy rows).
    SELECTORS=random_global,random_perlang,strat_meta,strat_quantile,median_quantile,strat_response,medoid_response,medoid_raw,highvar
    for s in ${CORESET_SETS}; do
        case "${s}" in
            itw)
                "${PY}" scripts/coreset/validate.py --set itw \
                    --ks 200,500,1000,2000 --seeds 0,1,2,3,4 \
                    --selectors "${SELECTORS},greedy" \
                    --report-selector "${MINI_SELECTOR}" --report-k "${ITW_MINI_K}" ;;
            clean)
                "${PY}" scripts/coreset/validate.py --set clean \
                    --ks 200,500,1000,2000,3500 --seeds 0,1,2,3,4 \
                    --selectors "${SELECTORS}" \
                    --report-selector "${MINI_SELECTOR}" --report-k "${CLEAN_MINI_K}" ;;
        esac
    done
else
    echo "=== 4. skipped (CORESET_SKIP_VALIDATE) ==="
fi

echo "=== 5. select the shipped panels ==="
for s in ${CORESET_SETS}; do
    case "${s}" in
        clean) mini_k=${CLEAN_MINI_K} delta_k=${CLEAN_DELTA_K} ;;
        itw)   mini_k=${ITW_MINI_K}   delta_k=${ITW_DELTA_K} ;;
    esac
    "${PY}" scripts/coreset/panel_select.py --set "${s}" --kind mini  --selector "${MINI_SELECTOR}" -k "${mini_k}"
    "${PY}" scripts/coreset/panel_select.py --set "${s}" --kind delta --selector delta -k "${delta_k}"
done

echo "=== 6. export panels as runnable task directories ==="
P=assets/coreset/panels
for s in ${CORESET_SETS}; do
    case "${s}" in
        clean) task=clean       mini_k=${CLEAN_MINI_K} delta_k=${CLEAN_DELTA_K} ;;
        itw)   task=in-the-wild mini_k=${ITW_MINI_K}   delta_k=${ITW_DELTA_K} ;;
    esac
    "${PY}" scripts/coreset/export_panel.py "${P}/${s}_mini_${MINI_SELECTOR}_k${mini_k}.json" --task "${task}_mini"  --overwrite
    "${PY}" scripts/coreset/export_panel.py "${P}/${s}_delta_delta_k${delta_k}.json"          --task "${task}_delta" --overwrite
done

echo "=== 7. regenerate RESULTS_CORESET.md from the CSVs + shipped panels ==="
"${PY}" scripts/coreset/gen_results_md.py "${set_args[@]}" > RESULTS_CORESET.md.tmp
mv RESULTS_CORESET.md.tmp RESULTS_CORESET.md
echo "wrote RESULTS_CORESET.md"

cat <<'EOF'

=== done ===
Run a system on a panel with the unmodified pipeline, e.g.:

  bash scripts/gen/run_omni.sh --model qwen3-tts-0.6b --task clean_mini --test-set en
  bash scripts/score/run_score.sh --decode-dir results/omni_qwen3-tts-0.6b/clean_mini --test-set en

Then read the weighted estimate of the FULL benchmark score:

  python scripts/coreset/score_panel.py --decode-dir results/omni_qwen3-tts-0.6b/clean_mini
EOF
