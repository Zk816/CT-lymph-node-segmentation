#!/usr/bin/env bash
# Full preprocessing pipeline for the lymph node dataset.
# Run steps in order. Each step is idempotent — safe to re-run.
#
# Usage:
#   bash scripts/preprocess.sh                    # ver2 (mediastinal, 256px)
#   bash scripts/preprocess.sh --dataset ver1     # full body (adds ABD_LYMPH, 384px)
#   bash scripts/preprocess.sh --step 4           # start from corridor crop
#
# Requirements: TotalSegmentator installed, Python env activated.
# Expected runtime: ~6-12h on a 32-core machine (TotalSegmentator dominates).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

START_STEP=1
DATASET=ver2
while [[ $# -gt 0 ]]; do
    case "$1" in
        --step) START_STEP="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

run_step() {
    local step=$1; local label=$2; local script=$3
    if [[ $step -ge $START_STEP ]]; then
        echo ""
        echo "=== Step ${step}: ${label} ==="
        python "$script" --dataset "$DATASET"
        echo "    Done."
    else
        echo "--- Step ${step}: ${label} (skipped) ---"
    fi
}

echo "Dataset: ${DATASET}"
run_step 1 "TotalSegmentator organ masks"  "src/preprocessing/01_run_totalseg.py"
run_step 2 "VOI extraction + resample"     "src/preprocessing/02_extract_voi_resample.py"
run_step 3 "Anatomy prior mask"            "src/preprocessing/03_create_prior.py"
run_step 4 "Corridor crop"                 "src/preprocessing/04_corridor_crop.py"
run_step 5 "Signed distance transform"     "src/preprocessing/05_compute_sdt.py"
run_step 6 "5-fold CV splits"              "src/preprocessing/06_create_cv_splits.py"

echo ""
echo "=== Preprocessing complete (${DATASET}) ==="
echo "Splits written to: data/processed/${DATASET}_new/cv_splits_${DATASET}/"
