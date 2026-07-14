#!/usr/bin/env bash
# Train CST (Cross-Slice Transformer UNet) on all 5 folds sequentially.
# Each fold runs to completion before the next starts.
#
# Usage:
#   bash scripts/train_cst.sh                          # all 5 folds, GPUs 0,1,2
#   bash scripts/train_cst.sh --gpus 0,1,2,3           # use 4 GPUs
#   bash scripts/train_cst.sh --fold 0                 # single fold
#   bash scripts/train_cst.sh --output-dir /my/runs    # custom output directory
#
# Output (default): results/cst/fold_{0..4}/
#   stage1_best.pth   — best EMA checkpoint
#   training_log.csv  — per-epoch metrics
#
# Expected runtime: ~8h per fold on 3× A100.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GPUS="0,1,2"
FOLDS="0 1 2 3 4"
WORKERS=8
OUTPUT_BASE="results/cst"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)       GPUS="$2";        shift 2 ;;
        --fold)       FOLDS="$2";       shift 2 ;;
        --workers)    WORKERS="$2";     shift 2 ;;
        --output-dir) OUTPUT_BASE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

echo "Training CST | folds=${FOLDS} | gpus=${GPUS} | output=${OUTPUT_BASE}"

for FOLD in $FOLDS; do
    OUT="${OUTPUT_BASE}/fold_${FOLD}"
    echo ""
    echo "=== Fold ${FOLD} → ${OUT} ==="

    CUDA_VISIBLE_DEVICES="${GPUS}" python scripts/train.py \
        --model cst \
        --fold  "${FOLD}" \
        --gpus  "${GPUS}" \
        --output-dir "${OUT}" \
        --num-workers "${WORKERS}" \
        --seed  0

    echo "=== Fold ${FOLD} done. Best checkpoint: ${OUT}/stage1_best.pth ==="
done

echo ""
echo "All CST folds complete."
