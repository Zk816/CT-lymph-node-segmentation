#!/usr/bin/env bash
# Train all baseline models (UNet, TransUNet, SwinUNet) on all 5 folds.
# Models run sequentially; folds within each model run sequentially.
#
# Usage:
#   bash scripts/train_baselines.sh                           # all models, all folds
#   bash scripts/train_baselines.sh --model unet              # one model, all folds
#   bash scripts/train_baselines.sh --fold 0                  # all models, fold 0 only
#   bash scripts/train_baselines.sh --gpus 0,1,2,3            # override GPU list
#   bash scripts/train_baselines.sh --output-dir /my/runs     # custom output directory
#
# Output (default): results/{unet,transunet,swinunet}/fold_{0..4}/
# Expected runtime: ~8h per fold per model on 3× A100.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GPUS="0,1,2"
MODELS="unet transunet swinunet"
FOLDS="0 1 2 3 4"
WORKERS=8
OUTPUT_BASE="results"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)       GPUS="$2";        shift 2 ;;
        --model)      MODELS="$2";      shift 2 ;;
        --fold)       FOLDS="$2";       shift 2 ;;
        --workers)    WORKERS="$2";     shift 2 ;;
        --output-dir) OUTPUT_BASE="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

echo "Training baselines | models=${MODELS} | folds=${FOLDS} | gpus=${GPUS} | output=${OUTPUT_BASE}"

for MODEL in $MODELS; do
    for FOLD in $FOLDS; do
        OUT="${OUTPUT_BASE}/${MODEL}/fold_${FOLD}"
        echo ""
        echo "=== ${MODEL} fold ${FOLD} → ${OUT} ==="

        CUDA_VISIBLE_DEVICES="${GPUS}" python scripts/train.py \
            --model "${MODEL}" \
            --fold  "${FOLD}" \
            --gpus  "${GPUS}" \
            --output-dir "${OUT}" \
            --num-workers "${WORKERS}" \
            --seed  0

        echo "=== ${MODEL} fold ${FOLD} done ==="
    done
done

echo ""
echo "All baseline folds complete."
