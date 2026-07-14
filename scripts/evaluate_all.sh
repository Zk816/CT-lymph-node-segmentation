#!/usr/bin/env bash
# Evaluate all trained checkpoints and print the per-fold Dice table.
#
# Usage:
#   bash scripts/evaluate_all.sh                          # all models, all folds
#   bash scripts/evaluate_all.sh --model cst              # one model only
#   bash scripts/evaluate_all.sh --fold 0                 # one fold only
#   bash scripts/evaluate_all.sh --device cuda:1          # use a specific GPU
#   bash scripts/evaluate_all.sh --results-dir /my/runs   # custom results directory
#
# Reads:  {results-dir}/{model}/fold_{N}/stage1_best.pth
# Splits: data/processed/ver2_new/cv_splits_ver2/fold_{N}/val.json
# Prints: per-fold Dice, and mean across folds for each model.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODELS="cst unet transunet swinunet"
FOLDS="0 1 2 3 4"
DEVICE="cuda:0"
RESULTS_DIR="results"
SPLITS_ROOT="data/processed/ver2_new/cv_splits_ver2"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)       MODELS="$2";      shift 2 ;;
        --fold)        FOLDS="$2";       shift 2 ;;
        --device)      DEVICE="$2";      shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

echo "Evaluating models: ${MODELS}"
echo "Device: ${DEVICE}"
echo ""
printf "%-12s  %-8s  %-8s\n" "Model" "Fold" "Dice"
printf "%-12s  %-8s  %-8s\n" "------------" "--------" "--------"

for MODEL in $MODELS; do
    total=0
    count=0
    for FOLD in $FOLDS; do
        CKPT="${RESULTS_DIR}/${MODEL}/fold_${FOLD}/stage1_best.pth"
        SPLITS="${SPLITS_ROOT}/fold_${FOLD}"

        if [[ ! -f "$CKPT" ]]; then
            printf "%-12s  fold_%-3s  MISSING\n" "$MODEL" "$FOLD"
            continue
        fi

        DICE=$(python scripts/evaluate.py \
            --checkpoint "$CKPT" \
            --splits-dir "$SPLITS" \
            --device "$DEVICE" \
            2>/dev/null | python -c "import json,sys; d=json.load(sys.stdin); print(f\"{d['mean_dice']:.4f}\")")

        printf "%-12s  fold_%-3s  %s\n" "$MODEL" "$FOLD" "$DICE"
        total=$(python -c "print($total + $DICE)")
        count=$((count + 1))
    done

    if [[ $count -gt 0 ]]; then
        mean=$(python -c "print(f'{$total/$count:.4f}')")
        printf "%-12s  %-8s  %s\n" "$MODEL" "MEAN" "$mean"
    fi
    echo ""
done
