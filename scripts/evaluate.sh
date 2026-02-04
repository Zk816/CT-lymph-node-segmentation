#!/bin/bash
#
# Evaluation Script for All Segmentation Models
#
# Usage:
#   bash scripts/evaluate.sh                           # Evaluate all, output to outputs/ver1
#   bash scripts/evaluate.sh --output-dir outputs/ver2 # Custom output directory
#
# Supported models (auto-discovered from experiments/):
#   - unet, transunet, swin_unet, unetplusplus, cst
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
EVAL_SCRIPT="$SCRIPT_DIR/evaluate/evaluate_all_experiments.py"

echo "========================================"
echo "Evaluating All Segmentation Models"
echo "========================================"

cd "$PROJECT_ROOT"
python3 "$EVAL_SCRIPT" "$@"

echo ""
echo "========================================"
echo "Evaluation Complete!"
echo "========================================"
