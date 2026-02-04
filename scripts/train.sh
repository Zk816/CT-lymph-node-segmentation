#!/bin/bash
#
# Unified Training Script for Segmentation Models
#
# Usage:
#   bash scripts/train.sh <model> <version> [gpu_id]
#
# Examples:
#   bash scripts/train.sh unet ver1
#   bash scripts/train.sh transunet ver2 1
#   bash scripts/train.sh swin_unet ver1 0
#
# Supported models:
#   - unet, transunet, swin_unet, unetplusplus, cst
#
# Supported versions:
#   - ver1, ver2
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# --- Argument Parsing ---
MODEL=${1:-""}
VERSION=${2:-""}
GPU_ID=${3:-0}

if [ -z "$MODEL" ] || [ -z "$VERSION" ]; then
    echo "Usage: bash scripts/train.sh <model> <version> [gpu_id]"
    echo ""
    echo "Arguments:"
    echo "  model    : unet | transunet | swin_unet | unetplusplus | cst"
    echo "  version  : ver1 | ver2"
    echo "  gpu_id   : GPU device ID (default: 0)"
    echo ""
    echo "Examples:"
    echo "  bash scripts/train.sh unet ver1"
    echo "  bash scripts/train.sh transunet ver2 1"
    exit 1
fi

# --- Validation ---
VALID_MODELS="unet transunet swin_unet unetplusplus cst"
if [[ ! " $VALID_MODELS " =~ " $MODEL " ]]; then
    echo "Error: Invalid model '$MODEL'"
    echo "Valid models: $VALID_MODELS"
    exit 1
fi

if [ "$VERSION" != "ver1" ] && [ "$VERSION" != "ver2" ]; then
    echo "Error: Version must be 'ver1' or 'ver2'"
    exit 1
fi

# --- Paths ---
CONFIG_FILE="$PROJECT_ROOT/configs/training/segmentation/${MODEL}.yaml"
TRAIN_SCRIPT="$SCRIPT_DIR/train/train_segmentation.py"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

# --- Run Training ---
echo "========================================"
echo "Training: $MODEL ($VERSION)"
echo "========================================"
echo "Config : $CONFIG_FILE"
echo "Script : $TRAIN_SCRIPT"
echo "GPU    : $GPU_ID"
echo "========================================"
echo ""

cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES=$GPU_ID python3 "$TRAIN_SCRIPT" \
    --model "$MODEL" \
    --config "$CONFIG_FILE" \
    --version "$VERSION"

echo ""
echo "========================================"
echo "Training Complete: $MODEL ($VERSION)"
echo "========================================"
