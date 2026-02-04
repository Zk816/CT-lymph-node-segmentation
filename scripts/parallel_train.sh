#!/bin/bash
#
# Parallel Training Script - Run multiple training jobs on separate GPUs
#
# Usage:
#   bash scripts/parallel_train.sh <model> [--gpus 0,1]
#
# Examples:
#   bash scripts/parallel_train.sh transunet
#   bash scripts/parallel_train.sh unet --gpus 0,1
#   bash scripts/parallel_train.sh swin_unet --gpus 2,3
#
# This script runs ver1 on first GPU and ver2 on second GPU in parallel.
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# --- Argument Parsing ---
MODEL=${1:-""}
GPU0=0
GPU1=1

# Parse optional --gpus argument
shift 1 2>/dev/null || true
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus)
            IFS=',' read -r GPU0 GPU1 <<< "$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ -z "$MODEL" ]; then
    echo "Usage: bash scripts/parallel_train.sh <model> [--gpus 0,1]"
    echo ""
    echo "Arguments:"
    echo "  model  : unet | transunet | swin_unet | unetplusplus | cst"
    echo ""
    echo "Options:"
    echo "  --gpus X,Y : GPU IDs for ver1 and ver2 (default: 0,1)"
    echo ""
    echo "Examples:"
    echo "  bash scripts/parallel_train.sh transunet"
    echo "  bash scripts/parallel_train.sh unet --gpus 2,3"
    exit 1
fi

# --- Validation ---
VALID_MODELS="unet transunet swin_unet unetplusplus cst"
if [[ ! " $VALID_MODELS " =~ " $MODEL " ]]; then
    echo "Error: Invalid model '$MODEL'"
    echo "Valid models: $VALID_MODELS"
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/training/segmentation/${MODEL}.yaml"
TRAIN_SCRIPT="$SCRIPT_DIR/train/train_${MODEL}.py"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "Error: Training script not found: $TRAIN_SCRIPT"
    exit 1
fi

# --- Setup Logging ---
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_VER1="$LOG_DIR/${MODEL}_ver1_${TIMESTAMP}.log"
LOG_VER2="$LOG_DIR/${MODEL}_ver2_${TIMESTAMP}.log"

# --- Run Parallel Training ---
echo "========================================"
echo "Parallel Training: $MODEL"
echo "========================================"
echo "Config  : $CONFIG_FILE"
echo "Ver1    : GPU $GPU0 -> $LOG_VER1"
echo "Ver2    : GPU $GPU1 -> $LOG_VER2"
echo "========================================"
echo ""

cd "$PROJECT_ROOT"

# Start ver1 on GPU0
echo "Starting ver1 training on GPU $GPU0..."
CUDA_VISIBLE_DEVICES=$GPU0 python3 "$TRAIN_SCRIPT" \
    --config "$CONFIG_FILE" \
    --version ver1 \
    > "$LOG_VER1" 2>&1 &
PID1=$!
echo "  PID: $PID1"

# Brief delay to avoid initialization conflicts
sleep 5

# Start ver2 on GPU1
echo "Starting ver2 training on GPU $GPU1..."
CUDA_VISIBLE_DEVICES=$GPU1 python3 "$TRAIN_SCRIPT" \
    --config "$CONFIG_FILE" \
    --version ver2 \
    > "$LOG_VER2" 2>&1 &
PID2=$!
echo "  PID: $PID2"

echo ""
echo "========================================"
echo "Training processes started:"
echo "  Ver1 (GPU $GPU0): PID $PID1"
echo "  Ver2 (GPU $GPU1): PID $PID2"
echo "========================================"
echo ""
echo "Monitor progress:"
echo "  tail -f $LOG_VER1"
echo "  tail -f $LOG_VER2"
echo ""
echo "Check GPU usage:"
echo "  nvidia-smi"
echo ""

# Wait for both processes
wait $PID1
EXIT1=$?

wait $PID2
EXIT2=$?

echo ""
echo "========================================"
echo "Parallel Training Complete!"
echo "========================================"
echo "Ver1 exit code: $EXIT1"
echo "Ver2 exit code: $EXIT2"
echo ""

if [ $EXIT1 -eq 0 ] && [ $EXIT2 -eq 0 ]; then
    echo "Both training runs completed successfully!"
    exit 0
else
    echo "One or more training runs failed. Check logs for details."
    exit 1
fi
