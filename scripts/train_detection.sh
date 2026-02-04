#!/bin/bash
#
# Training Script for Detection Models
#
# Usage:
#   bash scripts/train_detection.sh <model> <config_name> [gpu_id]
#
# Examples:
#   bash scripts/train_detection.sh yolo yolov8n_ver1
#   bash scripts/train_detection.sh yolo yolo11n_ver2 1
#   bash scripts/train_detection.sh detr detr_ver1
#
# Available configs:
#   YOLO: yolov8n_ver1, yolov8n_ver2, yolo11n_ver1, yolo11n_ver2
#   DETR: detr_ver1, detr_ver2
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# --- Argument Parsing ---
MODEL=${1:-""}
CONFIG_NAME=${2:-""}
GPU_ID=${3:-0}

if [ -z "$MODEL" ] || [ -z "$CONFIG_NAME" ]; then
    echo "Usage: bash scripts/train_detection.sh <model> <config_name> [gpu_id]"
    echo ""
    echo "Arguments:"
    echo "  model       : yolo | detr"
    echo "  config_name : Configuration name (e.g., yolov8n_ver1, detr_ver1)"
    echo "  gpu_id      : GPU device ID (default: 0)"
    echo ""
    echo "YOLO configs: yolov8n_ver1, yolov8n_ver2, yolo11n_ver1, yolo11n_ver2"
    echo "DETR configs: detr_ver1, detr_ver2"
    echo ""
    echo "Examples:"
    echo "  bash scripts/train_detection.sh yolo yolov8n_ver1"
    echo "  bash scripts/train_detection.sh yolo yolo11n_ver2 1"
    echo "  bash scripts/train_detection.sh detr detr_ver1"
    exit 1
fi

# --- Validation ---
VALID_MODELS="yolo detr"
if [[ ! " $VALID_MODELS " =~ " $MODEL " ]]; then
    echo "Error: Invalid model '$MODEL'"
    echo "Valid models: $VALID_MODELS"
    exit 1
fi

TRAIN_SCRIPT="$SCRIPT_DIR/train/train_${MODEL}.py"

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "Error: Training script not found: $TRAIN_SCRIPT"
    exit 1
fi

# --- Run Training ---
echo "========================================"
echo "Training Detection: $MODEL"
echo "========================================"
echo "Config : $CONFIG_NAME"
echo "Script : $TRAIN_SCRIPT"
echo "GPU    : $GPU_ID"
echo "========================================"
echo ""

cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES=$GPU_ID python3 "$TRAIN_SCRIPT" --config "$CONFIG_NAME"

echo ""
echo "========================================"
echo "Training Complete: $MODEL ($CONFIG_NAME)"
echo "========================================"
