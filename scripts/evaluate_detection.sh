#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL=${1:-""}
CONFIG_NAME=${2:-""}
shift 2 2>/dev/null || true
EXTRA_ARGS="$@"

if [ -z "$MODEL" ] || [ -z "$CONFIG_NAME" ]; then
    echo "Usage: bash scripts/evaluate_detection.sh <model> <config_name> [options]"
    echo ""
    echo "Arguments:"
    echo "  model       : yolo | detr"
    echo "  config_name : Configuration name (e.g., yolov8n_ver1, detr_ver1)"
    echo ""
    echo "YOLO configs: yolov8n_ver1, yolov8n_ver2, yolo11n_ver1, yolo11n_ver2"
    echo "DETR configs: detr_ver1, detr_ver2"
    echo ""
    echo "Options (passed to Python script):"
    echo "  --weights PATH : Path to weights file"
    echo "  --conf X       : Confidence threshold"
    echo ""
    echo "Examples:"
    echo "  bash scripts/evaluate_detection.sh yolo yolov8n_ver1"
    echo "  bash scripts/evaluate_detection.sh detr detr_ver1"
    exit 1
fi

# --- Validation ---
VALID_MODELS="yolo detr"
if [[ ! " $VALID_MODELS " =~ " $MODEL " ]]; then
    echo "Error: Invalid model '$MODEL'"
    echo "Valid models: $VALID_MODELS"
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/models/detection/${MODEL}.yaml"
EVAL_SCRIPT="$SCRIPT_DIR/evaluate/evaluate_${MODEL}.py"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

if [ ! -f "$EVAL_SCRIPT" ]; then
    echo "Error: Evaluation script not found: $EVAL_SCRIPT"
    exit 1
fi

# --- Run Evaluation ---
echo "========================================"
echo "Evaluating Detection: $MODEL ($CONFIG_NAME)"
echo "========================================"
echo "Config : $CONFIG_FILE"
echo "Version: $CONFIG_NAME"
echo "Script : $EVAL_SCRIPT"
echo "Options: $EXTRA_ARGS"
echo "========================================"
echo ""

cd "$PROJECT_ROOT"
python3 "$EVAL_SCRIPT" \
    --config "$CONFIG_FILE" \
    --version "$CONFIG_NAME" \
    $EXTRA_ARGS

echo ""
echo "========================================"
echo "Evaluation Complete: $MODEL ($CONFIG_NAME)"
echo "========================================"
