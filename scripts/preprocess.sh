#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VERSION=${1:-""}
shift 1 2>/dev/null || true

SKIP_SPLITTING=false
for arg in "$@"; do
    case $arg in
        --skip-splitting)
            SKIP_SPLITTING=true
            ;;
    esac
done

if [ -z "$VERSION" ]; then
    echo "Usage: bash scripts/preprocess.sh <version> [options]"
    echo ""
    echo "Arguments:"
    echo "  version  : ver1 | ver2"
    echo ""
    echo "Options:"
    echo "  --skip-splitting  : Skip train/val/test splitting"
    echo ""
    echo "Examples:"
    echo "  bash scripts/preprocess.sh ver1"
    echo "  bash scripts/preprocess.sh ver2 --skip-splitting"
    exit 1
fi

if [ "$VERSION" != "ver1" ] && [ "$VERSION" != "ver2" ]; then
    echo "Error: Version must be 'ver1' or 'ver2'"
    exit 1
fi

CONFIG_FILE="$PROJECT_ROOT/configs/data/${VERSION}.yaml"
PREPROCESS_SCRIPT="$SCRIPT_DIR/preprocessing/run_preprocessing.py"
SPLITTING_SCRIPT="$SCRIPT_DIR/preprocessing/run_splitting.py"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

echo "========================================"
echo "Preprocessing: $VERSION"
echo "Config: $CONFIG_FILE"
echo "========================================"
echo ""

cd "$PROJECT_ROOT"

python3 "$PREPROCESS_SCRIPT" --config "$CONFIG_FILE"

if [ "$SKIP_SPLITTING" = false ]; then
    echo ""
    echo "========================================"
    echo "Splitting: $VERSION"
    echo "========================================"
    echo ""

    OUTPUT_DIR=$(python3 -c "import yaml; print(yaml.safe_load(open('$CONFIG_FILE'))['output_dir'])")
    ANNOTATIONS_FILE="$OUTPUT_DIR/annotations.json"

    python3 "$SPLITTING_SCRIPT" --config "$CONFIG_FILE" --annotations "$ANNOTATIONS_FILE"
fi

echo ""
echo "========================================"
echo "Done: $VERSION"
echo "========================================"
