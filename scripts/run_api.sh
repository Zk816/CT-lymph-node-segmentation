#!/bin/bash
#
# Start the API Server
#
# Usage:
#   bash scripts/run_api.sh [--port 8000] [--host 0.0.0.0]
#
# Options:
#   --port  : Port number (default: 8000)
#   --host  : Host address (default: 0.0.0.0)
#   --dev   : Run in development mode with auto-reload
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# --- Defaults ---
HOST="0.0.0.0"
PORT="8000"
DEV_MODE=""

# --- Argument Parsing ---
while [[ $# -gt 0 ]]; do
    case $1 in
        --port)
            PORT="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --dev)
            DEV_MODE="--reload"
            shift
            ;;
        -h|--help)
            echo "Usage: bash scripts/run_api.sh [options]"
            echo ""
            echo "Options:"
            echo "  --port PORT  : Port number (default: 8000)"
            echo "  --host HOST  : Host address (default: 0.0.0.0)"
            echo "  --dev        : Enable auto-reload for development"
            echo ""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# --- Load Environment ---
cd "$PROJECT_ROOT"

if [ -f ".env" ]; then
    echo "Loading environment from .env..."
    set -a
    source .env
    set +a
fi

# --- Start Server ---
echo "========================================"
echo "Starting API Server"
echo "========================================"
echo "Host: $HOST"
echo "Port: $PORT"
echo "Mode: ${DEV_MODE:-production}"
echo "========================================"
echo ""

uvicorn src.api.main:app \
    --host "$HOST" \
    --port "$PORT" \
    $DEV_MODE
