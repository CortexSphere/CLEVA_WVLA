#!/bin/bash

# ==============================================================================
# Default configuration; command-line flags may override these values.
# ==============================================================================
CONFIG="cleva2_fr_gripper"
CKPT_DIR="/data/yuchen/ckpt/pi05/new_task/cleva/22000"
PORT="2221"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --ckpt_dir) CKPT_DIR="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "  --config NAME      Policy config name (default: cleva_fr_gripper)"
            echo "  --ckpt_dir PATH    Path to the checkpoint directory"
            echo "  --port INT         Port to serve the policy on (default: 2221)"
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

set -e

echo "========================================================================"
echo "🚀 开始启动 OpenPI VLA 推理服务 [Pipeline Phase 7]"
echo "========================================================================"
echo "Config:    $CONFIG"
echo "Ckpt Dir:  $CKPT_DIR"
echo "Port:      $PORT"
echo "========================================================================"

# 1. Activate the shared policy virtual environment.
source venv/policy/bin/activate || echo "Warning: Virtual environment activation failed."

# 2. Add DexLatent to PYTHONPATH relative to the project root.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/vla_policy/DexLatent:$PYTHONPATH"

# 3. Start the policy server directly from Python.
echo "[Info] Starting Policy Server on port $PORT..."

python3 vla_policy/openpi/scripts/serve_policy.py \
        --port "$PORT" \
        policy:checkpoint \
        --policy.config="$CONFIG" \
        --policy.dir="$CKPT_DIR"
