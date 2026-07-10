#!/bin/bash


CONFIG_NAME=${1:-"pi05_marvin_wuji"}
EXP_NAME=${2:-"pi05_marvin_wuji"}
NPROC_PER_NODE=${3:-1}


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
export PYTHONPATH="$(cd "$SCRIPT_DIR/../../vla_policy/DexLatent" && pwd):$PYTHONPATH"

echo "[Info] Setting PYTHONPATH to: $PYTHONPATH"
cd "$SCRIPT_DIR"


echo "[Step 1] Computing normalization stats for: $CONFIG_NAME"
python3 scripts/compute_norm_stats.py --config-name "$CONFIG_NAME"


echo "[Step 2] Launching torchrun for: $EXP_NAME"
torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
    scripts/train_pytorch.py "$CONFIG_NAME" --exp_name "$EXP_NAME"