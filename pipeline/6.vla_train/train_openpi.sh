#!/bin/bash

# ==============================================================================
# Default configuration; command-line flags may override these values.
# ==============================================================================
CONFIG_NAME="pi05_marvin_wuji"
EXP_NAME="pi05_marvin_wuji"
NPROC_PER_NODE=1
# ==============================================================================

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --config) CONFIG_NAME="$2"; shift 2 ;;
        --exp_name) EXP_NAME="$2"; shift 2 ;;
        --nproc) NPROC_PER_NODE="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "  --config NAME      Hydra config name (default: pi05_marvin_wuji)"
            echo "  --exp_name NAME    Experiment name for logging"
            echo "  --nproc INT        Number of processes per node (default: 1)"
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

set -e

echo "========================================================================"
echo "🚀 开始执行 OpenPI VLA 训练管线 [Pipeline Phase 6]"
echo "========================================================================"
echo "Config:    $CONFIG_NAME"
echo "Exp Name:  $EXP_NAME"
echo "Processes: $NPROC_PER_NODE"
echo "========================================================================"

# Activate the policy virtual environment.
source venv/policy/bin/activate

# Delegate to the OpenPI training script with parsed arguments.
bash vla_policy/openpi/scripts/train_pytorch.sh "$CONFIG_NAME" "$EXP_NAME" "$NPROC_PER_NODE"
