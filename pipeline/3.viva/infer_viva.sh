#!/bin/bash

# ==============================================================================
# Default configuration; command-line flags may override these values.
# ==============================================================================
DATASET_BASE_DIR="/mnt/disk1/dataset/datasets_fr3_gripper"
CHECKPOINT_DIR="/mnt/disk1/checkpoint/viva_fr3_gripper"
T5_DIR="/home/cyc/workspace/ViVa/t5_embeddings/fr3_gripper"
CONFIG_PATH="config/train_fr3.yaml"
# Required inference parameters.
STEP="44000"
STATE_TXT="/mnt/disk1/checkpoint/viva_fr3_gripper/state_stats_cache_73545391.json"
GPUS="0,1,2,3,4,5,6,7"

# Dynamic C_FAIL lower-bound settings.
C_FAIL_JSON='{"0": 6000, "1": 6000, "2": 6000, "3": 6000, "4": 6000, "5": 6000, "6": 6000, "7": 6000, "8": 3500, "9": 3500, "10": 3500, "11": 3500, "12": 3500, "13": 3500, "14": 3500, "15": 3500}'

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --base_dir) DATASET_BASE_DIR="$2"; shift 2 ;;
        --ckpt_dir) CHECKPOINT_DIR="$2"; shift 2 ;;
        --t5_dir) T5_DIR="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --step) STEP="$2"; shift 2 ;;
        --state_txt) STATE_TXT="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --c_fail) C_FAIL_JSON="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "  --step INT           Checkpoint step to test (e.g., 44000)"
            echo "  --state_txt PATH     Path to state_stats_cache JSON file"
            echo "  --gpus LIST          GPUs for inference (e.g., '0,1,2,3')"
            echo "  --ckpt_dir PATH      Base checkpoint directory"
            # Additional common options are omitted here.
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

set -e

echo "========================================================================"
echo "🎯 开始执行 ViVa 推理与可视化管线 [Pipeline Phase 3 - Infer]"
echo "========================================================================"
echo "Step:       $STEP"
echo "State Txt:  $STATE_TXT"
echo "GPUs:       $GPUS"
echo "========================================================================"

conda activate viva || echo "Warning: Conda env 'viva' activation failed."

cd vla_policy/ViVa || { echo "[Error] Directory vla_policy/ViVa not found!"; exit 1; }

bash visualization_and_infer.sh \
    --data_path "${DATASET_BASE_DIR}/lerobot_format_rl" \
    --ckpt_dir "$CHECKPOINT_DIR" \
    --step "$STEP" \
    --config "$CONFIG_PATH" \
    --t5_dir "$T5_DIR" \
    --state_txt "$STATE_TXT" \
    --gpus "$GPUS" \
    --c_fail "$C_FAIL_JSON"
