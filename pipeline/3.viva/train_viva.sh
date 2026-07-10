#!/bin/bash

# ==============================================================================
# Default configuration; command-line flags may override these values.
# ==============================================================================
DATASET_BASE_DIR="/mnt/disk1/dataset/datasets_fr3_gripper"
T5_SAVE_DIR="/home/cyc/workspace/ViVa/t5_embeddings/fr3_gripper"
CHECKPOINT_DIR="/mnt/disk1/checkpoint/viva_fr3_gripper"
CONFIG_PATH="./config/train_fr3.yaml"
GPUS="0,1,2,3,4,5,6,7"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --base_dir) DATASET_BASE_DIR="$2"; shift 2 ;;
        --t5_dir) T5_SAVE_DIR="$2"; shift 2 ;;
        --ckpt_dir) CHECKPOINT_DIR="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "  --base_dir PATH      LeRobot format dataset base dir"
            echo "  --t5_dir PATH        Directory to save T5 embeddings"
            echo "  --ckpt_dir PATH      Directory to save model checkpoints"
            echo "  --config PATH        Path to train YAML config"
            echo "  --gpus LIST          Comma-separated GPU list (e.g., '0,1,2,3')"
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

JSONL_PATH="${DATASET_BASE_DIR}/lerobot_format_rl/meta/tasks.jsonl"

set -e

echo "========================================================================"
echo "🚀 开始执行 ViVa 训练管线 [Pipeline Phase 3 - Train]"
echo "========================================================================"
echo "Tasks JSONL: $JSONL_PATH"
echo "T5 Emb Dir:  $T5_SAVE_DIR"
echo "Checkpoint:  $CHECKPOINT_DIR"
echo "GPUs:        $GPUS"
echo "========================================================================"

# Activate the training environment.
# eval "$(conda shell.bash hook)" # Uncomment if conda shell integration is needed.
conda activate viva || echo "Warning: Conda env 'viva' activation failed. Make sure you are in the right environment."

# Enter the ViVa workspace.
cd vla_policy/ViVa || { echo "[Error] Directory vla_policy/ViVa not found!"; exit 1; }

# Step 1: Generate T5 text embeddings.
echo -e "\n🔹 [Step 1/2] Generating T5 Embeddings for tasks..."
python3 generate_fr3_t5.py --jsonl_path "$JSONL_PATH" --save_dir "$T5_SAVE_DIR"

# Step 2: Launch the underlying training script.
echo -e "\n🔹 [Step 2/2] Starting training via DeepSpeed (Tmux Session)..."
bash train_fr3.sh --config "$CONFIG_PATH" --ckpt_dir "$CHECKPOINT_DIR" --gpus "$GPUS"
