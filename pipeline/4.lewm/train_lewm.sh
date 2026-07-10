#!/bin/bash

# ==============================================================================
# Default configuration; command-line flags may override these values.
# ==============================================================================
LEROBOT_DIR="/data/dataset/lerobot_format_rl"
OUTPUT_H5="/home/meituan/workspace/policy_env/vla_policy/le-wm/checkpoints/fr_gripper_home/fr3_gripper.h5"
T5_EMB_DIR="/home/meituan/workspace/policy_env/vla_policy/ViVa/t5_embeddings/fr3_gripper"
IMG_SIZE="224"
STABLEWM_HOME_DIR="/home/meituan/workspace/LaVa-VLA/vla_policy/le-wm/checkpoints/fr_gripper_home2"
DATA_CONFIG="fr3_gripper"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --lerobot_dir) LEROBOT_DIR="$2"; shift 2 ;;
        --output_h5) OUTPUT_H5="$2"; shift 2 ;;
        --t5_emb_dir) T5_EMB_DIR="$2"; shift 2 ;;
        --img_size) IMG_SIZE="$2"; shift 2 ;;
        --stablewm_home) STABLEWM_HOME_DIR="$2"; shift 2 ;;
        --data_config) DATA_CONFIG="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "  --lerobot_dir PATH     Source LeRobot dataset directory"
            echo "  --output_h5 PATH       Target HDF5 file output path"
            echo "  --t5_emb_dir PATH      Directory containing T5 .pt embeddings"
            echo "  --img_size INT         Image resolution (default: 224)"
            echo "  --stablewm_home PATH   Export path for STABLEWM_HOME"
            echo "  --data_config NAME     Hydra config name for data (default: fr3_gripper)"
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

set -e

echo "========================================================================"
echo "🚀 开始执行 Le-WM 训练管线 [Pipeline Phase 4 - Train Le-WM]"
echo "========================================================================"
echo "LeRobot Dir:    $LEROBOT_DIR"
echo "Output H5:      $OUTPUT_H5"
echo "T5 Emb Dir:     $T5_EMB_DIR"
echo "Image Size:     $IMG_SIZE"
echo "STABLEWM_HOME:  $STABLEWM_HOME_DIR"
echo "Data Config:    data=$DATA_CONFIG"
echo "========================================================================"

# Activate the policy environment.
source venv/policy/bin/activate || echo "Warning: Virtual environment activation failed."

# Enter the Le-WM workspace.
cd vla_policy/le-wm || { echo "[Error] Directory vla_policy/le-wm not found!"; exit 1; }

# # Step 1: Convert LeRobot data to HDF5.
# echo -e "\n🔹 [Step 1/2] Converting LeRobot dataset to Le-WM HDF5 format..."
# python3 convert_lerobot_to_lewm_h5.py \
#     --lerobot_dir "$LEROBOT_DIR" \
#     --output_h5 "$OUTPUT_H5" \
#     --t5_emb_dir "$T5_EMB_DIR" \
#     --img_size "$IMG_SIZE"

# Step 2: Export environment variables and start training.
echo -e "\n🔹 [Step 2/2] Starting Le-WM Training..."
export STABLEWM_HOME="$STABLEWM_HOME_DIR"
python3 train.py data="$DATA_CONFIG"
