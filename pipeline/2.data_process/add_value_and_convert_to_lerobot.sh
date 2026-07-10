#!/bin/bash

# 1. Set default paths and identifiers.
DATASET_BASE_DIR="/mnt/disk1/dataset/datasets_fr3_gripper"
REPO_NAME="fr3_gripper"

# 2. Parse command-line overrides.
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --base_dir) DATASET_BASE_DIR="$2"; shift 2 ;;
        --repo_name) REPO_NAME="$2"; shift 2 ;;
        --sft_dir) CUSTOM_SFT_DIR="$2"; shift 2 ;;
        --rollout_dir) CUSTOM_ROLLOUT_DIR="$2"; shift 2 ;;
        --output_dir) CUSTOM_OUTPUT_DIR="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --base_dir PATH      Set global base dataset directory"
            echo "  --repo_name NAME     Set LeRobot dataset repo name"
            echo "  --sft_dir PATH       Override SFT directory explicitly"
            echo "  --rollout_dir PATH   Override Rollout directory explicitly"
            echo "  --output_dir PATH    Override LeRobot output parent directory"
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

# 3. Derive subdirectories from base_dir unless explicitly provided.
SFT_DIR=${CUSTOM_SFT_DIR:-"${DATASET_BASE_DIR}/SFT"}
ROLLOUT_DIR=${CUSTOM_ROLLOUT_DIR:-"${DATASET_BASE_DIR}/Autonomous_Rollouts"}
OUTPUT_PARENT_DIR=${CUSTOM_OUTPUT_DIR:-"${DATASET_BASE_DIR}/lerobot_format_rl"}

# Abort on the first command failure.
set -e

echo "========================================================================"
echo "🚀 开始执行强化学习数据处理管线 [Pipeline Phase 2]"
echo "========================================================================"
echo "SFT 输入路径:       $SFT_DIR"
echo "Rollout 输入路径:   $ROLLOUT_DIR"
echo "LeRobot 输出路径:   $OUTPUT_PARENT_DIR"
echo "Repo 命名空间:      $REPO_NAME"
echo "========================================================================"

# Run value injection before LeRobot conversion.
python3 pipeline/2.data_process/add_value_to_raw_data.py --sft_dir "$SFT_DIR" --rollout_dir "$ROLLOUT_DIR"
python3 pipeline/2.data_process/conver_fr3_to_lerobot_v2_rl.py --sft_dir "$SFT_DIR" --rollout_dir "$ROLLOUT_DIR" --output_dir "$OUTPUT_PARENT_DIR" --repo_name "$REPO_NAME"
