#!/bin/bash

# ==============================================================================
# 默认配置区域 (可以通过命令行参数覆盖)
# ==============================================================================
DATASET_DIR="/home/meituan/workspace/datasets_marvin_wuji/SFT"
TRAIN_STEPS=20000
BATCH_SIZE=1024

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --dataset_dir) DATASET_DIR="$2"; shift 2 ;;
        --train_steps) TRAIN_STEPS="$2"; shift 2 ;;
        --batch_size) BATCH_SIZE="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "  --dataset_dir PATH   Path to the dataset directory (e.g., SFT data)"
            echo "  --train_steps INT    Number of training steps (default: 20000)"
            echo "  --batch_size INT     Batch size for training (default: 1024)"
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

set -e

echo "========================================================================"
echo "🚀 开始执行 DexLatent 微调管线 [Pipeline Phase 5 - DexLatent]"
echo "========================================================================"
echo "Dataset Dir:  $DATASET_DIR"
echo "Train Steps:  $TRAIN_STEPS"
echo "Batch Size:   $BATCH_SIZE"
echo "========================================================================"

# 进入工作目录
cd vla_policy/DexLatent || { echo "[Error] Directory vla_policy/DexLatent not found!"; exit 1; }

# 激活专属虚拟环境
source .venv/bin/activate || echo "Warning: Virtual environment activation failed. Make sure .venv exists."

# 启动底层微调脚本
echo -e "\n🔹 Starting DexLatent Finetuning..."
python3 finetune.py \
    --dataset_dir "$DATASET_DIR" \
    --train_steps "$TRAIN_STEPS" \
    --batch_size "$BATCH_SIZE"

echo -e "\n✅ DexLatent Finetuning Complete!"