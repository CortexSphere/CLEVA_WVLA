#!/bin/bash

# 接收从 pipeline 脚本传来的参数
CONFIG_NAME=${1:-"pi05_marvin_wuji"}
EXP_NAME=${2:-"pi05_marvin_wuji"}
NPROC_PER_NODE=${3:-1}

# 使用相对路径自动定位根目录 (不再依赖 /home/meituan/...)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
export PYTHONPATH="$(cd "$SCRIPT_DIR/../../vla_policy/DexLatent" && pwd):$PYTHONPATH"

echo "[Info] Setting PYTHONPATH to: $PYTHONPATH"
cd "$SCRIPT_DIR"

# Step 1: 计算归一化统计数据 (必须步骤)
echo "[Step 1] Computing normalization stats for: $CONFIG_NAME"
python3 scripts/compute_norm_stats.py --config-name "$CONFIG_NAME"

# Step 2: 启动 PyTorch 分布式训练
echo "[Step 2] Launching torchrun for: $EXP_NAME"
torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
    scripts/train_pytorch.py "$CONFIG_NAME" --exp_name "$EXP_NAME"