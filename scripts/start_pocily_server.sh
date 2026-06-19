#!/bin/bash

# 接收从 pipeline 脚本传来的参数
CONFIG=${1:-"cleva_fr_gripper"}
CKPT_DIR=${2:-"/data/yuchen/ckpt/pi05/new_task/cleva/18000"}
PORT=${3:-"2221"}

# 使用相对路径自动定位 openpi 根目录，彻底解决路径依赖问题
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
cd "$SCRIPT_DIR"

# 注入 DexLatent 环境变量 (继承第六步的经验，防止某些依赖找不到)
export PYTHONPATH="$(cd "$SCRIPT_DIR/../../vla_policy/DexLatent" && pwd):$PYTHONPATH"

echo "[Info] Starting Policy Server on port $PORT..."
echo "[Info] Config: $CONFIG"
echo "[Info] Checkpoint: $CKPT_DIR"

# 直接使用相对 openpi 目录的路径运行 Python
python scripts/serve_policy.py \
        --port "$PORT" \
        policy:checkpoint \
        --policy.config="$CONFIG" \
        --policy.dir="$CKPT_DIR"