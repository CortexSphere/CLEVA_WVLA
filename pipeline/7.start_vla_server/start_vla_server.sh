#!/bin/bash

# ==============================================================================
# 默认配置区域 (可以通过命令行参数覆盖)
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

# 1. 激活工作空间统一的 policy 虚拟环境
source venv/policy/bin/activate || echo "Warning: Virtual environment activation failed."

# 2. 动态注入环境变量
# 获取当前脚本所在目录，向上推导两次得到项目根目录绝对路径，将 DexLatent 加入 PYTHONPATH
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/vla_policy/DexLatent:$PYTHONPATH"

# 3. 直接调用 Python 启动服务 (省去了调用底层 sh 的中间环节)
echo "[Info] Starting Policy Server on port $PORT..."

python3 vla_policy/openpi/scripts/serve_policy.py \
        --port "$PORT" \
        policy:checkpoint \
        --policy.config="$CONFIG" \
        --policy.dir="$CKPT_DIR"