#!/bin/bash
# train_fr3.sh

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_CUMEM_ENABLE=0

# 默认配置
CONFIG_PATH="./config/train_fr3.yaml"
CHECKPOINT_DIR="/mnt/disk1/checkpoint/viva_fr3_gripper"
GPUS="0,1,2,3,4,5,6,7"
DS_CONFIG="./config/zero2.json"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --ckpt_dir) CHECKPOINT_DIR="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        *) shift 1 ;;
    esac
done

# 自动计算参与训练的 GPU 数量
IFS=',' read -ra GPU_ARR <<< "$GPUS"
NUM_GPUS=${#GPU_ARR[@]}

LOG_DIR="./logs"
LOG_FILE="${LOG_DIR}/train_fr3.log"
TMUX_SESSION="train_fr3_viva"

echo "=========================================="
echo "🚀 VivaModel Training - (GPUs: $NUM_GPUS)"
echo "=========================================="
echo "CUDA_VISIBLE_DEVICES: $GPUS"
echo "Config:        $CONFIG_PATH"
echo "Checkpoint:    $CHECKPOINT_DIR"
echo "=========================================="

mkdir -p "$LOG_DIR"
mkdir -p "$CHECKPOINT_DIR"

tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true

# 启动 Tmux 会话，挂载 accelerate launch
tmux new-session -d -s "$TMUX_SESSION" bash -c "
cd $SCRIPT_DIR && \
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch \
    --num_processes $NUM_GPUS \
    --mixed_precision bf16 \
    train.py \
    --config $CONFIG_PATH \
    --checkpoint_dir $CHECKPOINT_DIR \
    --deepspeed $DS_CONFIG \
    2>&1 | tee $LOG_FILE
"

echo ""
echo "✅ Training started in tmux session: $TMUX_SESSION"
echo "🔍 Attach:  tmux attach -t $TMUX_SESSION"