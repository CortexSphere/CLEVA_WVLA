#!/bin/bash
# train_custom.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_CUMEM_ENABLE=0  # Disable cuMem
CONFIG_PATH="./config/train_custom.yaml"
DS_CONFIG="./config/zero2.json"
LOG_DIR="./logs"
CHECKPOINT_DIR="./checkpoints/custom_dataset"
LOG_FILE="${LOG_DIR}/train_custom.log"
TMUX_SESSION="train_custom_viva"

echo "=========================================="
echo "🚀 VivaModel Training - Custom Dataset (8 GPUs)"
echo "=========================================="
echo "Config:        $CONFIG_PATH"
echo "DeepSpeed:     $DS_CONFIG"
echo "Log:           $LOG_FILE"
echo "GPUs:          0,1,2,3,4,5,6,7"
echo "Tmux session:  $TMUX_SESSION"
echo "=========================================="

mkdir -p "$LOG_DIR"
mkdir -p "$CHECKPOINT_DIR"

# 杀掉可能存在的旧 session
tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true

# 在 Tmux 中启动训练
tmux new-session -d -s "$TMUX_SESSION" bash -c "
cd $SCRIPT_DIR && \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
    --num_processes 8 \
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
echo "📊 Monitor: tail -f $LOG_FILE"