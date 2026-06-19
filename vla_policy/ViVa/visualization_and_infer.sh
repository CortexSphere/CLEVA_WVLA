#!/bin/bash
# visualization_and_infer.sh

set -e

# 解析上层传来的参数
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --data_path) DATA_PATH="$2"; shift 2 ;;
        --ckpt_dir) CKPT_DIR="$2"; shift 2 ;;
        --step) STEP="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --t5_dir) T5_DIR="$2"; shift 2 ;;
        --state_txt) STATE_TXT="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --c_fail) C_FAIL_JSON="$2"; shift 2 ;;
        *) shift 1 ;;
    esac
done

# 计算 GPU 数量
IFS=',' read -ra GPU_ARR <<< "$GPUS"
NUM_GPUS=${#GPU_ARR[@]}

# 确定具体的 Checkpoint 路径
TARGET_CKPT_DIR="${CKPT_DIR}/checkpoint_step_${STEP}"
HF_CHECKPOINT_DIR="${TARGET_CKPT_DIR}/hf_checkpoint"

echo "🔹 1. Checking / Extracting FP32 weights for Step $STEP..."
if [ ! -d "$HF_CHECKPOINT_DIR" ]; then
    echo "Converting DeepSpeed weights to FP32..."
    cd "$TARGET_CKPT_DIR"
    python zero_to_fp32.py . ./hf_checkpoint
    cd - > /dev/null
else
    echo "FP32 weights already exist, skipping conversion."
fi

echo -e "\n🔹 2. Running Batch Visualization..."
# 默认使用后半段 GPU 做 Vis (如果数量充裕)，否则共用
VIS_GPUS=$GPUS
CUDA_VISIBLE_DEVICES=$VIS_GPUS python batch_visualize.py \
  --data_path "$DATA_PATH" \
  --checkpoint "$HF_CHECKPOINT_DIR/" \
  --config "$CONFIG_PATH" \
  --t5_embedding_dir "$T5_DIR" \
  --state_txt "$STATE_TXT" \
  --output_dir ./result/batch_vis \
  --num_samples 16 \
  --num_gpus $NUM_GPUS \
  --infer_batch_size 128 \
  --c_fail "$C_FAIL_JSON" \
  --num_workers 16

echo -e "\n🔹 3. Running Large Scale Inference..."
CUDA_VISIBLE_DEVICES=$GPUS python inference.py \
  --data_path "$DATA_PATH" \
  --checkpoint "$HF_CHECKPOINT_DIR/" \
  --config "$CONFIG_PATH" \
  --t5_embedding_dir "$T5_DIR" \
  --state_txt "$STATE_TXT" \
  --output_dir ./result/inference_logs \
  --num_gpus $NUM_GPUS \
  --infer_batch_size 128 \
  --task_c_fails "$C_FAIL_JSON" \
  --num_workers 16

echo -e "\n✅ Visualization and Inference Pipeline Complete!"