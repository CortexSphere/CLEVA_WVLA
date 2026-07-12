#!/usr/bin/env bash

set -euo pipefail

DATA_PATH=""
CKPT_DIR=""
STEP=""
CONFIG_PATH=""
T5_DIR=""
STATE_TXT=""
GPUS=""
C_FAIL_JSON="{}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data_path) DATA_PATH="$2"; shift 2 ;;
        --ckpt_dir) CKPT_DIR="$2"; shift 2 ;;
        --step) STEP="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --t5_dir) T5_DIR="$2"; shift 2 ;;
        --state_txt) STATE_TXT="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --c_fail) C_FAIL_JSON="$2"; shift 2 ;;
        *) echo "[Error] Unknown parameter: $1" >&2; exit 1 ;;
    esac
done

: "${DATA_PATH:?--data_path is required}"
: "${CKPT_DIR:?--ckpt_dir is required}"
: "${STEP:?--step is required}"
: "${CONFIG_PATH:?--config is required}"
: "${T5_DIR:?--t5_dir is required}"
: "${STATE_TXT:?--state_txt is required}"
: "${GPUS:?--gpus is required}"

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
NUM_GPUS=${#GPU_ARR[@]}
TARGET_CKPT_DIR="${CKPT_DIR}/checkpoint_step_${STEP}"
HF_CHECKPOINT_DIR="${TARGET_CKPT_DIR}/hf_checkpoint"

echo "Preparing FP32 weights for checkpoint step $STEP..."
if [[ ! -d "$HF_CHECKPOINT_DIR" ]]; then
    (
        cd "$TARGET_CKPT_DIR"
        python zero_to_fp32.py . ./hf_checkpoint
    )
else
    echo "FP32 weights already exist; conversion skipped."
fi

echo "Running batch visualization..."
CUDA_VISIBLE_DEVICES="$GPUS" python batch_visualize.py \
    --data_path "$DATA_PATH" \
    --checkpoint "$HF_CHECKPOINT_DIR/" \
    --config "$CONFIG_PATH" \
    --t5_embedding_dir "$T5_DIR" \
    --state_txt "$STATE_TXT" \
    --output_dir ./result/batch_vis \
    --num_samples 16 \
    --num_gpus "$NUM_GPUS" \
    --infer_batch_size 128 \
    --c_fail "$C_FAIL_JSON" \
    --num_workers 16

echo "Running full ViVa inference..."
CUDA_VISIBLE_DEVICES="$GPUS" python inference.py \
    --data_path "$DATA_PATH" \
    --checkpoint "$HF_CHECKPOINT_DIR/" \
    --config "$CONFIG_PATH" \
    --t5_embedding_dir "$T5_DIR" \
    --state_txt "$STATE_TXT" \
    --output_dir ./result/inference_logs \
    --num_gpus "$NUM_GPUS" \
    --infer_batch_size 128 \
    --task_c_fails "$C_FAIL_JSON" \
    --num_workers 16

echo "ViVa visualization and inference completed successfully."
