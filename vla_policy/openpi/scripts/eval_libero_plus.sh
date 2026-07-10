#!/bin/bash

# ==========================================

# ==========================================
MYVLA_DIR="/mnt/ssd1/home/cyc/workspace/openpi_future/openpi"
LIBERO_DIR="/mnt/ssd1/home/cyc/workspace/LIBERO-plus"

CONFIG="pi05_lewm_libero_plus"
CKPT_DIR="${MYVLA_DIR}/checkpoints/pi05_lewm_libero_plus/pi05_lewm_libero_plus/15000"

PORTS=(8000 8001 8002 8003)
GPUS=(6 6 7 7)

OUT_DIR="/mnt/disk1/mysdd_usb/my_libero_benchmark_new/pi05_mem_"
EVAL_GPUS="6 7"
NUM_TRIALS=40
NUM_ENV=4
SUITES="libero_10 libero_spatial libero_object libero_goal"

# ==========================================

# ==========================================
trap 'echo -e "\n[INFO] Cleaning up background Policy Servers..."; kill $(jobs -p) 2>/dev/null; echo "[INFO] Cleanup done."' EXIT
set -e

# ==========================================

# ==========================================
echo "[INFO] Step 1: Starting ${#PORTS[@]} Policy Servers..."

cd "$MYVLA_DIR"
source .venv/bin/activate

for i in "${!PORTS[@]}"; do
    PORT=${PORTS[$i]}
    GPU=${GPUS[$i]}
    echo "  -> Spawning server on Port: $PORT | GPU: $GPU"
    

    PYTHONWARNINGS="ignore" uv run --active ./scripts/serve_policy.py \
        --port "$PORT" \
        --gpu "$GPU" \
        policy:checkpoint \
        --policy.config="$CONFIG" \
        --policy.dir="$CKPT_DIR" &
done

deactivate

# ==========================================

# ==========================================
echo "[INFO] Waiting 120 seconds for models to load into VRAM..."
sleep 120

# ==========================================

# ==========================================
echo "[INFO] Step 2: Starting Evaluation Client..."

cd "$LIBERO_DIR"
PYTHON_EXEC="${LIBERO_DIR}/.venv/bin/python"



PYTHONWARNINGS="ignore" $PYTHON_EXEC "${MYVLA_DIR}/examples/libero/main_vec_all.py" \
    --args.ports ${PORTS[@]} \
    --args.task_suite_names $SUITES \
    --args.video_out_path "$OUT_DIR" \
    --args.num_trials_per_task $NUM_TRIALS \
    --args.num_env $NUM_ENV \
    --args.gpus $EVAL_GPUS

echo "[INFO] All evaluations completed successfully!"