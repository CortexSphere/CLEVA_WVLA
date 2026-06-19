#!/bin/bash

# ==========================================
# 0. 脚本配置区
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
# 1. 自动清理机制
# ==========================================
trap 'echo -e "\n[INFO] Cleaning up background Policy Servers..."; kill $(jobs -p) 2>/dev/null; echo "[INFO] Cleanup done."' EXIT
set -e

# ==========================================
# 2. 启动后台 Policy Server 阵列
# ==========================================
echo "[INFO] Step 1: Starting ${#PORTS[@]} Policy Servers..."

cd "$MYVLA_DIR"
source .venv/bin/activate

for i in "${!PORTS[@]}"; do
    PORT=${PORTS[$i]}
    GPU=${GPUS[$i]}
    echo "  -> Spawning server on Port: $PORT | GPU: $GPU"
    
    # [MODIFIED] 在启动命令前注入 PYTHONWARNINGS="ignore"
    PYTHONWARNINGS="ignore" uv run --active ./scripts/serve_policy.py \
        --port "$PORT" \
        --gpu "$GPU" \
        policy:checkpoint \
        --policy.config="$CONFIG" \
        --policy.dir="$CKPT_DIR" &
done

deactivate

# ==========================================
# 3. 缓冲等待期
# ==========================================
echo "[INFO] Waiting 120 seconds for models to load into VRAM..."
sleep 120

# ==========================================
# 4. 启动前端评估客户端
# ==========================================
echo "[INFO] Step 2: Starting Evaluation Client..."

cd "$LIBERO_DIR"
PYTHON_EXEC="${LIBERO_DIR}/.venv/bin/python"

# [MODIFIED] 在执行评估脚本前同样注入 PYTHONWARNINGS="ignore"
# 这样不仅可以屏蔽主进程，也能屏蔽由其派生的所有子进程中的该警告
PYTHONWARNINGS="ignore" $PYTHON_EXEC "${MYVLA_DIR}/examples/libero/main_vec_all.py" \
    --args.ports ${PORTS[@]} \
    --args.task_suite_names $SUITES \
    --args.video_out_path "$OUT_DIR" \
    --args.num_trials_per_task $NUM_TRIALS \
    --args.num_env $NUM_ENV \
    --args.gpus $EVAL_GPUS

echo "[INFO] All evaluations completed successfully!"