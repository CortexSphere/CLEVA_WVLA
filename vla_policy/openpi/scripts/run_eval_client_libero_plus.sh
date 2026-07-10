#!/bin/bash

# ==========================================

# ==========================================
MYVLA_DIR="/mnt/ssd1/home/cyc/workspace/openpi_future/openpi"
LIBERO_DIR="/mnt/ssd1/home/cyc/workspace/LIBERO-plus"

# PORTS=(8010 8011 8012 8013 8014 8015)
PORTS=(8010 8011)
OUT_DIR="/mnt/disk1/mysdd_usb/my_libero_benchmark_new/pi05_stage"
EVAL_GPUS="1 2"
NUM_TRIALS=40
NUM_ENV=8
SUITES="libero_spatial libero_object libero_goal libero_10"

set -e

# ==========================================

# ==========================================
cleanup() {
    echo -e "\n[WARN] 脚本正在退出，正在清理残余进程..."


    pkill -9 -P $$ 2>/dev/null || true
    echo "[INFO] 进程清理完毕，安全退出！"
}


trap cleanup EXIT INT TERM
                             
# ==========================================

# ==========================================
echo "[INFO] Step 2: Starting Evaluation Client..."


unset VIRTUAL_ENV
unset PYTHONPATH
unset PYTHONHOME


cd "$LIBERO_DIR"
source .venv/bin/activate


export PYTHONPATH="$LIBERO_DIR"



PYTHONWARNINGS="ignore" python "${MYVLA_DIR}/examples/libero/main_vec_all_stage.py" \
    --args.ports ${PORTS[@]} \
    --args.task_suite_names $SUITES \
    --args.video_out_path "$OUT_DIR" \
    --args.num_trials_per_task $NUM_TRIALS \
    --args.num_env $NUM_ENV \
    --args.gpus $EVAL_GPUS

echo "[INFO] All evaluations completed successfully!"