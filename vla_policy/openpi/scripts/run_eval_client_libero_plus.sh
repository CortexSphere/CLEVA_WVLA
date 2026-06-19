#!/bin/bash

# ==========================================
# 0. 脚本配置区 (Client 专属)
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
# 🌟 新增：进程清理拦截器 (Trap Cleanup)
# ==========================================
cleanup() {
    echo -e "\n[WARN] 脚本正在退出，正在清理残余进程..."
    # 强制杀死当前 bash 脚本 ($$) 产生的所有子进程 (-P)
    # 使用 -9 确保哪怕是卡死的僵尸进程也能被杀掉，2>/dev/null 用于屏蔽无进程可杀时的报错
    pkill -9 -P $$ 2>/dev/null || true
    echo "[INFO] 进程清理完毕，安全退出！"
}

# 捕获 EXIT(正常或因错退出)、INT(Ctrl+C) 和 TERM(被kill) 信号，触发 cleanup 函数
trap cleanup EXIT INT TERM
                             
# ==========================================
# 1. 启动前端评估客户端
# ==========================================
echo "[INFO] Step 2: Starting Evaluation Client..."

# 1. 彻底清除上一个环境（如 uv 或 openpi）的残留
unset VIRTUAL_ENV
unset PYTHONPATH
unset PYTHONHOME

# 2. 进入 LIBERO 目录并激活它的专属环境
cd "$LIBERO_DIR"
source .venv/bin/activate

# 3. 补充正确的 PYTHONPATH（确保 Python 能找到 libero 模块）
export PYTHONPATH="$LIBERO_DIR"

# 4. 在执行评估脚本前注入 PYTHONWARNINGS="ignore"
# 注意：这里直接用 python 即可，因为我们已经 source 激活了环境
PYTHONWARNINGS="ignore" python "${MYVLA_DIR}/examples/libero/main_vec_all_stage.py" \
    --args.ports ${PORTS[@]} \
    --args.task_suite_names $SUITES \
    --args.video_out_path "$OUT_DIR" \
    --args.num_trials_per_task $NUM_TRIALS \
    --args.num_env $NUM_ENV \
    --args.gpus $EVAL_GPUS

echo "[INFO] All evaluations completed successfully!"