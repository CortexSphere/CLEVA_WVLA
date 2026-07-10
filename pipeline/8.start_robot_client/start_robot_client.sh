#!/bin/bash

# ==============================================================================
# Default configuration; command-line flags may override these values.
# ==============================================================================
CONFIG="real_world/cfg/fr3_gripper_gello.yaml"
TASK="task1"
OBJ="object6"
DT="0.02"
ARM_F_CUT="3.0"
HEADLESS="True"
CFG_WEIGHT="1.5"
# Default execution mode: hg_dagger or rollout.
MODE="hg_dagger"
# Default T5 cache directory produced by earlier pipeline stages.
T5_EMB_DIR="/home/meituan/workspace/policy_env/vla_policy/ViVa/t5_embeddings/fr3_gripper"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --task) TASK="$2"; shift 2 ;;
        --obj) OBJ="$2"; shift 2 ;;
        --dt) DT="$2"; shift 2 ;;
        --arm_f_cut) ARM_F_CUT="$2"; shift 2 ;;
        --headless) HEADLESS="$2"; shift 2 ;;
        --cfg_weight) CFG_WEIGHT="$2"; shift 2 ;;
        --t5_emb_dir) T5_EMB_DIR="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;; # Optional execution mode.
        -h|--help)
            echo "Usage: $0 [options]"
            echo "  --config PATH      Path to hardware YAML config"
            echo "  --task STR         Task name (e.g., task1, task2)"
            echo "  --obj STR          Object ID (e.g., object6)"
            echo "  --dt FLOAT         Control loop dt (default: 0.02)"
            echo "  --arm_f_cut FLOAT  Arm low pass filter cutoff (default: 3.0)"
            echo "  --headless BOOL    Disable cv2.imshow (default: True)"
            echo "  --cfg_weight FLOAT CFG guidance weight (default: 1.5)"
            echo "  --t5_emb_dir PATH  Directory containing T5 embeddings"
            echo "  --mode STR         Execution mode: hg_dagger (default) or rollout"
            exit 0
            ;;
        *) echo "[Error] Unknown parameter: $1"; exit 1 ;;
    esac
done

set -e

echo "========================================================================"
echo "🚀 开始启动机器人执行端 [Pipeline Phase 8 - Robot Client]"
echo "========================================================================"
echo "Config:      $CONFIG"
echo "Task & Obj:  $TASK - $OBJ"
echo "DT:          $DT"
echo "F_Cut:       $ARM_F_CUT"
echo "CFG Weight:  $CFG_WEIGHT"
echo "T5 Emb Dir:  $T5_EMB_DIR"
echo "Mode:        $MODE"
echo "========================================================================"

# Activate the deployment environment.
source venv/deploy/bin/activate || echo "Warning: Virtual environment activation failed."
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:$PYTHONPATH"

# Start the PT2 asynchronous robot client.
# python3 pipeline/8.start_robot_client/eval_mixed_teleop.py \
#     --config "$CONFIG" \
#     --task "$TASK" \
#     --obj "$OBJ" \
#     --dt "$DT" \
#     --arm_f_cut "$ARM_F_CUT" \
#     --headless "$HEADLESS" \
#     --cfg_weight "$CFG_WEIGHT" \
#     --t5_emb_dir "$T5_EMB_DIR" \
#     --mode "$MODE"

python3 pipeline/8.start_robot_client/eval_real_pt2.py \
    --config "$CONFIG" \
    --task "$TASK" \
    --obj "$OBJ" \
    --dt "$DT" \
    --arm_f_cut "$ARM_F_CUT" \
    --headless "$HEADLESS" \
    --cfg_weight "$CFG_WEIGHT" \
    --t5_emb_dir "$T5_EMB_DIR"
