#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
VIVA_DIR="${REPO_ROOT}/vla_policy/ViVa"

DATASET_BASE_DIR="/mnt/disk1/dataset/datasets_fr3_gripper"
CHECKPOINT_DIR="/mnt/disk1/checkpoint/viva_fr3_gripper"
T5_DIR="/home/cyc/workspace/ViVa/t5_embeddings/fr3_gripper"
CONFIG_PATH="config/train_fr3.yaml"
STEP="44000"
STATE_TXT="/mnt/disk1/checkpoint/viva_fr3_gripper/state_stats_cache_73545391.json"
GPUS="0,1,2,3,4,5,6,7"
C_FAIL_JSON='{"0": 6000, "1": 6000, "2": 6000, "3": 6000, "4": 6000, "5": 6000, "6": 6000, "7": 6000, "8": 3500, "9": 3500, "10": 3500, "11": 3500, "12": 3500, "13": 3500, "14": 3500, "15": 3500}'

AUTO_ADVANTAGE="true"
ADV_LOOKAHEAD="50"
ADV_SOURCE_COLUMN="model_prediction"
ADV_THRESHOLD_MODE="auto"
ADV_THRESHOLD_FILE=""
ADV_THRESHOLDS_JSON=""
ADV_DEFAULT_THRESHOLD=""
ADV_PERCENTILE="30"
ADV_RECALIBRATE="false"
ADV_REPORT_PATH=""
ADV_STRICT="true"
ADV_DRY_RUN="false"

parse_bool() {
    local value=${1,,}
    case "$value" in
        true|1|yes|on) printf '%s\n' "true" ;;
        false|0|no|off) printf '%s\n' "false" ;;
        *)
            echo "[Error] Expected a boolean value, got: $1" >&2
            return 1
            ;;
    esac
}

print_help() {
    cat <<'EOF'
Usage: infer_viva.sh [options]

ViVa inference:
  --base_dir PATH                 Dataset base directory
  --ckpt_dir PATH                 Base checkpoint directory
  --t5_dir PATH                   T5 embedding directory
  --config PATH                   ViVa config path relative to vla_policy/ViVa
  --step INT                      Checkpoint step
  --state_txt PATH                State statistics file
  --gpus LIST                     Comma-separated GPU IDs
  --c_fail JSON                   Per-task C_FAIL mapping

Advantage annotation:
  --auto_advantage BOOL           Enable annotation after inference (default: true)
  --adv_lookahead INT             Episode-local lookahead (default: 50)
  --adv_source_column NAME        Value column (default: model_prediction)
  --adv_threshold_mode MODE       auto, fixed, or calibrate (default: auto)
  --adv_threshold_file PATH       Threshold JSON path
  --adv_thresholds_json JSON      Inline fixed task thresholds
  --adv_default_threshold VALUE   Explicit fallback threshold
  --adv_percentile VALUE          Calibration percentile (default: 30)
  --adv_recalibrate               Allow threshold recalibration/overwrite
  --adv_report_path PATH          Statistics report path
  --adv_strict BOOL               Fail on malformed data (default: true)
  --adv_dry_run                   Analyze without writing files
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --base_dir) DATASET_BASE_DIR="$2"; shift 2 ;;
        --ckpt_dir) CHECKPOINT_DIR="$2"; shift 2 ;;
        --t5_dir) T5_DIR="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --step) STEP="$2"; shift 2 ;;
        --state_txt) STATE_TXT="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --c_fail) C_FAIL_JSON="$2"; shift 2 ;;
        --auto_advantage) AUTO_ADVANTAGE=$(parse_bool "$2"); shift 2 ;;
        --adv_lookahead) ADV_LOOKAHEAD="$2"; shift 2 ;;
        --adv_source_column) ADV_SOURCE_COLUMN="$2"; shift 2 ;;
        --adv_threshold_mode) ADV_THRESHOLD_MODE="$2"; shift 2 ;;
        --adv_threshold_file) ADV_THRESHOLD_FILE="$2"; shift 2 ;;
        --adv_thresholds_json) ADV_THRESHOLDS_JSON="$2"; shift 2 ;;
        --adv_default_threshold) ADV_DEFAULT_THRESHOLD="$2"; shift 2 ;;
        --adv_percentile) ADV_PERCENTILE="$2"; shift 2 ;;
        --adv_recalibrate) ADV_RECALIBRATE="true"; shift ;;
        --adv_report_path) ADV_REPORT_PATH="$2"; shift 2 ;;
        --adv_strict) ADV_STRICT=$(parse_bool "$2"); shift 2 ;;
        --adv_dry_run) ADV_DRY_RUN="true"; shift ;;
        -h|--help) print_help; exit 0 ;;
        *) echo "[Error] Unknown parameter: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -d "$VIVA_DIR" ]]; then
    echo "[Error] ViVa directory not found: $VIVA_DIR" >&2
    exit 1
fi
if [[ "$ADV_THRESHOLD_MODE" != "auto" && "$ADV_THRESHOLD_MODE" != "fixed" && "$ADV_THRESHOLD_MODE" != "calibrate" ]]; then
    echo "[Error] Invalid --adv_threshold_mode: $ADV_THRESHOLD_MODE" >&2
    exit 1
fi

if command -v conda >/dev/null 2>&1; then
    CONDA_BASE=$(conda info --base 2>/dev/null || true)
    if [[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1091
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    fi
    if ! conda activate viva; then
        echo "[Warning] Conda environment 'viva' could not be activated; using current Python." >&2
    fi
else
    echo "[Warning] Conda is unavailable; using current Python." >&2
fi

DATA_PATH="${DATASET_BASE_DIR%/}/lerobot_format_rl"

echo "[1/2] ViVa inference"
(
    cd "$VIVA_DIR"
    bash visualization_and_infer.sh \
        --data_path "$DATA_PATH" \
        --ckpt_dir "$CHECKPOINT_DIR" \
        --step "$STEP" \
        --config "$CONFIG_PATH" \
        --t5_dir "$T5_DIR" \
        --state_txt "$STATE_TXT" \
        --gpus "$GPUS" \
        --c_fail "$C_FAIL_JSON"
)

if [[ "$AUTO_ADVANTAGE" == "true" ]]; then
    echo "[2/2] Advantage annotation"
    ADV_ARGS=(
        --data-path "$DATA_PATH"
        --source-column "$ADV_SOURCE_COLUMN"
        --lookahead "$ADV_LOOKAHEAD"
        --threshold-mode "$ADV_THRESHOLD_MODE"
        --percentile "$ADV_PERCENTILE"
    )
    if [[ "$ADV_STRICT" == "true" ]]; then
        ADV_ARGS+=(--strict)
    else
        ADV_ARGS+=(--no-strict)
    fi
    if [[ -n "$ADV_THRESHOLD_FILE" ]]; then
        ADV_ARGS+=(--threshold-file "$ADV_THRESHOLD_FILE")
    fi
    if [[ -n "$ADV_THRESHOLDS_JSON" ]]; then
        ADV_ARGS+=(--thresholds-json "$ADV_THRESHOLDS_JSON")
    fi
    if [[ -n "$ADV_DEFAULT_THRESHOLD" ]]; then
        ADV_ARGS+=(--default-threshold "$ADV_DEFAULT_THRESHOLD")
    fi
    if [[ -n "$ADV_REPORT_PATH" ]]; then
        ADV_ARGS+=(--report-path "$ADV_REPORT_PATH")
    fi
    if [[ "$ADV_RECALIBRATE" == "true" ]]; then
        ADV_ARGS+=(--recalibrate)
    fi
    if [[ "$ADV_DRY_RUN" == "true" ]]; then
        ADV_ARGS+=(--dry-run)
    fi
    python "$VIVA_DIR/update_lerobot_info.py" "${ADV_ARGS[@]}"
else
    echo "[2/2] Advantage annotation disabled"
fi

echo "ViVa inference and Advantage pipeline completed successfully."
