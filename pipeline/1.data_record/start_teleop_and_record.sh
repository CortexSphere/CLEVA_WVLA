#!/bin/bash

# 1. Activate the virtual environment and enter the workspace.
source venv/deploy/bin/activate
cd real_world || { echo "[Error] Directory 'real_world' not found!"; exit 1; }

# 2. Resolve the config path; $1 overrides the default.
CONFIG_FILE=${1:-"cfg/fr3_gripper_gello.yaml"}
# Alternate config reminder: CONFIG_FILE="cfg/dual_marvin_wuji.yaml"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "[Error] Configuration file '$CONFIG_FILE' not found in $(pwd)!"
    exit 1
fi

echo "[Info] Parsing YAML configuration: $CONFIG_FILE"

# 3. Convert YAML fields into Python CLI arguments.
ARGS=$(python3 -c "
import yaml
import sys

try:
    with open('$CONFIG_FILE', 'r') as f:
        config = yaml.safe_load(f)
except Exception as e:
    print(f'[Error] reading YAML: {e}', file=sys.stderr)
    sys.exit(1)

if not config:
    sys.exit(0)

cli_args = []
for key, value in config.items():
    if value is None: continue
    
    if isinstance(value, (list, dict)):
        val_str = str(value).replace(\"'\", '\"')
        cli_args.append(f'--{key} \'{val_str}\'')
    elif isinstance(value, bool):
        cli_args.append(f'--{key} {str(value)}')
    else:
        if isinstance(value, str) and (' ' in value or '[' in value):
            cli_args.append(f'--{key} \'{value}\'')
        else:
            cli_args.append(f'--{key} {value}')

print(' '.join(cli_args))
")

if [ $? -ne 0 ]; then
    echo "[Error] Failed to parse YAML file."
    exit 1
fi

# 4. Launch the teleoperation entry point.
echo "[Info] Starting Teleoperation System..."
echo "========================================================"
echo "Executing: python3 teleop_and_record.py $ARGS"
echo "========================================================"

eval "python3 teleop_and_record.py $ARGS"
