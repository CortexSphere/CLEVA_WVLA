# CLEVA-WVLA

**Closed-Loop Value-Aware World-Vision-Language-Action Models via JEPA and CFG-Guided Pessimistic Foresight**

CLEVA-WVLA is an end-to-end robotics stack for collecting multimodal teleoperation data, assigning time-to-success value targets, training visual value and latent world models, training OpenPI-based VLA policies, and deploying those policies in real-world closed-loop robot execution.

The repository is organized around a staged pipeline:

1. Record real-world teleoperation trajectories.
2. Inject normalized return targets and convert raw data to LeRobot format.
3. Train and run ViVa to estimate visual value.
4. Train Le-WM as a latent world model for foresight.
5. Optionally train DexLatent for high-DOF hand-action compression.
6. Train the OpenPI VLA policy.
7. Serve the trained policy over a websocket policy server.
8. Run a real robot client with PT2 action smoothing and optional human intervention.

The system intentionally uses separate environments because the real-world stack, OpenPI training stack, ViVa stack, LeRobot conversion tools, and dexterous-hand tooling have conflicting dependencies.

---

## Architecture

The end-to-end topology connects value learning, probabilistic latent foresight, Advantage-conditioned policy learning, and online closed-loop robot control.

![CLEVA-WVLA overall algorithm architecture](docs/architecture/CLEVA_WVLA.png)

## Demo Video

[![CLEVA-WVLA demo preview](docs/media/cleva_wvla_demo_preview.gif)](docs/media/cleva_wvla_demo.mp4?raw=1)

The preview above plays automatically. Click it or use the [full H.264 demo video](docs/media/cleva_wvla_demo.mp4?raw=1) to watch the complete 11-minute presentation with audio.

---

## Repository Layout

```text
CLEVA_WVLA/
├── benchmark/                  # Prompt and task metadata helpers
├── pipeline/                   # Stage-by-stage automation scripts
├── real_world/                 # Robot, camera, teleoperation, and deployment utilities
├── scripts/                    # Auxiliary scripts and generated traces
├── vla_policy/
│   ├── DexLatent/              # Hand latent-space compression and VAE tooling
│   ├── ViVa/                   # Visual value model training and inference
│   ├── le-wm/                  # Latent world model training and evaluation
│   └── openpi/                 # OpenPI policy training, serving, and client package
└── README.md
```

---

## Environment Setup

### 1. Policy Environment

Use this environment for OpenPI policy training, Le-WM training, and the policy server.

```bash
cd venv
uv venv policy --python 3.11
source policy/bin/activate

cd ../vla_policy/openpi/
GIT_LFS_SKIP_SMUDGE=1 uv sync --active
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv pip install datasets==3.6.0
cp -r ./src/openpi/models_pytorch/transformers_replace/* ../../venv/policy/lib/python3.11/site-packages/transformers/

uv pip install stable-worldmodel==0.0.6 stable-pretraining==0.1.6
uv pip install gymnasium==1.3.0
cd ../..
uv pip install urdf_parser_py
```

For RTX 5090 systems with newer NVIDIA drivers, install a recent CUDA 13 preview PyTorch stack:

```bash
uv pip uninstall torch torchvision torchaudio
uv pip install --pre torch torchvision torchaudio -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cu130
uv pip install datasets==3.6.0
uv pip install transformers==4.53.2
```

### 2. Deployment Environment

Use this environment for robot hardware, cameras, teleoperation, tactile sensors, and the real-world client.

```bash
cd venv
uv venv deploy --python 3.11
source deploy/bin/activate
cd ../real_world

uv pip install -r requirements.txt
uv pip install wuji-sdk

cd third_party
git clone --recurse-submodules https://github.com/wuji-technology/wuji-retargeting.git
cd wuji-retargeting
uv pip install -r requirements.txt
uv pip install -e .
cd ../../
```

For Ubuntu 22.04 with RTX 4090:

```bash
uv pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 torchaudio -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cu126
cd utils/Daimon_Tactile/
uv pip install . -i https://mirrors.aliyun.com/pypi/simple
uv pip uninstall opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
uv pip install opencv-contrib-python==4.10.0.84 -i https://mirrors.aliyun.com/pypi/simple
cd ../../..
```

For Ubuntu 24.04 with RTX 5090:

```bash
uv pip install --pre torch torchvision torchaudio -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cu130
cd utils/Daimon_Tactile/
uv pip install . -i https://mirrors.aliyun.com/pypi/simple
uv pip uninstall opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
uv pip install opencv-contrib-python==4.10.0.84 -i https://mirrors.aliyun.com/pypi/simple
uv pip install cupy-cuda13x -i https://mirrors.aliyun.com/pypi/simple
cd ../../..
```

Install the OpenPI client package into the deployment environment:

```bash
uv pip install -e vla_policy/openpi/packages/openpi-client/
```

### 3. ViVa Environment

Use this environment for visual value model training, T5 feature extraction, and value inference.

```bash
conda create -n viva python=3.11.10 -y
conda activate viva
cd vla_policy/ViVa
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

### 4. DexLatent Environment

Use this environment for dexterous-hand latent-space modeling.

```bash
cd vla_policy/DexLatent
uv sync
```

### 5. LeRobot Conversion Environment

Use this environment for LeRobot dataset conversion.

```bash
conda create -y -n lerobot python=3.10
conda activate lerobot
pip install lerobot==0.3.2
```

---

## Pipeline

All major workflows are wrapped by scripts under `pipeline/`. Most scripts accept command-line overrides, so the examples below can be used as templates.

### Stage 1: Teleoperation Data Recording

Start the teleoperation system and record heterogeneous multimodal trajectories.

```bash
# Single arm plus gripper.
bash pipeline/1.data_record/start_teleop_and_record.sh cfg/fr3_gripper_gello.yaml

# Dual arms plus high-DOF dexterous hands.
bash pipeline/1.data_record/start_teleop_and_record.sh cfg/dual_marvin_wuji.yaml
```

### Stage 2: Return Injection and LeRobot Conversion

Inject normalized time-cost targets into raw episodes, then convert SFT and autonomous rollout data into LeRobot format.

Run this stage from the `lerobot` environment.

```bash
conda activate lerobot

bash pipeline/2.data_process/add_value_and_convert_to_lerobot.sh \
    --base_dir "/home/meituan/policy_env/datasets_fr3_gripper" \
    --repo_name "fr3_gripper" \
    --sft_dir "/home/meituan/policy_env/datasets_fr3_gripper/SFT" \
    --rollout_dir "/home/meituan/policy_env/datasets_fr3_gripper/Autonomous_Rollouts" \
    --output_dir "/home/meituan/policy_env/datasets_fr3_gripper/test"
```

The stage computes task-specific failure bounds (`C_FAIL`), maps raw remaining-time returns through SymLog, stores normalized values in `low_dim_data.json`, and writes a LeRobot dataset.

### Stage 3: ViVa Visual Value Training, Inference, and Advantage Annotation

Train ViVa on the LeRobot dataset and run offline value inference to write `prediction` and `model_prediction` back into the dataset. The inference pipeline then runs a single-process Advantage annotation pass after every GPU worker has completed successfully.

```bash
bash pipeline/3.viva/train_viva.sh \
    --base_dir "~/policy_env/datasets_fr3_gripper" \
    --t5_dir "/home/cyc/workspace/ViVa/t5_embeddings/fr3_gripper" \
    --ckpt_dir "/mnt/disk1/checkpoint/viva_fr3_gripper" \
    --config "./config/train_fr3.yaml" \
    --gpus "0,1,2,3,4,5,6,7"

bash pipeline/3.viva/infer_viva.sh \
    --base_dir "~/policy_env/datasets_fr3_gripper" \
    --ckpt_dir "/mnt/disk1/checkpoint/viva_fr3_gripper" \
    --t5_dir "/home/cyc/workspace/ViVa/t5_embeddings/fr3_gripper" \
    --config "config/train_fr3.yaml" \
    --step "44000" \
    --state_txt "/mnt/disk1/checkpoint/viva_fr3_gripper/state_stats_cache_73545391.json" \
    --gpus "0,1,2,3,4,5,6,7" \
    --c_fail '{"0": 6000, "1": 6000, "2": 6000, "3": 6000, "4": 6000, "5": 6000, "6": 6000, "7": 6000, "8": 3500, "9": 3500, "10": 3500, "11": 3500, "12": 3500, "13": 3500, "14": 3500, "15": 3500}'
```

By default, `infer_viva.sh` executes two phases:

```text
[1/2] ViVa inference
[2/2] Advantage annotation
```

The annotation phase is disabled with `--auto_advantage false` and can be configured without changing the inference workers:

```bash
bash pipeline/3.viva/infer_viva.sh \
    --adv_lookahead 50 \
    --adv_threshold_mode auto \
    --adv_percentile 30 \
    --adv_strict true
```

The standalone annotator is also available for an already inferred dataset:

```bash
python vla_policy/ViVa/update_lerobot_info.py \
    --data-path "/data/datasets/lerobot_format_rl" \
    --source-column model_prediction \
    --lookahead 50 \
    --threshold-mode auto \
    --percentile 30 \
    --strict \
    --report-path "/data/datasets/lerobot_format_rl/meta/advantage_stats.json"
```

Advantage is computed strictly within each episode after sorting by `frame_index`:

```text
h_t = min(lookahead, T_e - 1 - t)
advantage_t = -h_t + V(e, t + h_t) - V(e, t)
```

Terminal frames use `advantage=0` and `advantage_indicator=0`. Thresholds are calibrated across all valid episodes of each task, not independently per Parquet file or episode. The default threshold document is:

```text
<dataset_path>/meta/advantage_thresholds.json
```

The first `auto` run calibrates and atomically stores versioned task thresholds. Later `auto` runs reuse them after validating the source column, lookahead, and formula version. Use `fixed` for a saved threshold document or inline JSON, and use `calibrate --recalibrate` to explicitly replace an existing document:

```bash
# Fixed thresholds supplied inline.
python vla_policy/ViVa/update_lerobot_info.py \
    --data-path "/data/datasets/lerobot_format_rl" \
    --threshold-mode fixed \
    --thresholds-json '{"0": 0.1, "1": -0.2}'

# Explicit recalibration.
python vla_policy/ViVa/update_lerobot_info.py \
    --data-path "/data/datasets/lerobot_format_rl" \
    --threshold-mode calibrate \
    --percentile 30 \
    --recalibrate
```

The annotator atomically replaces or appends these columns:

```text
advantage           float32
advantage_indicator int64, values in {0, 1}
```

It also preserves other Parquet columns and schema metadata, updates `meta/info.json`, and writes `meta/advantage_stats.json` with task thresholds, counts, distribution statistics, skipped files, and verification results. Use `--dry-run` to perform validation without writing dataset files.

### Stage 4: Le-WM World Model Training

Train the latent world model from the value-annotated dataset.

```bash
bash pipeline/4.lewm/train_lewm.sh \
    --lerobot_dir "/data/dataset/lerobot_format_rl" \
    --output_h5 "/home/meituan/workspace/policy_env/vla_policy/le-wm/checkpoints/fr_gripper_home/fr3_gripper.h5" \
    --t5_emb_dir "/home/meituan/workspace/policy_env/vla_policy/ViVa/t5_embeddings/fr3_gripper" \
    --img_size 224 \
    --stablewm_home "/home/meituan/workspace/LaVa-VLA/vla_policy/le-wm/checkpoints/fr_gripper_home" \
    --data_config "fr3_gripper"
```

Le-WM consumes image observations, normalized/delta actions, value labels, and T5 prompt embeddings. It provides latent rollouts and pessimistic trajectory scoring for downstream policy selection. When enabled in the OpenPI data config, the current-frame `advantage_indicator` is injected into the task prompt; it is not treated as an action or value horizon.

### Stage 5: DexLatent Training

This stage is only needed for high-DOF dual-arm dual-hand systems. It compresses 54-D arm-hand states into a 32-D latent action/state representation.

```bash
bash pipeline/5.dexlatent/train_dexlatent.sh \
    --dataset_dir "/home/meituan/workspace/datasets_marvin_wuji/SFT" \
    --train_steps 20000 \
    --batch_size 1024
```

After training, point the OpenPI data config to the DexLatent checkpoint and bounds:

```python
TrainConfig(
    name="pi05_marvin_wuji",
    model=pi0_config.Pi0Config(
        pi05=True,
        action_horizon=50,
        action_dim=32,
        pytorch_model_class="pi0_pytorch",
    ),
    data=LeRobotMarvinWujiDataConfig(
        repo_id="/home/meituan/workspace/datasets_marvin_wuji/lerobot_format_sft",
        base_config=DataConfig(prompt_from_task=True),
        vae_ckpt_path="/home/meituan/workspace/policy_env/vla_policy/DexLatent/Checkpoints/VLA_OfficialLoss_20260601_180133/checkpoint_epoch_20000.pt",
        vae_bounds_path="/home/meituan/workspace/policy_env/vla_policy/DexLatent/Checkpoints/VLA_OfficialLoss_20260601_180133/dataset_bounds.pt",
    ),
)
```

### Stage 6: OpenPI VLA Policy Training

Train the VLA policy with the selected OpenPI training config.

```bash
bash pipeline/6.vla_train/train_openpi.sh \
    --config "cleva_fr_gripper" \
    --exp_name "cleva_fr_gripper" \
    --nproc 1

# Multi-GPU example:
# bash pipeline/6.vla_train/train_openpi.sh --config "pi05_marvin_wuji" --nproc 8
```

### Stage 7: Policy Server

Serve a trained checkpoint for robot clients.

```bash
bash pipeline/7.start_vla_server/start_vla_server.sh \
    --config "cleva_fr_gripper" \
    --ckpt_dir "/data/yuchen/ckpt/pi05/new_task/cleva/22000" \
    --port 2221

# Example with a Le-WM-enabled policy:
# bash pipeline/7.start_vla_server/start_vla_server.sh \
#     --config "pi05_lewm_fr_gripper" \
#     --ckpt_dir "/data/yuchen/ckpt/pi05/new_task/lewm_20000" \
#     --port 2221
```

### Stage 8: Real Robot Client

Run the robot-side client. The client captures observations, sends them to the policy server, trims actions according to inference latency, and dispatches timestamped actions through PT2 smoothing.

```bash
bash pipeline/8.start_robot_client/start_robot_client.sh \
    --config "real_world/cfg/fr3_gripper_gello.yaml" \
    --task "task1" \
    --obj "object6" \
    --dt 0.02 \
    --arm_f_cut 3.0 \
    --headless True \
    --cfg_weight 1.5 \
    --t5_emb_dir "/home/meituan/workspace/cleva_wvla/vla_policy/ViVa/t5_embeddings/fr3_gripper"

# Change task, object, or guidance weight:
# bash pipeline/8.start_robot_client/start_robot_client.sh --task "task2" --obj "object6" --cfg_weight 1.2
```

---

## Evaluation

### LIBERO-Plus Simulation Benchmark

The simulation evaluation covers the four long-horizon LIBERO-Plus suites `libero_10`, `libero_goal`, `libero_object`, and `libero_spatial`. Together they exercise spatial composition, goal-conditioned manipulation, object-centric reasoning, tool use, and robustness to compounded visual and control disturbances.

To keep the evaluation budget tractable, the reported experiment runs **one tenth of the complete benchmark trial budget** while retaining coverage of all four suites. Success rate (SR) is measured end to end under the same perturbation protocol for every compared method.

![LIBERO-Plus success-rate comparison](docs/experiments/libero_plus_success_rate.png)

| Model | Overall | `libero_10` | `libero_goal` | `libero_object` | `libero_spatial` |
| --- | ---: | ---: | ---: | ---: | ---: |
| gr00t_n1.6 | 26.0% | 3.1% | 27.7% | 23.5% | 51.0% |
| pi0 baseline | 57.1% | 38.5% | 44.3% | 76.0% | 70.5% |
| pi0.5 baseline | 61.1% | 38.0% | 54.2% | 72.0% | 81.4% |
| Spatial Forcing | 75.2% | 58.1% | 69.2% | 87.5% | 86.7% |
| Mixture of Horizons in Action Chunking | 77.5% | 60.8% | 74.8% | 88.9% | 86.1% |
| **CLEVA-WVLA** | **87.3%** | **81.1%** | **80.1%** | **93.6%** | **95.1%** |

CLEVA-WVLA reaches the best result in every suite. The largest practical gains appear in `libero_10` and `libero_goal`, where long-horizon causal validation matters most and autoregressive compounding errors are particularly costly.

### 7-DoF Single-Arm Real-Robot Experiment

#### Experimental Design

The physical evaluation uses a FAIRINO FR3 7-DoF collaborative arm with a direct-drive two-finger gripper, wrist and external cameras, and synchronized LeRobot-format multimodal recording. Experiments are performed under dynamic indoor lighting with marked workspace positions and an automatic reset to a fixed initial arm configuration after every rollout.

![7-DoF single-arm experiment design](docs/experiments/7dof_experiment_design.png)

The benchmark contains two standardized long-horizon tasks over eight objects with diverse materials, geometries, reflectance, and semantic categories:

- **Task 1, store and close:** `Store [object_description] in the SpongeBob box and close the lid.`
- **Task 2, open and retrieve:** `Open the SpongeBob box and take out [object_description] to the desk.`

The training dataset contains 1,600 multi-stage trajectories:

| Data source | Collection protocol | Trajectories |
| --- | --- | ---: |
| Expert teleoperation | 70 trajectories per object for each of two tasks | 1,120 |
| Autonomous policy rollouts | 20 trajectories per object for each task | 320 |
| Heuristic DAgger corrections | 10 recovery trajectories per object for each task | 160 |
| **Total** | Expert, autonomous, and corrective data | **1,600** |

The evaluation separates in-distribution pose generalization from out-of-distribution semantic and sequence generalization:

| Evaluation split | Design | Rollouts |
| --- | --- | ---: |
| Basic ID | 96 object, object-pose, and box-pose combinations, each repeated 5 times | 480 |
| OOD distractor robustness | Two-, three-, and four-object target disambiguation | 45 |
| OOD sequential execution | Four two-object store-and-close task pairs | 20 |
| OOD long-horizon composition | Store, close, reopen, retrieve, and return across all 8 objects | 40 |
| **Total** | 96 ID combinations and 21 OOD semantic/sequence cases | **585** |

#### Real-Robot Results

![7-DoF real-robot success-rate comparison](docs/experiments/7dof_success_rate_comparison.png)

| Evaluation dimension | Subtask | pi0.5 baseline | CLEVA-WVLA |
| --- | --- | ---: | ---: |
| In-distribution | Basic test | 364/480 (75.8%) | **434/480 (90.4%)** |
| Out-of-distribution | Multi-object distractor disambiguation | 21/45 (46.7%) | **40/45 (88.9%)** |
| Out-of-distribution | Multi-object sequential execution | 0/20 (0.0%) | **13/20 (65.0%)** |
| Out-of-distribution | Long-horizon composed reset | 0/40 (0.0%) | **38/40 (95.0%)** |
| **Overall** | **All rollouts** | **385/585 (65.8%)** | **525/585 (89.7%)** |

Both methods retain useful control accuracy in the basic ID setting, but their behavior diverges sharply as semantic ambiguity and temporal depth increase. The pi0.5 baseline falls to 0% on sequential execution and long-horizon composition, while CLEVA-WVLA reaches 65.0% and 95.0%, respectively. The result supports the central design choice: dense visual value guidance and pessimistic latent foresight constrain action generation before small local errors grow into unrecoverable long-horizon failures.

---

## Data Flow

```text
Teleoperation / Rollouts
        |
        v
Raw episode folders
        |
        v
Return injection + LeRobot conversion
        |
        v
LeRobot dataset with value fields
        |
        +--> ViVa training and inference
        |
        +--> Episode-safe Advantage calculation and task threshold calibration
        |
        +--> Le-WM HDF5 conversion and world-model training
        |
        v
OpenPI VLA policy training
        |
        v
Policy server
        |
        v
Real robot client with PT2 action dispatch
```

---

## Practical Notes

- Keep dataset paths, checkpoint paths, and T5 embedding paths consistent across stages.
- Run Stage 2 in the `lerobot` environment, Stage 3 in the `viva` environment, and Stages 4/6/7 in the `policy` environment.
- Run real robot collection and deployment from the `deploy` environment.
- Run Advantage annotation only after ViVa inference has completed successfully on all workers. The default pipeline performs this ordering automatically.
- `use_advantage_prompt=True` requires `advantage_indicator` to be registered in `meta/info.json`; the loader consumes it as a current-frame scalar and the prompt transform keeps its configured 0.3 dropout.
- Keep `meta/advantage_thresholds.json` with the dataset. `auto` mode intentionally reuses this fixed calibration instead of recalibrating from traversal order or a single episode.
- For high-DOF dexterous-hand systems, train DexLatent before training OpenPI configs that expect `action_dim=32`.
- The real robot client assumes a reachable websocket policy server, normally on `127.0.0.1:2221`.
- Hardware execution scripts should be reviewed against the active robot configuration before use.

---

## Acknowledgements

CLEVA-WVLA builds on several important open-source projects:

- [OpenPI](https://github.com/Physical-Intelligence/openpi): the base Vision-Language-Action policy training, serving, and client framework.
- [ViVa](https://github.com/GigaAI-research/ViVa): the visual value model foundation used for offline value estimation and T5 feature extraction.
- [Le-WM](https://github.com/lucas-maes/le-wm): the latent JEPA-style world model foundation adapted for temporal prediction and value-aware foresight.
- [Wuji Retargeting](https://github.com/wuji-technology/wuji-retargeting): the kinematic retargeting stack used for dexterous-hand teleoperation.

## License Notice

This repository follows the open-source spirit of its dependencies. When using this codebase or pipeline, comply with the licenses of the upstream projects listed above as well as any hardware SDK or dataset licenses involved in your deployment.
