# 🤖 CLEVA-WVLA

**Closed-Loop Value-Aware World-Vision-Language-Action Models via JEPA and CFG-Guided Pessimistic Foresight**

本项目提供了一套端到端的机器人系统管线，涵盖从多模态遥操作数据采集、物理价值下界注入、视频价值模型（ViVa）、世界模型（Le-WM）训练、异构灵巧手降维（DexLatent），到最终 VLA 大模型（OpenPI）的分布式训练与真机闭环部署。

---

## 🛠️ 一、 环境配置 (Environment Setup)

系统由多个高度解耦的虚拟环境组成，以防止底层依赖冲突（如 CUDA 版本、底层驱动等）。请按需配置以下环境：

### 1. 核心策略环境 (`policy`)

用于 OpenPI VLA 训练、Le-WM 世界模型训练及推理服务端。

```bash
cd venv
uv venv policy --python 3.11
source policy/bin/activate

# 安装 OpenPI 及补丁
cd ../vla_policy/openpi/
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv pip install datasets==3.6.0
cp -r ./src/openpi/models_pytorch/transformers_replace/* ../../venv/policy/lib/python3.11/site-packages/transformers/

# 安装世界模型与其他基础依赖
uv pip install stable-worldmodel==0.0.6 stable-pretraining==0.1.6
uv pip install gymnasium==1.3.0
cd ../..
uv pip install urdf_parser_py

```

> **⚡ 针对 RTX 5090 用户的额外补丁 (Driver 580+)：**
> ```bash
> uv pip uninstall torch torchvision torchaudio
> uv pip install --pre torch torchvision torchaudio -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cu130
> uv pip install datasets==3.6.0
> 
> ```
> 
> 

### 2. 真机部署与采集环境 (`deploy`)

用于连接真实机械臂、灵巧手、相机与视触觉传感器。

```bash
cd venv 
uv venv deploy --python 3.11
source deploy/bin/activate
cd ../real_world

# 基础依赖与灵巧手 SDK
uv pip install -r requirements.txt
uv pip install wuji-sdk

# 空间重定向 (Retargeting) 依赖
cd third_party
git clone --recurse-submodules https://github.com/wuji-technology/wuji-retargeting.git
cd wuji-retargeting
uv pip install -r requirements.txt
uv pip install -e .
cd ../../

```

**根据你的硬件，选择对应的视觉与深度学习栈：**

* **▶ 选项 A：Ubuntu 22.04 + RTX 4090**
```bash
uv pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 torchaudio -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cu126
cd utils/Daimon_Tactile/
uv pip install . -i https://mirrors.aliyun.com/pypi/simple
uv pip uninstall opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
uv pip install opencv-contrib-python==4.10.0.84 -i https://mirrors.aliyun.com/pypi/simple
cd ../../..

```


* **▶ 选项 B：Ubuntu 24.04 + RTX 5090**
```bash
uv pip install --pre torch torchvision torchaudio -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cu130
cd utils/Daimon_Tactile/
uv pip install . -i https://mirrors.aliyun.com/pypi/simple
uv pip uninstall opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
uv pip install opencv-contrib-python==4.10.0.84 -i https://mirrors.aliyun.com/pypi/simple
uv pip install cupy-cuda13x -i https://mirrors.aliyun.com/pypi/simple
cd ../../..

```



**最后，安装 VLA 客户端接口：**

```bash
uv pip install -e vla_policy/openpi/packages/openpi-client/

```

### 3. 视觉价值模型环境 (`viva`) & 灵巧手降维环境 (`dexlatent`)

```bash
# ViVa 价值模型环境
conda create -n viva python=3.11.10 -y
conda activate viva
cd vla_policy/ViVa
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation

# DexLatent 降维环境
cd ../DexLatent
uv sync

```

### 4. lerobot库
cd vla_policy
git clone --depth 1 --branch v0.3.2 https://github.com/huggingface/lerobot.git
cd lerobot/
conda create -y -n lerobot python=3.10
conda activate lerobot
pip install lerobot
---

## 🚀 二、 自动化管线 (Pipeline Execution)

本项目所有流程均被整合至 `pipeline/` 目录下的自动化脚本中，支持高度定制化的参数传入。

### 📌 2.1 遥操作数据采集 (Teleoperation Record)

启动主从控制端并开始录制异构多模态数据。

```bash
# 方案 A: 启动单臂+简单夹爪 (默认)
bash pipeline/1.data_record/start_teleop_and_record.sh cfg/fr3_gripper_gello.yaml

# 方案 B: 启动双臂+高自由度灵巧手 (Marvin+Wuji)
bash pipeline/1.data_record/start_teleop_and_record.sh cfg/dual_marvin_wuji.yaml

```

### 📌 2.2 数据格式转化与 R_t 标记 (Format & Return Injection)

将采集的异构数据压缩、标记并打包为标准的 LeRobot 格式。
*(注：执行此步骤需激活 `lerobot` conda 环境)*

```bash
conda activate lerobot

# 默认转换
bash pipeline/2.data_process/add_value_and_convert_to_lerobot.sh \
    --base_dir "/home/meituan/policy_env/datasets_fr3_gripper" \
    --repo_name "fr3_gripper" \
    --sft_dir "/home/meituan/policy_env/datasets_fr3_gripper/SFT" \
    --rollout_dir "/home/meituan/policy_env/datasets_fr3_gripper/Autonomous_Rollouts" \
    --output_dir "/home/meituan/policy_env/datasets_fr3_gripper/test"

# 扩展用法：仅修改生成的数据集名称
# bash pipeline/2.data_process/add_value_and_convert_to_lerobot.sh --repo_name "fr3_gello_v2"

```

### 📌 2.3 离线 R_t 转化为视觉价值 (ViVa Value Estimation)

提取文本特征（T5）并训练/推理 ViVa 模型，以获取带有前瞻性的状态价值（Value）。

```bash
# 1. 训练 ViVa 价值网络
bash pipeline/3.viva/train_viva.sh \
    --base_dir "~/policy_env/datasets_fr3_gripper" \
    --t5_dir "/home/cyc/workspace/ViVa/t5_embeddings/fr3_gripper" \
    --ckpt_dir "/mnt/disk1/checkpoint/viva_fr3_gripper" \
    --config "./config/train_fr3.yaml" \
    --gpus "0,1,2,3,4,5,6,7"

# 2. 推理获取全局 Cache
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

### 📌 2.4 训练世界模型 (Le-WM)

基于注入了 Value 的 HDF5 虚拟数据集 (VDS) 训练时序世界预测模型。

```bash
bash pipeline/4.lewm/train_lewm.sh \
    --lerobot_dir "/data/dataset/lerobot_format_rl" \
    --output_h5 "/home/meituan/workspace/policy_env/vla_policy/le-wm/checkpoints/fr_gripper_home/fr3_gripper.h5" \
    --t5_emb_dir "/home/meituan/workspace/policy_env/vla_policy/ViVa/t5_embeddings/fr3_gripper" \
    --img_size 224 \
    --stablewm_home "/home/meituan/workspace/LaVa-VLA/vla_policy/le-wm/checkpoints/fr_gripper_home" \
    --data_config "fr3_gripper"

```

### 📌 2.5 异构系统隐空间压缩 (DexLatent) *[仅双臂双手]*

针对 54 自由度的复杂双臂双手系统，使用 FK-Loss 训练特征降维 VAE。

```bash
bash pipeline/5.dexlatent/train_dexlatent.sh \
    --dataset_dir "/home/meituan/workspace/datasets_marvin_wuji/SFT" \
    --train_steps 20000 \
    --batch_size 1024 

```

在 `vla_policy/openpi/src/openpi/training/config.py` 中，添加你的降维边界与检查点路径：

```python
TrainConfig(
    name="pi05_marvin_wuji",
    model=pi0_config.Pi0Config(
        pi05=True, 
        action_horizon=50, 
        action_dim=32,  # 降维后 VLA 仅处理 32 维
        pytorch_model_class="pi0_pytorch" 
    ),
    data=LeRobotMarvinWujiDataConfig(  
        repo_id="/home/meituan/workspace/datasets_marvin_wuji/lerobot_format_sft",
        base_config=DataConfig(prompt_from_task=True),
        vae_ckpt_path="/home/meituan/workspace/policy_env/vla_policy/DexLatent/Checkpoints/VLA_OfficialLoss_20260601_180133/checkpoint_epoch_20000.pt",
        vae_bounds_path="/home/meituan/workspace/policy_env/vla_policy/DexLatent/Checkpoints/VLA_OfficialLoss_20260601_180133/dataset_bounds.pt",
    ),
    # ... 其他优化器与权重配置
)

```

### 📌 2.6 VLA 大模型端到端训练 (OpenPI VLA)

根据所选配置，并行启动 Torchrun 训练底层 VLA 策略网络。

```bash
# 默认训练 (单节点单卡--需lora)
bash pipeline/6.vla_train/train_openpi.sh \
    --config "cleva2_fr_gripper" \
    --exp_name "cleva2_fr_gripper" \
    --nproc 1

# 扩展用法：多卡数据并行训练
# bash pipeline/6.vla_train/train_openpi.sh --config "pi05_marvin_wuji" --nproc 8

```

### 📌 2.7 启动 VLA 策略服务端 (Start VLA Server)

将训练完成的权重作为后台 Service 挂载，准备接受真实环境发送的图像与状态数据。

```bash
# 启动 cleva 任务
bash pipeline/7.start_vla_server/start_vla_server.sh \
    --config "cleva_fr_gripper" \
    --ckpt_dir "/data/yuchen/ckpt/pi05/new_task/cleva/18000" \
    --port 2221

# 扩展用法：启动包含 LeWM 加成的策略
# bash pipeline/7.start_vla_server/start_vla_server.sh --config "pi05_lewm_fr_gripper" --ckpt_dir "/data/yuchen/ckpt/pi05/new_task/lewm_20000" --port 2221

```

### 📌 2.8 启动实体机闭环执行端 (Start Robot Client)

调用 PT2 异步动态融合滤波器，在真实环境中进行端到端闭环评估。

```bash
# 默认执行任务 1
bash pipeline/8.start_robot_client/start_robot_client.sh \
    --config "real_world/cfg/fr3_gripper_gello.yaml" \
    --task "task1" \
    --obj "object6" \
    --dt 0.02 \
    --arm_f_cut 3.0 \
    --headless True \
    --cfg_weight 1.5 \
    --t5_emb_dir "/home/meituan/workspace/policy_env/vla_policy/ViVa/t5_embeddings/fr3_gripper"

# 扩展用法：更换任务、修改操作对象及降低 CFG 引导权重
# bash pipeline/8.start_robot_client/start_robot_client.sh --task "task2" --obj "orange" --cfg_weight 1.2

```



## 🙏 三、 鸣谢与开源引用 (Acknowledgements & Open Source References)

本项目的成功构建深度依赖于活跃的机器人与人工智能开源社区。CLEVA-WVLA 的底层架构、算法基线与硬件驱动模块，部分或全部引用了以下卓越的开源项目。在此对相关团队和作者的无私开源表示最诚挚的感谢：

* **[OpenPI (Physical Intelligence)](https://github.com/Physical-Intelligence/openpi)** * **项目中扮演的角色：** 本项目 VLA（Vision-Language-Action）大模型的核心训练与推理框架。我们基于其分布式架构（Torchrun）和策略服务端（Policy Server）构建了端到端的物理闭环控制管线。
* **[ViVa (GigaAI Research)](https://github.com/GigaAI-research/ViVa)** * **项目中扮演的角色：** 视觉价值（Visual Value）评估模型的核心基座。本项目利用其框架提取 UMT5-XXL 文本特征，并在异构数据集上进行了离线价值估计（$V$-function），为世界模型的乐观/悲观推理提供了价值依据。
* **[Le-WM (Latent World Model)](https://github.com/lucas-maes/le-wm)** * **项目中扮演的角色：** JEPA 架构世界模型（World Model）的核心依赖。本项目基于此库做了修改实现了时序动作状态的潜在空间预测训练。
* **[Wuji Retargeting (Wuji Technology)](https://github.com/wuji-technology/wuji-retargeting)** * **项目中扮演的角色：** 异构灵巧手运动学重定向（Kinematic Retargeting）引擎。为本项目中 Wuji 灵巧手遥操作重映射提供了底层算法支持。

> **License Notice:** CLEVA-WVLA follows the open-source spirit. If you use our codebase or pipeline, please ensure you comply with the respective open-source licenses of the foundational repositories listed above.