import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from HandLatent.model import CrossEmbodimentTrainer, TrainingConfig

def lossless_normalize(qpos: torch.Tensor, d_min: torch.Tensor, d_max: torch.Tensor) -> torch.Tensor:
    """使用精确极值进行无损归一化映射到 [-1, 1]"""
    return (qpos - d_min) / (d_max - d_min) * 2.0 - 1.0

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Joint Curves for VLA Official Loss Model.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (e.g. Checkpoints/VLA_OfficialLoss_.../checkpoint_epoch_20000.pt)")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to episode data folder")
    parser.add_argument("--save_dir", type=str, default=".", help="Directory to save the plots")
    args = parser.parse_args()

    # 1. 初始化配置与加载模型
    config = TrainingConfig()
    # 默认加载双手的模型，如果你在训练时只训练了左手，这里改为 ["wuji_left"] 即可
    hand_names = ["wuji_left", "wuji_right"]
    trainer = CrossEmbodimentTrainer(hand_names, config)
    
    ckpt_path = Path(args.ckpt).expanduser().resolve()
    payload = torch.load(ckpt_path, map_location="cpu")
    trainer.load_autoencoders_from_payload(payload)

    # 2. 自动加载配套的精确数据边界 (dataset_bounds.pt)
    bounds_path = ckpt_path.parent / "dataset_bounds.pt"
    if not bounds_path.exists():
        raise FileNotFoundError(f"Cannot find {bounds_path}! Please ensure it was saved during training.")
    print(f"Loading exact dataset bounds from {bounds_path}...")
    data_bounds = torch.load(bounds_path, map_location=config.device)

    # 3. 读取 VLA 数据集
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    frame_dirs = sorted(dataset_dir.glob("frame_*"))
    
    if not frame_dirs:
        print(f"No frame directories found in {dataset_dir}")
        return

    left_hand_qpos = []
    right_hand_qpos = []
    
    print(f"Loading {len(frame_dirs)} frames from {dataset_dir}...")
    for fdir in frame_dirs:
        json_path = fdir / "low_dim_data.json"
        if not json_path.exists():
            continue
        with open(json_path, "r") as f:
            data = json.load(f)
            joints = data["robot_joints"]
            # 提取左手(7-26)和右手(34-53)
            left_hand_qpos.append(joints[7:27])
            right_hand_qpos.append(joints[34:54])
            
    qpos_dict = {
        "wuji_left": torch.tensor(left_hand_qpos, dtype=torch.float32),
        "wuji_right": torch.tensor(right_hand_qpos, dtype=torch.float32)
    }

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 我们按手指将 20 个关节分成 5 组，每根手指 4 个关节
    finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    joint_suffixes = ["Joint 1", "Joint 2", "Joint 3", "Joint 4"]

    # 4. 推理与绘图
    for hand_name in hand_names:
        # 如果当前手的数据为空，跳过（防错机制）
        if len(qpos_dict[hand_name]) == 0:
            continue
            
        qpos = qpos_dict[hand_name].to(config.device)
        
        # 核心：使用提取出的精确边界进行无损归一化
        d_min = data_bounds[hand_name]["min"].to(config.device)
        d_max = data_bounds[hand_name]["max"].to(config.device)
        qpos_norm = lossless_normalize(qpos, d_min, d_max)
        
        with torch.no_grad():
            autoencoder = trainer.autoencoders[hand_name]
            _, z_mu, _ = autoencoder.encode(qpos_norm)
            qpos_reconstructed = autoencoder.hand_decoder(z_mu)

        original_np = qpos_norm.cpu().numpy()
        recon_np = qpos_reconstructed.cpu().numpy()
        
        # 测谎仪打印：直观看到当前 Checkpoint 的重构精度
        import torch.nn.functional as F
        plot_mse = F.mse_loss(qpos_reconstructed, qpos_norm).item()
        print(f"\n[{hand_name.upper()}] VLA_OfficialLoss Reconstruction MSE: {plot_mse:.5f}")
        print(f"Plotting curves for {hand_name}...")

        # 创建 5行(手指) x 4列(关节) 的大图表
        fig, axs = plt.subplots(5, 4, figsize=(24, 18), dpi=150)
        fig.suptitle(f"Joint Angle Reconstruction: {hand_name.upper()}\n(VLA Data + Official Loss | Exact Bounds)", fontsize=20)

        for i in range(20):
            finger_idx = i // 4
            joint_idx = i % 4
            ax = axs[finger_idx, joint_idx]
            
            # 绘制真实数据（蓝色实线）
            ax.plot(original_np[:, i], label='Original (Ground Truth)', color='royalblue', linewidth=2)
            # 绘制重构数据（橙色虚线）
            ax.plot(recon_np[:, i], label='Reconstructed (9D Latent)', color='darkorange', linestyle='--', linewidth=2)
            
            ax.set_title(f"{finger_names[finger_idx]} - {joint_suffixes[joint_idx]}", fontsize=14)
            # 归一化后数据严格限制在 [-1, 1] 之间
            ax.set_ylim([-1.1, 1.1])
            ax.grid(True, linestyle=':', alpha=0.7)
            
            if finger_idx == 4:
                ax.set_xlabel("Frames")
            if joint_idx == 0:
                ax.set_ylabel("Normalized Angle")
                
            # 只在第一个子图显示图例
            if i == 0:
                ax.legend(loc='lower left')

        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        
        # 保存图片
        save_path = save_dir / f"joint_curves_{hand_name}.png"
        plt.savefig(save_path)
        plt.close()
        
        print(f"Successfully saved plot to {save_path}")

if __name__ == "__main__":
    main()