import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from HandLatent.model import CrossEmbodimentTrainer, TrainingConfig

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Joint Curves (Official Baseline)")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default=".")
    args = parser.parse_args()

    # 初始化配置与加载模型
    config = TrainingConfig()
    hand_names = ["wuji_left", "wuji_right"]
    trainer = CrossEmbodimentTrainer(hand_names, config)

    ckpt_path = Path(args.ckpt).expanduser().resolve()
    payload = torch.load(ckpt_path, map_location="cpu")
    trainer.load_autoencoders_from_payload(payload)

    # 读取 VLA 数据集
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    frame_dirs = sorted(dataset_dir.glob("frame_*"))

    left_hand_qpos = []
    right_hand_qpos = []
    for fdir in frame_dirs:
        json_path = fdir / "low_dim_data.json"
        if not json_path.exists(): continue
        with open(json_path, "r") as f:
            data = json.load(f)
            joints = data["robot_joints"]
            left_hand_qpos.append(joints[7:27])
            right_hand_qpos.append(joints[34:54])

    qpos_dict = {
        "wuji_left": torch.tensor(left_hand_qpos, dtype=torch.float32),
        "wuji_right": torch.tensor(right_hand_qpos, dtype=torch.float32)
    }

    finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    joint_suffixes = ["Joint 1", "Joint 2", "Joint 3", "Joint 4"]

    # 推理与绘图
    for hand_name in hand_names:
        qpos = qpos_dict[hand_name].to(config.device)
        
        # 核心：由于 kinematics.py 已被修改，这里会直接使用 [-3.14, 3.14] 进行归一化
        qpos_norm = trainer.normalized_qpos(hand_name, qpos)

        with torch.no_grad():
            autoencoder = trainer.autoencoders[hand_name]
            _, z_mu, _ = autoencoder.encode(qpos_norm)
            qpos_reconstructed = autoencoder.hand_decoder(z_mu)

        original_np = qpos_norm.cpu().numpy()
        recon_np = qpos_reconstructed.cpu().numpy()
        
        import torch.nn.functional as F
        plot_mse = F.mse_loss(qpos_reconstructed, qpos_norm).item()
        print(f"\n[{hand_name}] Official Baseline MSE: {plot_mse:.5f}")

        fig, axs = plt.subplots(5, 4, figsize=(24, 18), dpi=150)
        fig.suptitle(f"Joint Angle Reconstruction: {hand_name.upper()} (Official Baseline)", fontsize=20)

        for i in range(20):
            finger_idx = i // 4
            joint_idx = i % 4
            ax = axs[finger_idx, joint_idx]
            ax.plot(original_np[:, i], label='Original', color='royalblue', linewidth=2)
            ax.plot(recon_np[:, i], label='Recon', color='darkorange', linestyle='--', linewidth=2)
            ax.set_title(f"{finger_names[finger_idx]} - {joint_suffixes[joint_idx]}", fontsize=14)
            ax.set_ylim([-1.1, 1.1])
            ax.grid(True, linestyle=':', alpha=0.7)
            if finger_idx == 4: ax.set_xlabel("Frames")
            if joint_idx == 0: ax.set_ylabel("Normalized Angle")
            if i == 0: ax.legend(loc='lower left')

        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        save_path = Path(args.save_dir) / f"joint_curves_{hand_name}_official.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Saved plot to {save_path}")

if __name__ == "__main__":
    main()