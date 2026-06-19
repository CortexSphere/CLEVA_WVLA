import argparse
import os
import torch
import datetime
from pathlib import Path
from torch.nn import functional as F

# 引入官方依赖
from HandLatent.model import CrossEmbodimentTrainer, TrainingConfig
from vla_dataset import WujiRealDataset

class BoundedRandomTrainer(CrossEmbodimentTrainer):
    def __init__(self, hand_names, config, data_bounds):
        super().__init__(hand_names, config)
        
        # 【核心魔法】：将 URDF 的物理极限，强行覆盖为你 VLA 真实数据的经验极限
        for name in self.hand_names:
            model = self.hand_models[name]
            model._lower = data_bounds[name]["min"].to(self.config.device)
            model._upper = data_bounds[name]["max"].to(self.config.device)
            
    def step(self) -> dict:
        self.optimizer.zero_grad()
        device = self.config.device
        
        # 【重要】：直接调用官方的 _sample_qpos() 生成 [-1, 1] 的均匀分布随机数据
        # 由于我们在 __init__ 中替换了 _lower 和 _upper，
        # 这里的 [-1, 1] 在后续的解码和 FK 计算中，会自动等价于 VLA 数据的真实上下界
        batch_qpos = self._sample_qpos()

        hand_recon_loss = torch.tensor(0.0, device=device)
        hand_fk_loss = torch.tensor(0.0, device=device) 
        kl_loss = torch.tensor(0.0, device=device)
        component_count = 0

        for name in self.hand_names:
            # 获取纯随机生成的归一化关节角度
            hand_input = batch_qpos[name]
            _, qpos_hand_gt = self._split_qpos(name, hand_input)
            
            # 1. 编码与解码
            latent_arm, latent_hand, _, qpos_hand_pred, hand_stats = self.autoencoders[name](hand_input)
            
            # 2. 关节空间的 MSE Loss
            hand_recon_loss += F.mse_loss(qpos_hand_pred, qpos_hand_gt)
            
            # 3. 任务空间的 FK Loss (核心精度保障)
            # 这里的 forward 会自动使用我们覆盖后的 data_bounds 进行物理坐标系的计算
            tips_gt = self.hand_models[name].forward(qpos_hand_gt)
            tips_pred = self.hand_models[name].forward(qpos_hand_pred)
            hand_fk_loss += F.mse_loss(tips_pred, tips_gt)
            
            # 4. KL 散度
            mean, logvar = hand_stats  
            kl_divergence = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=1)
            kl_loss += kl_divergence.mean()
            component_count += 1

        hand_recon_loss = hand_recon_loss / len(self.hand_names)
        hand_fk_loss = hand_fk_loss / len(self.hand_names)
        kl_loss = kl_loss / component_count if component_count > 0 else torch.tensor(0.0, device=device)

        lambda_fk = 100.0 
        self.config.lambda_kl = 0.001
        total_loss = (
            hand_recon_loss * self.config.rec_hand_weight
            + hand_fk_loss * lambda_fk
            + kl_loss * self.config.lambda_kl
        )
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.autoencoders.parameters(), max_norm=1.0)
        self.optimizer.step()

        return {
            "loss_total": total_loss.item(),
            "loss_rec_joint": hand_recon_loss.item(),
            "loss_rec_fk": hand_fk_loss.item() * lambda_fk,
            "loss_kl": kl_loss.item() * self.config.lambda_kl,
        }

def main():
    parser = argparse.ArgumentParser(description="VLA Bounds + Random Sampling Trainer")
    parser.add_argument("--dataset_dir", type=str, required=True, help="仅用于提取上下界")
    parser.add_argument("--train_steps", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=1024)
    args = parser.parse_args()

    hand_names = ["wuji_left", "wuji_right"]
    
    config = TrainingConfig(
        num_steps=args.train_steps, 
        batch_size=args.batch_size,
        checkpoint_interval=2000,
        learning_rate=2e-3 
    )

    # 1. 预加载数据集，仅为了计算极值边界（计算完就可以不管真实数据了）
    print("Pre-loading dataset strictly to calculate exact physical boundaries...")
    dataset = WujiRealDataset(args.dataset_dir)
    if dataset.total_frames == 0:
        print("Error: Dataset is empty.")
        return

    eps = 1e-5
    data_bounds = {
        "wuji_left": {
            "min": dataset.tensor_left.min(dim=0)[0].to(config.device),
            "max": dataset.tensor_left.max(dim=0)[0].to(config.device) + eps
        },
        "wuji_right": {
            "min": dataset.tensor_right.min(dim=0)[0].to(config.device),
            "max": dataset.tensor_right.max(dim=0)[0].to(config.device) + eps
        }
    }
    
    # 释放数据集占用内存（可选，因为后续不再使用 DataLoader）
    del dataset 

    trainer = BoundedRandomTrainer(hand_names, config, data_bounds)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    trainer.checkpoint_dir = os.path.join("Checkpoints", f"VLA_RandomBounded_{timestamp}")
    os.makedirs(trainer.checkpoint_dir, exist_ok=True)
    
    # 保存 Bounds，方便后续在推理和 openpi policy 中使用
    torch.save(data_bounds, os.path.join(trainer.checkpoint_dir, "dataset_bounds.pt"))

    # 2. 直接开始无 DataLoader 的纯随机采样极速训练
    print(f"\nStarting Random Sampling Training (bounded by VLA data) for {args.train_steps} steps...")
    for step_index in range(args.train_steps):
        
        # 无需从迭代器取真实 batch，全部交给内部的 _sample_qpos 生成
        metrics = trainer.step()
        
        if step_index % 10 == 0:
            print(
                f"Step {step_index:05d} | "
                f"total={metrics['loss_total']:.4f} "
                f"rec_joint={metrics['loss_rec_joint']:.4f} "
                f"rec_fk={metrics['loss_rec_fk']:.4f} "
                f"kl={metrics['loss_kl']:.4f}"
            )
            
        if (step_index + 1) % config.checkpoint_interval == 0:
            ckpt_path = trainer.save_checkpoint(step_index + 1)
            print(f"==> Saved checkpoint to {ckpt_path}")

if __name__ == "__main__":
    main()