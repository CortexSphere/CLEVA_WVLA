import argparse
import os
import torch
import datetime
from pathlib import Path
from torch.nn import functional as F
from torch.utils.data import DataLoader


from HandLatent.model import CrossEmbodimentTrainer, TrainingConfig
from vla_dataset import WujiRealDataset

class VLAOfficialTrainer(CrossEmbodimentTrainer):
    def __init__(self, hand_names, config, data_bounds):
        super().__init__(hand_names, config)
        self.data_bounds = data_bounds

    def lossless_normalize(self, hand_name: str, qpos: torch.Tensor) -> torch.Tensor:
        d_min = self.data_bounds[hand_name]["min"]
        d_max = self.data_bounds[hand_name]["max"]
        return (qpos - d_min) / (d_max - d_min) * 2.0 - 1.0

    def vla_official_step(self, real_batch: dict) -> dict:
        self.optimizer.zero_grad()
        device = self.config.device
        
        qpos_inputs = {}
        for hand_name in self.hand_names:
            real_raw = real_batch[hand_name].to(device)
            qpos_inputs[hand_name] = self.lossless_normalize(hand_name, real_raw)

        hand_recon_loss = torch.tensor(0.0, device=device)
        hand_fk_loss = torch.tensor(0.0, device=device)
        kl_loss = torch.tensor(0.0, device=device)
        component_count = 0


        for name in self.hand_names:
            hand_input = qpos_inputs[name]
            _, qpos_hand_gt = self._split_qpos(name, hand_input)
            

            latent_arm, latent_hand, _, qpos_hand_pred, hand_stats = self.autoencoders[name](hand_input)
            

            hand_recon_loss += F.mse_loss(qpos_hand_pred, qpos_hand_gt)
            


            tips_gt = self.hand_models[name].forward(qpos_hand_gt)
            tips_pred = self.hand_models[name].forward(qpos_hand_pred)
            hand_fk_loss += F.mse_loss(tips_pred, tips_gt)
            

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
    parser = argparse.ArgumentParser(description="VLA Data + True Bounds + Official Loss Trainer")
    parser.add_argument("--dataset_dir", type=str, required=True)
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

    print("Pre-loading dataset to calculate exact physical boundaries...")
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

    trainer = VLAOfficialTrainer(hand_names, config, data_bounds)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    trainer.checkpoint_dir = os.path.join("Checkpoints", f"VLA_OfficialLoss_{timestamp}")
    os.makedirs(trainer.checkpoint_dir, exist_ok=True)
    

    torch.save(data_bounds, os.path.join(trainer.checkpoint_dir, "dataset_bounds.pt"))

    # Cross-body pinch loss was removed; skip expensive pinch templates.
    # trainer._cache_pinch_templates()

    drop_last_flag = dataset.total_frames > args.batch_size
    real_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=drop_last_flag)
    
    def infinite_iterator(loader):
        while True:
            for batch in loader: yield batch
    data_iter = iter(infinite_iterator(real_loader))

    print(f"\nStarting VLA Official Loss Training for {args.train_steps} steps...")
    for step_index in range(args.train_steps):
        real_batch = next(data_iter)
        metrics = trainer.vla_official_step(real_batch)
        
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