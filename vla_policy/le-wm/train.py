import os
import math
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA
from module import ARPredictor, Embedder, MLP, SIGReg, TemporalConditionedValueHead
from utils import get_column_normalizer, get_img_preprocessor, ModelObjectCallBack

def lejepa_forward(self, batch, stage, cfg):
    ctx_len = cfg.wm.history_size
    n_preds = cfg.wm.num_preds
    lambd = cfg.loss.sigreg.weight

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = self.model.encode(batch)

    emb = output["emb"]  
    act_emb = output["act_emb"]


    clean_ctx_emb = emb[:, :ctx_len]
    

    perturb_std = cfg.wm.get("latent_perturb_std", 0.02) 
    
    # ==========================================

    # ==========================================
    if self.training and perturb_std > 0:
        noise = torch.randn_like(clean_ctx_emb) * perturb_std


        ctx_emb_for_pred = clean_ctx_emb + noise
    else:
        ctx_emb_for_pred = clean_ctx_emb
    # ==========================================

    ctx_act = act_emb[:, : ctx_len]
    tgt_emb = emb[:, n_preds:] 
    

    pred_mu, pred_logvar = self.model.predict(ctx_emb_for_pred, ctx_act) 
    

    nll_loss = 0.5 * torch.exp(-pred_logvar.detach()) * (pred_mu - tgt_emb).pow(2) + 0.5 * pred_logvar
    output["pred_loss"] = nll_loss.mean()
    output["pred_mse_loss"] = (pred_mu - tgt_emb).pow(2).mean()
    

    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]  

    # ==========================================

    # ==========================================

    if clean_ctx_emb.size(1) > 1:
        signal_std = (clean_ctx_emb[:, 1:] - clean_ctx_emb[:, :-1]).std().item()
    else:
        signal_std = 0.0
        
    noise_std = perturb_std if self.training else 0.0
    SNR = signal_std / noise_std if noise_std > 0 else 0.0

    output["SNR"] = torch.tensor(SNR, device=emb.device) 


    if getattr(self.model, "value_head", None) is not None and "value" in batch and "prompt_emb" in batch:
        target_value = batch["value"].float() 
        if target_value.dim() == 3: 
            target_value = target_value.squeeze(-1) 
            
        prompt_emb = batch["prompt_emb"].float()
        

        pred_logits = self.model.estimate_value(emb, prompt_emb)
        
        seq_len = min(pred_logits.size(1), target_value.size(1))
        pred_logits = pred_logits[:, :seq_len, :]
        target_value = target_value[:, :seq_len]
        
        value_min = self.model.value_bin_centers[0].item()
        value_max = self.model.value_bin_centers[-1].item()
        num_bins = self.model.value_num_bins
        
        gt_symlog = torch.sign(target_value) * torch.log(torch.abs(target_value) + 1.0)
        gt_symlog = torch.clamp(gt_symlog, value_min, value_max)
        
        ratio = (gt_symlog - value_min) / (value_max - value_min)
        float_idx = torch.clamp(ratio * (num_bins - 1), 0.0, num_bins - 1.00001)
        
        floor_idx = float_idx.floor().to(torch.long)
        ceil_idx = float_idx.ceil().to(torch.long)
        ceil_weight = float_idx - floor_idx.to(torch.float32)
        floor_weight = 1.0 - ceil_weight
        
        soft_target = torch.zeros_like(pred_logits)
        soft_target.scatter_(2, floor_idx.unsqueeze(-1), floor_weight.unsqueeze(-1).to(soft_target.dtype))
        soft_target.scatter_(2, ceil_idx.unsqueeze(-1), ceil_weight.unsqueeze(-1).to(soft_target.dtype))
        
        target_for_loss = soft_target.permute(0, 2, 1) 
        pred_for_loss = pred_logits.permute(0, 2, 1)
        
        output["value_loss"] = F.cross_entropy(pred_for_loss, target_for_loss, reduction='mean')
        
        val_weight = cfg.loss.get("value_weight", 0.1) 
        output["loss"] = output["loss"] + val_weight * output["value_loss"]

    metrics_to_log = {}
    for k, v in output.items():
        if "loss" in k:
            metrics_to_log[f"{stage}/{k}"] = v.detach()
        elif k == "SNR" and stage == "fit": 
            metrics_to_log[f"{stage}/{k}"] = v.detach()

    self.log_dict(metrics_to_log, on_step=True, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    dataset = swm.data.HDF5Dataset(**cfg.data.dataset, transform=None)
    camera_keys = [k for k in cfg.data.dataset.keys_to_load if k.startswith("pixels")]
    num_cameras = len(camera_keys)

    transforms = []
    for cam_key in camera_keys:
        transforms.append(get_img_preprocessor(source=cam_key, target=cam_key, img_size=cfg.img_size))
    
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels") or col in ["value", "prompt_emb"]:
                continue
            current_save_dir = cfg.data.get("action_stats_save_dir", None) if col == "action" else None
            normalizer = get_column_normalizer(dataset, col, col, save_dir=current_save_dir)
            transforms.append(normalizer)
            setattr(cfg.wm, f"{col}_dim", dataset.get_dim(col))

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale, patch_size=cfg.patch_size, image_size=cfg.img_size, pretrained=False, use_mask_token=False,
    )

    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim

    predictor = ARPredictor(
        num_frames=cfg.wm.history_size, input_dim=embed_dim, hidden_dim=hidden_dim, output_dim=hidden_dim, **cfg.predictor,
    )

    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)
    
    projector = MLP(
        input_dim=hidden_dim * num_cameras, output_dim=embed_dim, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d,
    )

    predictor_proj = MLP(
        input_dim=hidden_dim, output_dim=embed_dim * 2, hidden_dim=2048, norm_fn=torch.nn.BatchNorm1d,
    )


    c_fail_max = 6000.0
    value_min = -math.log(c_fail_max + 1.0) - 0.1
    value_max = 0.0
    value_num_bins = 255
    prompt_dim = cfg.wm.get("prompt_dim", 4096)
    dim_head = embed_dim // 8 if embed_dim >= 64 else 64 
    
    value_head = TemporalConditionedValueHead(
        state_dim=embed_dim,
        prompt_dim=prompt_dim,
        num_bins=value_num_bins,
        heads=8,
        dim_head=dim_head, 
        mlp_dim=embed_dim * 4
    )

    world_model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=predictor_proj,
        value_head=value_head,  
        camera_keys=camera_keys,
        value_num_bins=value_num_bins,
        value_min=value_min,
        value_max=value_max
    )

    optimizers = {
        'model_opt': {
            "modules": 'model',
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(), run_id)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir, filename=cfg.output_model_name, epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=run_dir / f"{cfg.output_model_name}_weights.ckpt",
    )

    manager()
    return

if __name__ == "__main__":
    run()