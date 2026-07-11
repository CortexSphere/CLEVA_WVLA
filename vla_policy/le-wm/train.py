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


_BETA_NLL_METRICS = frozenset(
    {
        "beta_nll_beta",
        "beta_weight_mean",
        "beta_weight_min",
        "beta_weight_max",
        "pred_logvar_mean",
        "pred_logvar_min",
        "pred_logvar_max",
        "pred_var_mean",
        "pred_std_mean",
        "pred_std_max",
        "residual_sq_mean",
        "variance_residual_ratio",
    }
)


def _tensor_summary(name, tensor):
    value = tensor.detach().float()
    return (
        f"{name}_min={value.min().item():.6g}, "
        f"{name}_max={value.max().item():.6g}, "
        f"{name}_mean={value.mean().item():.6g}"
    )


def beta_nll_loss(
    pred_mu,
    pred_logvar,
    target,
    beta=0.5,
    reduction="mean",
):
    """Compute heteroscedastic Beta-NLL in float32.

    L_beta = sg(v**beta) * [0.5 * r**2 / v + 0.5 * log(v)].
    Only the outer variance weight is detached. Beta zero recovers Gaussian
    NLL, while beta one gives an MSE-like mean gradient. The variance
    stationary point remains the conditional residual second moment under
    ideal conditioning. Log-variance is unbounded, so hard clipping cannot
    create boundary stationary points. This is aleatoric uncertainty, not
    epistemic uncertainty.

    Returns the reduced loss and detached scalar diagnostics.
    """
    try:
        beta = float(beta)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"beta must be a number in [0, 1], got {beta!r}") from exc

    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError(
            f"reduction must be 'none', 'mean', or 'sum', got {reduction!r}"
        )

    pred_mu_f = pred_mu.float()
    pred_logvar_f = pred_logvar.float()
    target_f = target.float()
    if pred_logvar_f.numel() == 0:
        raise ValueError("pred_logvar must contain at least one element")
    if not torch.isfinite(pred_logvar_f).all():
        raise FloatingPointError(
            "Non-finite log-variance in Beta-NLL "
            f"(beta={beta}, {_tensor_summary('pred_logvar', pred_logvar_f)})"
        )

    residual = target_f - pred_mu_f
    residual_sq = residual.square()
    nll_kernel = 0.5 * (
        torch.exp(-pred_logvar_f) * residual_sq + pred_logvar_f
    )
    beta_weight = torch.exp(beta * pred_logvar_f).detach()
    elementwise_loss = beta_weight * nll_kernel

    if reduction == "mean":
        loss = elementwise_loss.mean()
    elif reduction == "sum":
        loss = elementwise_loss.sum()
    else:
        loss = elementwise_loss

    if not torch.isfinite(loss).all():
        details = ", ".join(
            (
                f"beta={beta}",
                _tensor_summary("pred_logvar", pred_logvar_f),
                _tensor_summary("residual_sq", residual_sq),
                _tensor_summary("beta_weight", beta_weight),
                _tensor_summary("nll_kernel", nll_kernel),
            )
        )
        raise FloatingPointError(f"Non-finite Beta-NLL ({details})")

    with torch.no_grad():
        pred_var = torch.exp(pred_logvar_f)
        pred_std = torch.exp(0.5 * pred_logvar_f)
        if not torch.isfinite(pred_var).all() or not torch.isfinite(pred_std).all():
            details = ", ".join(
                (
                    f"beta={beta}",
                    _tensor_summary("pred_logvar", pred_logvar_f),
                    _tensor_summary("pred_var", pred_var),
                    _tensor_summary("pred_std", pred_std),
                )
            )
            raise FloatingPointError(
                f"Non-finite Beta-NLL variance diagnostics ({details})"
            )
        residual_sq_mean = residual_sq.mean()
        variance_residual_ratio = pred_var.mean() / torch.maximum(
            residual_sq_mean,
            residual_sq_mean.new_tensor(1e-8),
        )
        stats = {
            "beta_nll_beta": pred_logvar_f.new_tensor(beta),
            "beta_weight_mean": beta_weight.mean(),
            "beta_weight_min": beta_weight.min(),
            "beta_weight_max": beta_weight.max(),
            "pred_logvar_mean": pred_logvar_f.mean(),
            "pred_logvar_min": pred_logvar_f.min(),
            "pred_logvar_max": pred_logvar_f.max(),
            "pred_var_mean": pred_var.mean(),
            "pred_std_mean": pred_std.mean(),
            "pred_std_max": pred_std.max(),
            "residual_sq_mean": residual_sq_mean,
            "variance_residual_ratio": variance_residual_ratio,
        }

    return loss, stats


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

    beta_cfg = cfg.loss.get("beta_nll", {})
    beta = float(beta_cfg.get("beta", 0.5))
    output["pred_loss"], beta_stats = beta_nll_loss(
        pred_mu=pred_mu,
        pred_logvar=pred_logvar,
        target=tgt_emb,
        beta=beta,
        reduction="mean",
    )
    output["pred_mse_loss"] = F.mse_loss(
        pred_mu.float(),
        tgt_emb.float(),
    )
    output.update(beta_stats)
    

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
        if "loss" in k or k in _BETA_NLL_METRICS:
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
