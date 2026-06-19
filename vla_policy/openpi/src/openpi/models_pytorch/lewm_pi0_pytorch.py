import os
import sys
import logging
import json
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F

import stable_worldmodel as swm
import stable_pretraining as spt
from torchvision.transforms import v2 as vision_transforms

import openpi.models.gemma as _gemma
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks


class LeWMPI0Pytorch(PI0Pytorch):
    def __init__(self, config):
        super().__init__(config)
        
        lewm_action_norm_stats_path = getattr(
            config, 
            "lewm_action_norm_stats_path", 
            "/mnt/ssd1/home/cyc/workspace/openpi_future/le-wm/lewm_action_norm_stats.pt"
        )
        
        if os.path.exists(lewm_action_norm_stats_path):
            lewm_dict = torch.load(lewm_action_norm_stats_path, map_location="cpu")
            lewm_mean = lewm_dict["mean"].squeeze(0)
            lewm_std = lewm_dict["std"].squeeze(0)
            
            self.act_dim = lewm_mean.numel()  
            
            self.register_buffer("lewm_action_mean", lewm_mean) 
            self.register_buffer("lewm_action_std", lewm_std)    
            logging.info(f"💾 [Normalization] Loaded LeWM action stats (Dim: {self.act_dim}) from {lewm_action_norm_stats_path}")
        else:
            self.act_dim = getattr(config, "action_dim", 7)
            logging.warning(f"⚠️ lewm_action_norm_stats.pt 未找到！初始化为 {self.act_dim} 维标准分布。")
            self.register_buffer("lewm_action_mean", torch.zeros(self.act_dim))
            self.register_buffer("lewm_action_std", torch.ones(self.act_dim))

        openpi_norm_stats_path = getattr(
            config, 
            "openpi_norm_stats_path", 
            "/mnt/disk1/checkpoint/pi05_torch/assets/fr3_gripper/norm_stats.json"
        )
        try:
            with open(openpi_norm_stats_path, 'r') as f:
                openpi_dict = json.load(f)
            stats_root = openpi_dict.get("norm_stats", openpi_dict)
            
            q01_tensor = torch.tensor(stats_root["actions"]["q01"], dtype=torch.float32)[:self.act_dim]
            q99_tensor = torch.tensor(stats_root["actions"]["q99"], dtype=torch.float32)[:self.act_dim]
            logging.info(f"📊 [Normalization] Successfully loaded OpenPI stats from {openpi_norm_stats_path}")
        except Exception as e:
            logging.error(f"❌ Failed to load OpenPI norm stats from {openpi_norm_stats_path}: {e}")
            raise e
            
        self.register_buffer("openpi_action_q01", q01_tensor) 
        self.register_buffer("openpi_action_q99", q99_tensor) 

        self.lewm = None
        lewm_name = getattr(config, "lewm_weight_name", "lewm_epoch_1")
        
        if lewm_name:
            lewm_dir = getattr(config, "lewm_dir", "/home/cyc/workspace/myvla/le-wm")
            os.environ["STABLEWM_HOME"] = lewm_dir
            if lewm_dir not in sys.path:
                sys.path.insert(0, lewm_dir)
                
            logging.info(f"🚀 Loading LeWM Physics Engine [{lewm_name}] from {lewm_dir}")
            try:
                self.lewm = swm.policy.AutoCostModel(lewm_name)
                self.lewm = self.lewm.eval()
                for param in self.lewm.parameters():
                    param.requires_grad = False
                
                if hasattr(self.lewm, "encoder") and hasattr(self.lewm.encoder, "config"):
                    self.lewm.encoder.config.torchscript = False
                    self.lewm.encoder.config.return_dict = True
            except Exception as e:
                logging.error(f"❌ Failed to load LeWM: {e}")

        elif not self.training:
            logging.info("✈️ Inference Mode: LEWM is bypassed for light-weight execution.")

    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, 'lewm') and self.lewm is not None:
            self.lewm.eval()
        return self
            
    def get_lewm_info_dict(self, observation, device):
        images = observation.images
        resize_transform = vision_transforms.Resize((224, 224), antialias=True)
        normalize_transform = vision_transforms.Normalize(**spt.data.dataset_stats.ImageNet)
        target_dtype = next(self.lewm.parameters()).dtype if self.lewm else torch.float32
        
        info_dict = {}
        
        lewm_module = getattr(self.lewm, "model", self.lewm)
        expected_keys = getattr(lewm_module, "camera_keys", ["pixels_global", "pixels_wrist"])
        
        pool = {}
        
        if "base_0_rgb" in images:
            pool["pixels_global"] = images["base_0_rgb"]
        elif "image_0_rgb" in images:
            pool["pixels_global"] = images["image_0_rgb"]
            
        if "left_wrist_0_rgb" in images:
            pool["pixels_wrist_left"] = images["left_wrist_0_rgb"]
            pool["pixels_wrist"] = images["left_wrist_0_rgb"] 
            
        if "right_wrist_0_rgb" in images:
            pool["pixels_wrist_right"] = images["right_wrist_0_rgb"]
        
        if "wrist_0_rgb" in images:
            pool["pixels_wrist"] = images["wrist_0_rgb"]

        for lewm_key in expected_keys:
            if lewm_key not in pool:
                raise KeyError(f"❌ LeWM 模型急需相机 [{lewm_key}]，但 OpenPI 提供的数据流中未能找到对应的匹配源！")
                
            img_tensor = pool[lewm_key]
            img = (resize_transform(img_tensor) + 1.0) / 2.0
            img = normalize_transform(img)
            info_dict[lewm_key] = img.unsqueeze(1).unsqueeze(1).to(device=device, dtype=target_dtype)
            
        return info_dict

    def _bridge_action_openpi_to_lewm(self, actions_openpi):
        act_truncated = actions_openpi[..., :self.act_dim].to(dtype=torch.float32) 
        q_diff = self.openpi_action_q99 - self.openpi_action_q01 + 1e-6
        act_physical = (act_truncated + 1.0) / 2.0 * q_diff + self.openpi_action_q01
        act_lewm = (act_physical - self.lewm_action_mean) / (self.lewm_action_std + 1e-6)
        return act_lewm 

    def forward(self, observation, actions, noise=None, time=None):
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

        if noise is None: noise = self.sample_noise(actions.shape, actions.device)
        if time is None: time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]  
        x_t = time_expanded * noise + (1 - time_expanded) * actions  
        u_t = noise - actions  

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        
        target_dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        
        prefix_embs = prefix_embs.to(dtype=target_dtype)
        suffix_embs = suffix_embs.to(dtype=target_dtype)

        if adarms_cond is not None and adarms_cond.dtype != torch.float32:
            adarms_cond = adarms_cond.to(dtype=torch.float32)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(p_embs, s_embs, mask_4d, pos_ids, cond):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=mask_4d, position_ids=pos_ids, past_key_values=None,
                inputs_embeds=[p_embs, s_embs], use_cache=False, adarms_cond=[None, cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )
        suffix_out = suffix_out[:, -self.config.action_horizon :].to(dtype=torch.float32)

        v_t = self._apply_checkpoint(self.action_out_proj, suffix_out) 
        fm_loss = F.mse_loss(u_t, v_t, reduction="none").mean()
        
        metrics = {"fm_loss": fm_loss.item()}
        total_loss = fm_loss

        if self.lewm is not None:
            x0_hat = x_t - time_expanded * v_t  
            lewm_x0_hat = self._bridge_action_openpi_to_lewm(x0_hat) 
            lewm_x0_hat = torch.clamp(lewm_x0_hat, min=-5.0, max=5.0)
            
            with torch.no_grad():
                lewm_a_gt = self._bridge_action_openpi_to_lewm(actions) 
                info = self.get_lewm_info_dict(observation, actions.device)
                HS = getattr(self.lewm.predictor, "num_frames", 3)
                
                out_gt = self.lewm.rollout(info, lewm_a_gt.unsqueeze(1), history_size=HS)
                z_gt = out_gt["predicted_emb"][:, 0, 1:, :] 
            
            out_pred = self.lewm.rollout(info, lewm_x0_hat.unsqueeze(1), history_size=HS)
            z_pred = out_pred["predicted_emb"][:, 0, 1:, :]
            
            max_bptt_steps = getattr(self.config, "max_bptt_steps", 5)
            min_len = min(z_pred.shape[1], z_gt.shape[1], max_bptt_steps)
            
            z_pred_aligned = z_pred[:, :min_len, :].to(dtype=torch.float32)
            z_gt_aligned = z_gt[:, :min_len, :].detach().to(dtype=torch.float32)

            loss_traj = F.smooth_l1_loss(z_pred_aligned, z_gt_aligned).mean()
            
            if min_len > 1:
                z_pred_diff = z_pred_aligned[:, 1:, :] - z_pred_aligned[:, :-1, :]
                z_gt_diff = z_gt_aligned[:, 1:, :] - z_gt_aligned[:, :-1, :]
                loss_td = F.smooth_l1_loss(z_pred_diff, z_gt_diff).mean()
            else:
                loss_td = torch.tensor(0.0, device=z_pred.device)
            
            w_traj = getattr(self.config, "distill_traj_weight", 0.05)
            w_td = getattr(self.config, "distill_td_weight", 0.02)
            
            total_loss = total_loss + w_traj * loss_traj + w_td * loss_td
            
            metrics.update({
                "distill_traj_loss": loss_traj.item(),
                "distill_td_loss": loss_td.item(),
                "total_loss": total_loss.item()
            })

        return total_loss, metrics