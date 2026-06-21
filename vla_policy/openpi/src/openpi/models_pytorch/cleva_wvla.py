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

logger = logging.getLogger("openpi")

class CLEVA_WVLA(PI0Pytorch):
    """
    OpenPI 与 LeWM 物理引擎的完美桥接。
    利用流匹配生成候选动作，并调用 LeWM 的 get_cost (内置蒙特卡洛+悲观价值推演) 进行终极决策。
    """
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
            logging.info(f"💾 [Normalization] Loaded LeWM action stats (Dim: {self.act_dim})")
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
            logging.info(f"📊 [Normalization] Successfully loaded OpenPI stats.")
        except Exception as e:
            logging.error(f"❌ Failed to load OpenPI norm stats: {e}")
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
        else:
            logging.info("✈️ Inference Mode: LEWM is bypassed for light-weight execution.")
            
    def load_state_dict(self, state_dict, strict=True, assign=False):
        """
        重写 load_state_dict，安全过滤权重。
        拦截并剥离 checkpoint 中关于 lewm 的权重，防止覆盖当前实例化的独立物理引擎。
        """
        # 1. 过滤掉所有以 'lewm.' 开头的 key
        filtered_dict = {k: v for k, v in state_dict.items() if not k.startswith("lewm.")}
        
        # 2. 顺便过滤掉代码一种特有的双价值头等无用权重（避免满屏 warning，虽然 strict=False 也能兼容）
        keys_to_ignore = ["value_head_1", "value_head_2", "text_pma_pooler", "value_bin_centers", "adv_token_ids"]
        for ignore_key in keys_to_ignore:
            filtered_dict = {k: v for k, v in filtered_dict.items() if not k.startswith(ignore_key)}

        logger.info(f"🛡️ [Weight Loading] Successfully filtered out lewm & train-only heads from checkpoint.")
        
        # 3. 将干净的权重字典交还给底层加载逻辑
        return super().load_state_dict(filtered_dict, strict=strict, assign=assign)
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
        if "base_0_rgb" in images: pool["pixels_global"] = images["base_0_rgb"]
        elif "image_0_rgb" in images: pool["pixels_global"] = images["image_0_rgb"]
            
        if "left_wrist_0_rgb" in images: pool["pixels_wrist_left"] = pool["pixels_wrist"] = images["left_wrist_0_rgb"]
        if "right_wrist_0_rgb" in images: pool["pixels_wrist_right"] = images["right_wrist_0_rgb"]
        if "wrist_0_rgb" in images: pool["pixels_wrist"] = images["wrist_0_rgb"]

        for lewm_key in expected_keys:
            if lewm_key not in pool:
                raise KeyError(f"❌ LeWM 模型急需相机 [{lewm_key}]，但未找到！")
                
            img_tensor = pool[lewm_key]
            img = (resize_transform(img_tensor) + 1.0) / 2.0
            img = normalize_transform(img)
            info_dict[lewm_key] = img.unsqueeze(1).unsqueeze(1).to(device=device, dtype=target_dtype)
            
        # 🌟 核心修改 1：提取 T5 语言指令特征，装填进 info_dict，作为激活 get_cost 价值网络的钥匙
        if hasattr(observation, "prompt_emb") and observation.prompt_emb is not None:
            info_dict["prompt_emb"] = observation.prompt_emb.to(device=device, dtype=target_dtype)
            
        return info_dict

    def _bridge_action_openpi_to_lewm(self, actions_openpi):
        act_truncated = actions_openpi[..., :self.act_dim].to(dtype=torch.float32) 
        q_diff = self.openpi_action_q99 - self.openpi_action_q01 + 1e-6
        act_physical = (act_truncated + 1.0) / 2.0 * q_diff + self.openpi_action_q01
        act_lewm = (act_physical - self.lewm_action_mean) / (self.lewm_action_std + 1e-6)
        return act_lewm 

    def _expand_kv_cache(self, past_key_values, N):
        """展平 KV Cache 用于 MPC 批量推演"""
        if past_key_values is None: return None
        expanded_kv = []
        for layer_kv in past_key_values:
            expanded_layer_kv = tuple(t.repeat_interleave(N, dim=0) if t is not None else None for t in layer_kv)
            expanded_kv.append(expanded_layer_kv)
        return tuple(expanded_kv)

    def forward(self, observation, actions, noise=None, time=None):
        """流匹配训练及 LeWM 轨迹蒸馏"""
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
                lewm_model = getattr(self.lewm, "model", self.lewm)
                HS = getattr(lewm_model.predictor, "num_frames", 3)
                
                # 训练时仅做 M=1 的确定性推演进行蒸馏
                out_gt = lewm_model.rollout(info, lewm_a_gt.unsqueeze(1), history_size=HS, num_samples=1)
                z_gt = out_gt["predicted_emb"][:, 0, 1:, :] 
            
            out_pred = lewm_model.rollout(info, lewm_x0_hat.unsqueeze(1), history_size=HS, num_samples=1)
            z_pred = out_pred["predicted_emb"][:, 0, 1:, :]
            
            max_bptt_steps = getattr(self.config, "max_bptt_steps", 25)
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
            
            w_traj = getattr(self.config, "distill_traj_weight", 1.0)
            w_td = getattr(self.config, "distill_td_weight", 0.5)
            total_loss = total_loss + w_traj * loss_traj + w_td * loss_td
            
            metrics.update({"distill_traj_loss": loss_traj.item(), "distill_td_loss": loss_td.item(), "total_loss": total_loss.item()})

        return total_loss, metrics

    @torch.no_grad()
    def sample_actions(self, device, observation_cond, observation_uncond=None, noise=None, num_steps=10, num_candidates=16, cfg_weight=1.5) -> Tensor:
        """
        集成 Batched CFG 流匹配生成，并一键调用 LeWM 的 get_cost。
        """
        bsize = observation_cond.state.shape[0] 
        N = num_candidates if self.lewm is not None else 1
        
        images_c, img_masks_c, lang_tokens_c, lang_masks_c, state_c = self._preprocess_observation(observation_cond, train=False)
        prefix_embs_c, prefix_pad_masks_c, prefix_att_masks_c = self.embed_prefix(images_c, img_masks_c, lang_tokens_c, lang_masks_c)
        prefix_att_2d_masks_4d_c = self._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks_c, prefix_att_masks_c))
        
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, kv_c = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d_c, position_ids=(torch.cumsum(prefix_pad_masks_c, dim=1) - 1),
            past_key_values=None, inputs_embeds=[prefix_embs_c, None], use_cache=True,
        )
        
        if N > 1:
            state_c_ext = state_c.repeat_interleave(N, dim=0)             
            prefix_mask_c_ext = prefix_pad_masks_c.repeat_interleave(N, dim=0) 
            kv_c_ext = self._expand_kv_cache(kv_c, N)
        else:
            state_c_ext, prefix_mask_c_ext, kv_c_ext = state_c, prefix_pad_masks_c, kv_c

        kv_u_ext = None
        if observation_uncond is not None and cfg_weight != 1.0:
            images_u, img_masks_u, lang_tokens_u, lang_masks_u, state_u = self._preprocess_observation(observation_uncond, train=False)
            prefix_embs_u, prefix_pad_masks_u, prefix_att_masks_u = self.embed_prefix(images_u, img_masks_u, lang_tokens_u, lang_masks_u)
            prefix_att_2d_masks_4d_u = self._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks_u, prefix_att_masks_u))
            
            _, kv_u = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d_u, position_ids=(torch.cumsum(prefix_pad_masks_u, dim=1) - 1),
                past_key_values=None, inputs_embeds=[prefix_embs_u, None], use_cache=True,
            )
            
            if N > 1:
                state_u_ext = state_u.repeat_interleave(N, dim=0)             
                prefix_mask_u_ext = prefix_pad_masks_u.repeat_interleave(N, dim=0) 
                kv_u_ext = self._expand_kv_cache(kv_u, N)
            else:
                state_u_ext, prefix_mask_u_ext, kv_u_ext = state_u, prefix_pad_masks_u, kv_u

        if noise is None:
            x_t = self.sample_noise((bsize * N, self.config.action_horizon, self.config.action_dim), device)
        else:
            x_t = noise 

        use_cfg = kv_u_ext is not None
        if use_cfg:
            L_c = prefix_mask_c_ext.shape[1]
            L_u = prefix_mask_u_ext.shape[1]
            if L_c != L_u:
                max_L = max(L_c, L_u)
                prefix_mask_c_ext = F.pad(prefix_mask_c_ext, (0, max_L - L_c), value=0)
                prefix_mask_u_ext = F.pad(prefix_mask_u_ext, (0, max_L - L_u), value=0)
                def pad_kv(kv, diff):
                    if diff == 0: return kv
                    return tuple((F.pad(k, (0, 0, 0, diff), value=0.0), F.pad(v, (0, 0, 0, diff), value=0.0)) for k, v in kv)
                kv_c_ext = pad_kv(kv_c_ext, max_L - L_c)
                kv_u_ext = pad_kv(kv_u_ext, max_L - L_u)

            state_combined = torch.cat([state_c_ext, state_u_ext], dim=0)
            prefix_mask_combined = torch.cat([prefix_mask_c_ext, prefix_mask_u_ext], dim=0)
            kv_combined = tuple((torch.cat([k_c, k_u], dim=0), torch.cat([v_c, v_u], dim=0)) for (k_c, v_c), (k_u, v_u) in zip(kv_c_ext, kv_u_ext))
            x_t_combined = torch.cat([x_t, x_t], dim=0)
        else:
            state_combined = state_c_ext
            prefix_mask_combined = prefix_mask_c_ext
            kv_combined = kv_c_ext
            x_t_combined = x_t
            
        dt = torch.tensor(-1.0 / num_steps, device=device)
        time = torch.tensor(1.0, device=device)
        
        while time >= -dt / 2:
            expanded_time = time.expand(bsize * N)
            if use_cfg:
                expanded_time_combined = torch.cat([expanded_time, expanded_time], dim=0)
                v_combined = self.denoise_step(state_combined, prefix_mask_combined, kv_combined, x_t_combined, expanded_time_combined)
                v_cond, v_uncond = v_combined.chunk(2, dim=0)
                v_t = v_uncond + cfg_weight * (v_cond - v_uncond)
                x_t = x_t + dt * v_t
                x_t_combined = torch.cat([x_t, x_t], dim=0)
            else:
                v_t = self.denoise_step(state_combined, prefix_mask_combined, kv_combined, x_t, expanded_time)
                x_t = x_t + dt * v_t
            time += dt

        # ==========================================================
        # 🌟 核心修改 3：调用 LeWM 黑盒 API (get_cost) 完成决策
        # ==========================================================
        if self.lewm is not None and N > 1:
            actions_reshaped = x_t.view(bsize, N, self.config.action_horizon, self.config.action_dim)
            eval_horizon = min(self.config.action_horizon, getattr(self.config, "max_bptt_steps", self.config.action_horizon))
            actions_for_eval = actions_reshaped[:, :, :eval_horizon, :]
            
            # 桥接候选动作到 LeWM 空间 (B, N, T, 7)
            lewm_actions = self._bridge_action_openpi_to_lewm(actions_for_eval)
            
            # 提取包含 prompt_emb 的上下文
            info = self.get_lewm_info_dict(observation_cond, device)
            lewm_model = getattr(self.lewm, "model", self.lewm)
            
            # 🚀 API 一键调用：获取 Cost (-Q_values)
            # 内部会自动探测 prompt_emb，触发 rollout 的 M=8 蒙特卡洛推演与悲观评分
            costs = lewm_model.get_cost(info, lewm_actions)  # Shape: (B, N)
            
            # 选择 Cost 最低的候选者（即 Q 收益最高的）
            best_idx = costs.argmin(dim=1)
            best_actions = actions_reshaped[torch.arange(bsize), best_idx]
            
            # 返回结构化字典供外层分析
            return {
                "action": best_actions,
                "action_candidates": actions_reshaped,
                "trajectory_values": -costs,  # 负负得正，还原为真实 Q 值
                "best_candidate_idx": best_idx
            }

        # 降级：无 LeWM 时默认选第一个动作
        actions = x_t.view(bsize, N, -1, self.config.action_dim)[:, 0]
        return {
            "action": actions,
            "action_candidates": x_t.view(bsize, N, -1, self.config.action_dim),
            "trajectory_values": torch.zeros((bsize, N), device=device),
            "best_candidate_idx": torch.zeros((bsize,), dtype=torch.long, device=device)
        }