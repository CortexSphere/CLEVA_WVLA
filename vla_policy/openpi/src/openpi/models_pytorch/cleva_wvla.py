import os
import sys
import logging
import json
import math
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F

import stable_worldmodel as swm
import stable_pretraining as spt
from torchvision.transforms import v2 as vision_transforms

import openpi.models.gemma as _gemma
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.models.tokenizer import PaligemmaTokenizer

# 🌟 核心：直接继承 LeWMPI0Pytorch，保留其原有的环境挂载和内部桥接方法
from openpi.models_pytorch.lewm_pi0_pytorch import LeWMPI0Pytorch

logger = logging.getLogger("openpi")


class PMAPooling(nn.Module):
    """
    Pooling by Multihead Attention (PMA)
    """
    def __init__(self, embed_dim=2048, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.norm1 = nn.LayerNorm(embed_dim)
        
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, padding_mask):
        B, S, D = x.shape

        q_in = self.query.expand(B, -1, -1) 
        
        q = self.q_proj(q_in).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2) 
        k = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)    
        v = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)    

        attn_mask = padding_mask.bool().unsqueeze(1).unsqueeze(2) 

        backends = [
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
            torch.nn.attention.SDPBackend.MATH
        ]
        with torch.nn.attention.sdpa_kernel(backends):
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, self.embed_dim)
        attn_out = self.out_proj(attn_out)

        out = self.norm1(q_in + attn_out)  
        out = out + self.mlp(out)          
        out = self.norm2(out)              
        return out.squeeze(1)             


class FiLMBlock(nn.Module):
    """单层级联 FiLM 调制块 (带有 Latent Dropout 增强泛化，及直连残差连接)"""
    def __init__(self, hidden_dim, text_dim, dropout_p=0.05):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout_p)
        
        self.film_gen = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 2)
        )
        nn.init.zeros_(self.film_gen[-1].weight)
        nn.init.zeros_(self.film_gen[-1].bias)

    def forward(self, x, text_feat):
        h = self.dropout(self.act(self.norm(self.fc(x))))
        gamma, beta = torch.chunk(self.film_gen(text_feat), 2, dim=-1)
        # 增加直连残差连接保证特征流通深度
        return x + h * (1.0 + gamma) + beta


class CascadedFiLMValueHead(nn.Module):
    """多级级联 FiLM 价值网络 (对齐代码二的更深网络结构)"""
    def __init__(self, z_dim=192, text_dim=2048, hidden_dim=1024, num_bins=255, num_blocks=3):
        super().__init__()
        self.num_bins = num_bins
        self.proj_z = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        self.blocks = nn.ModuleList([
            FiLMBlock(hidden_dim, text_dim) for _ in range(num_blocks)
        ])
        
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_bins)
        )
        
        self.text_bias_proj = nn.Linear(text_dim, num_bins)
        nn.init.zeros_(self.text_bias_proj.weight)
        nn.init.zeros_(self.text_bias_proj.bias)

    def forward(self, z, text_feat):
        x = self.proj_z(z) 
        for block in self.blocks:
            x = block(x, text_feat)
        return self.out_proj(x) + self.text_bias_proj(text_feat)


class CLEVA_WVLA(LeWMPI0Pytorch):
    """
    全功能整合大模型实现：
    1. SymLog 无标度动态蒸馏 (O2O-GVD)
    2. 多级级联 FiLM 价值头 + 语言直连偏置
    3. CFG 先验引导 + 双重悲观 MPC 价值后验判别
    """
    def __init__(self, config):
        # LeWMPI0Pytorch 会自动处理物理引擎挂载与 openpi/lewm 分布统计量加载
        super().__init__(config)
        
        target_dtype = getattr(torch, config.dtype) if isinstance(config.dtype, str) else config.dtype
        paligemma_config = _gemma.get_config(config.paligemma_variant)

        self.c_fail_max = getattr(config, "c_fail_max", 6000) 
        self.value_num_bins = getattr(config, "value_num_bins", 255)
        self.value_min = -math.log(self.c_fail_max + 1.0) - 0.1 
        self.value_max = 0.0
        
        logger.info(f"🌌 [SymLog Boundary] C_Fail_Max: {self.c_fail_max} -> Value Min: {self.value_min:.4f}")
        
        text_dim = paligemma_config.width
        self.text_pma_pooler = PMAPooling(embed_dim=text_dim).to(dtype=target_dtype)
        
        # 🧠 实例化双重价值网络
        self.value_head_1 = CascadedFiLMValueHead(z_dim=192, text_dim=text_dim, hidden_dim=512, num_bins=self.value_num_bins, num_blocks=2).to(dtype=target_dtype)
        self.value_head_2 = CascadedFiLMValueHead(z_dim=192, text_dim=text_dim, hidden_dim=512, num_bins=self.value_num_bins, num_blocks=2).to(dtype=target_dtype)

        bin_values = torch.linspace(self.value_min, self.value_max, self.value_num_bins, dtype=target_dtype)
        self.register_buffer('value_bin_centers', bin_values)
        self.register_buffer("adv_token_ids", torch.tensor([8322, 6222], dtype=torch.long))

    def _extract_text_feat_pma(self, prefix_embs, lang_tokens, lang_masks):
        num_lang_tokens = lang_tokens.shape[1]
        text_embs = prefix_embs[:, -num_lang_tokens:].detach() 
        return self.text_pma_pooler(text_embs, lang_masks)     

    def _evaluate_trajectory_value(self, observation, actions, prefix_embs, lang_tokens, lang_masks, is_mpc=False):
        mask_indices = torch.isin(lang_tokens, self.adv_token_ids)
        clean_lang_masks = lang_masks.clone()
        clean_lang_masks[mask_indices] = 0
        
        text_feat = self._extract_text_feat_pma(prefix_embs, lang_tokens, clean_lang_masks)

        # 后续物理引擎前瞻与双头评估
        actions_bridged = self._bridge_action_openpi_to_lewm(actions)
        
        with torch.no_grad():
            info = self.get_lewm_info_dict(observation, actions.device) 
            lewm_actions = actions_bridged if is_mpc else actions_bridged.unsqueeze(1)
            
            HS = getattr(self.lewm.predictor, "num_frames", 3)
            out_info = self.lewm.rollout(info, lewm_actions, history_size=HS)
            z_traj = out_info["predicted_emb"][:, :, 1:, :] 
            
        horizon_len = z_traj.size(2)
        N = z_traj.size(1)
        
        text_feat_ext = text_feat.unsqueeze(1).unsqueeze(2).expand(-1, N, horizon_len, -1)
        
        target_dtype = next(self.value_head_1.parameters()).dtype
        z_traj_aligned = z_traj.to(dtype=target_dtype)
        text_feat_ext_aligned = text_feat_ext.to(dtype=target_dtype)
        
        # ⚖️ 双头前向传播
        step_logits_1 = self.value_head_1(z_traj_aligned, text_feat_ext_aligned)
        step_logits_2 = self.value_head_2(z_traj_aligned, text_feat_ext_aligned)
        
        if not is_mpc:
            return step_logits_1[:, 0, :, :], step_logits_2[:, 0, :, :], z_traj[:, 0, :, :]
        else:
            probs_1 = F.softmax(step_logits_1, dim=-1) 
            probs_2 = F.softmax(step_logits_2, dim=-1) 
            
            scores_1 = (probs_1 * self.value_bin_centers).sum(dim=-1)
            scores_2 = (probs_2 * self.value_bin_centers).sum(dim=-1)
            
            # 对齐代码二的差分惩罚机制
            mean_scores = (scores_1 + scores_2) * 0.5
            score_diff = torch.abs(scores_1 - scores_2)

            # α~(0, 0.5)
            alpha = 0.4 
            safe_step_scores = mean_scores - alpha * score_diff
            return safe_step_scores, z_traj

    def _expand_kv_cache(self, past_key_values, N):
        """展平 KV Cache 用于 MPC 批量推演"""
        if past_key_values is None: return None
        expanded_kv = []
        for layer_kv in past_key_values:
            expanded_layer_kv = tuple(t.repeat_interleave(N, dim=0) if t is not None else None for t in layer_kv)
            expanded_kv.append(expanded_layer_kv)
        return tuple(expanded_kv)

    def forward(self, observation, actions, noise=None, time=None):
        """全量计算前向：流匹配 (FM) + 轨迹蒸馏 + 价值网络更新"""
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
            
            pred_logits_1, pred_logits_2, z_gt = self._evaluate_trajectory_value(
                observation, actions, prefix_embs, lang_tokens, lang_masks, is_mpc=False
            )
            
            lewm_x0_hat = self._bridge_action_openpi_to_lewm(x0_hat)  
            
            info = self.get_lewm_info_dict(observation, actions.device)
            HS = getattr(self.lewm.predictor, "num_frames", 3)
            out_pred = self.lewm.rollout(info, lewm_x0_hat.unsqueeze(1), history_size=HS)
            z_pred = out_pred["predicted_emb"][:, 0, 1:, :] 

            max_bptt_steps = getattr(self.config, "max_bptt_steps", 25)
            max_val_len = observation.value.shape[1] if hasattr(observation, "value") and observation.value is not None else z_pred.shape[1]
            min_len = min(z_pred.shape[1], z_gt.shape[1], max_bptt_steps, max_val_len)
            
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
            metrics.update({"distill_traj_loss": loss_traj.item(), "distill_td_loss": loss_td.item()})

            # 价值网络双热蒸馏与双头联合更新
            if hasattr(observation, "value") and observation.value is not None:
                v_true_traj = observation.value.to(actions.device).to(torch.float32)[:, :min_len]
                
                gt_value_symlog = torch.sign(v_true_traj) * torch.log(torch.abs(v_true_traj) + 1.0)
                gt_value_symlog = torch.clamp(gt_value_symlog, self.value_min, self.value_max)
                
                ratio = (gt_value_symlog - self.value_min) / (self.value_max - self.value_min)
                float_idx = torch.clamp(ratio * (self.value_num_bins - 1), 0.0, self.value_num_bins - 1.00001)
                
                floor_idx = float_idx.floor().to(torch.long)
                ceil_idx = float_idx.ceil().to(torch.long)
                ceil_weight = float_idx - floor_idx.to(torch.float32)
                floor_weight = 1.0 - ceil_weight
                
                soft_target = torch.zeros_like(pred_logits_1[:, :min_len, :])
                soft_target.scatter_(2, floor_idx.unsqueeze(-1), floor_weight.unsqueeze(-1).to(soft_target.dtype))
                soft_target.scatter_(2, ceil_idx.unsqueeze(-1), ceil_weight.unsqueeze(-1).to(soft_target.dtype))
                
                target_for_loss = soft_target.permute(0, 2, 1)
                
                loss_val_1 = F.cross_entropy(pred_logits_1[:, :min_len, :].permute(0, 2, 1), target_for_loss, reduction='none')
                loss_val_2 = F.cross_entropy(pred_logits_2[:, :min_len, :].permute(0, 2, 1), target_for_loss, reduction='none')
                
                lambda_discount = getattr(self.config, "value_lambda_discount", 0.98)
                time_weights = (lambda_discount ** torch.arange(min_len, device=actions.device)).view(1, -1)
                
                value_loss = ((loss_val_1 + loss_val_2) * 0.5 * time_weights).mean()
                
                w_val = getattr(self.config, "value_loss_weight", 0.1)
                total_loss = total_loss + w_val * value_loss
                metrics["value_loss"] = value_loss.item()
            else:
                total_loss = total_loss + (pred_logits_1 * 0).sum() + (pred_logits_2 * 0).sum()

        return total_loss, metrics

    @torch.no_grad()
    def sample_actions(self, device, observation_cond, observation_uncond=None, noise=None, num_steps=10, num_candidates=16, cfg_weight=1.5) -> Tensor:
        """
        终极推理函数：CFG 先验引导生成 + MPC 价值后验判别
        """
        bsize = observation_cond.state.shape[0] 
        N = num_candidates if self.lewm is not None else 1
        
        # ==========================================
        # 1. 提取有条件特征 (Conditional)
        # ==========================================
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

        # ==========================================
        # 2. 提取无条件特征 (Unconditional) - 激活 CFG
        # ==========================================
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

        # ==========================================
        # 3. 欧拉法 ODE 求解与 CFG 并发插值 (Batching CFG 优化)
        # ==========================================
        if noise is None:
            x_t = self.sample_noise((bsize * N, self.config.action_horizon, self.config.action_dim), device)
        else:
            x_t = noise 

        use_cfg = kv_u_ext is not None

        if use_cfg:
            # 🛠️ 对齐长度以融合进同一个 Batch
            L_c = prefix_mask_c_ext.shape[1]
            L_u = prefix_mask_u_ext.shape[1]
            if L_c != L_u:
                max_L = max(L_c, L_u)
                
                # 在最后一个维度(长度维度)补零
                prefix_mask_c_ext = F.pad(prefix_mask_c_ext, (0, max_L - L_c), value=0)
                prefix_mask_u_ext = F.pad(prefix_mask_u_ext, (0, max_L - L_u), value=0)
                
                def pad_kv(kv, diff):
                    if diff == 0: return kv
                    # kv的形状是 [B, num_heads, SeqLen, HeadDim]
                    # 对倒数第2个维度(SeqLen)进行pad: (0, 0, 0, diff)
                    return tuple(
                        (F.pad(k, (0, 0, 0, diff), value=0.0), 
                         F.pad(v, (0, 0, 0, diff), value=0.0))
                        for k, v in kv
                    )
                kv_c_ext = pad_kv(kv_c_ext, max_L - L_c)
                kv_u_ext = pad_kv(kv_u_ext, max_L - L_u)

            # 在第0个维度无缝拼接
            state_combined = torch.cat([state_c_ext, state_u_ext], dim=0)
            prefix_mask_combined = torch.cat([prefix_mask_c_ext, prefix_mask_u_ext], dim=0)
            kv_combined = tuple(
                (torch.cat([k_c, k_u], dim=0), torch.cat([v_c, v_u], dim=0))
                for (k_c, v_c), (k_u, v_u) in zip(kv_c_ext, kv_u_ext)
            )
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

        if self.lewm is not None and N > 1:
            actions_reshaped = x_t.view(bsize, N, self.config.action_horizon, self.config.action_dim)
            
            max_bptt_steps = getattr(self.config, "max_bptt_steps", self.config.action_horizon)
            eval_horizon = min(self.config.action_horizon, max_bptt_steps)
            actions_for_eval = actions_reshaped[:, :, :eval_horizon, :]
            
            step_scores_symlog, _ = self._evaluate_trajectory_value(
                observation_cond, actions_for_eval, prefix_embs_c, lang_tokens_c, lang_masks_c, is_mpc=True
            )
            
            step_scores_true_physical = torch.sign(step_scores_symlog) * (torch.exp(torch.abs(step_scores_symlog)) - 1.0)
            
            H = step_scores_true_physical.size(2)
            STEP_REWARD = -1.0
            R_chunk = H * STEP_REWARD                 
            v_terminal = step_scores_true_physical[:, :, -1]  
            q_bellman = R_chunk + v_terminal                  
            v_min = step_scores_true_physical.min(dim=2)[0]   
            
            w_safe = getattr(self.config, "mpc_w_safe", 1.0)
            scores = q_bellman + w_safe * v_min               
            
            best_idx = scores.argmax(dim=1)                   
            best_actions = actions_reshaped[torch.arange(bsize), best_idx]
            
            # 🌟 新增：返回结构化的 Dict，暴露全量数据
            return {
                "action": best_actions,                               # [B, H, D]
                "action_candidates": actions_reshaped,                # [B, N, H, D]
                "trajectory_values": q_bellman,                       # [B, N]
                "best_candidate_idx": best_idx                        # [B]
            }
            
        # 无 MPC 时的备用结构化返回
        actions = x_t.view(bsize, N, -1, self.config.action_dim)[:, 0]
        return {
            "action": actions,
            "action_candidates": x_t.view(bsize, N, -1, self.config.action_dim),
            "trajectory_values": torch.zeros((bsize, N), device=device),
            "best_candidate_idx": torch.zeros((bsize,), dtype=torch.long, device=device)
        }