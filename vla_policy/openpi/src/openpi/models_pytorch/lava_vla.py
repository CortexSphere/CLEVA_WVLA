import math
import logging
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F

import openpi.models.gemma as _gemma
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.models_pytorch.lewm_pi0_pytorch import LeWMPI0Pytorch

logger = logging.getLogger("openpi")
import contextlib
import time


@contextlib.contextmanager
def cuda_timer(name, log_func=logger.info, enable=True):
    """精确度量 GPU 异步操作耗时，生产环境请设置 enable=False"""
    if not enable:
        yield
        return
    torch.cuda.synchronize()
    start = time.perf_counter()
    yield
    torch.cuda.synchronize()
    end = time.perf_counter()
    log_func(f"⏱️ [Profiler] {name} 耗时: {(end - start) * 1000:.2f} ms")


class PMAPooling(nn.Module):
    """
    Pooling by Multihead Attention (PMA) - 高频 SDPA 极致优化版
    全面采用 F.scaled_dot_product_attention 激活 Flash Attention，消除原生 MHA 瓶颈。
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

        out = self.norm1(q_in + attn_out)  
        out = out + self.mlp(out)          
        out = self.norm2(out)              
        return out.squeeze(1)              


class FiLMBlock(nn.Module):
    """单层级联 FiLM 调制块 (带有 Latent Dropout 增强泛化)"""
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
        return h * (1.0 + gamma) + beta


class CascadedFiLMValueHead(nn.Module):
    """多级级联 FiLM 价值网络"""
    def __init__(self, z_dim=192, text_dim=2048, hidden_dim=512, num_bins=255, num_blocks=2):
        super().__init__()
        self.num_bins = num_bins
        
        self.proj_z = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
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

    def forward(self, z, text_feat):
        x = self.proj_z(z) 
        for block in self.blocks:
            x = block(x, text_feat)
        return self.out_proj(x)


class LaVaVLA(LeWMPI0Pytorch):
    def __init__(self, config):
        super().__init__(config)

        # ============================================================
        # 🚀 精准编译：只编译最耗时的单步去噪函数
        # ============================================================
        if config.pytorch_compile_mode is not None:
            # 撤销父类对整个 sample_actions 的粗犷编译
            if hasattr(self.sample_actions, "__wrapped__"):
                self.sample_actions = self.sample_actions.__wrapped__
            # 编译单步去噪，享受算子融合，不触及控制流
            self.denoise_step = torch.compile(
                self.denoise_step, mode=config.pytorch_compile_mode
            )
            logger.info("Compiled denoise_step with mode: %s", config.pytorch_compile_mode)

        target_dtype = getattr(torch, config.dtype) if isinstance(config.dtype, str) else config.dtype
        paligemma_config = _gemma.get_config(config.paligemma_variant)

        self.c_fail_max = getattr(config, "c_fail_max", 6000)
        self.value_num_bins = getattr(config, "value_num_bins", 255)

        self.value_min = -math.log(self.c_fail_max + 1.0) - 0.1
        self.value_max = 0.0

        text_dim = paligemma_config.width
        self.text_pma_pooler = PMAPooling(embed_dim=text_dim).to(dtype=target_dtype)

        self.value_head_1 = CascadedFiLMValueHead(
            z_dim=192, text_dim=text_dim, hidden_dim=512, num_bins=self.value_num_bins, num_blocks=2
        ).to(dtype=target_dtype)

        self.value_head_2 = CascadedFiLMValueHead(
            z_dim=192, text_dim=text_dim, hidden_dim=512, num_bins=self.value_num_bins, num_blocks=2
        ).to(dtype=target_dtype)

        bin_values = torch.linspace(self.value_min, self.value_max, self.value_num_bins, dtype=target_dtype)
        self.register_buffer('value_bin_centers', bin_values)

    def _extract_text_feat_pma(self, prefix_embs, lang_tokens, lang_masks):
        num_lang_tokens = lang_tokens.shape[1]
        text_embs = prefix_embs[:, -num_lang_tokens:].detach() 
        return self.text_pma_pooler(text_embs, lang_masks)     

    def _evaluate_trajectory_value(self, observation, actions, prefix_embs, lang_tokens, lang_masks, is_mpc=False):
        text_feat = self._extract_text_feat_pma(prefix_embs, lang_tokens, lang_masks)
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
        
        step_logits_1 = self.value_head_1(z_traj_aligned, text_feat_ext_aligned)
        step_logits_2 = self.value_head_2(z_traj_aligned, text_feat_ext_aligned)
        
        if not is_mpc:
            return step_logits_1[:, 0, :, :], step_logits_2[:, 0, :, :], z_traj[:, 0, :, :]
        else:
            probs_1 = F.softmax(step_logits_1, dim=-1) 
            probs_2 = F.softmax(step_logits_2, dim=-1) 
            
            scores_1 = (probs_1 * self.value_bin_centers).sum(dim=-1)
            scores_2 = (probs_2 * self.value_bin_centers).sum(dim=-1)
            
            safe_step_scores = torch.min(scores_1, scores_2)
            return safe_step_scores, z_traj

    def forward(self, observation, actions, noise=None, time=None):
        """流匹配 + 价值网络联合训练 Forward"""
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
            lewm_x0_hat = torch.clamp(lewm_x0_hat, min=-5.0, max=5.0)
            
            info = self.get_lewm_info_dict(observation, actions.device)
            HS = getattr(self.lewm.predictor, "num_frames", 3)
            out_pred = self.lewm.rollout(info, lewm_x0_hat.unsqueeze(1), history_size=HS)
            z_pred = out_pred["predicted_emb"][:, 0, 1:, :]  

            max_bptt_steps = getattr(self.config, "max_bptt_steps", 5)
            max_val_len = observation.value.shape[1] if hasattr(observation, "value") and observation.value is not None else float('inf')
            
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
            
            w_traj = getattr(self.config, "distill_traj_weight", 0.05)
            w_td = getattr(self.config, "distill_td_weight", 0.02)
            
            total_loss = total_loss + w_traj * loss_traj + w_td * loss_td
            
            metrics.update({
                "distill_traj_loss": loss_traj.item(),
                "distill_td_loss": loss_td.item()
            })

            if hasattr(observation, "value") and observation.value is not None:
                v_true_traj = observation.value.to(actions.device).to(torch.float32)[:, :min_len]
                
                gt_value_symlog = torch.sign(v_true_traj) * torch.log(torch.abs(v_true_traj) + 1.0)
                gt_value_symlog = torch.clamp(gt_value_symlog, self.value_min, self.value_max)
                
                ratio = (gt_value_symlog - self.value_min) / (self.value_max - self.value_min)
                float_idx = ratio * (self.value_num_bins - 1)
                
                float_idx = torch.clamp(float_idx, 0.0, self.value_num_bins - 1.00001)
                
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
                
                lambda_discount = getattr(self.config, "value_lambda_discount", 0.9)
                time_weights = (lambda_discount ** torch.arange(min_len, device=actions.device))
                time_weights = time_weights.view(1, -1)
                
                value_loss = ((loss_val_1 + loss_val_2) * 0.5 * time_weights).mean()
                
                w_val = getattr(self.config, "value_loss_weight", 0.1)
                total_loss = total_loss + w_val * value_loss
                metrics["value_loss"] = value_loss.item()
            else:
                total_loss = total_loss + (pred_logits_1 * 0).sum() + (pred_logits_2 * 0).sum()

        return total_loss, metrics

    def _expand_kv_cache(self, past_key_values, N, use_zero_copy=True):
        """
        根据 N 自动选择最快的 KV Cache 扩展策略。
        N ≤ 4 时直接复制，N ≥ 8 时使用零拷贝视图。
        """
        if past_key_values is None:
            return None
        if N == 1:
            return past_key_values

        expanded_kv = []
        if not use_zero_copy or N <= 4:  # 小批次直接复制更快
            for layer_kv in past_key_values:
                expanded_layer_kv = tuple(
                    t.repeat_interleave(N, dim=0) if t is not None else None
                    for t in layer_kv
                )
                expanded_kv.append(expanded_layer_kv)
        else:
            # 零拷贝：expand + reshape，节省显存和部分 IO
            for layer_kv in past_key_values:
                expanded_layer_kv = tuple(
                    (t.unsqueeze(1).expand(-1, N, *t.shape[1:])
                      .reshape(t.shape[0] * N, *t.shape[1:]))
                    if t is not None else None
                    for t in layer_kv
                )
                expanded_kv.append(expanded_layer_kv)
        return tuple(expanded_kv)

    def denoise_step(self, state, prefix_pad_masks, past_key_values, x_t, timestep):
        """
        单步去噪函数，被 torch.compile 编译以获得算子融合。
        去除了原版中强制 _attn_implementation="eager" 的语句，
        后端由 sample_actions 动态设置。
        """
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            state, x_t, timestep
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)

        # 🌟 精度对齐
        target_dtype = self.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.q_proj.weight.dtype
        suffix_embs = suffix_embs.to(dtype=target_dtype)
        full_att_2d_masks_4d = full_att_2d_masks_4d.to(dtype=target_dtype)

        if adarms_cond is not None and adarms_cond.dtype != torch.float32:
            adarms_cond = adarms_cond.to(dtype=torch.float32)

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon:]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)

    @torch.no_grad()
    def sample_actions(
        self, device, observation, noise=None, num_steps=10, num_candidates=16, **kwargs
    ) -> Tensor:
        """
        推理入口，支持 MPC 多候选人采样。
        N=num_candidates 由外部传入，无 LeWM 时强制 N=1。
        """
        bsize = observation.state.shape[0]
        N = num_candidates if self.lewm is not None else 1

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

        with cuda_timer("1. Prefix Embedding"):  # 生产环境建议关闭
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )

            target_dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            prefix_embs = prefix_embs.to(dtype=target_dtype)

            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks).to(dtype=target_dtype)

            self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "sdpa"
            self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "sdpa"

            _, past_key_values = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=(torch.cumsum(prefix_pad_masks, dim=1) - 1),
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

        with cuda_timer(f"2. KV Cache Expansion (N={N})"):
            if N > 1:
                state_ext = state.repeat_interleave(N, dim=0)
                prefix_mask_ext = prefix_pad_masks.repeat_interleave(N, dim=0)
                kv_ext = self._expand_kv_cache(past_key_values, N)
                x_t = self.sample_noise(
                    (bsize * N, self.config.action_horizon, self.config.action_dim), device
                )
            else:
                state_ext, prefix_mask_ext, kv_ext = state, prefix_pad_masks, past_key_values
                x_t = (
                    noise
                    if noise is not None
                    else self.sample_noise(
                        (bsize, self.config.action_horizon, self.config.action_dim), device
                    )
                )

        # ============================================================
        # 🚀 核心：固定次数 for 循环，零隐式同步，安全被外层编译
        # ============================================================
        dt = -1.0 / num_steps
        # 预先生成所有时间步，避免 while 循环中的 tensor 比较
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        # 当前状态就是 noise (t=1.0)
        with cuda_timer(f"3. Denoising Loop (steps={num_steps}, BS={bsize * N})"):
            for t in timesteps[:-1]:  # 去除最后一个 t=0 的步骤，因为最后一步不用再推演
                v_t = self.denoise_step(state_ext, prefix_mask_ext, kv_ext, x_t,
                                        t.expand(bsize * N))
                x_t = x_t + dt * v_t

        # MPC 价值评估（若存在世界模型且 N>1）
        if self.lewm is not None and N > 1:
            with cuda_timer("4. MPC Value Evaluation"):
                actions_reshaped = x_t.view(bsize, N, self.config.action_horizon, self.config.action_dim)
                max_bptt_steps = getattr(self.config, "max_bptt_steps", self.config.action_horizon)
                eval_horizon = min(self.config.action_horizon, max_bptt_steps)
                actions_for_eval = actions_reshaped[:, :, :eval_horizon, :]

                step_scores_symlog, _ = self._evaluate_trajectory_value(
                    observation, actions_for_eval, prefix_embs, lang_tokens, lang_masks, is_mpc=True
                )

                step_scores_true_physical = torch.sign(step_scores_symlog) * (
                    torch.exp(torch.abs(step_scores_symlog)) - 1.0
                )
                H = step_scores_true_physical.size(2)
                STEP_REWARD = -1.0

                R_chunk = float(H * STEP_REWARD)
                v_terminal = step_scores_true_physical[:, :, -1]
                q_bellman = R_chunk + v_terminal

                v_min = step_scores_true_physical.min(dim=2)[0]
                w_safe = getattr(self.config, "mpc_w_safe", 0.1)
                scores = q_bellman + w_safe * v_min

                best_idx = scores.argmax(dim=1)
                best_actions = actions_reshaped[torch.arange(bsize), best_idx]
                
            # 🌟 新增：返回结构化的 Dict，暴露全量数据
            return {
                "action": best_actions,                               # [B, H, D]
                "action_candidates": actions_reshaped,                # [B, N, H, D] 所有的候选轨迹
                "trajectory_values": q_bellman,                          # [B, N] 每条轨迹的价值评分
                "best_candidate_idx": best_idx                        # [B] 最优轨迹的索引
            }

        # 无 MPC 时直接返回去噪结果
        actions = x_t.view(bsize, N, -1, self.config.action_dim)[:, 0]
        # 🌟 保持数据格式统一
        return {
            "action": actions,
            "action_candidates": x_t.view(bsize, N, -1, self.config.action_dim),
            "trajectory_values": torch.zeros((bsize, N), device=device),
            "best_candidate_idx": torch.zeros((bsize,), dtype=torch.long, device=device)
        }