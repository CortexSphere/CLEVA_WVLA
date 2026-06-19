import torch
from torch import Tensor
import logging
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

# 🌟 核心：导入我们写好的基类
from openpi.models_pytorch.lewm_pi0_pytorch import LeWMPI0Pytorch

logger = logging.getLogger("openpi")

class LeWMPI06Pytorch(LeWMPI0Pytorch):
    """
    轻量级 RECAP + 物理流蒸馏模型 (Simple Version)。
    继承自 LeWMPI0Pytorch，复用所有初始化、维度探测与前向蒸馏逻辑。
    特化：推理阶段使用 Classifier-Free Guidance (CFG) 放大 Advantage 的条件速度场。
    """
    
    # __init__, train, get_lewm_info_dict, _bridge_action_openpi_to_lewm, forward 
    # 全部自动继承基类，无需重写！

    @torch.no_grad()
    def sample_actions(self, device, observation_cond, observation_uncond=None, noise=None, num_steps=10, cfg_weight=1.5) -> Tensor:
        """
        引入 Classifier-Free Guidance (CFG) 的推理采样。
        若外部提供了 observation_uncond (无 Advantage 指示的 Prompt)，则激活 CFG 放大机制。
        """
        bsize = observation_cond.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        # ==========================================
        # 1. 提取有条件特征 (Conditional)
        # ==========================================
        img_c, mask_c, lang_tok_c, lang_mask_c, state_c = self._preprocess_observation(observation_cond, train=False)
        p_embs_c, p_pad_c, p_att_c = self.embed_prefix(img_c, mask_c, lang_tok_c, lang_mask_c)
        
        p_att_2d_c = make_att_2d_masks(p_pad_c, p_att_c)
        p_pos_c = torch.cumsum(p_pad_c, dim=1) - 1
        p_att_4d_c = self._prepare_attention_masks_4d(p_att_2d_c)

        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, kv_c = self.paligemma_with_expert.forward(
            attention_mask=p_att_4d_c, position_ids=p_pos_c, past_key_values=None,
            inputs_embeds=[p_embs_c, None], use_cache=True,
        )

        # ==========================================
        # 2. 提取无条件特征 (Unconditional) - 若启用 CFG
        # ==========================================
        kv_u = None
        if observation_uncond is not None and cfg_weight != 1.0:
            img_u, mask_u, lang_tok_u, lang_mask_u, state_u = self._preprocess_observation(observation_uncond, train=False)
            p_embs_u, p_pad_u, p_att_u = self.embed_prefix(img_u, mask_u, lang_tok_u, lang_mask_u)
            
            p_att_2d_u = make_att_2d_masks(p_pad_u, p_att_u)
            p_pos_u = torch.cumsum(p_pad_u, dim=1) - 1
            p_att_4d_u = self._prepare_attention_masks_4d(p_att_2d_u)

            _, kv_u = self.paligemma_with_expert.forward(
                attention_mask=p_att_4d_u, position_ids=p_pos_u, past_key_values=None,
                inputs_embeds=[p_embs_u, None], use_cache=True,
            )
        else:
            p_pad_u = None
            state_u = None

        # ==========================================
        # 3. 欧拉法 ODE 求解与 CFG 插值
        # ==========================================
        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            
            v_cond = self.denoise_step(state_c, p_pad_c, kv_c, x_t, expanded_time)
            
            if kv_u is not None:
                v_uncond = self.denoise_step(state_u, p_pad_u, kv_u, x_t, expanded_time)
                v_t = v_uncond + cfg_weight * (v_cond - v_uncond)
            else:
                v_t = v_cond

            x_t = x_t + dt * v_t
            time += dt
            
        return x_t