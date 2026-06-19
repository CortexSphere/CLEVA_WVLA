"""JEPA Implementation"""
import math
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

class JEPA(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
        value_head=None,
        camera_keys=None,
        value_num_bins=255,     
        value_min=-8.8,
        value_max=0.0
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()
        self.value_head = value_head
        self.camera_keys = camera_keys or ["pixels_global", "pixels_wrist"]
         
        # 注册 Bin 的中心值缓存，供后续期望计算使用
        self.value_num_bins = value_num_bins
        bin_values = torch.linspace(value_min, value_max, value_num_bins)
        self.register_buffer('value_bin_centers', bin_values)

    def encode(self, info):
        base_cam = self.camera_keys[0]
        b, t = info[base_cam].shape[:2]
        
        pixels_list = []
        for cam_key in self.camera_keys:
            p = info[cam_key].float()
            p = rearrange(p, "b t ... -> (b t) ...")
            pixels_list.append(p)
            
        pixels_combined = torch.cat(pixels_list, dim=0)
        output = self.encoder(pixels_combined, interpolate_pos_encoding=True)
        cls_tokens = output.last_hidden_state[:, 0]
        
        cls_list = torch.split(cls_tokens, b * t, dim=0)
        fused_features = torch.cat(cls_list, dim=-1)
        
        emb = self.projector(fused_features)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def estimate_value(self, emb, prompt_emb):
        """计算序列价值预测的 Logits"""
        if self.value_head is None:
            raise ValueError("Value head is not initialized.")
        return self.value_head(emb, prompt_emb)

    def predict(self, emb, act_emb):
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        
        mu, log_var = torch.chunk(preds, 2, dim=-1)
        log_var = torch.clamp(log_var, min=-5.0, max=2.0)
        return mu, log_var

    def rollout(self, info, action_sequence, prompt_emb=None, history_size: int = 3, num_samples: int = 8, risk_penalty: float = 0.5):
        base_cam = self.camera_keys[0]
        assert base_cam in info, f"{base_cam} not in info_dict"
        
        H = info[base_cam].size(2)
        B, S, T = action_sequence.shape[:3] 
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        M = num_samples
        emb = emb.unsqueeze(2).expand(B, S, M, -1, -1)
        emb = rearrange(emb, "b s m t d -> (b s m) t d").clone()
        
        act = rearrange(act_0.unsqueeze(2).expand(B, S, M, -1, -1), "b s m t d -> (b s m) t d")
        act_future = rearrange(act_future.unsqueeze(2).expand(B, S, M, -1, -1), "b s m t d -> (b s m) t d")

        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  
            act_trunc = act_emb[:, -HS:]  
            
            pred_mu, pred_logvar = self.predict(emb_trunc, act_trunc)
            pred_mu = pred_mu[:, -1:]
            pred_logvar = pred_logvar[:, -1:]
            
            std = torch.exp(0.5 * pred_logvar)
            noise = torch.randn_like(std) if M > 1 else 0.0
            pred_emb = pred_mu + std * noise
            
            emb = torch.cat([emb, pred_emb], dim=1)  
            next_act = act_future[:, t : t + 1, :]  
            act = torch.cat([act, next_act], dim=1)  

        act_emb = self.action_encoder(act)  
        emb_trunc = emb[:, -HS:]  
        act_trunc = act_emb[:, -HS:]  
        pred_mu, pred_logvar = self.predict(emb_trunc, act_trunc)
        std = torch.exp(0.5 * pred_logvar[:, -1:])
        noise = torch.randn_like(std) if M > 1 else 0.0
        pred_emb = pred_mu[:, -1:] + std * noise
        emb = torch.cat([emb, pred_emb], dim=1)

        emb_full = rearrange(emb, "(b s m) t d -> b s m t d", b=B, s=S, m=M)
        info["predicted_emb"] = emb_full.mean(dim=2) 

        if prompt_emb is not None and self.value_head is not None:
            future_emb = rearrange(emb_full[:, :, :, H:], "b s m t d -> (b s m) t d")
            
            # 无论传入的是 (B, D) 还是 (B, T, D)，统一提取为全局语义向量
            if prompt_emb.dim() == 3:
                prompt_emb = prompt_emb[:, 0, :] 
                
            # 此时 prompt_emb 确定为 (B, D)，安全地扩展到所有蒙特卡洛分支
            prompt_flat = prompt_emb.unsqueeze(1).unsqueeze(2).expand(B, S, M, -1)
            prompt_flat = rearrange(prompt_flat, "b s m d -> (b s m) d")
                
            # 1. 获取分类 Logits (B*S*M, T, num_bins)
            logits_flat = self.estimate_value(future_emb, prompt_flat)
            logits = rearrange(logits_flat, "(b s m) t c -> b s m t c", b=B, s=S, m=M)
            
            # 2. 计算 SymLog 空间下的期望期望价值 (Expectation in SymLog space)
            probs = F.softmax(logits, dim=-1)
            v_symlog = (probs * self.value_bin_centers).sum(dim=-1) # (B, S, M, T_future)
            
            # 🌟 3. 逆向 SymLog：将网络预测映射回原始的真实物理空间 (-6000 ~ 0)
            v_physical = torch.sign(v_symlog) * (torch.exp(torch.abs(v_symlog)) - 1.0)
            
            # 4. 在物理空间上计算悲观价值
            if M > 1:
                q_mean = v_physical.mean(dim=2)  # (B, S, T_future)
                q_std = v_physical.std(dim=2)
                info["q_values"] = q_mean - risk_penalty * q_std
                info["q_std"] = q_std
            else:
                info["q_values"] = v_physical.squeeze(2)

        return info

    def criterion(self, info_dict: dict):
        pred_emb = info_dict["predicted_emb"]  
        goal_emb = info_dict["goal_emb"]  
        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  
        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        if "prompt_emb" in info_dict and self.value_head is not None:
            info_dict = self.rollout(info_dict, action_candidates, 
                                     prompt_emb=info_dict["prompt_emb"], 
                                     num_samples=8)
            # 因为我们在 rollout 中已经逆向还原为负的物理距离，这里返回 -Q 即为正距离代价
            final_q_values = info_dict["q_values"][:, :, -1] 
            return -final_q_values 

        assert "goal" in info_dict, "Missing goal or prompt_emb in info_dict"
        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        
        for k in list(info_dict.keys()):
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = info_dict.pop(k)

        goal.pop("action", None)
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates, num_samples=1)
        cost = self.criterion(info_dict)
        return cost