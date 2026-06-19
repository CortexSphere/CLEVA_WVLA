import dataclasses
import numpy as np
import torch
import einops

from openpi import transforms
from openpi.models import model as _model

class VAECodecSingleton:
    _autoencoders = None
    _bounds = None

    @classmethod
    def load(cls, ckpt_path: str, bounds_path: str):
        if cls._autoencoders is None:
            from HandLatent.model import CrossEmbodimentTrainer, TrainingConfig
            
            config = TrainingConfig()
            config.device = torch.device("cpu") 
            
            trainer = CrossEmbodimentTrainer(["wuji_left", "wuji_right"], config)
            payload = torch.load(ckpt_path, map_location="cpu")
            trainer.load_autoencoders_from_payload(payload)
            
            for hand in ["wuji_left", "wuji_right"]:
                trainer.autoencoders[hand].eval()
                
            cls._autoencoders = trainer.autoencoders
            cls._bounds = torch.load(bounds_path, map_location="cpu")
        return cls._autoencoders, cls._bounds

def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image

@dataclasses.dataclass(frozen=True)
class MarvinWujiInputs(transforms.DataTransformFn):
    model_type: _model.ModelType
    vae_ckpt_path: str
    vae_bounds_path: str

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["image"])
        left_wrist = _parse_image(data["left_wrist_image"])
        right_wrist = _parse_image(data["right_wrist_image"])
        
        if left_wrist.shape[0:2] == (480, 640):
            left_wrist = left_wrist[:, 80:560, :]
        if right_wrist.shape[0:2] == (480, 640):
            right_wrist = right_wrist[:, 80:560, :]

        inputs = {
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist,
                "right_wrist_0_rgb": right_wrist,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        autoencoders, bounds = VAECodecSingleton.load(self.vae_ckpt_path, self.vae_bounds_path)

        def encode_54_to_32(raw_array):
            is_batch = raw_array.ndim == 2
            if not is_batch:
                raw_array = raw_array[np.newaxis, :]
                
            # 严格按照物理硬件顺序 [左臂, 右臂, 左手, 右手] 提取数据
            left_arm = raw_array[:, 0:7]
            right_arm = raw_array[:, 7:14]
            left_hand = torch.as_tensor(raw_array[:, 14:34], dtype=torch.float32)
            right_hand = torch.as_tensor(raw_array[:, 34:54], dtype=torch.float32)
            
            # 左手归一化与编码 (9维)
            d_min_l, d_max_l = bounds["wuji_left"]["min"], bounds["wuji_left"]["max"]
            lh_norm = (left_hand - d_min_l) / (d_max_l - d_min_l) * 2.0 - 1.0
            with torch.no_grad():
                _, lh_latent, _ = autoencoders["wuji_left"].encode(lh_norm)
            
            # 右手归一化与编码 (9维)
            d_min_r, d_max_r = bounds["wuji_right"]["min"], bounds["wuji_right"]["max"]
            rh_norm = (right_hand - d_min_r) / (d_max_r - d_min_r) * 2.0 - 1.0
            with torch.no_grad():
                _, rh_latent, _ = autoencoders["wuji_right"].encode(rh_norm)
                
            # 组装 32 维潜空间 (保持 [左臂, 左手潜, 右臂, 右手潜] 结构)
            # 这样 config.py 中的 Delta 掩码 (0:7, 16:23) 依然完美生效！
            encoded = np.concatenate([left_arm, lh_latent.numpy(), right_arm, rh_latent.numpy()], axis=1)
            return encoded[0] if not is_batch else encoded

        if "state" in data:
            inputs["state"] = encode_54_to_32(data["state"])
        if "actions" in data:
            inputs["actions"] = encode_54_to_32(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs

@dataclasses.dataclass(frozen=True)
class MarvinWujiOutputs(transforms.DataTransformFn):
    vae_ckpt_path: str
    vae_bounds_path: str

    def __call__(self, data: dict) -> dict:
        if "actions" not in data:
            return data
            
        autoencoders, bounds = VAECodecSingleton.load(self.vae_ckpt_path, self.vae_bounds_path)
        
        def decode_32_to_54(latent_array):
            is_batch = latent_array.ndim == 2
            if not is_batch:
                latent_array = latent_array[np.newaxis, :]
                
            # 拆解 32 维潜空间 [左臂, 左手潜, 右臂, 右手潜]
            left_arm = latent_array[:, 0:7]
            lh_latent = torch.as_tensor(latent_array[:, 7:16], dtype=torch.float32)
            right_arm = latent_array[:, 16:23]
            rh_latent = torch.as_tensor(latent_array[:, 23:32], dtype=torch.float32)
            
            # 左手解码 (20维)
            with torch.no_grad():
                lh_norm = autoencoders["wuji_left"].hand_decoder(lh_latent)
            d_min_l, d_max_l = bounds["wuji_left"]["min"], bounds["wuji_left"]["max"]
            left_hand = (lh_norm + 1.0) / 2.0 * (d_max_l - d_min_l) + d_min_l
            
            # 右手解码 (20维)
            with torch.no_grad():
                rh_norm = autoencoders["wuji_right"].hand_decoder(rh_latent)
            d_min_r, d_max_r = bounds["wuji_right"]["min"], bounds["wuji_right"]["max"]
            right_hand = (rh_norm + 1.0) / 2.0 * (d_max_r - d_min_r) + d_min_r
            
            # 解码后，严格组装回物理硬件顺序 [左臂, 右臂, 左手, 右手]
            decoded = np.concatenate([left_arm, right_arm, left_hand.numpy(), right_hand.numpy()], axis=1)
            return decoded[0] if not is_batch else decoded
            
        decoded_actions = decode_32_to_54(data["actions"])
        return {"actions": decoded_actions}