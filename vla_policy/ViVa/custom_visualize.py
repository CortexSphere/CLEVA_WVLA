"""
custom_visualize.py

Standalone Single-GPU Batched Inference & Visualization for Custom Dataset Formats.
Dataset Structure:
  episode_1/
    ├── video/
    │   ├── rgb1.mp4 (High Cam)
    │   └── rgb2.mp4 (Wrist Cam)
    └── data/
        ├── frame_000000/low_dim_data.json
        ├── frame_000001/low_dim_data.json
"""

import os
import argparse
import ast
import logging
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import av
from omegaconf import OmegaConf
from tqdm import tqdm

from viva_model import VivaModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ────────────────── Image Processing Utility ──────────────────

def process_image(img_array: np.ndarray, target_h: int, target_w: int) -> torch.Tensor:
    """Replicates LeRobot's image preprocessing: resize, pad, normalize to [0,1]."""
    # [H, W, C] -> [C, H, W], [0, 255] -> [0, 1]
    image = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
    
    c, h, w = image.shape
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    # Resize
    image = F.interpolate(image.unsqueeze(0), size=(new_h, new_w), mode='bilinear', align_corners=False).squeeze(0)
    
    # Pad to target
    pad_h, pad_w = target_h - new_h, target_w - new_w
    image = F.pad(image, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), value=0)
    
    return image

# ────────────────── Custom Dataset ──────────────────

class CustomEpisodeDataset(Dataset):
    def __init__(self, episode_dir: str, state_stats: dict, target_h: int, target_w: int):
        self.episode_dir = episode_dir
        self.target_h = target_h
        self.target_w = target_w
        
        self.state_min = torch.tensor(state_stats['state_min'], dtype=torch.float32)
        self.state_max = torch.tensor(state_stats['state_max'], dtype=torch.float32)

        # 1. 扫描数据帧目录
        self.data_dir = os.path.join(episode_dir, "data")
        frame_dirs = [d for d in os.listdir(self.data_dir) if d.startswith("frame_")]
        self.frame_dirs = sorted(frame_dirs) # 保证按 frame_000000 顺序
        self.ep_len = len(self.frame_dirs)
        
        # 2. 一次性将视频加载进内存 (极速推理的关键)
        logger.info(f"Loading MP4 frames into memory for fast batching...")
        rgb1_path = os.path.join(episode_dir, "video", "rgb1.mp4")
        rgb2_path = os.path.join(episode_dir, "video", "rgb2.mp4")
        
        self.rgb1_frames = self._load_video(rgb1_path)
        self.rgb2_frames = self._load_video(rgb2_path)
        
        # 安全校验：取最小值防止越界
        self.ep_len = min(self.ep_len, len(self.rgb1_frames), len(self.rgb2_frames))
        logger.info(f"Dataset ready! Total valid frames: {self.ep_len}")

    def _load_video(self, path):
        if not os.path.exists(path):
            logger.warning(f"Video missing: {path}. Will use black frames.")
            return []
        container = av.open(path)
        frames = [f.to_rgb().to_ndarray() for f in container.decode(video=0)]
        return frames

    def __len__(self):
        return self.ep_len

    def __getitem__(self, idx):
        # 1. 读 JSON 状态
        json_path = os.path.join(self.data_dir, self.frame_dirs[idx], "low_dim_data.json")
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # 提取 robot_joints
        st = torch.tensor(data.get("robot_joints", [0.0]*7), dtype=torch.float32)
        
        # 强制对齐到 14 维
        full_state = torch.zeros(14, dtype=torch.float32)
        dim = min(len(st), 14)
        full_state[:dim] = st[:dim]
        
        # Min-Max 归一化到 [-1, 1]
        state = torch.clamp(full_state, self.state_min, self.state_max)
        state = (state - self.state_min) / (self.state_max - self.state_min + 1e-8)
        state = state * 2 - 1

        # 2. 处理图像 (假设 rgb1=cam_high, rgb2=cam_right_wrist)
        if len(self.rgb2_frames) > idx:
            cam_high = process_image(self.rgb2_frames[idx], self.target_h, self.target_w)
        else:
            cam_high = torch.zeros(3, self.target_h, self.target_w)
            
        if len(self.rgb1_frames) > idx:
            cam_right = process_image(self.rgb1_frames[idx], self.target_h, self.target_w)
        else:
            cam_right = torch.zeros(3, self.target_h, self.target_w)
            
        # 你的数据集可能没有左手相机，默认全 0
        cam_left = torch.zeros(3, self.target_h, self.target_w)

        return {
            "state": state,
            "cam_high": cam_high,
            "cam_left_wrist": cam_left,
            "cam_right_wrist": cam_right,
            "original_frame": self.rgb1_frames[idx] # 用于最后画图
        }


# ────────────────── Model Loading ──────────────────

def load_model(checkpoint_dir: str, config, device: str = "cuda"):
    from safetensors.torch import load_file
    from transformers.modeling_utils import load_sharded_checkpoint

    logger.info(f"Loading model from {checkpoint_dir}")
    model = VivaModel(config)
    safetensor_path = os.path.join(checkpoint_dir, "model.safetensors")
    pytorch_bin_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
    sharded_index_path = os.path.join(checkpoint_dir, "pytorch_model.bin.index.json")

    if os.path.isfile(safetensor_path):
        model.load_state_dict(load_file(safetensor_path), strict=False)
    elif os.path.isfile(pytorch_bin_path):
        model.load_state_dict(torch.load(pytorch_bin_path, map_location="cpu"), strict=False)
    elif os.path.isfile(sharded_index_path):
        load_sharded_checkpoint(model, checkpoint_dir)
    else:
        raise FileNotFoundError(f"No valid checkpoint found in {checkpoint_dir}")

    model = model.to(device)
    model.eval()
    return model


# ────────────────── Video Rendering ──────────────────

def render_video(frames, predictions, output_path, fps=30, title=""):
    T = min(len(frames), len(predictions))
    frames = frames[:T]
    predictions = predictions[:T]
    
    h_img, w_img = frames[0].shape[:2]
    fig_h, fig_w = (h_img + h_img // 2) / 100, w_img / 100
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100)
    fig.subplots_adjust(right=0.82)
    gs = fig.add_gridspec(2, 1, hspace=0.25, height_ratios=[2, 1])

    ax_video = fig.add_subplot(gs[0, 0])
    ax_video.axis("off")
    img_handle = ax_video.imshow(frames[0])
    if title: ax_video.set_title(title, fontsize=10)

    ax_plot = fig.add_subplot(gs[1, 0])
    ax_plot.set_xlim(0, T)
    ax_plot.set_ylim(-1.05, 0.05)
    ax_plot.set_xlabel("Timestep", fontsize=8)
    ax_plot.set_ylabel("Value", fontsize=8)
    ax_plot.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.3)
    ax_plot.axhline(-1, color="black", linewidth=0.5, linestyle="--", alpha=0.3)

    xs = np.arange(T)
    ax_plot.plot(xs, predictions, color="lightgray", alpha=0.4, linewidth=0.8)
    line_cur, = ax_plot.plot([], [], color="green", linewidth=1.5)
    vline = ax_plot.axvline(0, linestyle="--", color="gray", linewidth=0.8, alpha=0.6)

    abs_output_path = os.path.abspath(output_path)
    writer = cv2.VideoWriter(abs_output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_img, h_img + h_img // 2))
    if not writer.isOpened():
        writer = cv2.VideoWriter(abs_output_path, cv2.VideoWriter_fourcc(*"XVID"), fps, (w_img, h_img + h_img // 2))

    logger.info("Rendering video...")
    for t in tqdm(range(T)):
        img_handle.set_data(frames[t])
        line_cur.set_data(xs[: t + 1], predictions[: t + 1])
        vline.set_xdata([t, t])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        writer.write(cv2.cvtColor(buf[..., :3], cv2.COLOR_RGBA2BGR))

    writer.release()
    plt.close(fig)
    logger.info(f"✅ Video saved to {abs_output_path}")


# ────────────────── Main ──────────────────

def main():
    parser = argparse.ArgumentParser(description="Standalone Inference for Custom Episode")
    parser.add_argument("--episode_dir", type=str, required=True, help="Path to your custom episode_1 folder")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--t5_embedding", type=str, required=True, help="Path to the SPECIFIC .pt file for this task")
    parser.add_argument("--output", type=str, default="./result/custom_ep.mp4")
    parser.add_argument("--state_txt", type=str, required=True, help="Path to state_stats.json")
    parser.add_argument("--infer_batch_size", type=int, default=16, help="Parallel processing batch size")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    device = "cuda"
    dtype = torch.bfloat16
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Load State Stats
    with open(args.state_txt, 'r') as f:
        state_stats = json.load(f)

    # Load Config & Dataset
    config = OmegaConf.load(args.config)
    dataset = CustomEpisodeDataset(
        episode_dir=args.episode_dir,
        state_stats=state_stats,
        target_h=config.common.video_height,
        target_w=config.common.video_width
    )

    # DataLoader (Batching)
    dataloader = DataLoader(dataset, batch_size=args.infer_batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Load Model & T5
    model = load_model(args.checkpoint, config, device)
    
    logger.info(f"Loading T5 from {args.t5_embedding}")
    t5_emb = torch.load(args.t5_embedding, map_location='cpu').to(device, dtype=dtype)
    if t5_emb.dim() == 2: 
        t5_emb = t5_emb.unsqueeze(0) # [1, 4, 4096]

    # Batched Inference
    logger.info("🚀 Starting Mini-Batch Parallel Inference...")
    predictions = []
    original_frames = []

    for batch in tqdm(dataloader, desc="Inferring"):
        state_b = batch['state'].to(device, dtype=dtype)
        cam_high_b = batch['cam_high'].to(device, dtype=dtype)
        cam_left_b = batch['cam_left_wrist'].to(device, dtype=dtype)
        cam_right_b = batch['cam_right_wrist'].to(device, dtype=dtype)
        
        # 保存原图用于渲染
        for f in batch['original_frame']:
            original_frames.append(f.numpy())
            
        bs = state_b.shape[0]
        t5_emb_b = t5_emb.expand(bs, -1, -1)

        output = model.predict_value(state_b, cam_left_b, cam_right_b, cam_high_b, t5_emb_b)
        
        # [0, 1] 映射到 [-1, 0]
        batch_preds = output["value"].float().cpu().numpy() - 1.0
        predictions.extend(batch_preds)

    # Render
    render_video(original_frames, predictions, args.output, fps=args.fps)

if __name__ == "__main__":
    main()