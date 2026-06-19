"""
batch_visualize.py

Multi-GPU batch inference & visualization for VivaModel.
(Upgraded with Asynchronous DataLoader Prefetching for 100% GPU Utilization)
1. Randomly sample N episodes from the dataset.
2. Split work across available GPUs.
3. Fast Mini-Batch Inference via multi-threaded DataLoader.
4. Outputs composite video with curve drawn in RAW physical value space.
"""

import os
import argparse
import ast
import logging
import json
import numpy as np
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Subset
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import av
from omegaconf import OmegaConf
from typing import List, Dict, Optional
import random
import re

from viva_model import VivaModel
# 新增导入 viva_collate_fn 用于多线程组装 Batch
from viva_dataset import VivaDataset, compute_dataset_state_stats, viva_collate_fn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ────────────────── Model Loading (per GPU) ──────────────────

def load_model(checkpoint_dir: str, config, device: str = "cuda"):
    from safetensors.torch import load_file
    from transformers.modeling_utils import load_sharded_checkpoint

    logger.info(f"[GPU {device}] Loading model from {checkpoint_dir}")
    model = VivaModel(config)

    safetensor_path = os.path.join(checkpoint_dir, "model.safetensors")
    pytorch_bin_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
    sharded_index_path = os.path.join(checkpoint_dir, "pytorch_model.bin.index.json")

    if os.path.isfile(safetensor_path):
        state_dict = load_file(safetensor_path)
        model.load_state_dict(state_dict, strict=False)
    elif os.path.isfile(pytorch_bin_path):
        state_dict = torch.load(pytorch_bin_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
    elif os.path.isfile(sharded_index_path):
        load_sharded_checkpoint(model, checkpoint_dir)
    else:
        raise FileNotFoundError(f"No valid checkpoint found in {checkpoint_dir}")

    model = model.to(device)
    model.eval()
    return model


# ────────────────── T5 Embeddings Cache ──────────────────

def load_all_t5_embeddings(t5_embedding_dir: str) -> Dict[int, torch.Tensor]:
    emb_dict = {}
    if not t5_embedding_dir or not os.path.isdir(t5_embedding_dir):
        return emb_dict

    pt_files = [f for f in os.listdir(t5_embedding_dir) if f.endswith('.pt')]
    for f in pt_files:
        match = re.search(r'(?:fr3_task_?|task_?|obj_?)(\d+)', f)
        if match:
            tid = int(match.group(1))
            path = os.path.join(t5_embedding_dir, f)
            emb_dict[tid] = torch.load(path, map_location='cpu')
    logger.info(f"Loaded {len(emb_dict)} T5 embeddings from {t5_embedding_dir}")
    return emb_dict


# ────────────────── Dataset & Episode Table ──────────────────

def build_episode_table(dataset: VivaDataset) -> List[Dict]:
    table = []
    global_offset = 0
    for sub_ds_idx, sub_lengths in enumerate(dataset._subdataset_episode_lengths):
        for ep_idx, ep_len in enumerate(sub_lengths):
            table.append({
                "sub_ds_idx": sub_ds_idx,
                "episode_index": ep_idx,
                "episode_length": ep_len,
                "global_start": global_offset,
            })
            global_offset += ep_len
    return table


def load_video_frames(video_dir, episode_idx):
    path = os.path.join(video_dir, f"episode_{episode_idx:06d}.mp4")
    if not os.path.exists(path):
        logger.warning(f"Video not found: {path}")
        return None
    container = av.open(path)
    return [f.to_rgb().to_ndarray() for f in container.decode(video=0)]


# ────────────────── Value Transformations ──────────────────

def decode_norm_to_true_physical(norm_val: float, c_fail: float) -> float:
    """
    连续两次逆变换：将神经网络最终输出的 [0, 1] 解码回真实的物理时间代价
    1. Norm [0, 1] -> SymLog
    2. SymLog -> True Physical Steps
    """
    symlog_min = -float(np.log(c_fail + 1.0))
    symlog_max = 0.0
    
    # [0.0, 1.0] 的截断保护
    norm_val = max(0.0, min(1.0, norm_val))
    
    # 线性映射回 SymLog 域
    symlog_val = norm_val * (symlog_max - symlog_min) + symlog_min
    
    # 逆向 SymLog 膨胀，还原回绝对原生的物理 R_t (例如 -150.0 步)
    true_physical_val = np.sign(symlog_val) * (np.exp(np.abs(symlog_val)) - 1.0)
    return float(true_physical_val)


def encode_true_physical_to_norm(true_val: float, c_fail: float) -> float:
    """
    正向变换（用于在图表渲染时逆向推导，显示悬浮的 Norm 值）
    """
    symlog_min = -float(np.log(c_fail + 1.0))
    symlog_max = 0.0
    symlog_val = np.sign(true_val) * np.log(np.abs(true_val) + 1.0)
    symlog_val = max(symlog_min, min(symlog_max, symlog_val))
    norm_val = (symlog_val - symlog_min) / (symlog_max - symlog_min + 1e-8)
    return float(norm_val)


# ────────────────── DataLoader Accelerated Inference ──────────────────

@torch.no_grad()
def infer_episode(model, dataset, ep_info, t5_embeddings: Dict[int, torch.Tensor], device, num_inference_steps=1, infer_batch_size=16, c_fail_map=None, num_workers=4):
    """
    利用 DataLoader + num_workers 开启多线程预取，解决 CPU 解析图片瓶颈。
    并在获取预测值后实时在线逆向解码为物理步数曲线。
    """
    global_start = ep_info["global_start"]
    ep_len = ep_info["episode_length"]
    dtype = torch.bfloat16

    first_sample = dataset[global_start]
    task_id = int(first_sample.get("task_id", 0))
    
    t5_emb = t5_embeddings.get(task_id, None)
    if t5_emb is not None:
        t5_emb = t5_emb.to(device=device, dtype=dtype)
        if t5_emb.dim() == 2:
            t5_emb = t5_emb.unsqueeze(0)
    else:
        t5_emb = torch.zeros(1, 4, 4096, device=device, dtype=dtype)

    current_c_fail = c_fail_map.get(task_id, c_fail_map.get(-1, 1000.0)) if c_fail_map else 1000.0

    # 创建 Subset 提取当前 Episode 的所有帧
    ep_indices = list(range(global_start, global_start + ep_len))
    ep_subset = Subset(dataset, ep_indices)
    
    # 开启多线程预取流
    loader = DataLoader(
        ep_subset, 
        batch_size=infer_batch_size, 
        num_workers=num_workers,      
        pin_memory=True,              
        collate_fn=viva_collate_fn,
        shuffle=False
    )

    predictions = []

    for batch in loader:
        state_b = batch['state'].to(device, dtype=dtype, non_blocking=True)
        cam_high_b = batch['cam_high'].to(device, dtype=dtype, non_blocking=True)
        cam_left_b = batch['cam_left_wrist'].to(device, dtype=dtype, non_blocking=True)
        cam_right_b = batch['cam_right_wrist'].to(device, dtype=dtype, non_blocking=True)

        B = state_b.shape[0]
        t5_emb_b = t5_emb.expand(B, -1, -1)

        output = model.predict_value(
            state_b, cam_left_b, cam_right_b, cam_high_b,
            t5_emb_b,
            num_inference_steps=num_inference_steps,
        )
        
        # 获取原生的 [0.0, 1.0] 特征值
        raw_preds = output["value"].float().cpu().numpy()
        
        # 🌟 核心修改 1：在此处立刻应用逆变换，将曲线完全拉伸、映射回到最真实的原始物理区间
        batch_preds = [decode_norm_to_true_physical(float(p), current_c_fail) for p in raw_preds]
        predictions.extend(batch_preds)

    return np.array(predictions, dtype=np.float32), current_c_fail


# ────────────────── Video Rendering ──────────────────

def render_video(frames, predictions, output_path, c_fail, fps=30, title=""):
    T = min(len(frames), len(predictions))
    frames = frames[:T]
    predictions = predictions[:T]
    if T == 0:
        logger.warning(f"No frames to render for {output_path}")
        return
    h_img, w_img = frames[0].shape[:2]

    fig_h = (h_img + h_img // 2) / 100
    fig_w = w_img / 100
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100)
    fig.subplots_adjust(right=0.82)

    gs = fig.add_gridspec(2, 1, hspace=0.25, height_ratios=[2, 1])

    ax_video = fig.add_subplot(gs[0, 0])
    ax_video.axis("off")
    img_handle = ax_video.imshow(frames[0])
    if title:
        ax_video.set_title(title, fontsize=10)

    # 🌟 核心修改 2：自适应重塑 Y 轴坐标系，完全退化到真实的原始负数物理区间
    ax_plot = fig.add_subplot(gs[1, 0])
    ax_plot.set_xlim(0, T)
    ax_plot.set_ylim(-c_fail * 1.05, c_fail * 0.05)
    ax_plot.set_xlabel("Timestep", fontsize=8)
    ax_plot.set_ylabel("Remaining Steps (Raw Value)", fontsize=8)
    
    # 🌟 在真实的物理网格上均匀划分 5 条辅助刻度线
    physical_ticks = np.linspace(0.0, -c_fail, 5)
    for tick in physical_ticks:
        ax_plot.axhline(tick, color="black", linewidth=0.4, linestyle="--", alpha=0.3)

    xs = np.arange(T)
    actual_preds = predictions  # 这里面目前是绝对真实的负数步数曲线

    ax_plot.plot(xs, actual_preds, color="lightgray", alpha=0.4, linewidth=0.8)
    line_cur, = ax_plot.plot([], [], color="green", linewidth=1.5)
    vline = ax_plot.axvline(0, linestyle="--", color="gray", linewidth=0.8, alpha=0.6)

    # 动态双域信息屏
    text_info = ax_plot.text(0.02, 0.85, "", transform=ax_plot.transAxes, 
                             fontsize=9, color="darkgreen", 
                             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))

    W, H = fig.canvas.get_width_height()
    
    abs_output_path = os.path.abspath(output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(abs_output_path, fourcc, fps, (W, H))

    if not writer.isOpened():
        fourcc_fallback = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(abs_output_path, fourcc_fallback, fps, (W, H))

    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {abs_output_path}")

    for t in range(T):
        img_handle.set_data(frames[t])
        line_cur.set_data(xs[: t + 1], actual_preds[: t + 1])
        vline.set_xdata([t, t])
        
        # 实时根据物理曲线的值，正向推算出高斯 Norm 值，进行双域同步监控
        true_val = actual_preds[t]
        norm_val = encode_true_physical_to_norm(true_val, c_fail)
        text_info.set_text(f"True Steps: {true_val:.1f} | Norm: {norm_val:.3f}")
        
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        writer.write(cv2.cvtColor(buf[..., :3], cv2.COLOR_RGBA2BGR))

    writer.release()
    plt.close(fig)
    logger.info(f"Video saved to {abs_output_path}")


# ────────────────── Worker Process ──────────────────

def worker(rank, world_size, args, config, episode_table, all_t5_embeddings, state_stats, c_fail_map):
    torch.cuda.set_device(rank)
    device = 'cuda'

    model = load_model(args.checkpoint, config, device)

    dataset = VivaDataset(
        data_paths=args.data_path,
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        state_stats=state_stats,
        future_offset=config.dataset.get('future_offset', 50),
        skip_video_decoding=False  
    )

    my_episodes = [ep for i, ep in enumerate(episode_table) if i % world_size == rank]
    if not my_episodes:
        logger.info(f"[GPU {rank}] No episodes.")
        return

    for ep_info in my_episodes:
        ep_idx = ep_info["episode_index"]
        output_path = os.path.join(args.output_dir, f"episode_{ep_idx:06d}.mp4")
        if os.path.exists(output_path) and not args.force:
            logger.info(f"[GPU {rank}] Skip {output_path}")
            continue

        logger.info(f"[GPU {rank}] Starting Episode {ep_idx} (len={ep_info['episode_length']})")
        predictions, current_c_fail = infer_episode(
            model, dataset, ep_info, all_t5_embeddings, device, 
            num_inference_steps=args.num_inference_steps,
            infer_batch_size=args.infer_batch_size,
            c_fail_map=c_fail_map,
            num_workers=args.num_workers
        )

        chunk_idx = ep_idx // 1000
        base_video_dir = os.path.join(args.data_path[0], f"videos/chunk-{chunk_idx:03d}")
        possible_cam_dirs = ["observation.images.cam_high", "observation.images.main", "image", ""]
        video_dir = None
        for cam_dir in possible_cam_dirs:
            test = os.path.join(base_video_dir, cam_dir, f"episode_{ep_idx:06d}.mp4")
            if os.path.exists(test):
                video_dir = os.path.join(base_video_dir, cam_dir)
                break
        if video_dir is None:
            logger.error(f"[GPU {rank}] Video not found for ep {ep_idx} in {base_video_dir}")
            continue

        frames = load_video_frames(video_dir, ep_idx)
        if not frames:
            continue

        render_video(frames, predictions, output_path, c_fail=current_c_fail, fps=args.fps, title=f"Ep{ep_idx}")

    logger.info(f"[GPU {rank}] Done.")


# ────────────────── Main ──────────────────

def main():
    parser = argparse.ArgumentParser(description="Batch multi-GPU visualization with random sampling")
    parser.add_argument("--data_path", type=str, nargs='+', required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--t5_embedding_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--num_gpus", type=int, default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num_inference_steps", type=int, default=1)
    parser.add_argument("--infer_batch_size", type=int, default=16, help="GPU Batch Size")
    parser.add_argument("--num_workers", type=int, default=4, help="CPU DataLoader workers for prefetching")
    parser.add_argument("--state_txt", type=str, default=None)
    parser.add_argument("--c_fail", type=str, default="1000.0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action='store_true')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = OmegaConf.load(args.config)

    # 解析 c_fail
    c_fail_map = {}
    c_fail_default = 1000.0
    try:
        if os.path.isfile(args.c_fail) and args.c_fail.endswith('.json'):
            with open(args.c_fail, 'r') as f:
                c_data = json.load(f)
        else:
            c_data = json.loads(args.c_fail)
            
        if isinstance(c_data, dict):
            c_fail_map = {int(k): float(v) for k, v in c_data.items()}
        elif isinstance(c_data, list):
            c_fail_map = {i: float(v) for i, v in enumerate(c_data)}
        else:
            c_fail_default = float(c_data)
    except (json.JSONDecodeError, ValueError):
        c_fail_default = float(args.c_fail)
        
    c_fail_map[-1] = c_fail_default

    state_stats = None
    if args.state_txt and os.path.exists(args.state_txt):
        with open(args.state_txt, 'r') as f:
            if args.state_txt.endswith('.json'):
                state_stats = json.load(f)
            else:
                state_stats = {}
                for line in f:
                    line = line.strip()
                    if line.startswith("state_min"):
                        state_stats['state_min'] = ast.literal_eval(line.split('=')[1])
                    elif line.startswith("state_max"):
                        state_stats['state_max'] = ast.literal_eval(line.split('=')[1])

    dataset = VivaDataset(
        data_paths=args.data_path,
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        state_stats=state_stats,
        skip_video_decoding=True,
        future_offset=config.dataset.get('future_offset', 50),
    )

    episode_table = build_episode_table(dataset)
    total_episodes = len(episode_table)
    logger.info(f"Total episodes in dataset: {total_episodes}")

    random.seed(args.seed)
    n = min(args.num_samples, total_episodes)
    sampled_episodes = random.sample(episode_table, n)
    logger.info(f"Sampled {n} episodes (seed={args.seed})")

    num_gpus = args.num_gpus if args.num_gpus else torch.cuda.device_count()
    if num_gpus > len(sampled_episodes):
        num_gpus = len(sampled_episodes)
    
    logger.info(f"Running with {num_gpus} GPUs.")
    logger.info(f"Speedup Config: Batch Size = {args.infer_batch_size}, DataLoader Workers = {args.num_workers}")

    all_t5_embeddings = {}
    if args.t5_embedding_dir:
        all_t5_embeddings = load_all_t5_embeddings(args.t5_embedding_dir)

    mp.spawn(
        worker,
        args=(num_gpus, args, config, sampled_episodes, all_t5_embeddings, state_stats, c_fail_map),
        nprocs=num_gpus,
        join=True
    )

    logger.info("All done!")


if __name__ == "__main__":
    main()