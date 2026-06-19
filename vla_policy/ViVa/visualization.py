"""
visualization.py

Run frame-by-frame inference on a specified episode using VivaModel,
and generate a composite video with the original video on top and
a real-time value curve below.

New: --t5_embedding_dir enables automatic per-episode T5 embedding selection
     based on the episode's task_id (compatible with fr3_task_X.pt naming).
"""

import os
import argparse
import ast
import logging
import numpy as np
import torch
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import av
from omegaconf import OmegaConf

from viva_model import VivaModel
from viva_dataset import VivaDataset, compute_dataset_state_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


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
        logger.info(f"Loading safetensors: {safetensor_path}")
        state_dict = load_file(safetensor_path)
        model.load_state_dict(state_dict, strict=False)

    elif os.path.isfile(pytorch_bin_path):
        logger.info(f"Loading pytorch bin: {pytorch_bin_path}")
        state_dict = torch.load(pytorch_bin_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)

    elif os.path.isfile(sharded_index_path):
        logger.info("Loading sharded checkpoint")
        load_sharded_checkpoint(model, checkpoint_dir)

    else:
        raise FileNotFoundError(f"No valid checkpoint found in {checkpoint_dir}")

    model = model.to(device)
    model.eval()

    return model


# ────────────────── Data Loading ──────────────────

def build_episode_table(dataset: VivaDataset):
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


def load_state_txt(path: str):
    import json
    if path.endswith('.json'):
        with open(path, "r") as f:
            data = json.load(f)
        if "state_min" not in data or "state_max" not in data:
            raise ValueError(f"Invalid JSON format in {path}, missing keys.")
        return {
            "state_min": np.array(data["state_min"], dtype=np.float32),
            "state_max": np.array(data["state_max"], dtype=np.float32),
        }

    state_min = None
    state_max = None
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("state_min ="):
                val_str = line.split("=", 1)[1].strip()
                state_min = ast.literal_eval(val_str)
            elif line.startswith("state_max ="):
                val_str = line.split("=", 1)[1].strip()
                state_max = ast.literal_eval(val_str)
    if state_min is None or state_max is None:
        raise ValueError(f"Could not parse state_min/state_max from {path}")
    return {
        "state_min": np.array(state_min, dtype=np.float32),
        "state_max": np.array(state_max, dtype=np.float32),
    }


# ────────────────── Single-Episode Inference ──────────────────

@torch.no_grad()
def infer_episode(model, dataset, ep_info, t5_embedding, device, num_inference_steps=1):
    """
    t5_embedding: torch.Tensor of shape [4, 4096] or None.
    If None, a zero embedding is used.
    """
    global_start = ep_info["global_start"]
    ep_len = ep_info["episode_length"]
    dtype = torch.bfloat16

    predictions = []

    for i in range(ep_len):
        global_idx = global_start + i
        
        # 复用 Dataset 获取对齐后的 14维状态 和 多视角图像
        batch = dataset[global_idx]

        state_b = batch['state'].unsqueeze(0).to(device=device, dtype=dtype)
        cam_high_b = batch['cam_high'].unsqueeze(0).to(device=device, dtype=dtype)
        cam_left_b = batch['cam_left_wrist'].unsqueeze(0).to(device=device, dtype=dtype)
        cam_right_b = batch['cam_right_wrist'].unsqueeze(0).to(device=device, dtype=dtype)

        if t5_embedding is not None:
            t5_emb = t5_embedding.unsqueeze(0).to(device=device, dtype=dtype)
        else:
            t5_emb = torch.zeros(1, 4, 4096, device=device, dtype=dtype)

        output = model.predict_value(
            state_b, cam_left_b, cam_right_b, cam_high_b,
            t5_emb, num_inference_steps=num_inference_steps,
        )
        pred_value = output["value"][0].float().item()
        
        # 还原 [-1, 0] 真实范围（训练时 value 范围是 [-1,0]）
        pred_value = pred_value - 1.0 
        
        predictions.append(pred_value)

    return np.array(predictions, dtype=np.float32)


# ────────────────── Visualization Rendering ──────────────────

def render_video(frames, predictions, output_path, fps=30, title=""):
    T = min(len(frames), len(predictions))
    frames = frames[:T]
    predictions = predictions[:T]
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

    ax_plot = fig.add_subplot(gs[1, 0])
    ax_plot.set_xlim(0, T)
    ax_plot.set_ylim(-1.05, 0.05)
    ax_plot.set_xlabel("Timestep", fontsize=8)
    ax_plot.set_ylabel("Value", fontsize=8)
    ax_plot.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.3)
    ax_plot.axhline(-1, color="black", linewidth=0.5, linestyle="--", alpha=0.3)

    xs = np.arange(T)
    actual_preds = predictions 
    
    ax_plot.plot(xs, actual_preds, color="lightgray", alpha=0.4, linewidth=0.8)
    line_cur, = ax_plot.plot([], [], color="green", linewidth=1.5)
    vline = ax_plot.axvline(0, linestyle="--", color="gray", linewidth=0.8, alpha=0.6)

    W, H = fig.canvas.get_width_height()
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {output_path}")

    for t in range(T):
        img_handle.set_data(frames[t])
        line_cur.set_data(xs[: t + 1], actual_preds[: t + 1])
        vline.set_xdata([t, t])

        fig.canvas.draw()
        
        # 兼容 Matplotlib 3.9+
        buf = np.asarray(fig.canvas.buffer_rgba())
        writer.write(cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR))

    writer.release()
    plt.close(fig)
    logger.info(f"Video saved to {output_path}")


# ────────────────── Main Function ──────────────────

def main():
    parser = argparse.ArgumentParser(description="VivaModel single-episode real-time inference visualization")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--t5_embedding", type=str, default=None,
                        help="Path to a single T5 embedding .pt file (legacy)")
    parser.add_argument("--t5_embedding_dir", type=str, default=None,
                        help="Directory containing per-task T5 .pt files (e.g., fr3_task_0.pt). "
                             "If provided, the script automatically picks the embedding based on the episode's task_id.")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_inference_steps", type=int, default=1)
    parser.add_argument("--state_txt", type=str, default=None)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    model = load_model(args.checkpoint, config, args.device)

    # --- Load T5 embedding ---
    # Priority: 1) --t5_embedding (explicit single file), 2) --t5_embedding_dir (auto), 3) zeros.
    t5_embedding = None
    if args.t5_embedding and os.path.exists(args.t5_embedding):
        t5_embedding = torch.load(args.t5_embedding, map_location="cpu")
        logger.info(f"T5 embedding loaded from single file: {args.t5_embedding}, shape {t5_embedding.shape}")

    # --- Prepare dataset and episode table ---
    state_stats = None
    if args.state_txt and os.path.exists(args.state_txt):
        state_stats = load_state_txt(args.state_txt)
    elif config.dataset.get("compute_state_stats", False):
        state_stats = compute_dataset_state_stats([args.data_path])
    else:
        logger.info("Using default state range [-3, 3]")

    future_offset = getattr(config.dataset, 'future_offset', 50)
    
    dataset = VivaDataset(
        data_paths=[args.data_path],
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        state_stats=state_stats,
        future_offset=future_offset,
    )
    episode_table = build_episode_table(dataset)

    ep_info = None
    for ep in episode_table:
        if ep["episode_index"] == args.episode:
            ep_info = ep
            break
    if ep_info is None:
        raise ValueError(f"Episode {args.episode} not found.")

    # --- Auto-select T5 from directory if not already loaded ---
    if t5_embedding is None and args.t5_embedding_dir:
        # Get task_id from first frame of the episode
        first_sample = dataset[ep_info["global_start"]]
        ep_task_id = first_sample["task_id"]
        # Assume naming convention: fr3_task_{task_id}.pt
        t5_path = os.path.join(args.t5_embedding_dir, f"fr3_task_{ep_task_id}.pt")
        if os.path.exists(t5_path):
            t5_embedding = torch.load(t5_path, map_location="cpu")
            logger.info(f"Auto-loaded T5 embedding for episode {args.episode} (task_id={ep_task_id}): {t5_path}, shape {t5_embedding.shape}")
        else:
            logger.warning(f"T5 embedding file not found for task {ep_task_id}: {t5_path}. Using zeros.")

    # --- Inference ---
    predictions = infer_episode(model, dataset, ep_info, t5_embedding, args.device, args.num_inference_steps)
    logger.info(f"Inference done. predictions range: [{predictions.min():.4f}, {predictions.max():.4f}]")

    # --- Find video file ---
    chunk_idx = args.episode // 1000
    base_video_dir = os.path.join(args.data_path, f"videos/chunk-{chunk_idx:03d}")
    possible_cam_dirs = ["observation.images.cam_high", "observation.images.main", "image", ""]
    
    video_dir = None
    for cam_dir in possible_cam_dirs:
        test_path = os.path.join(base_video_dir, cam_dir)
        if os.path.exists(os.path.join(test_path, f"episode_{args.episode:06d}.mp4")):
            video_dir = test_path
            break
            
    if video_dir is None:
        raise RuntimeError(f"Failed to find episode_{args.episode:06d}.mp4 in {base_video_dir}")

    frames = load_video_frames(video_dir, args.episode)

    # --- Output path ---
    if args.output is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, "result")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"episode_{args.episode:06d}.mp4")
    else:
        output_path = args.output

    title = f"Ep{args.episode}"
    render_video(frames, predictions, output_path, fps=args.fps, title=title)


if __name__ == "__main__":
    main()