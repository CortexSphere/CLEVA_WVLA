import os
import json
import h5py
import numpy as np
import cv2
import re
import torch
from pathlib import Path
from tqdm import tqdm
import argparse

# =====================================================================
# 1. 命令行参数定义
# =====================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", type=str, required=True, help="数据集根目录")
parser.add_argument("--output_h5", type=str, required=True, help="输出的h5文件路径")
# 新增：VAE 模型参数（如果是 54 维的 marvin_wuji 则必须传入）
parser.add_argument("--vae_ckpt_path", type=str, default="", help="手部 VAE 模型路径")
parser.add_argument("--vae_bounds_path", type=str, default="", help="手部 VAE 归一化边界路径")
args = parser.parse_args()

DATASET_ROOT = Path(args.data_dir) 
TARGET_SUBDIRS = ["SFT", "Autonomous_Rollouts"]
OUTPUT_H5_PATH = args.output_h5

TARGET_IMG_SIZE = (224, 224) 

# =====================================================================
# 2. VAE 编解码器单例 (直接嵌入你的逻辑)
# =====================================================================
class VAECodecSingleton:
    _autoencoders = None
    _bounds = None

    @classmethod
    def load(cls, ckpt_path: str, bounds_path: str):
        if cls._autoencoders is None:
            if not os.path.exists(ckpt_path) or not os.path.exists(bounds_path):
                raise FileNotFoundError(f"找不到 VAE 模型或边界文件！请检查路径：\n{ckpt_path}\n{bounds_path}")
                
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

def encode_54_to_32(raw_array, autoencoders, bounds):
    """批量将 54 维原生空间压缩到 32 维潜空间"""
    if raw_array.ndim == 1:
        raw_array = raw_array[np.newaxis, :]

    # 严格按数据集原始顺序提取：左臂(7) -> 右臂(7) -> 左手(20) -> 右手(20)
    left_arm   = raw_array[:, 0:7]
    right_arm  = raw_array[:, 7:14]
    left_hand  = torch.as_tensor(raw_array[:, 14:34], dtype=torch.float32)
    right_hand = torch.as_tensor(raw_array[:, 34:54], dtype=torch.float32)

    # 左手归一化并编码为 9 维潜变量
    d_min_l, d_max_l = bounds["wuji_left"]["min"], bounds["wuji_left"]["max"]
    lh_norm = (left_hand - d_min_l) / (d_max_l - d_min_l) * 2.0 - 1.0
    with torch.no_grad():
        _, lh_latent, _ = autoencoders["wuji_left"].encode(lh_norm)

    # 右手归一化并编码为 9 维潜变量
    d_min_r, d_max_r = bounds["wuji_right"]["min"], bounds["wuji_right"]["max"]
    rh_norm = (right_hand - d_min_r) / (d_max_r - d_min_r) * 2.0 - 1.0
    with torch.no_grad():
        _, rh_latent, _ = autoencoders["wuji_right"].encode(rh_norm)

    # 潜空间 32 维：左臂(7) + 左手潜(9) + 右臂(7) + 右手潜(9)
    encoded = np.concatenate(
        [left_arm, lh_latent.numpy(), right_arm, rh_latent.numpy()],
        axis=1
    )
    return encoded

# =====================================================================
# 3. 视频与 Episode 处理逻辑
# =====================================================================
def extract_video_frames(video_path, target_length, need_crop=False):
    if not video_path.exists():
        raise FileNotFoundError(f"找不到视频文件: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 针对鱼眼的显式中心裁剪
        if need_crop:
            frame = frame[:, 80:560]  

        if frame.shape[:2] != TARGET_IMG_SIZE:
            frame = cv2.resize(frame, (TARGET_IMG_SIZE[1], TARGET_IMG_SIZE[0]), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    frames = np.stack(frames) if len(frames) > 0 else np.array([])
    min_len = min(len(frames), target_length)
    return frames[:min_len], min_len

def process_episode(ep_path):
    data_dir = ep_path / "data"
    video_dir = ep_path / "video"
    
    has_3_views = (video_dir / "rgb3.mp4").exists()
    
    if has_3_views:
        cam_mapping = {
            "pixels_global": {"file": "rgb1.mp4", "crop": False},
            "pixels_wrist_right": {"file": "rgb2.mp4", "crop": True},
            "pixels_wrist_left": {"file": "rgb3.mp4", "crop": True},
        }
    else:
        cam_mapping = {
            "pixels_global": {"file": "rgb2.mp4", "crop": False},
            "pixels_wrist": {"file": "rgb1.mp4", "crop": False},
        }

    frame_dirs = sorted(data_dir.glob("frame_*"))
    states, actions = [], []
    for fdir in frame_dirs:
        json_path = fdir / "low_dim_data.json"
        if not json_path.exists(): continue
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            states.append(data["robot_joints"])      
            actions.append(data["action_joints"])    
            
    states = np.array(states, dtype=np.float32)      
    actions = np.array(actions, dtype=np.float32)    
    
    # =========================================================================
    # 🌟 核心对齐 1：判断并执行 VAE 潜空间降维 (54维 -> 32维)
    # =========================================================================
    if states.shape[-1] == 54:
        if not args.vae_ckpt_path or not args.vae_bounds_path:
            raise ValueError("探测到 54 维数据 (marvin_wuji)，但未传入 --vae_ckpt_path 和 --vae_bounds_path！")
        autoencoders, bounds = VAECodecSingleton.load(args.vae_ckpt_path, args.vae_bounds_path)
        states = encode_54_to_32(states, autoencoders, bounds)
        actions = encode_54_to_32(actions, autoencoders, bounds)

    # =========================================================================
    # 🌟 核心对齐 2：物理状态增量 (Delta Action) 计算
    # 完全映射 OpenPI Transform 中的 _transforms.DeltaActions(mask) 逻辑
    # =========================================================================
    actions_delta = actions.copy()
    current_dim = states.shape[-1]
    
    if current_dim == 7:
        # 单臂 (fr3_gripper)：前 6 维是 Delta，第 7 维绝对值
        actions_delta[:, :6] = actions[:, :6] - states[:, :6]
    elif current_dim == 32:
        # 双臂 (marvin_wuji)：0~6维(左臂) 和 16~22维(右臂) 是 Delta，手部潜空间是绝对值
        actions_delta[:, 0:7] = actions[:, 0:7] - states[:, 0:7]
        actions_delta[:, 16:23] = actions[:, 16:23] - states[:, 16:23]
    else:
        print(f"⚠️ 未知的状态维度 {current_dim}，直接存储绝对值动作不作 Delta 处理。")

    target_length = len(states)
    lengths = [target_length]
    pixels_data = {}
    
    for semantic_key, config in cam_mapping.items():
        vid_path = video_dir / config["file"]
        frames, length = extract_video_frames(vid_path, target_length, need_crop=config["crop"])
        pixels_data[semantic_key] = frames
        lengths.append(length)
    
    aligned_length = min(lengths)
    
    states = states[:aligned_length]
    actions_delta = actions_delta[:aligned_length]
    for key in pixels_data:
        pixels_data[key] = pixels_data[key][:aligned_length]
        
    return states, actions_delta, pixels_data, aligned_length

def convert_and_link():
    episode_paths = []
    for subdir in TARGET_SUBDIRS:
        sub_path = DATASET_ROOT / subdir
        if sub_path.exists():
            episode_paths.extend([p for p in sub_path.rglob("episode_*") if p.is_dir()])
    
    def natural_sort_key(s):
        return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))] 
    episode_paths.sort(key=natural_sort_key)
    
    ep_lens, traj_keys = [], []
    Path(OUTPUT_H5_PATH).parent.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(OUTPUT_H5_PATH, "w") as h5f:
        global_ep_idx = 0
        for ep_path in tqdm(episode_paths, desc="Processing Episodes"):
            try:
                states, actions_delta, pixels_data, aligned_length = process_episode(ep_path)
            except KeyboardInterrupt:
                print("\n\n🛑 用户中止了训练数据转换。正在退出...")
                raise KeyboardInterrupt
            except Exception as e: 
                print(f"Skipping {ep_path}: {e}")
                continue
            if aligned_length == 0: continue
                
            traj_key = f"traj_{global_ep_idx}"
            grp = h5f.create_group(traj_key)
            grp.create_dataset("action", data=actions_delta, compression="gzip")
            grp.create_dataset("state", data=states, compression="gzip")
            
            for cam_key, frames in pixels_data.items():
                grp.create_dataset(cam_key, data=frames, compression="gzip")
                
            ep_lens.append(aligned_length)
            traj_keys.append(traj_key)
            global_ep_idx += 1
            
        ep_lens_arr = np.array(ep_lens, dtype=np.int64)
        ep_offsets_arr = np.zeros_like(ep_lens_arr)
        if len(ep_lens_arr) > 1:
            ep_offsets_arr[1:] = np.cumsum(ep_lens_arr)[:-1]
            
        h5f.create_dataset('ep_len', data=ep_lens_arr)
        h5f.create_dataset('ep_offset', data=ep_offsets_arr)
        total_frames = np.sum(ep_lens_arr)
        
        def link_vds(key_name):
            sample_ds = h5f[traj_keys[0]][key_name]
            feature_shape = sample_ds.shape[1:]
            dtype = sample_ds.dtype
            layout = h5py.VirtualLayout(shape=(total_frames,) + feature_shape, dtype=dtype)
            for i, k in enumerate(traj_keys):
                start = ep_offsets_arr[i]
                end = start + ep_lens_arr[i]
                layout[start:end] = h5py.VirtualSource(h5f[k][key_name])
            h5f.create_virtual_dataset(key_name, layout)

        if len(traj_keys) > 0:
            link_vds('action')
            link_vds('state')  
            for key in h5f[traj_keys[0]].keys():
                if key.startswith("pixels_"):
                    link_vds(key)

if __name__ == "__main__":
    convert_and_link()