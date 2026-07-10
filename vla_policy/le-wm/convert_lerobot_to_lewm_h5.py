import os
import json
import h5py
import numpy as np
import cv2
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import argparse
import av

# =====================================================================

# =====================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--lerobot_dir", type=str, required=True, help="LeRobot 数据集根目录 (包含 meta, data, videos)")
parser.add_argument("--output_h5", type=str, required=True, help="输出的 h5 文件路径")
parser.add_argument("--t5_emb_dir", type=str, required=True, help="预计算的 T5 Embedding 文件夹路径 (包含 .pt 文件)")
parser.add_argument("--img_size", type=int, default=224, help="目标图像分辨率")
args = parser.parse_args()

DATASET_ROOT = Path(args.lerobot_dir)
OUTPUT_H5_PATH = args.output_h5
T5_EMB_DIR = Path(args.t5_emb_dir)
TARGET_IMG_SIZE = (args.img_size, args.img_size)

# =====================================================================

# =====================================================================
class PrecomputedT5Loader:
    _cache = {}

    @classmethod
    def get_embedding(cls, task_idx: int, emb_dir: Path) -> np.ndarray:
        if task_idx in cls._cache:
            return cls._cache[task_idx]
        
        pt_path = emb_dir / f"fr3_task_{task_idx}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"❌ 找不到任务 {task_idx} 的 T5 embedding 文件: {pt_path}")
        

        tensor = torch.load(pt_path, map_location="cpu").float()
        
        if tensor.ndim == 3:
            tensor = tensor.mean(dim=1).squeeze(0)
        elif tensor.ndim == 2:
            if tensor.size(0) == 1:
                tensor = tensor.squeeze(0) 
            else:
                tensor = tensor.mean(dim=0) 
                
        emb = tensor.detach().numpy().astype(np.float32)
        emb = np.squeeze(emb) 
        
        cls._cache[task_idx] = emb
        return emb

# =====================================================================

# =====================================================================
def extract_video_frames(video_path, target_length):
    if not video_path.exists():
        raise FileNotFoundError(f"❌ 找不到视频文件: {video_path}")
    
    frames = []
    # Use PyAV for LeRobot-compatible decoding.
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            # Extract frames as RGB24 NumPy arrays.
            img = frame.to_ndarray(format='rgb24')
            

            if img.shape[:2] != TARGET_IMG_SIZE:
                img = cv2.resize(img, (TARGET_IMG_SIZE[1], TARGET_IMG_SIZE[0]), interpolation=cv2.INTER_AREA)
            
            frames.append(img)
            

            if len(frames) >= target_length:
                break

    frames = np.stack(frames) if len(frames) > 0 else np.array([])
    min_len = min(len(frames), target_length)
    return frames[:min_len], min_len

def process_lerobot_episode(ep_idx, ep_chunk):
    parquet_path = DATASET_ROOT / f"data/chunk-{ep_chunk:03d}/episode_{ep_idx:06d}.parquet"
    if not parquet_path.exists():
        return None
    
    df = pd.read_parquet(parquet_path)
    

    def force_to_float32(arr):
        """
        Coerce scalar-like values through Python float() before packing.
        This avoids dtype edge cases that PyTorch or NumPy cannot serialize directly.
        """
        out = []
        for row in arr:
            if hasattr(row, "detach"): 
                # Handle PyTorch tensors.
                out.append(row.detach().cpu().float().numpy())
            elif np.isscalar(row): 

                out.append(float(row))
            else: 


                out.append([float(x) for x in row])
        
        return np.array(out, dtype=np.float32)


    states = force_to_float32(df['observation.state'].values)

    actions = force_to_float32(df['action'].values)
    

    if 'model_prediction' in df.columns:
        values = force_to_float32(df['model_prediction'].values)
        if values.ndim == 1:
            values = values[:, np.newaxis]
    else:
        print(f"⚠️ Episode {ep_idx} 缺少 model_prediction")
        return None


    task_idx = int(df['task_index'].iloc[0])
    prompt_emb_single = PrecomputedT5Loader.get_embedding(task_idx, T5_EMB_DIR)
    prompt_embs = np.tile(prompt_emb_single, (len(states), 1)).astype(np.float32)

    # Convert to delta actions.
    actions_delta = actions.copy()
    if states.shape[-1] == 7:
        actions_delta[:, :6] = actions[:, :6] - states[:, :6]

    target_length = len(states)
    
    cam_mapping = {
        "pixels_global": f"videos/chunk-{ep_chunk:03d}/observation.images.main/episode_{ep_idx:06d}.mp4",
        "pixels_wrist":  f"videos/chunk-{ep_chunk:03d}/observation.images.wrist/episode_{ep_idx:06d}.mp4"
    }
    
    pixels_data = {}
    lengths = [target_length]
    
    for semantic_key, rel_vid_path in cam_mapping.items():
        vid_path = DATASET_ROOT / rel_vid_path
        frames, length = extract_video_frames(vid_path, target_length)
        pixels_data[semantic_key] = frames
        lengths.append(length)
        
    aligned_length = min(lengths)
    if aligned_length == 0:
        return None
        
    states = states[:aligned_length]
    actions_delta = actions_delta[:aligned_length]
    values = values[:aligned_length]
    prompt_embs = prompt_embs[:aligned_length]
    
    for key in pixels_data:
        pixels_data[key] = pixels_data[key][:aligned_length]
        
    return states, actions_delta, values, prompt_embs, pixels_data, aligned_length

# =====================================================================

# =====================================================================
def convert_and_link():
    info_path = DATASET_ROOT / "meta/info.json"
    
    with open(info_path, "r") as f:
        info_data = json.load(f)
    
    total_episodes = info_data["total_episodes"]
    chunks_size = info_data.get("chunks_size", 1000)

    Path(OUTPUT_H5_PATH).parent.mkdir(parents=True, exist_ok=True)
    
    ep_lens, traj_keys = [], []
    
    with h5py.File(OUTPUT_H5_PATH, "w") as h5f:
        global_ep_idx = 0
        
        for ep_idx in tqdm(range(total_episodes), desc="Converting to H5"):
            ep_chunk = ep_idx // chunks_size
            
            try:
                result = process_lerobot_episode(ep_idx, ep_chunk)
                if result is None: continue
                states, actions_delta, values, prompt_embs, pixels_data, aligned_length = result
            except Exception as e: 
                print(f"⚠️ Skipping episode {ep_idx}: {e}")
                continue
                
            traj_key = f"traj_{global_ep_idx}"
            grp = h5f.create_group(traj_key)
            

            grp.create_dataset("action", data=actions_delta, compression="gzip")
            grp.create_dataset("state", data=states, compression="gzip")
            grp.create_dataset("value", data=values, compression="gzip")
            grp.create_dataset("prompt_emb", data=prompt_embs, compression="gzip")
            
            for cam_key, frames in pixels_data.items():
                grp.create_dataset(cam_key, data=frames, compression="gzip")
                
            ep_lens.append(aligned_length)
            traj_keys.append(traj_key)
            global_ep_idx += 1
            
        # ==========================================
        # Build LeWM-required virtual datasets.
        # ==========================================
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
            link_vds('value')
            link_vds('prompt_emb')
            for key in h5f[traj_keys[0]].keys():
                if key.startswith("pixels_"):
                    link_vds(key)
                    
        print(f"\n✅ 转换完成！总计保留 {len(traj_keys)} 个轨迹，{total_frames} 帧。")
        print(f"�� 存储至: {OUTPUT_H5_PATH}")

if __name__ == "__main__":
    convert_and_link()
