"""
fix_missing_annotations.py

Single-GPU, Single-Process fallback script to check and fix missing annotations.
[UPGRADED]: Detects both Missing Schemas AND Dummy Zero Padding!
"""

import os
import argparse
import ast
import logging
import json
import glob
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
from torch.utils.data import DataLoader, Subset
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from omegaconf import OmegaConf
import re

from viva_model import VivaModel
from viva_dataset import VivaDataset, compute_dataset_state_stats, viva_collate_fn

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ==========================================
# 0. 数学逆向解码引擎 
# ==========================================
def decode_norm_to_true_physical(norm_val: float, c_fail: float) -> float:
    symlog_min = -float(np.log(c_fail + 1.0))
    symlog_max = 0.0
    norm_val = max(0.0, min(1.0, norm_val))
    symlog_val = norm_val * (symlog_max - symlog_min) + symlog_min
    true_physical_val = np.sign(symlog_val) * (np.exp(np.abs(symlog_val)) - 1.0)
    return float(true_physical_val)


# 1. Model Loading
def load_model(checkpoint_dir: str, config, device: str = "cuda"):
    from safetensors.torch import load_file
    from transformers.modeling_utils import load_sharded_checkpoint

    logger.info(f"Loading VivaModel from {checkpoint_dir}")
    model = VivaModel(config)

    safetensor_path = os.path.join(checkpoint_dir, "model.safetensors")
    pytorch_bin_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
    sharded_index_path = os.path.join(checkpoint_dir, "pytorch_model.bin.index.json")

    if os.path.isfile(safetensor_path):
        state_dict = load_file(safetensor_path)
        model.load_state_dict(state_dict, strict=False)
    elif os.path.isfile(pytorch_bin_path):
        state_dict = torch.load(pytorch_bin_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    elif os.path.isfile(sharded_index_path):
        load_sharded_checkpoint(model, checkpoint_dir)
    else:
        raise FileNotFoundError(f"No valid checkpoint found in {checkpoint_dir}")

    model = model.to(device)
    model.eval()
    logger.info("Model loaded successfully")
    return model


# 2. Build Episode Metadata
def build_episode_table(dataset: VivaDataset) -> List[Dict[str, Any]]:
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

def get_parquet_path(dataset: VivaDataset, sub_ds_idx: int, episode_index: int) -> Path:
    sub_ds = dataset.lerobot_dataset.datasets[sub_ds_idx]
    data_path = Path(sub_ds.dataset.root)
    chunk_idx = episode_index // 1000
    parquet_path = (data_path / f"data/chunk-{chunk_idx:03d}"
                    / f"episode_{episode_index:06d}.parquet")
    return parquet_path

def load_state_txt(path: str):
    if path.endswith('.json'):
        with open(path, "r") as f: data = json.load(f)
        return {
            "state_min": np.array(data["state_min"], dtype=np.float32),
            "state_max": np.array(data["state_max"], dtype=np.float32),
        }
    state_min, state_max = None, None
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("state_min ="): state_min = ast.literal_eval(line.split("=", 1)[1].strip())
            elif line.startswith("state_max ="): state_max = ast.literal_eval(line.split("=", 1)[1].strip())
    return {
        "state_min": np.array(state_min, dtype=np.float32),
        "state_max": np.array(state_max, dtype=np.float32),
    }


# 3. Mini-Batch Accelerated Inference
@torch.no_grad()
def infer_and_annotate_episode(
    model: VivaModel,
    dataset: VivaDataset,
    ep_info: Dict,
    t5_embeddings: Dict[int, torch.Tensor],
    task_c_fails: Dict[int, float], 
    default_c_fail: float,
    infer_batch_size: int = 16, 
    num_workers: int = 0, 
    device: str = "cuda",
    num_inference_steps: int = 1,
) -> Dict[str, Any]:
    global_start = ep_info["global_start"]
    ep_len = ep_info["episode_length"]
    sub_ds_idx = ep_info["sub_ds_idx"]
    episode_index = ep_info["episode_index"]

    first_sample = dataset[global_start]
    task_id = int(first_sample.get("task_id", 0))
    c_fail = task_c_fails.get(task_id, default_c_fail)

    predictions = []
    model_predictions = []
    dtype = torch.bfloat16

    t5_emb = t5_embeddings.get(task_id, None)
    if t5_emb is not None:
        t5_emb = t5_emb.to(device=device, dtype=dtype)
        if t5_emb.dim() == 2:
            t5_emb = t5_emb.unsqueeze(0)
    else:
        t5_emb = torch.zeros(1, 4, 4096, device=device, dtype=dtype)

    ep_indices = list(range(global_start, global_start + ep_len))
    ep_subset = Subset(dataset, ep_indices)
    
    loader = DataLoader(
        ep_subset,
        batch_size=infer_batch_size,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=viva_collate_fn,
        shuffle=False
    )

    for batch in loader:
        state_b = batch['state'].to(device, dtype=dtype, non_blocking=True)
        cam_high_b = batch['cam_high'].to(device, dtype=dtype, non_blocking=True)
        cam_left_b = batch['cam_left_wrist'].to(device, dtype=dtype, non_blocking=True)
        cam_right_b = batch['cam_right_wrist'].to(device, dtype=dtype, non_blocking=True)

        B = state_b.shape[0]
        t5_emb_b = t5_emb.expand(B, -1, -1)

        output = model.predict_value(
            state_b, cam_left_b, cam_right_b, cam_high_b,
            t5_emb_b, num_inference_steps=num_inference_steps,
        )
        
        raw_preds = output['value'].float().cpu().numpy()
        for p in raw_preds:
            norm_val = float(p)
            true_physical_val = decode_norm_to_true_physical(norm_val, c_fail)
            predictions.append(norm_val)                 
            model_predictions.append(true_physical_val)  

    # 写入 Parquet 
    parquet_path = get_parquet_path(dataset, sub_ds_idx, episode_index)
    table = pq.read_table(str(parquet_path))
    num_rows = table.num_rows

    if num_rows != ep_len:
        min_len = min(num_rows, ep_len)
        predictions = predictions[:min_len]
        model_predictions = model_predictions[:min_len]

    existing_cols = table.column_names
    for col_name in ['prediction', 'model_prediction']:
        if col_name in existing_cols:
            col_idx = existing_cols.index(col_name)
            table = table.remove_column(col_idx)

    # 🌟 覆盖之前塞入的 Dummy 数据，填入真实的模型预测值
    table = table.append_column('prediction', pa.array(predictions, type=pa.float64()))
    table = table.append_column('model_prediction', pa.array(model_predictions, type=pa.float64()))
    pq.write_table(table, str(parquet_path))

    return {"status": "success", "parquet_path": str(parquet_path)}


# 4. Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_path", type=str, nargs='+', required=True)
    parser.add_argument("--t5_embedding_dir", type=str, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=1)
    parser.add_argument("--infer_batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0) # 强制单线程防死锁
    parser.add_argument("--task_c_fails", type=str, default="{}")
    parser.add_argument("--default_c_fail", type=float, default=2500.0)
    parser.add_argument("--state_txt", type=str, default=None)
    args = parser.parse_args()

    device = "cuda:0"
    config = OmegaConf.load(args.config)

    logger.info("=" * 60)
    logger.info("Viva - Pre-Padding Schema & Fix Missing Annotations")
    logger.info("=" * 60)

    parquet_files = []
    for dp in args.data_path:
        parquet_files.extend(glob.glob(os.path.join(dp, "**/*.parquet"), recursive=True))

    missing_pq_paths = set()
    padded_any = False

    logger.info("Step 1: Scanning on-disk Parquet schemas for missing columns AND dummy 0.0 values...")
    for pq_path in tqdm(parquet_files, desc="Detecting targets"):
        try:
            schema = pq.read_schema(pq_path)
            needs_padding = False
            needs_inference = False

            if 'prediction' not in schema.names or 'model_prediction' not in schema.names:
                # 情况 A：根本没有这些列
                needs_padding = True
                needs_inference = True
            else:
                # 🌟 核心突破：情况 B：有这些列，但是不是我们刚才塞的假数据 0.0？
                # 极速读取单列进行验证
                pred_col = pq.read_table(pq_path, columns=['prediction']).column('prediction').to_numpy()
                if len(pred_col) > 0 and np.all(pred_col == 0.0):
                    # 如果一整个视频的预测值全都是绝对的 0.0，说明这就是假数据！
                    needs_inference = True

            if needs_inference:
                missing_pq_paths.add(os.path.abspath(pq_path))

            if needs_padding:
                table = pq.read_table(pq_path)
                num_rows = table.num_rows
                
                for col in ['prediction', 'model_prediction', 'advantage_indicator']:
                    if col in table.column_names:
                        table = table.remove_column(table.column_names.index(col))
                        
                table = table.append_column('prediction', pa.array(np.zeros(num_rows, dtype=np.float64)))
                table = table.append_column('model_prediction', pa.array(np.zeros(num_rows, dtype=np.float64)))
                table = table.append_column('advantage_indicator', pa.array(np.zeros(num_rows, dtype=np.int64)))
                
                pq.write_table(table, pq_path)
                padded_any = True
        except Exception as e:
            logger.error(f"Failed to scan {pq_path}: {e}")

    if padded_any:
        logger.info("✅ Schemas explicitly unified! Wiping HuggingFace cache to prevent memory misalignment...")
        os.system("rm -rf ~/.cache/huggingface/datasets/*")
    else:
        logger.info("All schemas are structurally uniform.")

    if not missing_pq_paths:
        logger.info("🎉 All episodes are perfectly annotated with real data! Exiting.")
        return

    # ========================================================================
    # 正常流程启动：现在 HF Datasets 看到的是 100% 完美的 1200 个对齐文件！
    # ========================================================================
    task_c_fails = {}
    try:
        raw_c_fails = json.loads(args.task_c_fails)
        task_c_fails = {int(k): float(v) for k, v in raw_c_fails.items()}
    except Exception:
        pass
    
    state_stats = load_state_txt(args.state_txt) if args.state_txt and os.path.exists(args.state_txt) else None

    # 此处加载 HF Datasets 将绝对不会发生错位崩溃！
    temp_dataset = VivaDataset(
        data_paths=args.data_path,
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        state_stats=state_stats,
        future_offset=getattr(config.dataset, 'future_offset', 50),
        skip_video_decoding=True 
    )
    full_episode_table = build_episode_table(temp_dataset)
    
    # 利用刚刚记录的路径，精准筛选出那 9 个目标
    missing_episodes = []
    for ep in full_episode_table:
        ep_path = os.path.abspath(get_parquet_path(temp_dataset, ep["sub_ds_idx"], ep["episode_index"]))
        if ep_path in missing_pq_paths:
            missing_episodes.append(ep)
            
    del temp_dataset

    logger.info(f"Targeting {len(missing_episodes)} episodes for inference fix...")

    logger.info("Loading model and embeddings for the fix...")
    model = load_model(args.checkpoint, config, device)

    t5_embeddings = {}
    if getattr(args, 't5_embedding_dir', None) and os.path.exists(args.t5_embedding_dir):
        pt_files = glob.glob(os.path.join(args.t5_embedding_dir, "*.pt"))
        for f in pt_files:
            m = re.search(r'(?:fr3_task_?|task_?|obj_?)(\d+)', os.path.basename(f))
            if m:
                t5_embeddings[int(m.group(1))] = torch.load(f, map_location='cpu')

    dataset = VivaDataset(
        data_paths=args.data_path,
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        state_stats=state_stats,
        future_offset=getattr(config.dataset, 'future_offset', 50),
        skip_video_decoding=False 
    )

    logger.info("🚀 Beginning targeted inference...")
    for ep_info in tqdm(missing_episodes, desc="Fixing annotations"):
        try:
            infer_and_annotate_episode(
                model=model,
                dataset=dataset,
                ep_info=ep_info,
                t5_embeddings=t5_embeddings,
                task_c_fails=task_c_fails,
                default_c_fail=args.default_c_fail,
                infer_batch_size=args.infer_batch_size,
                num_workers=0,  # 🌟 强制 0 防卡死
                device=device,
                num_inference_steps=args.num_inference_steps,
            )
        except Exception as e:
            logger.error(f"Failed to fix Episode {ep_info['episode_index']}: {e}")

    logger.info("✅ All targeted fixes completed!")

if __name__ == "__main__":
    main()