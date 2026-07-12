"""
Viva - Multi-GPU batch inference that writes model predictions back to parquet files.

Features:
1. Iterate over all frames of all episodes under all `data_paths`.
2. Split work across N GPUs, running per-frame inference on each GPU.
3. [UPGRADED] Asynchronous Mini-Batch Parallel Inference via DataLoader to maximize GPU utilization.
4. Generate two new fields for each frame:
   - prediction: raw model output feature in [0.0, 1.0] Gaussian space
   - model_prediction: denormalized true physical remaining steps via SymLog decoding (Raw interval)
5. Append `prediction` and `model_prediction` to the original parquet file.
"""

import os
import argparse
import ast
import logging
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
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

# ==========================================
def decode_norm_to_true_physical(norm_val: float, c_fail: float) -> float:
    """
    Decode a normalized network output back to physical time cost.
    """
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
        with open(path, "r") as f:
            data = json.load(f)
        if "state_min" not in data or "state_max" not in data:
            raise ValueError(f"Invalid JSON format in {path}, missing keys.")
        return {
            "state_min": np.array(data["state_min"], dtype=np.float32),
            "state_max": np.array(data["state_max"], dtype=np.float32),
        }

    state_min, state_max = None, None
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("state_min ="):
                state_min = ast.literal_eval(line.split("=", 1)[1].strip())
            elif line.startswith("state_max ="):
                state_max = ast.literal_eval(line.split("=", 1)[1].strip())
    if state_min is None or state_max is None:
        raise ValueError(f"Could not parse state_min/state_max from {path}")
    return {
        "state_min": np.array(state_min, dtype=np.float32),
        "state_max": np.array(state_max, dtype=np.float32),
    }


# 3. Mini-Batch Accelerated Inference via DataLoader
@torch.no_grad()
def infer_and_annotate_episode(
    model: VivaModel,
    dataset: VivaDataset,
    ep_info: Dict,
    t5_embeddings: Dict[int, torch.Tensor],
    task_c_fails: Dict[int, float], 
    default_c_fail: float,
    infer_batch_size: int = 16, 
    num_workers: int = 4, 
    device: str = "cuda",
    num_inference_steps: int = 1,
    rank: int = 0,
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


    parquet_path = get_parquet_path(dataset, sub_ds_idx, episode_index)
    if not parquet_path.exists():
        logger.warning(f"[Rank {rank}] Parquet file not found: {parquet_path}")
        return {
            "sub_ds_idx": sub_ds_idx,
            "episode_index": episode_index,
            "status": "file_not_found",
            "parquet_path": str(parquet_path),
        }

    table = pq.read_table(str(parquet_path))
    num_rows = table.num_rows

    if num_rows != ep_len or len(predictions) != num_rows:
        logger.error(
            "[Rank %s] Episode %s row count mismatch: parquet=%s, expected=%s, predictions=%s",
            rank,
            episode_index,
            num_rows,
            ep_len,
            len(predictions),
        )
        return {
            "sub_ds_idx": sub_ds_idx,
            "episode_index": episode_index,
            "status": "row_count_mismatch",
            "parquet_path": str(parquet_path),
        }

    existing_cols = table.column_names
    for col_name in ['prediction', 'model_prediction']:
        if col_name in existing_cols:
            col_idx = existing_cols.index(col_name)
            table = table.remove_column(col_idx)
            existing_cols = table.column_names

    table = table.append_column('prediction', pa.array(predictions, type=pa.float64()))
    table = table.append_column('model_prediction', pa.array(model_predictions, type=pa.float64()))
    pq.write_table(table, str(parquet_path))

    return {
        "sub_ds_idx": sub_ds_idx,
        "episode_index": episode_index,
        "episode_length": ep_len,
        "status": "success",
        "parquet_path": str(parquet_path),
    }


# 4. Worker Process
def worker_fn(
    rank: int,
    world_size: int,
    args: argparse.Namespace,
    config,
    data_paths: List[str],
    episode_table: List[Dict],
    task_c_fails: Dict[int, float],
    default_c_fail: float,
    state_stats: Optional[Dict] = None,
):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)

    logger.info(f"[Rank {rank}/{world_size}] Starting on {device}")

    model = load_model(args.checkpoint, config, device)


    t5_embeddings = {}
    if getattr(args, 't5_embedding_dir', None) and os.path.exists(args.t5_embedding_dir):
        import glob
        pt_files = glob.glob(os.path.join(args.t5_embedding_dir, "*.pt"))
        for f in pt_files:
            m = re.search(r'(?:fr3_task_?|task_?|obj_?)(\d+)', os.path.basename(f))
            if m:
                tid = int(m.group(1))
                t5_embeddings[tid] = torch.load(f, map_location='cpu')
        logger.info(f"[Rank {rank}] Loaded {len(t5_embeddings)} T5 embeddings from dir.")

    dataset = VivaDataset(
        data_paths=data_paths,
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        state_stats=state_stats,
        future_offset=getattr(config.dataset, 'future_offset', 50),
        skip_video_decoding=False 
    )

    my_episodes = [ep for i, ep in enumerate(episode_table) if i % world_size == rank]
    total_frames = sum(ep["episode_length"] for ep in my_episodes)

    logger.info(f"[Rank {rank}] Assigned {len(my_episodes)} episodes, {total_frames} total frames")

    results = []
    processed_frames = 0

    ep_iter = tqdm(
        my_episodes,
        desc=f"[Rank {rank}] episodes",
        position=rank,
        leave=True,
        dynamic_ncols=True
    )

    for ep_info in ep_iter:
        ep_len = ep_info["episode_length"]

        result = infer_and_annotate_episode(
            model=model,
            dataset=dataset,
            ep_info=ep_info,
            t5_embeddings=t5_embeddings,
            task_c_fails=task_c_fails,
            default_c_fail=default_c_fail,
            infer_batch_size=args.infer_batch_size,
            num_workers=args.num_workers,
            device=device,
            num_inference_steps=args.num_inference_steps,
            rank=rank,
        )
        results.append(result)
        processed_frames += ep_len

        status_str = "OK" if result["status"] == "success" else result["status"]
        ep_iter.set_postfix(
            ep_idx=ep_info["episode_index"],
            frames=f"{processed_frames}/{total_frames}",
            status=status_str,
        )

        if result["status"] != "success":
            logger.warning(f"[Rank {rank}] Failed: {result['status']} - {result['parquet_path']}")

    failed_results = [r for r in results if r["status"] != "success"]
    summary_path = os.path.join(args.output_dir, f"annotate_failures_rank{rank}.json")
    os.makedirs(args.output_dir, exist_ok=True)
    if failed_results:
        with open(summary_path, 'w') as f:
            json.dump({
                "rank": rank,
                "world_size": world_size,
                "num_failed": len(failed_results),
                "checkpoint": args.checkpoint,
                "num_inference_steps": args.num_inference_steps,
                "failed_results": failed_results,
            }, f, indent=2)
    return results


# 5. Distributed Entry (torchrun)
def run_distributed(
    args,
    config,
    data_paths,
    episode_table,
    task_c_fails,
    default_c_fail,
    state_stats=None,
):
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")

    results = worker_fn(
        rank,
        world_size,
        args,
        config,
        data_paths,
        episode_table,
        task_c_fails,
        default_c_fail,
        state_stats,
    )
    dist.barrier()
    if rank == 0: merge_summaries(args.output_dir, world_size)
    dist.barrier()
    failed_results = [result for result in results if result["status"] != "success"]
    dist.destroy_process_group()
    if failed_results:
        raise RuntimeError(
            f"Rank {rank} failed to annotate {len(failed_results)} episode(s); "
            f"see {args.output_dir} for details"
        )


# 6. Multi-Process Entry (mp.spawn)
def spawn_worker(
    rank,
    world_size,
    args,
    config,
    data_paths,
    episode_table,
    task_c_fails,
    default_c_fail,
    state_stats=None,
):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    results = worker_fn(
        rank,
        world_size,
        args,
        config,
        data_paths,
        episode_table,
        task_c_fails,
        default_c_fail,
        state_stats,
    )
    dist.barrier()
    if rank == 0: merge_summaries(args.output_dir, world_size)
    dist.barrier()
    failed_results = [result for result in results if result["status"] != "success"]
    dist.destroy_process_group()
    if failed_results:
        raise RuntimeError(
            f"Rank {rank} failed to annotate {len(failed_results)} episode(s); "
            f"see {args.output_dir} for details"
        )

def run_mp_spawn(
    args,
    config,
    data_paths,
    episode_table,
    world_size,
    task_c_fails,
    default_c_fail,
    state_stats=None,
):
    mp.spawn(
        spawn_worker,
        args=(
            world_size,
            args,
            config,
            data_paths,
            episode_table,
            task_c_fails,
            default_c_fail,
            state_stats,
        ),
        nprocs=world_size,
        join=True,
    )


# 7. Single-GPU Entry
def run_single_gpu(
    args,
    config,
    data_paths,
    episode_table,
    task_c_fails,
    default_c_fail,
    state_stats=None,
):
    results = worker_fn(
        0,
        1,
        args,
        config,
        data_paths,
        episode_table,
        task_c_fails,
        default_c_fail,
        state_stats,
    )
    failed_results = [result for result in results if result["status"] != "success"]
    if failed_results:
        raise RuntimeError(
            f"Inference failed to annotate {len(failed_results)} episode(s); "
            f"see {args.output_dir} for details"
        )


# 8. Merge Per-Rank Summaries
def merge_summaries(output_dir: str, world_size: int):
    all_failures = []
    total_failures = 0

    for rank in range(world_size):
        summary_path = os.path.join(output_dir, f"annotate_failures_rank{rank}.json")
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f: summary = json.load(f)
            failures = summary.get("failed_results", [])
            all_failures.extend(failures)
            total_failures += len(failures)
            os.remove(summary_path)

    if all_failures:
        merged = {"total_failures": total_failures, "failed_results": all_failures}
        merged_path = os.path.join(output_dir, "annotate_failures.json")
        with open(merged_path, 'w') as f: json.dump(merged, f, indent=2)
        logger.info(f"Failure summary saved: {merged_path}")
    else:
        logger.info("No failures encountered across all ranks.")


# 9. Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_path", type=str, nargs='+', required=True)
    parser.add_argument("--t5_embedding", type=str, default=None)
    parser.add_argument("--t5_embedding_dir", type=str, default=None)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--gpus", type=int, nargs='+', default=None)
    parser.add_argument("--num_inference_steps", type=int, default=1)
    parser.add_argument("--infer_batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--task_c_fails", type=str, default="{}")
    parser.add_argument("--default_c_fail", type=float, default=2500.0)
    parser.add_argument("--output_dir", type=str, default="logs/anno")
    parser.add_argument("--launch_mode", type=str, default="auto", choices=["auto", "torchrun", "spawn", "single"])
    parser.add_argument("--max_episodes_per_dataset", type=int, default=None)
    parser.add_argument("--state_txt", type=str, default=None)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.gpus:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, args.gpus))
        args.num_gpus = len(args.gpus)


    task_c_fails = {}
    try:
        raw_c_fails = json.loads(args.task_c_fails)
        task_c_fails = {int(k): float(v) for k, v in raw_c_fails.items()}
    except Exception as e:
        logger.error(f"Failed to parse --task_c_fails. Error: {e}")

    logger.info("=" * 60)
    logger.info("Viva - Batch Inference & Annotate (Multi-GPU + Mini-Batch Prefetching)")
    logger.info(f"  Batch Size: {args.infer_batch_size} | Workers: {args.num_workers}")
    logger.info(f"  Task C_FAIL Map (Int Keys): {task_c_fails}")
    
    state_stats = load_state_txt(args.state_txt) if args.state_txt and os.path.exists(args.state_txt) else None


    temp_dataset = VivaDataset(
        data_paths=args.data_path,
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        state_stats=state_stats,
        future_offset=getattr(config.dataset, 'future_offset', 50),
        skip_video_decoding=True 
    )
    episode_table = build_episode_table(temp_dataset)
    del temp_dataset

    launch_mode = args.launch_mode
    if launch_mode == "auto":
        launch_mode = "torchrun" if "RANK" in os.environ and "WORLD_SIZE" in os.environ else ("single" if args.num_gpus == 1 else "spawn")

    if launch_mode == "torchrun":
        run_distributed(args, config, args.data_path, episode_table, task_c_fails, args.default_c_fail, state_stats)
    elif launch_mode == "spawn":
        num_gpus = min(args.num_gpus, torch.cuda.device_count())
        run_mp_spawn(args, config, args.data_path, episode_table, num_gpus, task_c_fails, args.default_c_fail, state_stats)
    else:
        run_single_gpu(args, config, args.data_path, episode_table, task_c_fails, args.default_c_fail, state_stats)
        merge_summaries(args.output_dir, 1)

if __name__ == "__main__":
    main()
