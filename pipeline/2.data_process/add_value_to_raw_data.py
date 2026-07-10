import os
import json
import numpy as np
import argparse
import concurrent.futures
from tqdm import tqdm

# ==========================================
# Core return-scaling constants.
# ==========================================
STEP_REWARD = -1.0    
io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=16)

# ==========================================
# Return conversion: raw R_t -> SymLog -> [-1, 1].
# ==========================================
def compute_final_normalized_targets(T: int, is_success: bool, c_fail: float) -> np.ndarray:
    """
    Convert undiscounted time cost to SymLog-normalized targets.
    """
    returns = np.zeros(T, dtype=np.float32)
    if T == 0: return returns

    # Backfill undiscounted remaining-time returns.
    curr_R = 0.0 if is_success else -float(c_fail)
    for t in reversed(range(T)):
        returns[t] = curr_R
        curr_R = STEP_REWARD + curr_R
        
    # Compress long-horizon costs in SymLog space.
    symlog_returns = np.sign(returns) * np.log(np.abs(returns) + 1.0)
    
    # Use the task-specific failure bound as the lower limit.
    symlog_min = -float(np.log(c_fail + 1.0))
    symlog_max = 0.0
    
    # Clip numerical drift back into the valid SymLog interval.
    symlog_returns = np.clip(symlog_returns, symlog_min, symlog_max)
    
    # Map SymLog values into [-1.0, 1.0].
    norm_returns = 2.0 * (symlog_returns - symlog_min) / (symlog_max - symlog_min + 1e-8) - 1.0
    
    return norm_returns

# ==========================================
# Background JSON writer.
# ==========================================
def write_returns_to_frames_worker(data_dir, frame_folders, returns_final):
    try:
        for frame_idx, frame_folder in enumerate(frame_folders):
            json_path = os.path.join(data_dir, frame_folder, "low_dim_data.json")
            if not os.path.exists(json_path): continue
                
            with open(json_path, "r", encoding="utf-8") as f:
                frame_data = json.load(f)
                
            # Store the final normalized scalar target.
            frame_data["value"] = float(returns_final[frame_idx])
            
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(frame_data, f, ensure_ascii=False)
    except Exception as e:
        print(f"\n❌ [后台写入失败] {data_dir}: {e}")

# ==========================================
# Episode discovery.
# ==========================================
def normalize_task_name(raw_name):
    name_lower = raw_name.lower()
    if "task1" in name_lower: return "task1"
    elif "task2" in name_lower: return "task2"
    return raw_name

def find_all_episodes(target_dirs):
    anno_db = {}
    for d in target_dirs:
        for root, _, files in os.walk(d):
            if "stage_annotations.json" in files:
                j_path = os.path.join(root, "stage_annotations.json")
                try:
                    with open(j_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        for uid, anno in data.items():
                            anno_db[(os.path.abspath(root), uid)] = anno
                except Exception: pass

    episodes_info = []
    
    for d in target_dirs:
        for root, dirs, files in os.walk(d):
            if "data" in dirs:
                abs_ep_dir = os.path.abspath(root)
                data_dir = os.path.join(abs_ep_dir, "data")
                
                frame_folders = sorted([f for f in os.listdir(data_dir) if f.startswith('frame_')], 
                                       key=lambda x: int(x.split('_')[-1]))
                T = len(frame_folders)
                if T == 0: continue
                
                source_type = "SFT" if "SFT" in abs_ep_dir else "Rollout"
                raw_task_name = os.path.basename(os.path.dirname(os.path.dirname(abs_ep_dir)))
                task_name = normalize_task_name(raw_task_name)
                
                matched_anno = None
                for (json_root, uid), anno in anno_db.items():
                    uid_norm = os.path.normpath(uid)
                    if abs_ep_dir.endswith(uid_norm) and abs_ep_dir.startswith(json_root):
                        matched_anno = anno
                        break
                        
                is_success = False
                if matched_anno:
                    status = matched_anno.get('status', '')
                    if status not in ['manual_confirmed', 'confirmed', 'human_verified', 'auto_predicted', 'value_injected'] and status != "":
                        continue 
                    raw_val = matched_anno.get('is_success', True)
                    is_success = False if str(raw_val).lower() == 'false' or raw_val == 0 else True
                else:
                    if "episode_metadata.json" in files:
                        meta_path = os.path.join(abs_ep_dir, "episode_metadata.json")
                        with open(meta_path, 'r', encoding='utf-8') as f:
                            meta = json.load(f)
                        is_success = meta.get("trial_info", {}).get("success", False)

                episodes_info.append({
                    'task_name': task_name,
                    'source': source_type,
                    'is_success': is_success,
                    'T': T,
                    'data_dir': data_dir,
                    'frame_folders': frame_folders
                })
    return episodes_info

# ==========================================
# Main pipeline.
# ==========================================
def main(sft_dir, rollout_dir):
    dataset_roots = [os.path.expanduser(sft_dir), os.path.expanduser(rollout_dir)]
    print("🚀 正在全局物理扫描并聚合异构双模数据集 (SFT & Rollout)...")
    episodes_info = find_all_episodes(dataset_roots)
    if not episodes_info: 
        print("❌ 未发现任何有效轨迹。")
        return
    print(f"✅ 成功锁定 {len(episodes_info)} 条有效轨迹。")

    print(f"📊 [Phase 1] 正在计算各任务的绝对失败下界 (C_FAIL)...")
    task_max_lengths = {}
    for info in episodes_info:
        if info['is_success']:
            task_name = info['task_name']
            if task_name not in task_max_lengths: 
                task_max_lengths[task_name] = 0
            if info['T'] > task_max_lengths[task_name]: 
                task_max_lengths[task_name] = info['T']

    task_c_fails = {}
    print("\n" + "="*85)
    print("📈 各 Task 动态 C_FAIL 设定字典 (重要：请记录此字典供在线 MPC 规划推理时使用！)")
    
    for task_name, t_max in task_max_lengths.items():
        c_fail = ((t_max // 500) + 1) * 500
        task_c_fails[task_name] = float(c_fail)
        print(f"🔹 '{task_name}': {c_fail},  # T_max = {t_max}")
        
    global_max_c_fail = float(max(task_c_fails.values())) if task_c_fails else 2500.0
    print(f"🔹 'default': {global_max_c_fail},")
    print("="*85 + "\n")

    print(f"💉 [Phase 2] 正在将 [-1.0, 1.0] 的最终数值注入 JSON...")
    futures = []
    for info in episodes_info:
        task_name = info['task_name']
        c_fail_val = task_c_fails.get(task_name, global_max_c_fail)
        final_norm_returns = compute_final_normalized_targets(info['T'], info['is_success'], c_fail_val)
        futures.append(io_executor.submit(write_returns_to_frames_worker, info['data_dir'], info['frame_folders'], final_norm_returns))

    for _ in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="底层特征极速注入"):
        pass
    io_executor.shutdown(wait=True)
    print("\n🎉 一站式转换完毕！JSON 内现已全部是最纯净的 [-1.0, 1.0] 特征值。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="All-in-One Normalized Return Injector")
    parser.add_argument("--sft_dir", type=str, required=True, help="SFT dataset directory")
    parser.add_argument("--rollout_dir", type=str, required=True, help="Autonomous Rollouts dataset directory")
    args = parser.parse_args()
    main(args.sft_dir, args.rollout_dir)
