import os
import re
import cv2
import json
import sys
import tempfile
import time
import logging
import argparse
from pathlib import Path
import numpy as np

# Force HuggingFace dependencies to run offline.
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from tqdm import tqdm
import datasets
datasets.disable_progress_bars()
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ==========================================
# C-level stderr interceptor with output filtering.
# ==========================================
class CatchCLevelOutput:
    def __init__(self):
        self.err_output = ""
        
    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.saved_stderr = os.dup(sys.stderr.fileno())
        self.tfile = tempfile.TemporaryFile(mode='w+b')
        os.dup2(self.tfile.fileno(), sys.stderr.fileno())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stderr.flush()
        os.dup2(self.saved_stderr, sys.stderr.fileno())
        os.close(self.saved_stderr)
        self.tfile.seek(0)
        self.err_output = self.tfile.read().decode('utf-8', errors='ignore')
        self.tfile.close()
        
        if self.err_output:
            for line in self.err_output.splitlines():
                line = line.strip()
                if not line or "Svt[info]" in line or "Map:" in line or "Creating parquet" in line:
                    continue 
                logger.warning(f"C-API: {line}")

# ==========================================
# Task prompt construction and path parsing.
# ==========================================
OBJECT_MAP = {
    "1": "the medium brown paper Luckin Coffee bag",
    "2": "the medium red-and-white paper Manner Coffee bag",
    "3": "the small plain brown paper bag",                 
    "4": "the medium yellow paper Meituan pharmacy bag",     
    "5": "the large red non-woven fabric stew bag",          
    "6": "the small blue plastic Labubu figure",             
    "7": "the small yellow plush Usachi toy",                
    "8": "the small yellow-green artificial plastic pineapple" 
}

def parse_task_and_obj_from_path(ep_path):
    """Parse task and object IDs from the physical episode path."""
    p = Path(ep_path)
    parent_name = p.parent.name         # SFT: 'object1', Rollout: 'task_task1_obj_1'
    grandparent_name = p.parent.parent.name # SFT: 'task1', Rollout: 'Basic_Task1'

    # Parse task name.
    if "task_" in parent_name and "obj_" in parent_name:
        # Rollout format: task_task1_obj_1.
        t_match = re.search(r'task_(.+?)_obj', parent_name)
        task_name = t_match.group(1) if t_match else grandparent_name
    else:
        # SFT format: parent grandparent such as task1.
        task_name = grandparent_name

    # Extract numeric object ID to align with SFT and OBJECT_MAP.
    if "obj_" in parent_name:
        # Rollout object format.
        o_match = re.search(r'obj_(\d+)', parent_name)
        obj_id = o_match.group(1) if o_match else "1"
    else:
        # SFT object format, e.g. object1 -> 1.
        o_match = re.search(r'\d+', parent_name)
        obj_id = o_match.group() if o_match else "1"

    return task_name, obj_id

def get_task_instruction(task_name, obj_id):
    obj_desc = OBJECT_MAP.get(str(obj_id), f"object {obj_id}")
    if "task1" in task_name.lower():
        return f"Store {obj_desc} in the SpongeBob box and close the lid."
    elif "task2" in task_name.lower():
        return f"Open the SpongeBob box and take out {obj_desc} to the desk."
    return f"{task_name} {obj_desc}".replace("_", " ")

# ==========================================
# Resolve physical paths from annotation JSON.
# ==========================================
def resolve_physical_path(json_path, uid):
    json_dir = os.path.dirname(json_path)
    dir_name = os.path.basename(json_dir)
    if uid.startswith(dir_name + "/"):
        return os.path.join(os.path.dirname(json_dir), uid)
    return os.path.join(json_dir, uid)

def get_video_resolution(video_path):
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return h, w

def get_all_episodes(target_dirs, logger):
    episodes = []
    json_paths = []
    for d in target_dirs:
        p_dir = Path(d)
        if not p_dir.exists(): continue
        for json_file in p_dir.glob("*/stage_annotations.json"):
            json_paths.append(str(json_file))
            logger.info(f"找到标注文件: {json_file}")
            
    for j_path in json_paths:
        with open(j_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for uid, anno in data.items():
            ep_path = resolve_physical_path(j_path, uid)
            if not os.path.exists(os.path.join(ep_path, "data")): continue
            task_name, obj_id = parse_task_and_obj_from_path(ep_path)
            task_str = get_task_instruction(task_name, obj_id)
            raw_val = anno.get('is_success', True)
            is_success = False if str(raw_val).lower() == 'false' or raw_val == 0 else True
            episodes.append({
                "path": ep_path,
                "task_str": task_str,
                "is_success": is_success,
                "p1": anno.get('p1', 99999),
                "p2": anno.get('p2', 99999),
                "p3": anno.get('p3', 99999)
            })
    episodes.sort(key=lambda x: x["path"])
    return episodes

# ==========================================
# LeRobot V2 dataset conversion.
# ==========================================
def main(sft_dir, rollout_dir, output_parent_dir, repo_name):
    # Point LeRobot at the requested output parent directory.
    os.environ["HF_LEROBOT_HOME"] = output_parent_dir
    output_path = Path(output_parent_dir)
    
    # Keep logs and caches next to the output directory.
    # This avoids pre-creating output_path before LeRobotDataset.create().
    log_dir = output_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"{repo_name}_conversion.log"
    cache_file = log_dir / f"{repo_name}_processed_episodes.txt"
    failed_file = log_dir / f"{repo_name}_failed_episodes.txt" 
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logger = logging.getLogger(__name__)

    logger.info("="*60)
    logger.info(f"🚀 开始合并转化 SFT 与 Rollouts 数据集为 LeRobot 格式")
    logger.info("="*60)
    
    dataset_roots = [sft_dir, rollout_dir]
    episodes = get_all_episodes(dataset_roots, logger)
    if not episodes:
        logger.warning("未找到任何轨迹。请检查上游脚本。")
        return
    logger.info(f"📌 共解析到 {len(episodes)} 条准备就绪的合法 Episode。")

    FPS = 50
    MAX_RETRIES = 5  
    processed_set = set()

    if cache_file.exists() and output_path.exists():
        logger.info(f"[🔄 精确增量模式] 检测到缓存文件，正在读取已处理记录...")
        with open(cache_file, "r") as f:
            for line in f:
                processed_set.add(line.strip())
        dataset = LeRobotDataset(repo_id=repo_name, root=output_parent_dir)
        logger.info(f"已跳过 {len(processed_set)} 个历史 Episode。")
    else:
        logger.info(f"[✨ 创建模式] 初始化全新数据集与缓存...")
        ep0_path = episodes[0]["path"]
        h_wrist, w_wrist = get_video_resolution(os.path.join(ep0_path, "video", "rgb1.mp4"))
        h_img, w_img = get_video_resolution(os.path.join(ep0_path, "video", "rgb2.mp4"))

        dataset = LeRobotDataset.create(
            repo_id=repo_name,
            robot_type="fr3",
            fps=FPS,
            root=output_parent_dir, 
            use_videos=True,        
            features={
                "observation.images.main": { "dtype": "video", "shape": (h_img, w_img, 3), "names": ["height", "width", "channel"] },
                "observation.images.wrist": { "dtype": "video", "shape": (h_wrist, w_wrist, 3), "names": ["height", "width", "channel"] },
                "observation.state": { "dtype": "float32", "shape": (7,), "names": ["state"] },
                "action": { "dtype": "float32", "shape": (7,), "names": ["actions"] },
                "success": { "dtype": "bool", "shape": (1,), "names": ["success"] },
                "value": { "dtype": "float32", "shape": (1,), "names": ["value"] },
                "stage": { "dtype": "int64", "shape": (1,), "names": ["stage"] },
                "advantage": { "dtype": "float32", "shape": (1,), "names": ["advantage"] }
            },
            image_writer_threads=16,
            image_writer_processes=8, 
        )
        open(cache_file, 'a').close() 

    logger.info("Starting frame extraction and LeRobot encoding...")
    new_conversions = 0
    pending_episodes = [ep for ep in episodes if ep["path"] not in processed_set]
    if not pending_episodes:
        logger.info("\n🎉 无新增数据，数据集已是最新状态！")
        return

    pbar = tqdm(pending_episodes, desc="Converting New Episodes", dynamic_ncols=True)
    
    for ep_info in pbar:
        ep_path = ep_info["path"]
        task_str = ep_info["task_str"]
        ep_name = Path(ep_path).name
        is_success = ep_info["is_success"]
        p1, p2, p3 = ep_info["p1"], ep_info["p2"], ep_info["p3"]

        wrist_vid_path = os.path.join(ep_path, "video", "rgb1.mp4")
        image_vid_path = os.path.join(ep_path, "video", "rgb2.mp4")
        data_dir = os.path.join(ep_path, "data")
        frame_folders = sorted(os.listdir(data_dir), key=lambda x: int(x.split('_')[-1]))

        pbar.set_postfix_str(f"Processing: {ep_name} ({len(frame_folders)} frames)")
        episode_saved_successfully = False

        for attempt in range(MAX_RETRIES):
            try:
                cap_wrist = cv2.VideoCapture(wrist_vid_path)
                cap_image = cv2.VideoCapture(image_vid_path)

                for frame_idx, frame_folder in enumerate(frame_folders):
                    frame_path = os.path.join(data_dir, frame_folder)
                    with open(os.path.join(frame_path, "low_dim_data.json"), "r") as f:
                        low_dim = json.load(f)

                    ret1, frame1 = cap_wrist.read()
                    ret2, frame2 = cap_image.read()
                    if not ret1 or not ret2: break
                    
                    if frame_idx < p1: stage_idx = 0
                    elif frame_idx < p2: stage_idx = 1
                    elif frame_idx < p3: stage_idx = 2
                    else: stage_idx = 3

                    frame_value = low_dim.get("value", 0.0)

                    dataset.add_frame({
                        "observation.images.main": cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB),             
                        "observation.images.wrist": cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB),       
                        "observation.state": np.array(low_dim["robot_joints"], dtype=np.float32),
                        "action": np.array(low_dim["action_joints"], dtype=np.float32),
                        "success": np.array([is_success], dtype=bool),
                        "value": np.array([frame_value], dtype=np.float32),
                        "stage": np.array([stage_idx], dtype=np.int64),
                        "advantage": np.zeros(1, dtype=np.float32)
                    }, task=task_str) 

                cap_wrist.release()
                cap_image.release()
                
                catcher = CatchCLevelOutput()
                with catcher:
                    dataset.save_episode()
                
                if "Svt[error]" in catcher.err_output:
                    err_msg = catcher.err_output.split('Svt[error]')[1].strip()
                    raise RuntimeError(f"SVT-AV1 Bug: {err_msg}")

                episode_saved_successfully = True
                break 

            except Exception as e:
                err_str = str(e)
                tqdm.write(f"\n[⚠️] 第 {attempt + 1}/{MAX_RETRIES} 次尝试失败: {err_str}")
                if 'cap_wrist' in locals() and cap_wrist.isOpened(): cap_wrist.release()
                if 'cap_image' in locals() and cap_image.isOpened(): cap_image.release()
                if "No space left on device" in err_str or "Errno 28" in err_str:
                    tqdm.write("\n[!] 🚨 致命物理错误: 服务器硬盘空间已满！程序已被强行终止。")
                    sys.exit(1)
                if attempt < MAX_RETRIES - 1: time.sleep(1.5)  
                else: tqdm.write("  [❌] 已达最大重试次数，转换彻底失败！")

        if episode_saved_successfully:
            new_conversions += 1
            with open(cache_file, "a") as f:
                f.write(ep_path + "\n")
            processed_set.add(ep_path)
        else:
            with open(failed_file, "a") as f:
                f.write(ep_path + "\n")
            tqdm.write(f"\n[!] 🚨 错误: Episode {ep_path} 连续 {MAX_RETRIES} 次重试均遭遇底层崩溃！")
            sys.exit(1) 

    pbar.close()
    if new_conversions == 0:
        logger.info("\n🎉 无新增数据，数据集已是最新状态！")
    else:
        logger.info(f"\n✅ Conversion complete! Added {new_conversions} new episodes.")
        logger.info(f"Dataset is located at: {output_path / repo_name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LeRobot Format Dataset Converter")
    parser.add_argument("--sft_dir", type=str, required=True)
    parser.add_argument("--rollout_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True, help="Parent output directory")
    parser.add_argument("--repo_name", type=str, required=True, help="Name of the repo dataset")
    args = parser.parse_args()
    main(args.sft_dir, args.rollout_dir, args.output_dir, args.repo_name)
