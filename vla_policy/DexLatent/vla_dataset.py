import json
import torch
from pathlib import Path
from typing import Dict, List
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class WujiRealDataset(Dataset):
    """
    解析 VLA 数据集，提取纯手部关节数据（流式加载优化版）
    """
    def __init__(self, root_dir: str):
        self.root_path = Path(root_dir).expanduser().resolve()
        self.qpos_left: List[List[float]] = []
        self.qpos_right: List[List[float]] = []
        
        print(f"Streaming and parsing low_dim_data.json from {self.root_path}...")
        
        file_generator = self.root_path.rglob("low_dim_data.json")
        
        parsed_count = 0
        for json_path in tqdm(file_generator, desc="Parsing Dataset", unit="file"):
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    joints = data["robot_joints"]
                    
                    # 🛠️ 修复切片索引：
                    # 0-6: 左臂, 7-13: 右臂, 14-33: 左手(20), 34-53: 右手(20)
                    self.qpos_left.append(joints[14:34])
                    self.qpos_right.append(joints[34:54])
                    parsed_count += 1
            except Exception as e:
                tqdm.write(f"Error reading {json_path}: {e}")
                
        if parsed_count == 0:
            print("Warning: No low_dim_data.json successfully parsed!")
            return
            
        # 转换为 Tensor，形状 (N, 20)
        self.tensor_left = torch.tensor(self.qpos_left, dtype=torch.float32)
        self.tensor_right = torch.tensor(self.qpos_right, dtype=torch.float32)
        
        self.total_frames = self.tensor_left.shape[0]
        print(f"\nSuccessfully loaded {self.total_frames} frames of real teleoperation data.")

    def __len__(self):
        return self.total_frames

    def __getitem__(self, idx):
        return {
            "wuji_left": self.tensor_left[idx],
            "wuji_right": self.tensor_right[idx]
        }

def get_real_dataloader(root_dir: str, batch_size: int) -> DataLoader:
    dataset = WujiRealDataset(root_dir)
    # 打乱顺序以保证训练的随机性
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    return loader