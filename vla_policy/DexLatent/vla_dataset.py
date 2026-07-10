import json
import torch
from pathlib import Path
from typing import Dict, List
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class WujiRealDataset(Dataset):
    """
    Stream VLA episodes and extract hand-only joint observations.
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
                    


                    self.qpos_left.append(joints[14:34])
                    self.qpos_right.append(joints[34:54])
                    parsed_count += 1
            except Exception as e:
                tqdm.write(f"Error reading {json_path}: {e}")
                
        if parsed_count == 0:
            print("Warning: No low_dim_data.json successfully parsed!")
            return
            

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

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    return loader
