import json
import argparse
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm

def parse_urdf_limits(urdf_path: Path) -> dict:
    """解析 URDF，提取所有 revolute 关节的 lower 和 upper limit"""
    limits = {}
    if not urdf_path.exists():
        print(f"  [Error] URDF not found: {urdf_path}")
        return limits
        
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    for joint in root.findall('joint'):
        if joint.get('type') == 'revolute':
            name = joint.get('name')
            limit = joint.find('limit')
            if limit is not None:
                lower = float(limit.get('lower', 0.0))
                upper = float(limit.get('upper', 0.0))
                limits[name] = (lower, upper)
    return limits

def get_joint_names(side: str) -> list:
    """生成 20 个关节的标准名称列表"""
    names = []
    for finger in range(1, 6):
        for joint in range(1, 5):
            names.append(f"{side}_finger{finger}_joint{joint}")
    return names

def main():
    parser = argparse.ArgumentParser(description="Probe VLA Dataset vs URDF Limits")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to SFT data folder")
    parser.add_argument("--left_urdf", type=str, default="Assets/wuji_hand/left.urdf", help="Path to left hand URDF")
    parser.add_argument("--right_urdf", type=str, default="Assets/wuji_hand/right.urdf", help="Path to right hand URDF")
    args = parser.parse_args()

    # 1. 解析 URDF 极限值
    print(">>> 1. Parsing URDF Limits...")
    left_urdf_limits = parse_urdf_limits(Path(args.left_urdf))
    right_urdf_limits = parse_urdf_limits(Path(args.right_urdf))
    
    # 2. 遍历数据集提取极值
    print(f"\n>>> 2. Scanning Dataset: {args.dataset_dir} ...")
    dataset_path = Path(args.dataset_dir).expanduser().resolve()
    
    left_qpos_list = []
    right_qpos_list = []
    
    file_generator = dataset_path.rglob("low_dim_data.json")
    for json_path in tqdm(file_generator, desc="Reading Data", unit="file"):
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
                joints = data["robot_joints"]
                left_qpos_list.append(joints[7:27])
                right_qpos_list.append(joints[34:54])
        except Exception:
            pass

    if not left_qpos_list:
        print("No valid data found!")
        return

    # 转换为 numpy 数组以快速计算极值
    left_arr = np.array(left_qpos_list)
    right_arr = np.array(right_qpos_list)
    
    left_min = np.min(left_arr, axis=0)
    left_max = np.max(left_arr, axis=0)
    
    right_min = np.min(right_arr, axis=0)
    right_max = np.max(right_arr, axis=0)

    # 3. 对比并输出报告
    def print_report(side: str, data_min, data_max, urdf_limits):
        print(f"\n{'='*80}")
        print(f" PROBE REPORT: WUJI {side.upper()} HAND ")
        print(f"{'='*80}")
        print(f"{'Joint Name':<25} | {'URDF Limits':<20} | {'Dataset Min-Max':<20} | {'Status'}")
        print("-" * 80)
        
        joint_names = get_joint_names(side)
        
        clamped_count = 0
        for i, j_name in enumerate(joint_names):
            d_min = data_min[i]
            d_max = data_max[i]
            
            u_min, u_max = urdf_limits.get(j_name, (0.0, 0.0))
            
            # 判断是否超出极限
            underflow = d_min < u_min
            overflow = d_max > u_max
            
            status = []
            if underflow: status.append(f"UNDER ({d_min - u_min:.2f})")
            if overflow: status.append(f"OVER (+{d_max - u_max:.2f})")
            
            if status:
                status_str = "⚠️ CLIPPED: " + " & ".join(status)
                clamped_count += 1
            else:
                status_str = "✅ OK"
                
            urdf_str = f"[{u_min:>6.3f}, {u_max:>6.3f}]"
            data_str = f"[{d_min:>6.3f}, {d_max:>6.3f}]"
            
            print(f"{j_name:<25} | {urdf_str:<20} | {data_str:<20} | {status_str}")
            
        print("-" * 80)
        print(f"Summary: {clamped_count}/20 joints are experiencing data clipping.")

    print_report("left", left_min, left_max, left_urdf_limits)
    print_report("right", right_min, right_max, right_urdf_limits)

if __name__ == "__main__":
    main()