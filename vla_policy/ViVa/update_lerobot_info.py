import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np
import glob
import os
import json
from tqdm import tqdm

def process_and_register_dataset(data_dir: str):
    # ==========================================

    # ==========================================
    parquet_files = glob.glob(os.path.join(data_dir, "**/*.parquet"), recursive=True)
    print(f"🔍 找到 {len(parquet_files)} 个 Parquet 文件，开始重新计算 Advantage...")
    
    for pq_path in tqdm(parquet_files, desc="Calculating Advantage (Top 70%)"):
        

        try:
            table = pq.read_table(pq_path)
        except Exception as e:
            if "duplicate" in str(e).lower() or "unify" in str(e).lower():
                pf = pq.ParquetFile(pq_path)
                table = pf.read()
            else:
                raise e
                

        names = table.column_names
        seen = set()
        to_keep = []
        for i, name in enumerate(names):
            if name not in seen:
                to_keep.append(i)
                seen.add(name)
        if len(to_keep) < len(names):
            table = table.select(to_keep)

        if "model_prediction" not in table.column_names:
            print(f"\n⚠️ Skip: 'model_prediction' not found in {pq_path}")
            continue
            
        v_values = table.column("model_prediction").to_numpy()
        num_rows = len(v_values)
        adv = np.zeros(num_rows, dtype=np.float32)
        lookahead = 50
        

        for t in range(num_rows):
            if t + lookahead < num_rows:
                adv[t] = -float(lookahead) + v_values[t + lookahead] - v_values[t]
            else:
                adv[t] = -float(num_rows - 1 - t) + v_values[-1] - v_values[t]
                
        # ==========================================

        # ==========================================


        threshold = np.percentile(adv, 30)
        indicator = (adv > threshold).astype(np.int64)
        

        while "advantage_indicator" in table.column_names:
            table = table.remove_column(table.column_names.index("advantage_indicator"))
            
        table = table.append_column("advantage_indicator", pa.array(indicator, type=pa.int64()))
        pq.write_table(table, pq_path)

    print("\n✅ 所有 Parquet 文件的 Advantage (Top 70%) 重新计算和写入已完成！")

    # ==========================================

    # ==========================================
    info_path = os.path.join(data_dir, "meta", "info.json")
    if os.path.exists(info_path):
        with open(info_path, "r") as f:
            info_data = json.load(f)
            
        if "features" in info_data:
            if "prediction" not in info_data["features"]:
                info_data["features"]["prediction"] = {
                    "dtype": "float64",
                    "shape": [1],
                    "names": ["prediction"]
                }
            if "model_prediction" not in info_data["features"]:
                info_data["features"]["model_prediction"] = {
                    "dtype": "float64",
                    "shape": [1],
                    "names": ["model_prediction"]
                }
            if "advantage_indicator" not in info_data["features"]:
                info_data["features"]["advantage_indicator"] = {
                    "dtype": "int64",
                    "shape": [1],
                    "names": ["advantage_indicator"]
                }
                
            with open(info_path, "w") as f:
                json.dump(info_data, f, indent=4)
            print(f"🎉 Successfully updated {info_path}")
    else:
        print(f"❌ Error: info.json not found at {info_path}")


dataset_path = "/mnt/disk1/dataset/datasets_fr3_gripper/lerobot_format_rl"
process_and_register_dataset(dataset_path)