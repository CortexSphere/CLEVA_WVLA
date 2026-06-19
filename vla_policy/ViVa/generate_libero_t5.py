import os
import json
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader

# 引入官方 Wan2.2 的 T5 封装
from wan.modules.t5 import T5EncoderModel

class LiberoTaskDataset(Dataset):
    def __init__(self, jsonl_path, save_dir):
        """
        专门用于解析 LIBERO tasks.jsonl 的 Dataset
        """
        self.data_list = []
        os.makedirs(save_dir, exist_ok=True)
        
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                
                # 解析 jsonl
                task_info = json.loads(line.strip())
                task_id = task_info["task_index"]
                raw_content = task_info["task"].strip()
                
                # 官方的防空字符串保护逻辑
                if not raw_content:
                    content = "A two-hand robot is performing a task with grippers."
                else:
                    content = " ".join(raw_content.split())
                    
                # 拼接保存路径: libero_task_0.pt
                save_pth = os.path.join(save_dir, f"libero_task_{task_id}.pt")
                self.data_list.append((content, save_pth))

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # 返回 (文本内容, 保存路径)
        return self.data_list[idx]

def main():
    parser = argparse.ArgumentParser()
    # 默认指向你的 LIBERO 任务文件
    parser.add_argument("--jsonl_path", type=str, default="/mnt/disk1/dataset/libero_plus/meta/tasks.jsonl")
    # 默认输出到你的 t5_embeddings 文件夹
    parser.add_argument("--save_dir", type=str, default="/mnt/ssd1/home/cyc/workspace/ViVa/t5_embeddings/libero_plus")
    parser.add_argument("--device", type=str, default="cuda:0")
    # 默认 Wan2.2 权重路径 (请确认你的服务器上这个路径是否正确)
    parser.add_argument("--wan_path", type=str, default="weights/Wan2.2-TI2V-5B")
    
    args = parser.parse_args()

    print(f"📖 正在解析任务列表: {args.jsonl_path}")
    dataset = LiberoTaskDataset(args.jsonl_path, args.save_dir)
    print(f"📊 总共发现 {len(dataset)} 个任务需要处理。")

    # 配置官方模型路径
    ckpt = os.path.join(args.wan_path, "models_t5_umt5-xxl-enc-bf16.pth")
    tok = os.path.join(args.wan_path, "google/umt5-xxl")
    
    print(f"🚀 Loading UMT5-XXL model to {args.device}...")
    
    # 严格按照官方参数初始化
    t5_model = T5EncoderModel(
        text_len=512,
        dtype=torch.bfloat16,
        device=args.device,
        checkpoint_path=ckpt,
        tokenizer_path=tok,
    )
    t5_model.model.eval()

    # 数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=16, # LIBERO 只有40句话，16的Batch Size瞬间就能跑完
        shuffle=False,  
        num_workers=4,
        pin_memory=True,  
        drop_last=False  
    )

    print("⚡ Starting inference and saving .pt files...")
    with torch.no_grad():  
        for batch_texts, batch_save_paths in tqdm(dataloader):
            texts_list = list(batch_texts)
            try:
                # 调用官方的 forward 提取特征
                context = t5_model(texts_list, args.device)
                
                # 处理不同设备返回的格式
                if isinstance(context, torch.Tensor):
                    context = context.cpu()
                elif isinstance(context, list):  
                    context = [c.cpu() for c in context]

                # 保存为单独的 .pt 文件
                for i, emb in enumerate(context):
                    torch.save(emb.clone(), batch_save_paths[i])

            except Exception as e:
                print(f"❌ Error processing batch starting with {batch_save_paths[0]}: {e}")
                continue
                
    print(f"🎉 所有 {len(dataset)} 个特征提取完毕！请查看 {args.save_dir}")

if __name__ == "__main__":
    main()