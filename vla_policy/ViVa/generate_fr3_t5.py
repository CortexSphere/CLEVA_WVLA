import os
import json
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from wan.modules.t5 import T5EncoderModel

class FR3TaskDataset(Dataset):
    def __init__(self, jsonl_path, save_dir):
        self.data_list = []
        os.makedirs(save_dir, exist_ok=True)
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                task_info = json.loads(line.strip())
                task_id = task_info["task_index"]
                raw_content = task_info["task"].strip()
                content = " ".join(raw_content.split()) if raw_content else "A two-hand robot is performing a task with grippers."
                
                # 保存为 fr3_task_X.pt
                save_pth = os.path.join(save_dir, f"fr3_task_{task_id}.pt")
                self.data_list.append((content, save_pth))

    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx): return self.data_list[idx]

def main(args):
    print(f"📖 解析任务列表: {args.jsonl_path}")
    dataset = FR3TaskDataset(args.jsonl_path, args.save_dir)
    ckpt = os.path.join(args.wan_path, "models_t5_umt5-xxl-enc-bf16.pth")
    tok = os.path.join(args.wan_path, "google/umt5-xxl")
    
    print(f"🚀 Loading UMT5-XXL model on {args.device}...")
    t5_model = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=args.device, checkpoint_path=ckpt, tokenizer_path=tok)
    t5_model.model.eval()

    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)

    print(f"⚡ Starting inference and saving .pt files to {args.save_dir}...")
    with torch.no_grad():  
        for batch_texts, batch_save_paths in tqdm(dataloader):
            texts_list = list(batch_texts)
            try:
                context = t5_model(texts_list, args.device)
                if isinstance(context, torch.Tensor): context = context.cpu()
                elif isinstance(context, list): context = [c.cpu() for c in context]
                for i, emb in enumerate(context):
                    torch.save(emb.clone(), batch_save_paths[i])
            except Exception as e:
                print(f"❌ Error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl_path", type=str, required=True, help="Path to tasks.jsonl")
    parser.add_argument("--save_dir", type=str, required=True, help="Dir to save T5 embeddings")
    parser.add_argument("--wan_path", type=str, default="weights/Wan2.2-TI2V-5B")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    main(args)