import os
import time
import torch
import argparse
import numpy as np
from prettytable import PrettyTable

def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark get_cost latency for LeWM (O(T^2) detection)")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to your lewm_epoch_X_object.ckpt")
    parser.add_argument("--batch_size", type=int, default=1, help="B: 场景数量 (推理时通常为1)")
    parser.add_argument("--num_candidates", type=int, default=16, help="N (或 S): MPC 生成的候选动作数量")
    parser.add_argument("--history_size", type=int, default=1, help="H: 输入的历史观测帧数")
    parser.add_argument("--act_dim", type=int, default=7, help="动作空间维度")
    # 核心：测试不同的推演步数，看耗时是线性增长还是指数爆炸
    parser.add_argument("--chunk_sizes", type=int, nargs="+", default=[5, 10, 20, 30, 40, 50], help="测试的未来推演步数")
    parser.add_argument("--num_warmup", type=int, default=3, help="预热次数 (消除 CUDA 初始化开销)")
    parser.add_argument("--num_trials", type=int, default=10, help="正式测速次数，取平均值")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()

@torch.no_grad()
def benchmark_get_cost():
    args = parse_args()
    device = args.device

    print(f"🚀 [Init] Loading LeWM Model from {args.ckpt_path}...")
    model = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    model.eval()

    # 如果有特定参数被冻结，确保都在 eval 模式
    for param in model.parameters():
        param.requires_grad = False

    print(f"📊 [Config] B={args.batch_size}, Candidates(N)={args.num_candidates}, History(H)={args.history_size}")
    
    # 准备输出表格
    table = PrettyTable()
    table.field_names = ["Chunk Size (Future Steps)", "Total Steps (H+T)", "Avg Latency (ms)", "Max Latency (ms)", "TPS (Steps/sec)"]

    for chunk_size in args.chunk_sizes:
        total_steps = args.history_size + chunk_size
        
        # 1. 构造 Dummy Info Dict (模拟真实的 5维输入格式 B, H, C, H, W)
        info_dict = {
            "pixels_global": torch.randn(args.batch_size, 1, args.history_size, 3, 224, 224, device=device),
            "pixels_wrist": torch.randn(args.batch_size, 1, args.history_size, 3, 224, 224, device=device),
            "prompt_emb": torch.randn(args.batch_size, 4096, device=device) # 模拟 T5/Gemma 语言指令
        }
        
        # 2. 构造候选动作 Tensor (B, N, Total_Steps, Act_Dim)
        action_candidates = torch.randn(args.batch_size, args.num_candidates, total_steps, args.act_dim, device=device)
        
        # 3. CUDA 预热阶段 (非常重要)
        print(f"🔥 Warming up for Chunk Size: {chunk_size}...")
        for _ in range(args.num_warmup):
            # 必须深拷贝字典，因为内部 rollout 可能会 inplace 修改
            dummy_info = {k: v.clone() for k, v in info_dict.items()}
            _ = model.get_cost(dummy_info, action_candidates)
            if device == "cuda":
                torch.cuda.synchronize()

        # 4. 正式测速阶段
        latencies = []
        for _ in range(args.num_trials):
            dummy_info = {k: v.clone() for k, v in info_dict.items()}
            
            if device == "cuda":
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            
            _ = model.get_cost(dummy_info, action_candidates)
            
            if device == "cuda":
                torch.cuda.synchronize()
                
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000.0) # 转换为毫秒 (ms)

        avg_latency = np.mean(latencies)
        max_latency = np.max(latencies)
        tps = (chunk_size * args.num_candidates * args.batch_size) / (avg_latency / 1000.0)

        table.add_row([
            f"{chunk_size}", 
            f"{total_steps}", 
            f"{avg_latency:.2f}", 
            f"{max_latency:.2f}", 
            f"{tps:.0f}"
        ])

    print("\n" + "="*50)
    print(" ⚡ LeWM get_cost() Performance Benchmark ⚡ ")
    print("="*50)
    print(table)
    print("="*50)
    
    print("\n💡 【数据诊断指南】")
    print("1. O(T) 线性增长：如果你看到 Chunk=10 是 50ms，Chunk=20 是 100ms，说明计算复杂度是健康的。")
    print("2. O(T^2) 二次方爆炸：如果你看到 Chunk=10 是 50ms，Chunk=20 是 200ms，Chunk=40 是 800ms...")
    print("   -> 这就是典型的 'Missing KV-Cache' 灾难！说明自回归每次都在做极其庞大的冗余计算。")

if __name__ == "__main__":
    benchmark_get_cost()