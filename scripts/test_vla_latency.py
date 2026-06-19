"""
VLA Model Inference Latency Benchmark
A standalone script to evaluate how MPC candidates (N) and denoising steps 
affect the total inference latency. Outputs a publication-ready plot.
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from termcolor import cprint

# 尝试导入你的 WebSocket 客户端
try:
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
except ImportError:
    cprint("[Warning] Could not import WebsocketClientPolicy. Make sure you run this from the project root.", "yellow")
    sys.exit(1)

def generate_dummy_example(prompt: str):
    """生成用于压测的伪造数据"""
    # 假设图像分辨率为 480x640，3通道，uint8格式 (根据你的实际预处理格式调整)
    dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_state = np.random.randn(7).astype(np.float32)
    
    return {
        "image": dummy_img,
        "wrist_image": dummy_img,  # 简化处理，使用相同维度
        "state": dummy_state,
        "prompt": prompt
    }

def setup_scientific_plot_style():
    """配置科研绘图风格 (类似 IEEE/CVPR 论文格式)"""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "lines.linewidth": 2.5,
        "lines.markersize": 8,
        "figure.dpi": 300,
        "grid.alpha": 0.5,
        "grid.linestyle": "--"
    })

def main():
    parser = argparse.ArgumentParser(description="Benchmark VLA Latency")
    parser.add_argument('--host', type=str, default="127.0.0.1", help="WebSocket Server Host")
    parser.add_argument('--port', type=int, default=2221, help="WebSocket Server Port")
    parser.add_argument('--warmup', type=int, default=5, help="Number of warmup iterations")
    parser.add_argument('--trials', type=int, default=10, help="Number of trials per configuration")
    parser.add_argument('--out_dir', type=str, default="./results", help="Directory to save plots")
    # 🌟 新增 CFG 引导系数
    parser.add_argument('--cfg_weight', type=float, default=1.5, help="CFG 引导系数")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    agent_dp = WebsocketClientPolicy(host=args.host, port=args.port)
    
    # 🌟 构造带有 Advantage 的测试 Prompt
    base_prompt = "[EXTRACT]: Open the SpongeBob box and take out the medium brown paper Luckin Coffee bag to the desk"
    cond_prompt = f"{base_prompt}. Advantage: positive".strip()
    uncond_prompt = base_prompt.strip()
    
    dummy_example = generate_dummy_example(cond_prompt)

    # --- 测试参数网格 ---
    # N: MPC 采样轨迹数
    N_list = [1, 4, 8, 16, 32]
    # steps: 扩散去噪步数
    steps_list = [5, 10]
    
    results = {step: [] for step in steps_list}

    # --- 1. 预热阶段 (消除 CUDA Context 初始化与懒加载耗时) ---
    cprint(f"🔥 Warming up the model for {args.warmup} iterations with CFG...", "cyan", attrs=['bold'])
    for i in range(args.warmup):
        _ = agent_dp.infer(
            dummy_example, 
            num_steps=10, 
            num_candidates=1,
            cfg_weight=args.cfg_weight,         # 🌟 注入 CFG
            uncond_prompt=uncond_prompt         # 🌟 注入 CFG
        )
    cprint("✅ Warmup complete.\n", "green")

    # --- 2. 压测阶段 ---
    cprint("🚀 Starting benchmark grid...", "cyan", attrs=['bold'])
    
    for steps in steps_list:
        for N in N_list:
            latencies = []
            cprint(f"Testing configuration: N={N:2d}, steps={steps:2d}", "yellow")
            
            # ================================================================
            # 🛡️ 核心修复：针对当前配置进行独占的【动态 Shape 冷启动热身】
            # ================================================================
            print("   ↳ ⏳ Detecting new shape / Running Triton Autotune...", end="", flush=True)
            try:
                # 这一次推理会吃掉所有的 torch.compile / Triton 编译卡顿
                _ = agent_dp.infer(
                    dummy_example,
                    prev_action_chunk=None,
                    inference_delay=0,
                    execute_horizon=25,
                    schedule="exp",
                    max_guidance_weight=5.0,
                    num_steps=steps,
                    num_candidates=N,
                    cfg_weight=args.cfg_weight,      # 🌟 注入 CFG
                    uncond_prompt=uncond_prompt      # 🌟 注入 CFG
                )
                print(" Done! (Kernel compiled)")
            except Exception as e:
                print(f" Failed! Error: {e}")
                continue

            # ================================================================
            # ⏱️ 正式纯净计时阶段 (此时 Triton 已经 Tune 完，算子全速前进)
            # ================================================================
            for t in range(args.trials):
                start_time = time.perf_counter()
                
                _ = agent_dp.infer(
                    dummy_example,
                    prev_action_chunk=None,
                    inference_delay=0,
                    execute_horizon=25,
                    schedule="exp",
                    max_guidance_weight=5.0,
                    num_steps=steps,
                    num_candidates=N,
                    cfg_weight=args.cfg_weight,      # 🌟 注入 CFG
                    uncond_prompt=uncond_prompt      # 🌟 注入 CFG
                )
                
                elapsed = (time.perf_counter() - start_time) * 1000.0  # ms
                latencies.append(elapsed)
                
            # 去除由于系统级网络抖动带来的最高和最低值后取平均
            if len(latencies) > 3:
                latencies.remove(max(latencies))
                latencies.remove(min(latencies))
            
            avg_latency = np.mean(latencies)
            std_latency = np.std(latencies)
            results[steps].append(avg_latency)
            
            cprint(f"   📊 Real Latency: {avg_latency:6.2f} ms (±{std_latency:5.2f} ms)\n", "green")

    # 保存原始数据
    with open(os.path.join(args.out_dir, "latency_data.json"), "w") as f:
        json.dump({"N_list": N_list, "results": results}, f, indent=4)

    # --- 3. 绘制科研配图 ---
    cprint("\n📊 Generating scientific plot...", "cyan", attrs=['bold'])
    setup_scientific_plot_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    markers = ['o', 's', '^', 'D', 'v']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, steps in enumerate(steps_list):
        ax.plot(N_list, results[steps], marker=markers[i % len(markers)], 
                color=colors[i % len(colors)], label=f'num_steps = {steps}',
                linewidth=2, markersize=8, markeredgecolor='white')

    # 图表装饰
    ax.set_xlabel('Number of Candidates ($N$)')
    ax.set_ylabel('End-to-End Inference Latency (ms)')
    ax.set_title('VLA Model Latency vs. MPC Configuration (with CFG)')
    
    # 设置刻度
    ax.set_xticks(N_list)
    ax.grid(True, which='both', axis='both', color='gray', linewidth=0.5)
    
    # 添加图例
    ax.legend(loc='upper left', frameon=True, shadow=True)
    
    # 调整布局并保存
    plt.tight_layout()
    png_path = os.path.join(args.out_dir, "mpc_latency_benchmark_cfg.png")
    pdf_path = os.path.join(args.out_dir, "mpc_latency_benchmark_cfg.pdf")
    
    plt.savefig(png_path)
    plt.savefig(pdf_path) # PDF格式适合插入 LaTeX 论文，矢量无损
    
    cprint(f"✅ Benchmark finished! Plot saved to {png_path} and {pdf_path}", "green", attrs=['bold'])

if __name__ == "__main__":
    main()