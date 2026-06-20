import os
import h5py
import numpy as np
import cv2
import torch
import argparse
import random
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
from tqdm import tqdm

# ================= 美化 Matplotlib 全局配置 (科研级配色) =================
plt.rcParams['figure.facecolor'] = '#F8F9FA'
plt.rcParams['axes.facecolor'] = '#FFFFFF'
plt.rcParams['axes.edgecolor'] = '#DEE2E6'
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.color'] = '#E9ECEF'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.8
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
# 预设高级科研配色
COLOR_GT = "#868E96"        # 冷灰色 (真实轨迹)
COLOR_CTX = "#20C997"       # 青绿色 (上下文/观察期)
COLOR_PRED = "#FF6B6B"      # 珊瑚红 (预测均值)
COLOR_UNCERT = "#FFA8A8"    # 浅红色 (不确定性区间)
COLOR_EXEC = "#4DABF7"      # 亮蓝色 (当前执行指针)
COLOR_TRUE_END = "#5C7CFA"  # 靛蓝色 (真实终点)
COLOR_PRED_END = "#E599F7"  # 浅紫色 (预测终点)
# =========================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VLA & LeWM in Action Chunking Mode")
    parser.add_argument("--h5_path", type=str, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--action_stats", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./eval_renders_chunking")
    parser.add_argument("--num_samples", type=int, default=3)
    
    # 核心架构参数
    parser.add_argument("--context_frames", type=int, default=1, help="每次规划时实际观看的画面帧数 (T)")
    parser.add_argument("--latent_memory", type=int, default=3, help="JEPA 潜空间自回归最大窗口 (HS)")
    parser.add_argument("--chunk_size", type=int, default=25, help="推演并执行的动作步数 (Horizon)")
    parser.add_argument("--mc_samples", type=int, default=8, help="蒙特卡洛采样数，用于绘制不确定性区间")
    
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()

def load_action_stats(stats_path, device):
    if stats_path and os.path.exists(stats_path):
        stats = torch.load(stats_path, map_location=device)
        return stats['mean'], stats['std']
    return None, None

def preprocess_images_for_model(images_np, device):
    # images_np: (T, H, W, C)
    img_tensor = torch.from_numpy(images_np).float() / 255.0
    img_tensor = img_tensor.permute(0, 3, 1, 2) # (T, C, H, W)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    return (img_tensor.to(device) - mean) / std

def fig_to_numpy(fig):
    fig.canvas.draw()
    img_rgba = np.asarray(fig.canvas.buffer_rgba())
    img = img_rgba[:, :, :3]
    plt.close(fig)
    return img

@torch.no_grad()
def evaluate_chunking_trajectory(args, model, h5f, traj_key, act_mean, act_std):
    print(f"🔄 正在处理轨迹: {traj_key} (Chunk={args.chunk_size}, MC={args.mc_samples})...")
    
    grp = h5f[traj_key]
    raw_pixels_global = grp['pixels_global'][:]
    raw_pixels_wrist = grp['pixels_wrist'][:]
    raw_actions = grp['action'][:]
    raw_values = grp['value'][:]
    prompt_emb = grp['prompt_emb'][:]
    
    T_total = len(raw_actions)
    C_Frames = args.context_frames  
    L_Mem = args.latent_memory      
    Chunk = args.chunk_size         
    
    if T_total <= C_Frames + Chunk:
        print(f"⚠️ 轨迹长度过短，跳过。")
        return

    out_video_path = Path(args.output_dir) / f"{traj_key}_research_eval.mp4"
    frame_h, frame_w, _ = raw_pixels_global[0].shape
    
    # 画布尺寸计算
    plot_w = frame_w * 2  
    plot_h = 480          # 增加高度以容纳更专业的图例
    canvas_w = plot_w
    canvas_h = frame_h + plot_h
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_vid = cv2.VideoWriter(str(out_video_path), fourcc, 10.0, (canvas_w, canvas_h))
    
    gt_values = np.squeeze(raw_values)
    
    # 状态寄存器
    last_plan_t = -1
    current_pred_q_mean = None
    current_pred_q_std = None
    current_time_axis = None
    
    history_target_time = []
    history_pred_horizon_q = []
    history_true_horizon_q = []
    
    y_min, y_max = np.min(gt_values), np.max(gt_values)
    y_pad = (y_max - y_min) * 0.15 + 1e-3
    
    # 逐帧渲染
    for t in tqdm(range(C_Frames, T_total), desc="World Model Eval", leave=False):
        
        # 🌟 1. 世界模型推演阶段 (仅在 Chunk 起点触发)
        if (t - C_Frames) % Chunk == 0:
            if t + Chunk > T_total:
                break 
            
            ctx_start = t - C_Frames
            ctx_end = t
            fut_end = t + Chunk
            
            # 提取数据
            context_global = raw_pixels_global[ctx_start:ctx_end]
            context_wrist = raw_pixels_wrist[ctx_start:ctx_end]
            actions_window = raw_actions[ctx_start:fut_end]
            
            # 🎯 核心对齐：完美复刻 CLEVA_WVLA 的安全 6D 张量构造 (B=1, S=1, T, C, H, W)
            img_g_t = preprocess_images_for_model(context_global, args.device).unsqueeze(0).unsqueeze(0)
            img_w_t = preprocess_images_for_model(context_wrist, args.device).unsqueeze(0).unsqueeze(0)
            info_dict = {"pixels_global": img_g_t, "pixels_wrist": img_w_t}
            
            # 动作处理 (B=1, S=1, Total_T, Act_Dim)
            actions_t = torch.from_numpy(actions_window).float().to(args.device)
            if act_mean is not None and act_std is not None:
                actions_t = (actions_t - act_mean) / (act_std + 1e-6)
            actions_t = actions_t.unsqueeze(0).unsqueeze(0) 
            
            # 提取语言指令特征 (B=1, D)
            prompt_t = torch.from_numpy(prompt_emb[0]).float().to(args.device).unsqueeze(0)

            # 🚀 调用 Rollout，激活 MC 采样以获取认知不确定性 (Epistemic Uncertainty)
            out_info = model.rollout(
                info=info_dict, 
                action_sequence=actions_t, 
                prompt_emb=prompt_t,
                history_size=L_Mem, 
                num_samples=args.mc_samples, # 默认 8
                risk_penalty=0.5
            )
            
            # 提取推演出的均值和标准差 (剥离 B 和 S 维度)
            # q_values 这里已经是 q_mean - penalty * std，为了画图，我们可以分开取
            # 由于你的 rollout 返回了 q_values 和 q_std，我们直接利用它们
            current_pred_q_mean = out_info["q_values"].squeeze(0).squeeze(0).cpu().numpy()[:Chunk]
            
            if "q_std" in out_info:
                current_pred_q_std = out_info["q_std"].squeeze(0).squeeze(0).cpu().numpy()[:Chunk]
            else:
                current_pred_q_std = np.zeros_like(current_pred_q_mean)

            current_time_axis = range(t, t + Chunk)
            last_plan_t = t
            
            # 记录 Chunk 终点用于评估预测偏差
            eval_time = t + Chunk - 1
            history_target_time.append(eval_time)
            history_pred_horizon_q.append(current_pred_q_mean[-1])
            history_true_horizon_q.append(gt_values[eval_time])
            
        if last_plan_t == -1: 
            continue
            
        # ================= 2. 画面组装阶段 =================
        img_g = cv2.cvtColor(raw_pixels_global[t], cv2.COLOR_RGB2BGR)
        img_w = cv2.cvtColor(raw_pixels_wrist[t], cv2.COLOR_RGB2BGR)
        cameras_row = np.hstack((img_g, img_w))
        
        # 🌟 构建专业科研图表
        fig, ax = plt.subplots(figsize=(plot_w/100, plot_h/100), dpi=100)
        
        # 背景：真实全局 Q 值
        ax.plot(range(T_total), gt_values, color=COLOR_GT, linestyle="--", linewidth=1.8, alpha=0.7, label="Ground Truth V(s)")
        
        # 视觉化：观测上下文窗口
        ax.axvspan(last_plan_t - C_Frames, last_plan_t, color=COLOR_CTX, alpha=0.15)
        ax.axvline(x=last_plan_t, color=COLOR_CTX, linestyle='-', linewidth=2, label="Observation Context ($s_0$)")
        
        # 视觉化：未来推演均值与不确定性区间 (Epistemic Uncertainty)
        ax.plot(current_time_axis, current_pred_q_mean, color=COLOR_PRED, linewidth=2.5, label=f"Predicted Mean Q (Horizon={Chunk})")
        ax.fill_between(
            current_time_axis, 
            current_pred_q_mean - current_pred_q_std, 
            current_pred_q_mean + current_pred_q_std, 
            color=COLOR_UNCERT, alpha=0.4, label="Epistemic Uncertainty ($\pm 1\sigma$)"
        )
        
        # 动态执行指针
        ax.axvline(x=t, color=COLOR_EXEC, linestyle=':', linewidth=3, label="Current Execution Step")
        
        # 终点偏差追踪 (Model Drift)
        if len(history_target_time) > 1:
            ax.plot(history_target_time, history_pred_horizon_q, color=COLOR_PRED_END, linewidth=2, marker='o', markersize=4, label="Pred Horizon State")
            ax.plot(history_target_time, history_true_horizon_q, color=COLOR_TRUE_END, linewidth=2, marker='s', markersize=4, label="True Horizon State")
            ax.fill_between(history_target_time, history_pred_horizon_q, history_true_horizon_q, color=COLOR_PRED_END, alpha=0.1)
        
        steps_executed = t - last_plan_t
        ax.set_title(f"LeWM Latent Rollout Evaluation (Execution Step: {steps_executed}/{Chunk})", fontsize=14, fontweight='bold', color='#343A40', pad=12)
        ax.set_xlabel("Environment Steps", fontsize=12, fontweight='bold', color='#495057')
        ax.set_ylabel("Pessimistic Value Estimate (Q)", fontsize=12, fontweight='bold', color='#495057')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#ADB5BD')
        ax.spines['bottom'].set_color('#ADB5BD')
        
        # 动态 Y 轴缩放
        current_max = max(y_max, np.max(current_pred_q_mean + current_pred_q_std))
        current_min = min(y_min, np.min(current_pred_q_mean - current_pred_q_std))
        ax.set_ylim(current_min - y_pad, current_max + y_pad)
        
        # 高级图例排版
        ax.legend(
            loc="upper center", 
            bbox_to_anchor=(0.5, -0.22),  
            ncol=3,                       
            fontsize=9,                   # 稍微调小字体，防止横向爆框
            frameon=True, 
            edgecolor='#DEE2E6', 
            facecolor='#FFFFFF',
            columnspacing=0.5,            # 🌟 关键：大幅压缩列间距
            handletextpad=0.3             # 🌟 关键：压缩图例图标与文字间距
        )
        
        # 2. 调整布局：将 left 和 right 边界往外扩，让图表“撑开”
        # left=0.04 (紧贴左侧), right=0.98 (紧贴右侧)
        plt.subplots_adjust(left=0.04, right=0.96, top=0.88, bottom=0.38)
        
        plot_img = fig_to_numpy(fig)
        plot_img = cv2.cvtColor(plot_img, cv2.COLOR_RGB2BGR)
        if plot_img.shape[:2] != (plot_h, plot_w):
            plot_img = cv2.resize(plot_img, (plot_w, plot_h))
            
        canvas = np.vstack((cameras_row, plot_img))
        
        # ================= 3. 专业级 OSD (On-Screen Display) 装饰 =================
        overlay = canvas.copy()
        # 绘制半透明黑色 HUD 挡板
        cv2.rectangle(overlay, (15, 15), (600, 80), (20, 25, 30), -1)
        cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
        
        # 文本渲染
        font = cv2.FONT_HERSHEY_SIMPLEX
        if t == last_plan_t:
            cv2.putText(canvas, f"SYSTEM: LATENT RE-PLANNING (s_0)", (30, 45), font, 0.8, (151, 201, 32), 2)
            cv2.putText(canvas, f"MC SAMPLES: {args.mc_samples} | HORIZON: {Chunk}", (30, 70), font, 0.5, (200, 200, 200), 1)
        else:
            cv2.putText(canvas, f"SYSTEM: OPEN-LOOP EXECUTION", (30, 45), font, 0.8, (255, 171, 77), 2)
            cv2.putText(canvas, f"STEP: {steps_executed}/{Chunk} | AWAITING RE-PLAN", (30, 70), font, 0.5, (200, 200, 200), 1)
        
        out_vid.write(canvas)
        
    out_vid.release()
    print(f"✅ 科研展示级评估视频已保存至: {out_video_path}")

def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    h5f = h5py.File(args.h5_path, "r")
    traj_keys = [k for k in h5f.keys() if k.startswith("traj_")]
    
    num_samples = min(args.num_samples, len(traj_keys))
    sampled_trajs = random.sample(traj_keys, num_samples)
    
    act_mean, act_std = load_action_stats(args.action_stats, args.device)
    
    print(f"🚀 加载世界模型: {args.ckpt_path} ...")
    model = torch.load(args.ckpt_path, map_location=args.device, weights_only=False)
    model.eval()
    
    for traj in sampled_trajs:
        evaluate_chunking_trajectory(args, model, h5f, traj, act_mean, act_std)
        
    h5f.close()
    print("🎉 所有评估任务执行完毕！")

if __name__ == "__main__":
    main()