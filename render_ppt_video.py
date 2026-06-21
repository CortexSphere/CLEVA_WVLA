import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from tqdm import tqdm
import matplotlib.font_manager as fm

# ================= 配置区 =================
SESSION_DIR = "/home/meituan/workspace/cleva_wvla/pipeline/8.start_robot_client/logs/session_1782040240"
OUT_VIDEO_PATH = os.path.join(SESSION_DIR, "academic_presentation_video.mp4")

# 学术风格配置：深色背景，使用类似 LaTeX 的数学字体
plt.style.use('dark_background')
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'
# =========================================

def draw_transparent_hud(img, text_lines, x, y, alpha=0.6):
    """在视频画面上绘制半透明的学术数据 HUD 面板"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    margin = 10
    line_height = 25
    
    # 计算面板尺寸
    max_width = 0
    for line in text_lines:
        (w, h), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_width = max(max_width, w)
    
    box_w = max_width + 2 * margin
    box_h = len(text_lines) * line_height + 2 * margin
    
    # 提取 ROI 并混合半透明黑色背景
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), (20, 20, 25), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    
    # 绘制文本
    for i, line in enumerate(text_lines):
        text_y = y + margin + (i + 1) * line_height - 5
        color = (200, 200, 200) # 默认浅灰
        if "Policy" in line or "CLEVA_WLVA" in line:
            color = (100, 200, 255) # 浅蓝
        elif "Q-Value" in line:
            color = (150, 255, 150) # 浅绿
            
        cv2.putText(img, line, (x + margin, text_y), font, font_scale, color, thickness)

def main():
    print(f"🎬 开始渲染学术风格展示视频...")
    
    # 1. 加载数据
    print("加载数据文件中...")
    bg_data = np.load(os.path.join(SESSION_DIR, "background_state.npz"))
    bg_timestamps = bg_data["timestamps"]
    
    inf_data = np.load(os.path.join(SESSION_DIR, "inference_log.npz"))
    inf_timestamps = inf_data["planning_timestamps"]
    traj_values = inf_data["trajectory_values"]  # Shape: (T_inf, Num_candidates)
    best_indices = inf_data["best_indices"].astype(int)     # Shape: (T_inf,)
    
    # 计算全局统计量
    best_vals_history = [traj_values[i, best_indices[i]] for i in range(len(inf_timestamps))]
    min_val, max_val = np.min(traj_values), np.max(traj_values)
    num_candidates = traj_values.shape[1]
    
    # 2. 初始化视频读取
    cap = cv2.VideoCapture(os.path.join(SESSION_DIR, "background_video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    vid_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 3. 初始化 Matplotlib 画布
    plot_width = 850
    dpi = 120
    fig = plt.figure(figsize=(plot_width / dpi, vid_height / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    
    # 调整网格纵向间距，防止重合
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1], hspace=0.55)
    ax_history = fig.add_subplot(gs[0, 0])
    ax_dist = fig.add_subplot(gs[1, 0])
    
    # 4. 初始化视频写入器
    out_width = vid_width + plot_width
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUT_VIDEO_PATH, fourcc, fps, (out_width, vid_height))
    
    print(f"🎥 分辨率: {out_width}x{vid_height} @ {fps}fps")
    inf_idx = -1
    
    # 学术配色方案
    COLOR_PRIMARY = '#4C72B0'    # 经典学术蓝
    COLOR_HIGHLIGHT = '#55A868'  # 柔和绿 (表示最优解)
    COLOR_BG_GRID = '#444444'

    for frame_idx in tqdm(range(min(total_frames, len(bg_timestamps))), desc="Rendering"):
        ret, frame = cap.read()
        if not ret:
            break
            
        current_time = bg_timestamps[frame_idx]
        new_inf_idx = np.searchsorted(inf_timestamps, current_time, side='right') - 1
        new_inf_idx = max(0, min(new_inf_idx, len(inf_timestamps) - 1))
        
        # --- 渲染右侧 Matplotlib 图表 ---
        if new_inf_idx != inf_idx or frame_idx == 0:
            inf_idx = new_inf_idx
            ax_history.clear()
            ax_dist.clear()
            
            # -------------------------------------------------------------
            # 上图：时间轴上的悲观价值函数演变
            # -------------------------------------------------------------
            ax_history.set_title(r"Temporal Evolution of Pessimistic Value $\max_{a} \hat{Q}_{\mathrm{pess}}(s_t, a)$", 
                                 fontsize=14, pad=10)
            
            x_hist = range(inf_idx + 1)
            y_hist = best_vals_history[:inf_idx + 1]
            ax_history.plot(x_hist, y_hist, color=COLOR_PRIMARY, linewidth=2.5, label='Optimal Action Return')
            ax_history.fill_between(x_hist, min_val, y_hist, color=COLOR_PRIMARY, alpha=0.15)
            ax_history.scatter(inf_idx, best_vals_history[inf_idx], 
                               color=COLOR_HIGHLIGHT, s=100, zorder=5, edgecolor='white', linewidth=1.5)
            
            ax_history.set_xlim(0, max(10, len(inf_timestamps)))
            ax_history.set_ylim(min_val - 0.2, max_val + 0.2)
            ax_history.set_xlabel(r"Decision Step $t$", fontsize=11, labelpad=4)
            ax_history.set_ylabel(r"Expected Return $\hat{Q}$", fontsize=11)
            ax_history.grid(True, linestyle=':', color=COLOR_BG_GRID, alpha=0.7)
            ax_history.legend(loc='upper left', frameon=False, fontsize=9)
            
            # -------------------------------------------------------------
            # 下图：当前步骤的世界模型候选者评估 (已删除红色虚线)
            # -------------------------------------------------------------
            ax_dist.set_title(r"Policy Confidence via Boltzmann Distribution at $t={}$".format(inf_idx), 
                              fontsize=14, pad=10)
            
            current_raw_vals = traj_values[inf_idx]
            best_id = best_indices[inf_idx]
            
            # 自适应温控机制
            raw_std = np.std(current_raw_vals)
            adaptive_tau = raw_std * 0.5 if raw_std > 1e-4 else 1.0
            
            max_raw = np.max(current_raw_vals)
            exp_vals = np.exp((current_raw_vals - max_raw) / adaptive_tau)
            current_probs = exp_vals / np.sum(exp_vals)
            
            colors = ['#555555'] * num_candidates
            colors[best_id] = COLOR_HIGHLIGHT
            
            bars = ax_dist.bar(range(num_candidates), current_probs, color=colors, alpha=0.85, edgecolor='black')
            
            # 在最优柱子上方标出具体概率百分比
            best_prob_str = f"{current_probs[best_id]*100:.1f}%"
            ax_dist.text(best_id, current_probs[best_id] + 0.03, 
                         best_prob_str, ha='center', va='bottom', color=COLOR_HIGHLIGHT, fontsize=11, fontweight='bold')
            
            ax_dist.set_xlim(-0.8, num_candidates - 0.2)
            ax_dist.set_ylim(0, 1.15)
            ax_dist.set_xlabel(r"Action Candidate Index $k \in \{1, \dots, N\}$", fontsize=11, labelpad=4)
            ax_dist.set_ylabel(r"Selection Probability $\pi(a_k|s)$", fontsize=11)
            ax_dist.grid(True, axis='y', linestyle=':', color=COLOR_BG_GRID, alpha=0.7)
            
            fig.subplots_adjust(top=0.92, bottom=0.12, left=0.12, right=0.95)
            
            canvas.draw()
            plot_img = np.asarray(canvas.buffer_rgba())[..., :3]
            plot_img_bgr = cv2.cvtColor(plot_img, cv2.COLOR_RGB2BGR)
        
        # --- 渲染左侧视频物理画面的 HUD ---
        current_best_val = best_vals_history[inf_idx] if inf_idx >= 0 else 0.0
        hud_lines = [
            f"[Execution State] t = {current_time:.2f}s",
            f"Active Plan Step: {inf_idx}",
            f"Control Mode: Joints",
            f"Policy: CLEVA_WLVA",
            f"Horizon (H): 25",
            f"Candidates (N): {num_candidates}",
            f"Current max Q-Value: {current_best_val:.3f}"
        ]
        draw_transparent_hud(frame, hud_lines, x=20, y=30, alpha=0.65)
        
        # 6. 拼合画面
        combined_frame = np.hstack((frame, plot_img_bgr))
        out.write(combined_frame)

    cap.release()
    out.release()
    plt.close('all')
    print(f"\n✅ 渲染完成！学术演示视频已保存至:\n{OUT_VIDEO_PATH}")

if __name__ == "__main__":
    main()