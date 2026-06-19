import os
import cv2
import random
import numpy as np
import pyarrow.parquet as pq
import av
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# ==========================================
# 1. 核心参数配置
# ==========================================
DATASET_DIR = "/mnt/disk1/dataset/datasets_fr3_gripper/lerobot_format_rl"
MAP_FILE = "/mnt/disk1/dataset/datasets_fr3_gripper/processed_episodes.txt"
OUTPUT_BASE_DIR = "/home/cyc/workspace/ViVa/result/ppt_visualizations"  # 新版本输出夹
NUM_SAMPLES = 500
NUM_WORKERS = 16
LOOKAHEAD_STEPS = 50

# 🌟 宽屏排版控制 (强制拉伸宽度以舒展 X 轴)
TARGET_WIDTH = 1280              # 强制拉宽到 1280 像素
PLOT_HEIGHT = 260                # 稍微加高图表面板，给悬浮箭头留出空间

# --- 学术级配色卡 (BGR格式) ---
COLOR_BG = (30, 30, 30)          
COLOR_CURVE_BG = (100, 100, 100) 
COLOR_CURVE_FG = (255, 255, 0)   # 当前走过的轨迹 (青色)
COLOR_POS = (100, 220, 100)      # 优效动作 (绿)
COLOR_NEG = (70, 70, 220)        # 次优动作 (红)

def draw_dashed_line(img, pt1, pt2, color, thickness=1, gap=5):
    """绘制极细的辅助虚线"""
    dist = ((pt1[0]-pt2[0])**2 + (pt1[1]-pt2[1])**2)**0.5
    if dist == 0: return
    pts = []
    for i in np.arange(0, dist, gap):
        r = i / dist
        x = int((pt1[0] * (1 - r) + pt2[0] * r))
        y = int((pt1[1] * (1 - r) + pt2[1] * r))
        pts.append((x, y))
    for i in range(0, len(pts)-1, 2):
        cv2.line(img, pts[i], pts[i+1], color, thickness, cv2.LINE_AA)

def draw_floating_arrow(img, pt1, pt2, color, thickness=2, gap=8, offset_y=40):
    """🌟 绘制悬浮在曲线上方的差值评估箭头"""
    # 悬浮的起点和终点
    float_pt1 = (pt1[0], pt1[1] - offset_y)
    float_pt2 = (pt2[0], pt2[1] - offset_y)
    
    # 1. 画两条向下的锚定虚线
    draw_dashed_line(img, float_pt1, pt1, color, thickness=1, gap=4)
    draw_dashed_line(img, float_pt2, pt2, color, thickness=1, gap=4)
    
    # 2. 画悬浮的主箭头 (虚线形式，更显高级)
    dist = ((float_pt1[0]-float_pt2[0])**2 + (float_pt1[1]-float_pt2[1])**2)**0.5
    if dist == 0: return
    pts = []
    for i in np.arange(0, dist, gap):
        r = i / dist
        x = int((float_pt1[0] * (1 - r) + float_pt2[0] * r))
        y = int((float_pt1[1] * (1 - r) + float_pt2[1] * r))
        pts.append((x, y))
    for i in range(0, len(pts)-1, 2):
        cv2.line(img, pts[i], pts[i+1], color, thickness, cv2.LINE_AA)
        
    # 箭头头部
    cv2.arrowedLine(img, float_pt1, float_pt2, color, thickness, cv2.LINE_AA, tipLength=12/dist)
    
    # 悬浮文字标注
    mid_x = (float_pt1[0] + float_pt2[0]) // 2
    mid_y = (float_pt1[1] + float_pt2[1]) // 2 - 10
    delta = pt2[1] - pt1[1] # y轴像素差，反映下降的陡峭程度
    cv2.putText(img, f"Eval Window", (mid_x - 30, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

def render_single_video(args):
    ep_idx, orig_path = args
    chunk_idx = ep_idx // 1000
    
    video_path = os.path.join(DATASET_DIR, f"videos/chunk-{chunk_idx:03d}/observation.images.main/episode_{ep_idx:06d}.mp4")
    parquet_path = os.path.join(DATASET_DIR, f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet")
    
    if not os.path.exists(video_path) or not os.path.exists(parquet_path):
        return False

    rel_path = orig_path.split("datasets_fr3_gripper/")[-1] if "datasets_fr3_gripper/" in orig_path else f"episode_{ep_idx}"
    out_vid_path = os.path.join(OUTPUT_BASE_DIR, rel_path + ".mp4")
    os.makedirs(os.path.dirname(out_vid_path), exist_ok=True)
    
    table = pq.read_table(parquet_path)
    if "model_prediction" not in table.column_names or "advantage_indicator" not in table.column_names:
        return False
        
    preds = table.column("model_prediction").to_numpy()
    advs = table.column("advantage_indicator").to_numpy()
    num_frames_data = len(preds)
    
    try:
        container = av.open(video_path)
        video_stream = container.streams.video[0]
        fps = float(video_stream.average_rate)
        if fps == 0 or np.isnan(fps): fps = 50.0 
        orig_v_width = video_stream.codec_context.width
        orig_v_height = video_stream.codec_context.height
    except Exception:
        return False
        
    # 🌟 视频按比例拉伸到目标宽度
    scale = TARGET_WIDTH / orig_v_width
    target_v_height = int(orig_v_height * scale)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_vid_path, fourcc, fps, (TARGET_WIDTH, target_v_height + PLOT_HEIGHT))
    
    # 动态 Y 轴留白 (给上方悬浮箭头留出足足 35% 的充足空间)
    min_p, max_p = np.min(preds), np.max(preds)
    pad_top = (max_p - min_p) * 0.35 if max_p > min_p else 2.0
    pad_bot = (max_p - min_p) * 0.10 if max_p > min_p else 1.0
    min_p, max_p = min_p - pad_bot, max_p + pad_top
    
    # 折线坐标映射
    points = []
    for i in range(num_frames_data):
        x = int(60 + (i / (num_frames_data - 1)) * (TARGET_WIDTH - 120))
        y = int(PLOT_HEIGHT - 30 - ((preds[i] - min_p) / (max_p - min_p)) * (PLOT_HEIGHT - 60))
        points.append((x, y))

    frame_iter = container.decode(video=0)
    for t in range(num_frames_data):
        try:
            av_frame = next(frame_iter)
            orig_frame = av_frame.to_ndarray(format='bgr24')
            # 🌟 强行放大画面尺寸
            frame = cv2.resize(orig_frame, (TARGET_WIDTH, target_v_height), interpolation=cv2.INTER_CUBIC)
        except (StopIteration, av.AVError):
            break 
            
        is_adv = (advs[t] == 1)
        status_color = COLOR_POS if is_adv else COLOR_NEG
        
        # 底部精致的极细状态指示条 (不再使用粗重的框)
        cv2.rectangle(frame, (0, target_v_height-8), (TARGET_WIDTH, target_v_height), status_color, -1)
        
        # ==================================
        # 数据域：画布与轨迹
        # ==================================
        canvas = np.full((PLOT_HEIGHT, TARGET_WIDTH, 3), COLOR_BG, dtype=np.uint8)
        
        # 0. 绘制 0点网格辅助线 (极细)
        y_zero = int(PLOT_HEIGHT - 30 - ((0 - min_p) / (max_p - min_p)) * (PLOT_HEIGHT - 60))
        if 0 <= y_zero <= PLOT_HEIGHT:
            cv2.line(canvas, (30, y_zero), (TARGET_WIDTH-30, y_zero), (60, 80, 60), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Task Complete (0)", (10, y_zero-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 150, 100), 1, cv2.LINE_AA)
            
        # 1. 绘制 N-Step 预测视界阴影区
        t_end = min(t + LOOKAHEAD_STEPS, num_frames_data - 1)
        x_start, x_end = points[t][0], points[t_end][0]
        
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x_start, 40), (x_end, PLOT_HEIGHT-20), (50, 50, 60), -1)
        cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0, canvas)
        
        # 视界边界极细虚线
        draw_dashed_line(canvas, (x_end, 40), (x_end, PLOT_HEIGHT-20), (100, 100, 100), thickness=1, gap=4)

        # 2. 绘制轨迹底纹与当前进度 (全面瘦身)
        pts_array = np.array(points, dtype=np.int32)
        cv2.polylines(canvas, [pts_array], isClosed=False, color=COLOR_CURVE_BG, thickness=1, lineType=cv2.LINE_AA)
        if t > 0:
            cv2.polylines(canvas, [pts_array[:t+1]], isClosed=False, color=COLOR_CURVE_FG, thickness=2, lineType=cv2.LINE_AA)
            
        # 🌟 3. 绘制 悬浮式评价箭头 (完美分离，再也不会和曲线黏在一起)
        draw_floating_arrow(canvas, points[t], points[t_end], status_color, thickness=2, gap=8, offset_y=35)
            
        # 4. 指示灯 (球体变小，更精致)
        cv2.circle(canvas, points[t_end], 3, (150,150,150), -1, cv2.LINE_AA)
        cv2.circle(canvas, points[t], 5, status_color, -1, cv2.LINE_AA)      
        cv2.circle(canvas, points[t], 2, (255, 255, 255), -1, cv2.LINE_AA)   
        
        # ==================================
        # UI 域：严谨的学术排版
        # ==================================
        cv2.putText(canvas, f"Value (Steps): {preds[t]:.1f}", (40, 30), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Frame: {t:03d} / {num_frames_data}", (40, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
        
        badge_title = "ACTION EVAL (50-Step Horizon):"
        badge_status = "OPTIMAL (CORRECTING)" if is_adv else "SUB-OPTIMAL"
        
        text_size = cv2.getTextSize(badge_status, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)[0]
        text_x = TARGET_WIDTH - text_size[0] - 60
        cv2.putText(canvas, badge_title, (text_x - 30, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, badge_status, (text_x, 50), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, status_color, 1, cv2.LINE_AA)
        
        final_frame = np.vstack((frame, canvas))
        out.write(final_frame)
        
    container.close()
    out.release()
    return True

def main():
    print("=" * 70)
    print("🎬 启动 宽屏学术级视界渲染引擎 (Widescreen Horizon Visualizer)")
    print("=" * 70)

    if not os.path.exists(MAP_FILE):
        return
        
    with open(MAP_FILE, 'r') as f:
        original_paths = [line.strip() for line in f.readlines() if line.strip()]
        
    total = len(original_paths)
    random.seed(2026)
    sample_indices = sorted(random.sample(range(total), min(NUM_SAMPLES, total)))
    tasks = [(idx, original_paths[idx]) for idx in sample_indices]
    
    print(f"🎯 已抽取 {len(tasks)} 条数据，启动拉伸渲染 ({NUM_WORKERS} Workers)...")

    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    success_count = 0
    
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(render_single_video, tasks), total=len(tasks), desc="Rendering"))
        success_count = sum(1 for r in results if r)

    print(f"🎉 大功告成！导出 {success_count} 个宽屏视频。目录: {os.path.abspath(OUTPUT_BASE_DIR)}")

if __name__ == "__main__":
    main()