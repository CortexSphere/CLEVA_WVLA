"""
VLA Real-World Automated Benchmark Pipeline (Async + PT2 Fusion + Autonomous Rollout Record)
A script for automated VLA policy execution sweeping through basic and advanced benchmark suites.
Features background execution, smooth PT2 action chunk fusion, auto-recording, and Breakpoint Resume.
"""

import os
import sys
import random
import re

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import time
import math
import yaml
import json
import cv2
import argparse
import threading
import concurrent.futures
import multiprocessing as mp
import numpy as np
from collections import deque
from multiprocessing.managers import SharedMemoryManager
from termcolor import cprint

from real_world.utils.robot_env import MultimodalRobotEnv
from real_world.utils.precise_sleep import precise_wait
from real_world.utils.keystroke_counter import KeystrokeCounter, KeyCode

# 引入数据录制、UI组件与 PT2 滤波器
from real_world.utils.data_record_utils import DataRecorder, ImageDisplayer
from real_world.utils.filter_algorithm import PT2Filter

# 引入基础和进阶 Prompt 生成器
from benchmark.prompts import get_obj_description, get_task_instruction, get_advanced_instruction
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 5000
SERVER_PORT = 2221
DIM_ACTION = 32      
HORIZON = 50         
EXECUTE_HORIZON = 25  # 每次下发的固定物理帧数

# --- 调试日志系统初始化 ---
DEBUG_LOG_FILE = os.path.join(current_dir, f"pt2_pipeline_trace_{int(time.time())}.log")
T0_GLOBAL = None  

def log_trace(module, msg):
    global T0_GLOBAL
    if T0_GLOBAL is None:
        t_str = "[Pre-Init]"
    else:
        t_str = f"[T0+{(time.time() - T0_GLOBAL):.4f}s]"
    formatted_msg = f"{t_str} [{module}] {msg}"
    print(formatted_msg)
    with open(DEBUG_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted_msg + "\n")

def preprocess_image(image):
    return image

class ActionQueue:
    """Thread-safe queue with built-in PT2 dynamics for Action Chunk Fusion"""
    def __init__(self, dt, f_cut=4.0):
        self.queue = deque()
        self.lock = threading.Lock()
        self.last_popped_action = None  
        self.dt = dt
        self.f_cut = f_cut
        self.pt2 = None

    def get(self):
        with self.lock:
            if self.queue:
                item = self.queue.popleft()
                self.last_popped_action = item[0]  
                return item
            else:
                return None

    def merge(self, now_actions: np.ndarray, scheduled_times):
        assert now_actions.shape[0] == len(scheduled_times)
        now_actions = np.copy(now_actions) 
        
        with self.lock:
            if len(now_actions) > 0:
                start_action = None
                
                # 寻找融合的物理锚点
                if self.queue:
                    start_action = self.queue[0][0]
                elif self.last_popped_action is not None:
                    start_action = self.last_popped_action

                if start_action is not None:
                    if self.pt2 is None:
                        self.pt2 = PT2Filter(initial_pos=start_action, f_cut=self.f_cut, dt=self.dt)
                    else:
                        self.pt2.pos = np.array(start_action, dtype=np.float64)
                        
                    for i in range(len(now_actions)):
                        now_actions[i] = self.pt2.update(now_actions[i])
                else:
                    if len(now_actions) > 0:
                        self.pt2 = PT2Filter(initial_pos=now_actions[0], f_cut=self.f_cut, dt=self.dt)

            old_len = len(self.queue)
            self.queue = deque((np.copy(now_actions[i]), scheduled_times[i]) 
                               for i in range(now_actions.shape[0]))
            return old_len

def parse_cfg_value(val, default):
    if val is None: return default
    if isinstance(val, str):
        try: return eval(val)
        except Exception: return val
    return val

def str2bool(v):
    if isinstance(v, bool): return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'): return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'): return False
    else: raise argparse.ArgumentTypeError('Boolean value expected.')

def get_args():
    parser = argparse.ArgumentParser(description="Automated VLA Rollout Pipeline (Async + PT2)")
    parser.add_argument('--config', type=str, required=True, help="Path to hardware YAML config")
    parser.add_argument('--suite', type=str, choices=['basic', 'advanced', 'all'], default='all', help="Which benchmark suite to run")
    parser.add_argument('--headless', type=str2bool, default=False, help="Disable cv2.imshow for SSH environments.")
    parser.add_argument('--base_dir', type=str, default='/home/meituan/policy_env/datasets_fr3_gripper/Autonomous_Rollouts', help="Dataset root directory")
    parser.add_argument('--resume', type=str2bool, default=True, help="Enable breakpoint resume to skip completed trials.")
    return parser.parse_args()

def generate_benchmark_suite(suite_type="all", trials_per_case=5):
    flat_list = []
    
    if suite_type in ["basic", "all"]:
        for obj_id in range(1, 9):
            for t in range(1, trials_per_case + 1):
                # 动态生成一组随机推荐位姿用于 setup 提示
                obj_pose = random.randint(1, 5)
                box_pose = random.randint(1, 2)
                
                # 先插入 Task 1
                flat_list.append({
                    "category": "Basic_Task1", "task": "task1", "obj": str(obj_id), 
                    "setup": f"物体放置位姿(推荐): {obj_pose}, 箱子放置位姿(推荐): {box_pose}",
                    "trial_num": t, "trials_per_case": trials_per_case,
                    "pose_tag": "default"  # <--- 修复：固定为 "default"，脱离随机数
                })
                # 紧接着插入 Task 2
                flat_list.append({
                    "category": "Basic_Task2", "task": "task2", "obj": str(obj_id), 
                    "setup": f"请将物体 {obj_id} 放入箱子内并盖上, 参考位姿: {obj_pose}, 箱子放置位姿: {box_pose}",
                    "trial_num": t, "trials_per_case": trials_per_case,
                    "pose_tag": "default"  # <--- 修复：固定为 "default"
                })
                
    if suite_type in ["advanced", "all"]:
        adv_cases = []
        distractor_groups = [
            ("1", ["1", "2"]), ("2", ["1", "2"]),
            ("3", ["3", "4", "5"]), ("4", ["3", "4", "5"]), ("5", ["3", "4", "5"]),
            ("6", ["6", "7", "8", "1"]), ("7", ["6", "7", "8", "1"]), 
            ("8", ["6", "7", "8", "1"]), ("1", ["6", "7", "8", "1"])
        ]
        for target, group in distractor_groups:
            adv_cases.append({
                "category": "Adv_Distractor", "task": "distractor", "obj": [target], 
                "distractors": group, "setup": f"在 {group} 中选择 {target}。所有物品和箱子均使用一号位姿。"
            })
            
        seq_groups = [["1", "4"], ["2", "3"], ["5", "6"], ["7", "8"]]
        for group in seq_groups:
            adv_cases.append({
                "category": "Adv_Sequential", "task": "sequential", "obj": group, 
                "setup": f"依次收纳 {group}。所有物品和箱子均使用一号位姿。"
            })
            
        for obj_id in range(1, 9):
            adv_cases.append({
                "category": "Adv_Composite", "task": "composite", "obj": [str(obj_id)], 
                "setup": f"将 {obj_id} 放入后立刻拿出。所有物品和箱子均使用一号位姿。"
            })
            
        for case in adv_cases:
            for t in range(1, trials_per_case + 1):
                flat_list.append({**case, "trial_num": t, "trials_per_case": trials_per_case, "pose_tag": "default"})
                
    return flat_list

def get_latest_episode_number(path):
    if not os.path.exists(path): return 0
    episodes = [int(f.split("_")[1]) for f in os.listdir(path) if f.startswith("episode_") and os.path.isdir(os.path.join(path, f))]
    return max(episodes) if episodes else 0

def save_eval_episode_thread(episode_dir, temp_data, trial_info, prompt, record_dt, env=None):
    try:
        start_t = time.time()
        v_dir = os.path.join(episode_dir, "video")
        d_dir = os.path.join(episode_dir, "data")
        os.makedirs(v_dir, exist_ok=True)
        os.makedirs(d_dir, exist_ok=True)

        metadata = {
            "trial_info": trial_info,
            "prompt": prompt,
            "total_frames": len(temp_data),
            "dt": record_dt,
            "mode": "Async_PT2_Pipeline"
        }
        with open(os.path.join(episode_dir, "episode_metadata.json"), 'w', encoding="utf-8") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)

        if temp_data:
            fps = int(1.0 / record_dt)
            writers = {}
            if len(temp_data[0]['camera_ids']) > 0:
                for cam_idx, cam_id in enumerate(temp_data[0]['camera_ids'], 1):
                    h, w = temp_data[0][f'rgb_{cam_id}'].shape[:2]
                    writers[f'rgb_{cam_id}'] = cv2.VideoWriter(os.path.join(v_dir, f"rgb{cam_idx}.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

            enable_tac_render = ('tactile_shear' in temp_data[0] and env is not None and getattr(env, 'tactile', None) is not None)
            if enable_tac_render:
                writers['tac_shear'] = cv2.VideoWriter(os.path.join(v_dir, "tactile_shear.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), fps, (320, 240))
                writers['tac_depth'] = cv2.VideoWriter(os.path.join(v_dir, "tactile_depth.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), fps, (320, 240))

            for frame in temp_data:
                for cid in frame['camera_ids']:
                    writers[f'rgb_{cid}'].write(cv2.cvtColor(frame[f'rgb_{cid}'], cv2.COLOR_RGB2BGR))
                if enable_tac_render:
                    shear_img, depth_img = env.tactile.render(frame['tactile_shear'], frame['tactile_depth'])
                    writers['tac_shear'].write(shear_img)
                    writers['tac_depth'].write(depth_img)

            for w in writers.values(): w.release()

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as exe:
                def save_frame(idx, fd):
                    fdir = os.path.join(d_dir, f"frame_{idx:06d}")
                    os.makedirs(fdir, exist_ok=True)
                    with open(os.path.join(fdir, "timestamp.txt"), 'w') as f: f.write(str(fd['timestamp']))
                    with open(os.path.join(fdir, "low_dim_data.json"), 'w') as f:
                        json.dump({'robot_joints': fd['robot_joints'].tolist(), 'robot_eef': fd['robot_eef'].tolist(), 'action_joints': fd['action_joints'].tolist()}, f)
                    for ci, cid in enumerate(fd['camera_ids'], 1):
                        if f'depth_{cid}' in fd: cv2.imwrite(os.path.join(fdir, f"depth{ci}_raw.png"), fd[f'depth_{cid}'])
                exe.map(save_frame, range(len(temp_data)), temp_data)
        
        cprint(f"✅ [Success] 自动保存完毕 (耗时: {time.time()-start_t:.2f}s) -> {episode_dir}", 'green')
    except Exception as e:
        cprint(f"❌ [Error] 数据保存失败: {e}", 'red', attrs=['bold'])

def main():
    args = get_args()
    
    with open(DEBUG_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=== VLA Async PT2 Automated Pipeline Trace Log ===\n")
        
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
        
    cam_ids = parse_cfg_value(cfg.get('camera_ids', '[]'), [])
    wrist_cam = cam_ids[0]
    main_cam = cam_ids[1] if len(cam_ids) > 1 else cam_ids[0]
    arm_type = cfg.get('arm_type', 'FR3')
    
    arm_kwargs = {}
    if arm_type in ['MarvinArm', 'DualMarvinArm']:
        arm_kwargs = {
            'control_mode': cfg.get('marvin_control_mode', 1),
            'vel_ratio': cfg.get('marvin_vel_ratio', 100),
            'acc_ratio': cfg.get('marvin_acc_ratio', 100),
            'k_params': parse_cfg_value(cfg.get('marvin_k_params'), None),
            'd_params': parse_cfg_value(cfg.get('marvin_d_params'), None),
            'kine_cfg': cfg.get('kine_cfg', ''),
        }
        if arm_type == 'DualMarvinArm':
            arm_kwargs.update({
                'tool_kine_l': parse_cfg_value(cfg.get('marvin_tool_kine_l'), None),
                'tool_kine_r': parse_cfg_value(cfg.get('marvin_tool_kine_r'), None),
                'tool_dyn_l': parse_cfg_value(cfg.get('marvin_tool_dyn_l'), None),
                'tool_dyn_r': parse_cfg_value(cfg.get('marvin_tool_dyn_r'), None),
            })
        else:
            arm_kwargs.update({
                'arm_id': cfg.get('arm_id', 'B'),
                'tool_kine': parse_cfg_value(cfg.get('marvin_tool_kine_l' if cfg.get('arm_id') == 'A' else 'marvin_tool_kine_r'), None),
                'tool_dyn': parse_cfg_value(cfg.get('marvin_tool_dyn_l' if cfg.get('arm_id') == 'A' else 'marvin_tool_dyn_r'), None),
            })

    try: mp.set_start_method('spawn')
    except RuntimeError: pass

    # --- 生成评测套件 ---
    suite_trials = generate_benchmark_suite(args.suite)
    total_trials = len(suite_trials)
    cprint(f"🚀 [Pipeline] 共生成 {total_trials} 个测试 Trial (模式: {args.suite})", "cyan", attrs=['bold'])

    # 🌟 断点续传初始化：读取已完成记录

    progress_file = os.path.join(args.base_dir, f"rollout_progress_{args.suite}.json")
    completed_trials = set()
    if args.resume:
        os.makedirs(args.base_dir, exist_ok=True)
        if os.path.exists(progress_file):
            try:
                with open(progress_file, 'r', encoding='utf-8') as f:
                    raw_records = json.load(f)
                
                # 核心修复：将历史记录中的旧位姿标识(如 _op1_bp1) 自动转换为 _default，实现向下兼容
                for record in raw_records:
                    cleaned_record = re.sub(r'_op\d+_bp\d+', '_default', record)
                    completed_trials.add(cleaned_record)

                cprint(f"📦 [Resume] 发现断点记录文件！已安全跳过 {len(completed_trials)} 个成功完成的 Trial。", "green", attrs=['bold'])
            except Exception as e:
                cprint(f"⚠️ [Resume] 读取进度文件失败，将从头开始: {e}", "yellow")

    # --- 录制与 UI 共享状态变量 ---
    ui_state = mp.Value('c', b'I')  
    ui_episode_counter = mp.Value('i', 0)
    record_frame_counter = mp.Value('i', 0)   
    ui_start_timestamp = mp.Value('d', time.time())
    ui_paused = mp.Value('b', False)
    done_flag = mp.Value('b', False)
    record_data = mp.Manager().list()

    with SharedMemoryManager() as shm_manager:
        dt_val = cfg.get('dt', 0.02)
        arm_f_cut_val = cfg.get('arm_f_cut', 3.0)
        
        env = MultimodalRobotEnv(
            shm_manager=shm_manager,
            arm_type=arm_type,
            robot_ip=cfg.get('robot_ip', '192.168.58.2'),
            serial_port=cfg.get('serial_port', '/dev/gripper'),
            camera_ids=cam_ids,
            camera_types=parse_cfg_value(cfg.get('camera_types', '[]'), []),
            only_rgbs=parse_cfg_value(cfg.get('only_rgbs', '[]'), []),
            resolutions=parse_cfg_value(cfg.get('resolutions', '[]'), []),
            resolutions_depth=parse_cfg_value(cfg.get('resolutions_depth', '[]'), []),
            camera_fps=cfg.get('camera_fps', 60),
            dt=dt_val,
            n_obs_steps=cfg.get('n_obs_steps', 1),
            max_arm_joints_speed=cfg.get('max_arm_joints_speed', math.radians(90)),
            max_gripper_speed=cfg.get('max_gripper_speed', float('inf')),
            arm_home=np.array(parse_cfg_value(cfg.get('arm_home', '[0.0]*6'), [0.0]*6)),
            gripper_type=cfg.get('gripper_type', 'simple'),
            gripper_open=cfg.get('gripper_open', 1.14),
            gripper_close=cfg.get('gripper_close', 0.0),
            hand_comm_type=cfg.get('hand_comm_type', 'ethercat'),
            hand_serial_port_l=cfg.get('hand_serial_port_l', '/dev/ttyUSB0'),
            hand_serial_port_r=cfg.get('hand_serial_port_r', '/dev/ttyUSB1'),
            hand_home=np.array(parse_cfg_value(cfg.get('hand_home', '[60.0]*8'), [60.0]*8)),
            arm_frequency=cfg.get('arm_frequency', 125),
            control_freq=cfg.get('control_freq', None),
            arm_f_cut=arm_f_cut_val,
            enable_tac=cfg.get('enable_tac', False),
            sensor_id=cfg.get('sensor_id', ''),
            tactile_capture_fps=cfg.get('tactile_capture_fps', 120),
            arm_kwargs=arm_kwargs
        )
        log_trace("ENV", f"Starting Multimodal Environment...")
        env.start()

        log_trace("ENV", "Waiting for Hardware telemetry sync...")
        while True:
            obs = env.get_obs()
            if obs['timestamp'][-1] > 0: break
            time.sleep(0.1)

        data_recorder = DataRecorder(
            env, record_data, ui_state, ui_start_timestamp, record_frame_counter, 
            dt_val, cam_ids, parse_cfg_value(cfg.get('only_rgbs', '[]'), []), done_flag=done_flag
        )
        data_recorder.start()

        image_display_stop_event = threading.Event()
        image_displayer = ImageDisplayer(
            env, 
            cam_ids, 
            image_display_stop_event, 
            daimon_tac=getattr(env, 'tactile', None), 
            state=ui_state, 
            episode_counter=ui_episode_counter, 
            frame_counter=record_frame_counter, 
            start_timestamp=ui_start_timestamp, 
            paused=ui_paused,
            headless=args.headless  
        )
        image_displayer.start()

        try:
            agent_dp = WebsocketClientPolicy(host="127.0.0.1", port=SERVER_PORT)
            server_meta = agent_dp.get_server_metadata()
            
            global DIM_ACTION, HORIZON
            DIM_ACTION = server_meta.get('action_dim', 32)
            HORIZON = server_meta.get('action_horizon', 50)

            dummy_example = {
                "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                "state": obs['robot_joints'][-1],
                "prompt": "Warm up prompt."
            }
            cprint("⏳ [VLA] 正在预热模型，请稍候...", "yellow")
            for _ in range(3):
                _ = agent_dp.infer(dummy_example, prev_action_chunk=None)
            cprint("✅ [VLA] 模型预热完毕。", "green")

            # 增加全局退出标志位
            global_quit = False

            # ================= 核心 Pipeline 自动循环 =================
            for trial_idx, trial in enumerate(suite_trials):
                # 🌟 断点续传拦截逻辑（已带入新加入的pose_tag确保精细度）
                safe_obj_name = "_".join(trial['obj']) if isinstance(trial['obj'], list) else trial['obj']
                trial_signature = f"{trial['category']}_{trial['task']}_obj_{safe_obj_name}_{trial['pose_tag']}_t{trial['trial_num']}"
                
                if args.resume and trial_signature in completed_trials:
                    continue 

                # 1. 动态生成 Prompt
                if trial['category'].startswith('Basic'):
                    obj_desc = get_obj_description(trial['obj'])
                    prompt = get_task_instruction(trial['task'], obj_desc, prompt_style="short")
                else:
                    prompt = get_advanced_instruction(trial['task'], trial['obj'], prompt_style="short")

                # 2. 终端交互提示
                cprint(f"\n{'='*60}", "magenta")
                cprint(f"📦 进度: [Trial {trial_idx+1} / {total_trials}] | 类别: {trial['category']} | 组内第 {trial['trial_num']}/{trial['trials_per_case']} 次", "cyan", attrs=['bold'])
                cprint(f"🔹 任务: {trial['task']}", "cyan")
                cprint(f"🔹 物品: {trial['obj']}", "cyan")
                cprint(f"🛠️  摆放要求: {trial['setup']}", "yellow", attrs=['bold'])
                cprint(f"📝 Prompt: {prompt}", "magenta")
                cprint(f"{'='*60}", "magenta")
                
                cprint("\n>>> 🤖 请按上述要求摆放物理环境。准备就绪后按 [Enter] 启动本轮 Rollout (按 q 退出程序)...", "yellow", attrs=['bold'])
                
                # 🎯 用同一个 KeystrokeCounter 管理整个生命周期
                with KeystrokeCounter() as key_counter:
                    
                    # --- 第一阶段：等待按下 [Enter] 启动 ---
                    wait_for_start = True
                    while wait_for_start:
                        for ks in key_counter.get_press_events():
                            if getattr(ks, 'name', None) == 'enter' or ks == KeyCode(char='\r') or ks == KeyCode(char='\n'):
                                cprint("▶️ [启动] 接收到回车键，开始环境数据采集与推理...", "green")
                                wait_for_start = False
                                break
                            elif ks == KeyCode(char='q'):
                                cprint("\n🛑 接收到全局退出指令(q键)，安全结束整个程序...", "red", attrs=['bold'])
                                global_quit = True
                                wait_for_start = False
                                break
                        if not wait_for_start:
                            break
                        time.sleep(0.01)

                    if global_quit:
                        break

                    # 3. 确定保存路径
                    task_dir = os.path.join(args.base_dir, trial['category'], f"task_{trial['task']}_obj_{safe_obj_name}")
                    os.makedirs(task_dir, exist_ok=True)
                    active_ep_num = get_latest_episode_number(task_dir) + 1
                    ui_episode_counter.value = active_ep_num
                    
                    # 4. 初始化录制与执行状态
                    ui_state.value = b'I' 
                    first_infer_done = False

                    global T0_GLOBAL
                    T0_GLOBAL = time.time()
                    epsilon = 1e-4  
                    
                    action_queue = ActionQueue(dt=dt_val, f_cut=arm_f_cut_val)
                    action_idx = mp.Value('i', 0)
                    stop_event = threading.Event()
                    
                    # 启动后台执行线程
                    def execution_thread():
                        while not stop_event.is_set() and action_idx.value < MAX_EPISODE_STEPS:
                            item = action_queue.get()
                            if item is None:
                                time.sleep(0.001)
                                continue
                            
                            action, target_time = item
                            dispatch_time = target_time - dt_val
                            
                            if time.time() - dispatch_time > (dt_val / 2):
                                continue 

                            precise_wait(dispatch_time, time_func=time.time)
                            env.exec_actions(action.reshape(1, -1), np.array([target_time]), mode=1)
                            action_idx.value += 1

                    exec_thread = threading.Thread(target=execution_thread, daemon=True)
                    exec_thread.start()

                    current_obs_tick = 0
                    
                    # --- 第二阶段：主推理循环，等待第二次按下 [Enter] 结束 ---
                    while action_idx.value < MAX_EPISODE_STEPS and not stop_event.is_set():
                        
                        for ks in key_counter.get_press_events():
                            if getattr(ks, 'name', None) == 'enter' or ks == KeyCode(char='\r') or ks == KeyCode(char='\n'):
                                cprint("\n🛑 接收到结束指令(回车键)，正在结束本轮 Rollout...", "yellow", attrs=['bold'])
                                stop_event.set()
                                break
                            elif ks == KeyCode(char='q'):
                                cprint("\n🛑 接收到全局退出指令(q键)，正在保存本轮数据并准备安全退出程序...", "red", attrs=['bold'])
                                stop_event.set()
                                global_quit = True
                                break
                        if stop_event.is_set(): break

                        target_obs_time = T0_GLOBAL + current_obs_tick * dt_val
                        precise_wait(target_obs_time, time_func=time.time)

                        obs = env.get_obs()
                        state = obs['robot_joints'][-1]
                        example = {
                            "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                            "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                            "state": state,
                            "prompt": prompt
                        }

                        infer_start_time = time.time()

                        response = agent_dp.infer(
                            example, 
                            prev_action_chunk=None,
                            inference_delay=0, 
                            execute_horizon=EXECUTE_HORIZON, 
                            schedule="exp", 
                            max_guidance_weight=0.1,
                            num_steps=10              
                        )
                        
                        # 🎯 核心修复：第一次推理完成后，必须重置 record_frame_counter 避免时间戳漂移
                        if not first_infer_done:
                            first_infer_done = True
                            record_data[:] = []
                            record_frame_counter.value = 0   # 必须清零，否则下一轮录制会查询未来的错误时间戳！
                            ui_start_timestamp.value = time.time()
                            ui_state.value = b'R'
                            cprint("🎥 [录制] 第一次推理已完成，正式开始录制视频与数据...", "red", attrs=['bold'])

                        infer_elapsed = time.time() - infer_start_time

                        d_actual = math.ceil((infer_elapsed - epsilon) / dt_val)
                        d_actual = max(1, d_actual)
                        
                        robot_total_dim = len(obs['robot_joints'][-1])
                        full_action_chunk = response["actions"][:EXECUTE_HORIZON, :robot_total_dim]
                        
                        valid_idx = min(d_actual, EXECUTE_HORIZON - 1)
                        next_chunk = full_action_chunk[valid_idx:]
                        
                        base_target_time = target_obs_time + (1 + valid_idx) * dt_val
                        scheduled_times = base_target_time + np.arange(next_chunk.shape[0]) * dt_val
                        
                        action_queue.merge(next_chunk, scheduled_times)
                        
                        s_current = max(d_actual, EXECUTE_HORIZON)
                        current_obs_tick += s_current

                # --- 【新增修改 2】退出按键监控上下文后，进行交互询问阶段 ---
                # 6. 本轮结束清理
                stop_event.set()
                exec_thread.join()
                
                ui_state.value = b'D' 
                time.sleep(0.5)       
                getattr(env.robot, 'down_hand', lambda: None)()
                
                # ================= 评估录入 =================
                if not global_quit:
                    cprint("\n" + "="*60, "cyan")
                    while True:
                        cprint("📝 [评估] 本次 Rollout 是否完全成功？ (y/n, 或输入 q 退出程序): ", "yellow", attrs=["bold"], end="")
                        ans = input().strip().lower()
                        if ans in ['y', 'n', 'q']:
                            break
                        cprint("⚠️ 输入无效，请输入 y, n 或 q。", "red")
                    
                    if ans == 'q':
                        global_quit = True
                        trial['success'] = False
                        trial['failure_stage'] = -1
                    elif ans == 'y':
                        trial['success'] = True
                        trial['failure_stage'] = 0  # 0 代表无失败
                    else:
                        trial['success'] = False
                        while True:
                            cprint("📝 [评估] 请指定在哪一个阶段失败 (1: 靠近/抓取前, 2: 抓取, 3: 移动/执行, 4: 放置/完成复位): ", "yellow", attrs=["bold"], end="")
                            stage = input().strip()
                            if stage in ['1', '2', '3', '4']:
                                trial['failure_stage'] = int(stage)
                                break
                            cprint("⚠️ 输入无效，请在 1, 2, 3, 4 中选择。", "red")
                else:
                    trial['success'] = False
                    trial['failure_stage'] = -1
                # ============================================

                # 自动保存 (附带已更新了 success 字段的 trial 对象)
                episode_dir = os.path.join(task_dir, f"episode_{active_ep_num}")
                temp_data = list(record_data)
                
                save_thread = threading.Thread(
                    target=save_eval_episode_thread, 
                    args=(episode_dir, temp_data, trial, prompt, dt_val, env), 
                    daemon=True
                )
                save_thread.start()
                save_thread.join() 

                completed_trials.add(trial_signature)
                try:
                    with open(progress_file, 'w', encoding='utf-8') as f:
                        json.dump(list(completed_trials), f, ensure_ascii=False, indent=2)
                except Exception as e:
                    cprint(f"⚠️ [Warning] 保存断点进度失败: {e}", "yellow")

                if global_quit:
                    break

                cprint("🔄 正在复位环境...", "yellow")
                env.reset()
                
            if not global_quit:
                cprint("\n🎉 [Pipeline] 恭喜！所有的 Benchmark 实验均已完成！", "green", attrs=['bold'])

        finally:
            log_trace("UI", "Shutting down system components...")
            ui_state.value = b'D'
            
            data_recorder.stop()
            data_recorder.join()
            
            image_display_stop_event.set()
            image_displayer.join()
            cv2.destroyAllWindows()
            
            env.stop()
            log_trace("MAIN", "System Terminated Safely.")

if __name__ == '__main__':
    main()