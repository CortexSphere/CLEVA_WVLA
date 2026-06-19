"""
VLA Real-World Single Task Runner (Async Baseline with PT2 Fusion)
A non-blocking script using original standard inference, achieving smooth 
robotic execution via background threads and PT2 Action Chunk Fusion.
"""

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

if project_root not in sys.path:
    sys.path.insert(0, project_root)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import time
import math
import yaml
import cv2
import argparse
import threading
import multiprocessing as mp
import numpy as np
from collections import deque
from multiprocessing.managers import SharedMemoryManager
from termcolor import cprint

from real_world.utils.robot_env import MultimodalRobotEnv
from real_world.utils.precise_sleep import precise_wait
from real_world.utils.keystroke_counter import KeystrokeCounter, KeyCode

# 引入 UI组件 和 PT2 滤波器
from real_world.utils.data_record_utils import ImageDisplayer
from real_world.utils.filter_algorithm import PT2Filter

from benchmark.prompts import get_obj_description, get_task_instruction
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 5000
SERVER_PORT = 2221
DIM_ACTION = 32      
EXECUTE_HORIZON = 25  
DENOISE_STEPS = 5
NUM_CANDIDATES = 32

# --- 调试日志系统初始化 ---
DEBUG_LOG_FILE = os.path.join(current_dir, f"async_pt2_trace_{int(time.time())}.log")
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
    """
    工业级级联融合队列 (2-Stage Cascade Fusion Queue)
    Stage 1: 绝对时域跨 Chunk 意图群集 (Temporal Ensembling) -> 破除静止起步幻觉
    Stage 2: 运动学时序二阶动态滤波 (PT2 Trajectory Smoothing) -> 确保 C1/C2 极致丝滑
    """
    def __init__(self, dt, f_cut=4.0, k_ema=0.5):
        self.queue = deque()
        self.lock = threading.Lock()
        self.last_popped_item = None  # 存储格式: (action, timestamp, filter_vel)
        self.dt = dt
        self.f_cut = f_cut
        self.k_ema = k_ema
        
        # 显式声明二阶滤波器的运动学状态空间
        self.pt2_pos = None
        self.pt2_vel = None

    def get(self):
        with self.lock:
            if self.queue:
                item = self.queue.popleft()
                # 记录真实发给硬件的最后一帧完整状态 (位置、绝对时间、时序速度)
                self.last_popped_item = item  
                return (item[0], item[1]) # 返回给执行线程 (action, timestamp)
            else:
                return None

    def merge(self, now_actions: np.ndarray, scheduled_times):
        assert now_actions.shape[0] == len(scheduled_times)
        now_actions = np.copy(now_actions) 
        dim_action = now_actions.shape[1]
        
        with self.lock:
            # ------------------------------------------------================
            # 【Stage 1】绝对时域意图群集 (Temporal Ensembling)
            # ------------------------------------------------================
            # 将当前残留队列映射为字典: {timestamp: (filtered_action, filter_vel)}
            existing_dict = {item[1]: (item[0], item[2]) for item in self.queue}
            
            ideal_targets = []
            for i in range(len(now_actions)):
                t_target = scheduled_times[i]
                act_new = now_actions[i]
                
                if t_target in existing_dict:
                    # 空间重叠区：通过一阶 EMA 强行融合前向动量意图，斩断“进5退2”的反向回弹幻觉
                    act_ideal = self.k_ema * act_new + (1.0 - self.k_ema) * existing_dict[t_target][0]
                else:
                    # 纯未来探索区：直接承接新预测
                    act_ideal = act_new
                ideal_targets.append(act_ideal)

            # ------------------------------------------------================
            # 【Stage 2】运动学时序二阶动态滤波 (PT2 Filter Forward Simulation)
            # ----------------------------------------------------------------
            if len(ideal_targets) > 0:
                # 🛠️ 核心同步锚点：寻找截断交替边界的精准位置与物理速度
                if self.queue:
                    # 情况 A：残留队列不为空，边界锚点即为即将被复写的第一帧
                    self.pt2_pos = np.array(self.queue[0][0], dtype=np.float64)
                    self.pt2_vel = np.array(self.queue[0][2], dtype=np.float64)
                elif self.last_popped_item is not None:
                    # 情况 B：残留队列恰好耗尽，边界锚点为刚执行完的最后一帧
                    self.pt2_pos = np.array(self.last_popped_item[0], dtype=np.float64)
                    self.pt2_vel = np.array(self.last_popped_item[2], dtype=np.float64)
                else:
                    # 情况 C：系统冷启动初始化
                    self.pt2_pos = np.array(ideal_targets[0], dtype=np.float64)
                    self.pt2_vel = np.zeros(dim_action, dtype=np.float64)

                # 计算二阶阻尼临界角频率 omega
                omega = 2.0 * math.pi * self.f_cut
                omega_sq = omega ** 2
                two_omega = 2.0 * omega
                
                merged_items = []
                # 顺着时间轴，向未来全量打磨整条群集轨迹
                for i in range(len(ideal_targets)):
                    t_target = scheduled_times[i]
                    target = ideal_targets[i]
                    
                    # 标准二阶连续运动学状态方程（临界阻尼驱近算子）
                    acc = omega_sq * (target - self.pt2_pos) - two_omega * self.pt2_vel
                    self.pt2_vel = self.pt2_vel + acc * self.dt
                    self.pt2_pos = self.pt2_pos + self.pt2_vel * self.dt
                    
                    # 存储完整的运动学状态元组 (已滤波位置, 绝对时间戳, 当前时序速度)
                    merged_items.append((np.copy(self.pt2_pos), t_target, np.copy(self.pt2_vel)))
                
                # 重新灌入物理执行队列
                self.queue = deque(merged_items)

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
    parser = argparse.ArgumentParser(description="Run Single VLA Task Evaluation (Async PT2 Baseline)")
    parser.add_argument('--config', type=str, required=True, help="Path to hardware YAML config")
    parser.add_argument('--task', type=str, required=True, choices=['task1', 'task2'])
    parser.add_argument('--obj', type=str, required=True, help="Object ID")
    parser.add_argument('--dt', type=float, default=0.02, help="Control loop dt")
    parser.add_argument('--arm_f_cut', type=float, default=3.0, help="Arm low pass filter cutoff")
    parser.add_argument('--headless', type=str2bool, default=False, help="Disable cv2.imshow for SSH environments.")
    return parser.parse_args()

def main():
    args = get_args()
    
    with open(DEBUG_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=== VLA Async PT2 Baseline Execution Trace Log ===\n")
        
    obj_desc = get_obj_description(args.obj)
    if not obj_desc:
        print(f"[Error] Object ID '{args.obj}' not found.")
        sys.exit(1)
        
    prompt = get_task_instruction(task_name=args.task, obj_desc=obj_desc, prompt_style="short")
    log_trace("MAIN", f"📝 Prompt: {prompt}")
    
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

    # 为 UI 准备虚拟状态变量 
    ui_state = mp.Value('c', b'E') 
    ui_episode_counter = mp.Value('i', 0)
    action_idx = mp.Value('i', 0)   
    ui_start_timestamp = mp.Value('d', time.time())
    ui_paused = mp.Value('b', False)

    with SharedMemoryManager() as shm_manager:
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
            dt=args.dt,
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
            arm_f_cut=args.arm_f_cut,
            enable_tac=cfg.get('enable_tac', False),
            sensor_id=cfg.get('sensor_id', ''),
            tactile_capture_fps=cfg.get('tactile_capture_fps', 120),
            arm_kwargs=arm_kwargs
        )
        log_trace("ENV", "Starting Multimodal Environment...")
        env.start()

        log_trace("ENV", "Waiting for Hardware telemetry sync...")
        while True:
            obs = env.get_obs()
            if obs['timestamp'][-1] > 0: break
            time.sleep(0.1)

        image_display_stop_event = threading.Event()
        image_displayer = ImageDisplayer(
            env, 
            cam_ids, 
            image_display_stop_event, 
            daimon_tac=getattr(env, 'tactile', None), 
            state=ui_state, 
            episode_counter=ui_episode_counter, 
            frame_counter=action_idx, 
            start_timestamp=ui_start_timestamp, 
            paused=ui_paused,
            headless=args.headless  
        )
        image_displayer.start()
        log_trace("UI", "Image displayer started.")

        try:
            agent_dp = WebsocketClientPolicy(host="127.0.0.1", port=SERVER_PORT)
            
            # Warmup
            dummy_example = {
                "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                "state": obs['robot_joints'][-1],
                "prompt": "Warm up prompt."
            }
            log_trace("VLA", "Warming up VLA Model...")
            for _ in range(3):
                _ = agent_dp.infer(dummy_example, prev_action_chunk=None, num_steps=DENOISE_STEPS, num_candidates=NUM_CANDIDATES)
            log_trace("VLA", "Warm-up Complete.")

            input("\n>>> 🤖 请通过可视化窗口确认环境。按下 [Enter] 开始异步基线执行...\n")
            ui_start_timestamp.value = time.time()  

            global T0_GLOBAL
            T0_GLOBAL = time.time()
            dt = env.dt
            epsilon = 1e-4
            
            # 初始化带有 PT2 融合的 ActionQueue
            action_queue = ActionQueue(dt=dt, f_cut=args.arm_f_cut)
            stop_event = threading.Event()
            
            # --- 异步执行线程 (后台默默按 dt 执行) ---
            def execution_thread():
                while not stop_event.is_set() and action_idx.value < MAX_EPISODE_STEPS:
                    item = action_queue.get()
                    if item is None:
                        time.sleep(0.001)
                        continue
                    
                    action, target_time = item
                    dispatch_time = target_time - dt
                    
                    if time.time() - dispatch_time > (dt / 2):
                        continue # 过期保护

                    precise_wait(dispatch_time, time_func=time.time)
                    env.exec_actions(action.reshape(1, -1), np.array([target_time]), mode=1)
                    action_idx.value += 1

            exec_thread = threading.Thread(target=execution_thread, daemon=True)
            exec_thread.start()
            
            loop_counter = 0
            current_obs_tick = 0
            
            cprint("\n[Rollout] 标准异步执行中 (无RTC预测，PT2动态融合开启)...", "green", attrs=['bold'])
            cprint("[提示] 按下 'q' 键随时停止机器人\n", "cyan")

            with KeystrokeCounter() as key_counter:
                while action_idx.value < MAX_EPISODE_STEPS and not stop_event.is_set():
                    loop_counter += 1
                    
                    for ks in key_counter.get_press_events():
                        if ks == KeyCode(char='q'):
                            stop_event.set()
                            break
                    if stop_event.is_set(): break
                    
                    # 1. 严格时钟对齐拍照
                    target_obs_time = T0_GLOBAL + current_obs_tick * dt
                    precise_wait(target_obs_time, time_func=time.time)

                    obs = env.get_obs()
                    state = obs['robot_joints'][-1]
                    example = {
                        "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                        "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                        "state": state,
                        "prompt": prompt
                    }

                    log_trace("STD", f"=== 循环 #{loop_counter} | 开始原生阻塞推理 ===")
                    infer_start_time = time.time()

                    # 2. 调用最原始的 infer（无参考、无延迟修正）
                    response = agent_dp.infer(
                        example, 
                        prev_action_chunk=None,      # 👈 不输入过去动作
                        execute_horizon=EXECUTE_HORIZON, 
                        num_steps=DENOISE_STEPS,
                        num_candidates=NUM_CANDIDATES,            
                    )
                    
                    infer_elapsed = time.time() - infer_start_time
                    log_trace("STD", f"推理完成 -> 耗时 {(infer_elapsed*1000):.1f}ms")
                    
                    # 3. 计算时间漂移，向未来进行截断
                    robot_total_dim = len(obs['robot_joints'][-1])
                    full_action_chunk = response["actions"][:EXECUTE_HORIZON, :robot_total_dim]
                    
                    # 计算这段时间内机器人“本该”走过多少帧
                    d_actual = math.ceil((infer_elapsed - epsilon) / dt)
                    d_actual = max(1, d_actual)
                    
                    # 跳过生成的动作开头“已经过期”的部分
                    valid_idx = min(d_actual, EXECUTE_HORIZON - 1)
                    next_chunk = full_action_chunk[valid_idx:]
                    
                    # 根据绝对时钟计算后续动作的时间戳
                    base_target_time = target_obs_time + (1 + valid_idx) * dt
                    scheduled_times = base_target_time + np.arange(next_chunk.shape[0]) * dt
                    
                    # 4. 把截断后的未来动作扔给 PT2 队列融合
                    action_queue.merge(next_chunk, scheduled_times)
                    
                    # 5. 更新物理主频计时器
                    #s_current = max(d_actual,EXECUTE_HORIZON)
                    s_current = d_actual
                    current_obs_tick += s_current

            stop_event.set()
            exec_thread.join()
            
            log_trace("MAIN", "任务执行完毕，正在复位环境...")
            getattr(env.robot, 'down_hand', lambda: None)()
            env.reset()

        finally:
            log_trace("UI", "Shutting down image displayer...")
            image_display_stop_event.set()
            image_displayer.join()
            cv2.destroyAllWindows()
            
            env.stop()
            log_trace("MAIN", "System Terminated Safely.")

if __name__ == '__main__':
    main()