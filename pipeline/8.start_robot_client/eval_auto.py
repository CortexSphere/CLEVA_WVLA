"""
VLA Real-World Infinite Closed-Loop Task Runner (Async Baseline with PT2 Fusion)
A non-blocking script using original standard inference, achieving smooth 
robotic execution via background threads, 2-Stage Cascade Action Chunk Fusion,
and Q-Value guided autonomous task switching with hard env.reset().
"""

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
# Resolve the project root from pipeline/8.start_robot_client.
project_root = os.path.dirname(os.path.dirname(current_dir))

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

# UI and PT2 filtering utilities.
from real_world.utils.data_record_utils import ImageDisplayer
from real_world.utils.filter_algorithm import PT2Filter

# Prompt helpers and task-index lookup for T5 embeddings.
from benchmark.prompts import get_obj_description, get_task_instruction, get_task_index
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 100000  # Keep the loop open for long autonomous runs.
SERVER_PORT = 2221
DIM_ACTION = 32      
EXECUTE_HORIZON = 25  
DENOISE_STEPS = 5
NUM_CANDIDATES = 8

# Per-object and per-task Q-value convergence thresholds.
DEFAULT_Q_THRESHOLDS = {
    "object1": {"task1": -150.0, "task2": -150.0},
    "object2": {"task1": -150.0, "task2": -150.0},
    "object3": {"task1": -150.0, "task2": -150.0},
    "object4": {"task1": -50.0,  "task2": -300.0},  
    "object5": {"task1": -150.0, "task2": -150.0},
    "object6": {"task1": -150.0, "task2": -150.0},
    "object7": {"task1": -150.0, "task2": -150.0},
    "object8": {"task1": -150.0, "task2": -150.0},
}

# Debug trace logging.
DEBUG_LOG_FILE = os.path.join(current_dir, f"async_pt2_closed_loop_trace_{int(time.time())}.log")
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

# ==============================================================================
# Dynamic task context helpers.
# ==============================================================================
def load_task_context(task_name, obj_desc, args):
    """Load prompts and optional T5 embeddings for one task."""
    base_prompt = get_task_instruction(task_name=task_name, obj_desc=obj_desc, prompt_style="short")
    cond_prompt = f"{base_prompt}. Advantage: positive".strip()
    uncond_prompt = base_prompt.strip()

    log_trace("TASK_SWITCH", f"🔄 激活任务文本目标: {cond_prompt}")
    
    prompt_emb = None
    task_idx = get_task_index(task_name, args.obj)
    
    if args.t5_emb_dir and task_idx is not None:
        import torch
        pt_path = os.path.join(args.t5_emb_dir, f"fr3_task_{task_idx}.pt")
        if os.path.exists(pt_path):
            tensor = torch.load(pt_path, map_location="cpu").float()
            if tensor.ndim == 3: 
                tensor = tensor.mean(dim=1).squeeze(0)
            elif tensor.ndim == 2: 
                tensor = tensor.squeeze(0) if tensor.size(0) == 1 else tensor.mean(dim=0)
                
            prompt_emb = tensor.detach().numpy().astype(np.float32)
            log_trace("TASK_SWITCH", f"✅ 成功加载任务化特征 T5 Embedding (Index: {task_idx})")
        else:
            log_trace("TASK_SWITCH", f"⚠️ 未在路径找到 T5 Embedding: {pt_path}，将跳过价值网络精细化评定")
    return cond_prompt, uncond_prompt, prompt_emb

def get_q_threshold(obj_id, task_name, cfg, args):
    """Resolve the Q-value threshold for the current object-task pair."""
    if args.q_threshold is not None:
        return args.q_threshold
    if 'q_threshold' in cfg:
        # YAML may override all object-task thresholds with one scalar.
        return float(cfg['q_threshold'])
    
    # Fall back to the built-in object-specific threshold map.
    obj_thresh = DEFAULT_Q_THRESHOLDS.get(obj_id, {})
    if isinstance(obj_thresh, dict):
        return obj_thresh.get(task_name, -40.0) # Default when the task key is absent.
    return float(obj_thresh) # Support scalar entries in the threshold table.


class ActionQueue:
    """
    Two-stage action queue for smooth closed-loop execution.
    Stage 1: temporal ensembling across chunks.
    Stage 2: PT2 trajectory smoothing for C1/C2 continuity.
    """
    def __init__(self, dt, f_cut=1.0, k_ema=0.5):
        self.queue = deque()
        self.lock = threading.Lock()
        self.last_popped_item = None  # Stored as (action, timestamp, filter_vel).
        self.dt = dt
        self.f_cut = f_cut
        self.k_ema = k_ema
        
        # Explicit PT2 kinematic state.
        self.pt2_pos = None
        self.pt2_vel = None

    def get(self):
        with self.lock:
            if self.queue:
                item = self.queue.popleft()
                self.last_popped_item = item  
                return (item[0], item[1]) 
            else:
                return None

    def clear(self):
        """Clear queued actions when resetting the environment."""
        with self.lock:
            self.queue.clear()
            self.last_popped_item = None
            self.pt2_pos = None
            self.pt2_vel = None
            log_trace("ACTION_QUEUE", "🧹 动作队列与 PT2 运动学状态已完全清空重置")

    def merge(self, now_actions: np.ndarray, scheduled_times):
        assert now_actions.shape[0] == len(scheduled_times)
        now_actions = np.copy(now_actions) 
        dim_action = now_actions.shape[1]
        
        with self.lock:
            # ------------------------------------------------================
            # Stage 1: temporal ensembling.
            # ----------------------------------------------------------------
            existing_dict = {item[1]: (item[0], item[2]) for item in self.queue}
            
            ideal_targets = []
            for i in range(len(now_actions)):
                t_target = scheduled_times[i]
                act_new = now_actions[i]
                
                if t_target in existing_dict:
                    act_ideal = self.k_ema * act_new + (1.0 - self.k_ema) * existing_dict[t_target][0]
                else:
                    act_ideal = act_new
                ideal_targets.append(act_ideal)

            # ----------------------------------------------------------------
            # Stage 2: PT2 forward smoothing.
            # ----------------------------------------------------------------
            if len(ideal_targets) > 0:
                if self.queue:
                    self.pt2_pos = np.array(self.queue[0][0], dtype=np.float64)
                    self.pt2_vel = np.array(self.queue[0][2], dtype=np.float64)
                elif self.last_popped_item is not None:
                    self.pt2_pos = np.array(self.last_popped_item[0], dtype=np.float64)
                    self.pt2_vel = np.array(self.last_popped_item[2], dtype=np.float64)
                else:
                    self.pt2_pos = np.array(ideal_targets[0], dtype=np.float64)
                    self.pt2_vel = np.zeros(dim_action, dtype=np.float64)

                omega = 2.0 * math.pi * self.f_cut
                omega_sq = omega ** 2
                two_omega = 2.0 * omega
                
                merged_items = []
                for i in range(len(ideal_targets)):
                    t_target = scheduled_times[i]
                    target = ideal_targets[i]
                    
                    acc = omega_sq * (target - self.pt2_pos) - two_omega * self.pt2_vel
                    self.pt2_vel = self.pt2_vel + acc * self.dt
                    self.pt2_pos = self.pt2_pos + self.pt2_vel * self.dt
                    
                    merged_items.append((np.copy(self.pt2_pos), t_target, np.copy(self.pt2_vel)))
                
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
    parser = argparse.ArgumentParser(description="Run Auto-Switching Symmetrical VLA Tasks (Async PT2)")
    parser.add_argument('--config', type=str, required=True, help="Path to hardware YAML config")
    parser.add_argument('--task', type=str, required=True, choices=['task1', 'task2'], help="Initial task name")
    parser.add_argument('--obj', type=str, required=True, help="Object ID")
    parser.add_argument('--dt', type=float, default=0.02, help="Control loop dt")
    parser.add_argument('--arm_f_cut', type=float, default=3.0, help="Arm low pass filter cutoff")
    parser.add_argument('--headless', type=str2bool, default=False, help="Disable cv2.imshow for SSH environments.")
    parser.add_argument('--cfg_weight', type=float, default=1.5, help="CFG 引导系数")
    parser.add_argument('--t5_emb_dir', type=str, default=None, help="Directory containing T5 embedding .pt files")
    parser.add_argument('--q_threshold', type=float, default=None, help="Optional override for Q-Value convergence threshold")
    return parser.parse_args()

def main():
    args = get_args()
    
    with open(DEBUG_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=== VLA Async PT2 Infinite Closed-Loop Execution Log ===\n")
        
    obj_desc = get_obj_description(args.obj)
    if not obj_desc:
        print(f"[Error] Object ID '{args.obj}' not found.")
        sys.exit(1)
        
    current_task = args.task
    cond_prompt, uncond_prompt, prompt_emb = load_task_context(current_task, obj_desc, args)

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    # Resolve the initial task-specific convergence threshold.
    target_q_threshold = get_q_threshold(args.obj, current_task, cfg, args)
    log_trace("INIT", f"🎯 初始匹配 Object [{args.obj}] Task [{current_task}] 的 Q 阈值: {target_q_threshold}")
        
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
                "prompt": "Warm up prompt"
            }
            if prompt_emb is not None:
                dummy_example["prompt_emb"] = prompt_emb
                
            log_trace("VLA", "Warming up VLA Model...")
            for _ in range(3):
                _ = agent_dp.infer(
                    dummy_example, 
                    prev_action_chunk=None, 
                    num_steps=DENOISE_STEPS, 
                    num_candidates=NUM_CANDIDATES,
                    cfg_weight=args.cfg_weight,
                    uncond_prompt="Warm up uncond prompt"
                )
            log_trace("VLA", "Warm-up Complete.")

            input(f"\n>>> 🤖 初始对齐任务已就绪 [{current_task}]。请通过可视化窗口确认环境后，敲击 [Enter] 开启无限自动化闭环...\n")
            ui_start_timestamp.value = time.time()  

            global T0_GLOBAL
            T0_GLOBAL = time.time()
            dt = env.dt
            epsilon = 1e-4
            
            action_queue = ActionQueue(dt=dt)
            stop_event = threading.Event()
            reset_event = threading.Event()
            
            # Background execution thread.
            def execution_thread():
                while not stop_event.is_set() and action_idx.value < MAX_EPISODE_STEPS:
                    item = action_queue.get()
                    if item is None:
                        time.sleep(0.001)
                        continue
                    
                    action, target_time = item
                    dispatch_time = target_time - dt
                    
                    if time.time() - dispatch_time > (dt / 2):
                        continue 

                    precise_wait(dispatch_time, time_func=time.time)
                    if reset_event.is_set():
                        continue
                    env.exec_actions(action.reshape(1, -1), np.array([target_time]), mode=1)
                    action_idx.value += 1

            exec_thread = threading.Thread(target=execution_thread, daemon=True)
            exec_thread.start()
            
            loop_counter = 0
            current_obs_tick = 0
            
            # Require consecutive threshold hits before switching tasks.
            consecutive_trigger_count = 0 
            
            cprint(f"\n[Rollout] 无限自适应双向闭环流转激活中... 实时监控潜空间价值网络 Q 值状态", "green", attrs=['bold'])
            cprint("[提示] 您可以随时在终端按下 'q' 键安全中止机器人执行\n", "cyan")

            with KeystrokeCounter() as key_counter:
                while action_idx.value < MAX_EPISODE_STEPS and not stop_event.is_set():
                    loop_counter += 1
                    
                    for ks in key_counter.get_press_events():
                        if ks == KeyCode(char='q'):
                            stop_event.set()
                            break
                    if stop_event.is_set(): break
                    
                    # 1. Capture observations on the control clock.
                    target_obs_time = T0_GLOBAL + current_obs_tick * dt
                    precise_wait(target_obs_time, time_func=time.time)

                    obs = env.get_obs()
                    state = obs['robot_joints'][-1].copy()

                    example = {
                        "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                        "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                        "state": state,
                        "prompt": cond_prompt
                    }
                    if prompt_emb is not None:
                        example["prompt_emb"] = prompt_emb
                        
                    log_trace("STD", f"=== 循环 #{loop_counter} | 当前激活任务状态: [{current_task}] ===")
                    infer_start_time = time.time()

                    # 2. Run the policy inference call.
                    response = agent_dp.infer(
                        example, 
                        prev_action_chunk=None,      
                        execute_horizon=EXECUTE_HORIZON, 
                        num_steps=DENOISE_STEPS,
                        num_candidates=NUM_CANDIDATES,
                        cfg_weight=args.cfg_weight,
                        uncond_prompt=uncond_prompt
                    )
                    
                    infer_elapsed = time.time() - infer_start_time
                    
                    # ------------------------------------------------------------------
                    # Parse Q-values and switch tasks after a safe reset.
                    # ------------------------------------------------------------------
                    traj_values = response.get("trajectory_values", [])
                    raw_best_idx = response.get("best_candidate_idx", 0)
                    
                    if hasattr(raw_best_idx, 'item'):
                        best_idx = int(raw_best_idx.item())  
                    elif isinstance(raw_best_idx, (list, tuple, np.ndarray)):
                        best_idx = int(raw_best_idx[0])
                    else:
                        best_idx = int(raw_best_idx)
                    
                    task_switched = False # Track whether this cycle switched tasks.
                    
                    if len(traj_values) > 0:
                        q_val = traj_values[best_idx] if best_idx < len(traj_values) else max(traj_values)
                        current_q = float(q_val.item()) if hasattr(q_val, 'item') else float(q_val)
                        
                        log_trace("STD", f"推理完成 -> 耗时 {(infer_elapsed*1000):.1f}ms | 估计潜在价值 Q: {current_q:.3f} (当前目标阈值: {target_q_threshold})")
                        
                        # Require two consecutive threshold crossings.
                        if current_q > target_q_threshold:
                            consecutive_trigger_count += 1
                            log_trace("STATE_MACHINE", f"⚠️ 警告: Q-Value ({current_q:.3f}) > {target_q_threshold}! 连续触发次数: {consecutive_trigger_count}/2")
                            
                            if consecutive_trigger_count >= 2:
                                log_trace("STATE_MACHINE", f"🔥 条件完全触发! [{current_task}] 宣告阶段性收敛")
                                
                                # 1. Stop dispatching queued residual actions.
                                reset_event.set()
                                action_queue.clear()
                                
                                # 2. Run a blocking hardware reset.
                                cprint(f"\n[🔄 任务切换] 触发环境重置！正在复位硬件环境...", "yellow", attrs=['bold'])
                                log_trace("STATE_MACHINE", "env.reset() 发起...")
                                env.reset()
                                log_trace("STATE_MACHINE", "env.reset() 完成，硬件已归位")
                                reset_event.clear()
                                
                                # 3. Recalibrate the time origin after reset latency.
                                T0_GLOBAL = time.time()
                                current_obs_tick = 0
                                task_switched = True
                                consecutive_trigger_count = 0 # Reset the trigger counter.
                                
                                # 4. Switch task context and refresh thresholds.
                                current_task = 'task2' if current_task == 'task1' else 'task1'
                                target_q_threshold = get_q_threshold(args.obj, current_task, cfg, args) # Refresh the new threshold.
                                
                                cprint(f"[🔄 任务切换] 动作空间已热切换至相反任务: {current_task} (新阈值: {target_q_threshold})\n", "green", attrs=['bold'])
                                cond_prompt, uncond_prompt, prompt_emb = load_task_context(current_task, obj_desc, args)
                        else:
                            if consecutive_trigger_count > 0:
                                log_trace("STATE_MACHINE", f"📉 Q-Value ({current_q:.3f}) 回落低于阈值 ({target_q_threshold})，连续触发计数器清零。")
                            consecutive_trigger_count = 0
                    else:
                        log_trace("STD", f"推理完成 -> 耗时 {(infer_elapsed*1000):.1f}ms | ⚠️ 警告: Response 未检测到有效 Q-Value 值")
                    
                    # After a reset, discard actions produced from stale observations.
                    if task_switched:
                        continue
                    # ------------------------------------------------------------------
                    
                    # 3. Trim stale actions according to inference latency.
                    robot_total_dim = len(obs['robot_joints'][-1])
                    full_action_chunk = response["actions"][:EXECUTE_HORIZON, :robot_total_dim]
                    
                    d_actual = math.ceil((infer_elapsed - epsilon) / dt)
                    d_actual = max(1, d_actual)
                    
                    valid_idx = min(d_actual, EXECUTE_HORIZON - 1)
                    next_chunk = full_action_chunk[valid_idx:]
                    
                    base_target_time = target_obs_time + (1 + valid_idx) * dt
                    scheduled_times = base_target_time + np.arange(next_chunk.shape[0]) * dt
                    
                    # 4. Merge the valid future actions into the queue.
                    action_queue.merge(next_chunk, scheduled_times)
                    
                    # 5. Advance the control-clock tick.
                    s_current = d_actual
                    current_obs_tick += s_current

            stop_event.set()
            exec_thread.join()
            
            log_trace("MAIN", "双向自动任务流转正常终止，正在复位环境...")
            getattr(env.robot, 'down_hand', lambda: None)()
            env.reset()

        finally:
            log_trace("UI", "Shutting down image displayer...")
            if 'image_display_stop_event' in locals():
                image_display_stop_event.set()
            if 'image_displayer' in locals():
                image_displayer.join()
            cv2.destroyAllWindows()
            
            if 'env' in locals():
                env.stop()
            log_trace("MAIN", "System Terminated Safely.")

if __name__ == '__main__':
    main()
