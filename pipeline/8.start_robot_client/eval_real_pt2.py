"""
VLA Real-World Single Task Runner (Interactive with Env Reset)
A non-blocking script using original standard inference, achieving smooth 
robotic execution via background threads, with safe hardware reset on prompt switch.
"""

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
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

from real_world.utils.data_record_utils import ImageDisplayer
from real_world.utils.filter_algorithm import PT2Filter

from benchmark.prompts import get_obj_description, get_task_instruction, get_task_index
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 100000 
SERVER_PORT = 2221
DIM_ACTION = 32      
EXECUTE_HORIZON = 25  
DENOISE_STEPS = 5
NUM_CANDIDATES = 8

DEBUG_LOG_FILE = os.path.join(current_dir, f"async_pt2_interactive_reset_trace_{int(time.time())}.log")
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

def update_prompt_state(task_name, obj_id, emb_dir):
    """Build prompts and load the optional T5 embedding for a task-object pair."""
    obj_desc = get_obj_description(obj_id)
    if not obj_desc:
        cprint(f"[Warning] Object ID '{obj_id}' not found, using empty description.", "yellow")
        obj_desc = ""
        
    base_prompt = get_task_instruction(task_name=task_name, obj_desc=obj_desc, prompt_style="short")
    cond_prompt = f"{base_prompt}. Advantage: positive".strip()
    uncond_prompt = base_prompt.strip()

    prompt_emb = None
    task_idx = get_task_index(task_name, obj_id)
    
    if emb_dir and task_idx is not None:
        import torch
        pt_path = os.path.join(emb_dir, f"fr3_task_{task_idx}.pt")
        if os.path.exists(pt_path):
            tensor = torch.load(pt_path, map_location="cpu").float()
            if tensor.ndim == 3: 
                tensor = tensor.mean(dim=1).squeeze(0)
            elif tensor.ndim == 2: 
                tensor = tensor.squeeze(0) if tensor.size(0) == 1 else tensor.mean(dim=0)
                
            prompt_emb = tensor.detach().numpy().astype(np.float32)
        else:
            cprint(f"[Warning] T5 Embedding not found at {pt_path}", "yellow")
            
    return cond_prompt, uncond_prompt, prompt_emb


class ActionQueue:
    """Two-stage action queue with temporal blending and PT2 smoothing."""
    def __init__(self, dt, f_cut=0.8, k_ema=0.5):
        self.queue = deque()
        self.lock = threading.Lock()
        self.last_popped_item = None  
        self.dt = dt
        self.f_cut = f_cut
        self.k_ema = k_ema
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
        """Clear queued actions so reset residuals cannot leak into execution."""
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
    parser = argparse.ArgumentParser(description="Run Interactive VLA Task Evaluation")
    parser.add_argument('--config', type=str, required=True, help="Path to hardware YAML config")
    parser.add_argument('--task', type=str, required=True, choices=['task1', 'task2'])
    parser.add_argument('--obj', type=str, required=True, help="Initial Object ID")
    parser.add_argument('--dt', type=float, default=0.02, help="Control loop dt")
    parser.add_argument('--arm_f_cut', type=float, default=3.0, help="Arm low pass filter cutoff")
    parser.add_argument('--headless', type=str2bool, default=False, help="Disable cv2.imshow for SSH")
    parser.add_argument('--cfg_weight', type=float, default=1.5, help="CFG weight")
    parser.add_argument('--t5_emb_dir', type=str, default=None, help="Dir for T5 embedding .pt files")
    return parser.parse_args()

def main():
    args = get_args()
    
    with open(DEBUG_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=== VLA Interactive PT2 Reset Execution Log ===\n")

    current_task = args.task
    current_obj = args.obj
    cond_prompt, uncond_prompt, prompt_emb = update_prompt_state(current_task, current_obj, args.t5_emb_dir)
    
    key_to_obj_map = {str(i): str(i) for i in range(1, 9)} 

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
        env.start()

        while True:
            obs = env.get_obs()
            if obs['timestamp'][-1] > 0: break
            time.sleep(0.1)

        image_display_stop_event = threading.Event()
        image_displayer = ImageDisplayer(
            env, cam_ids, image_display_stop_event, 
            daimon_tac=getattr(env, 'tactile', None), 
            state=ui_state, episode_counter=ui_episode_counter, 
            frame_counter=action_idx, start_timestamp=ui_start_timestamp, 
            paused=ui_paused, headless=args.headless  
        )
        image_displayer.start()

        try:
            agent_dp = WebsocketClientPolicy(host="127.0.0.1", port=SERVER_PORT)
            
            dummy_example = {
                "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                "state": obs['robot_joints'][-1],
                "prompt": "Warm up prompt"
            }
            if prompt_emb is not None:
                dummy_example["prompt_emb"] = prompt_emb
                
            for _ in range(3):
                _ = agent_dp.infer(
                    dummy_example, prev_action_chunk=None, 
                    num_steps=DENOISE_STEPS, num_candidates=NUM_CANDIDATES,
                    cfg_weight=args.cfg_weight, uncond_prompt="Warm up"
                )
            
            input("\n>>> 🤖 请确认环境安全。按下 [Enter] 开始交互式执行...\n")
            ui_start_timestamp.value = time.time()  

            global T0_GLOBAL
            T0_GLOBAL = time.time()
            dt = env.dt
            epsilon = 1e-4
            
            action_queue = ActionQueue(dt=dt)
            stop_event = threading.Event()
            reset_event = threading.Event() # Blocks background action dispatch during reset.
            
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
                    # Block outgoing actions while reset is active.
                    if reset_event.is_set():
                        continue
                        
                    env.exec_actions(action.reshape(1, -1), np.array([target_time]), mode=1)
                    action_idx.value += 1

            exec_thread = threading.Thread(target=execution_thread, daemon=True)
            exec_thread.start()
            
            loop_counter = 0
            current_obs_tick = 0
            
            cprint("\n[Rollout] 终端交互模式就绪...", "green", attrs=['bold'])
            cprint("-------------------------------------------------------", "cyan")
            cprint("   [q]    退出程序", "cyan")
            cprint("   [t]    切换 Task (自动触发 env.reset)", "cyan")
            cprint("   [1-8]  切换 Object (自动触发 env.reset)", "cyan")
            cprint("-------------------------------------------------------\n", "cyan")

            with KeystrokeCounter() as key_counter:
                while action_idx.value < MAX_EPISODE_STEPS and not stop_event.is_set():
                    loop_counter += 1
                    
                    state_changed = False
                    for ks in key_counter.get_press_events():
                        if ks == KeyCode(char='q'):
                            stop_event.set()
                            break
                        elif ks == KeyCode(char='t'):
                            current_task = 'task2' if current_task == 'task1' else 'task1'
                            state_changed = True
                        elif hasattr(ks, 'char') and ks.char in key_to_obj_map:
                            current_obj = key_to_obj_map[ks.char]
                            state_changed = True
                            
                    if stop_event.is_set(): break
                    
                    # ==========================================
                    # Handle task/object changes with a safe reset and clock recalibration.
                    # ==========================================
                    if state_changed:
                        cprint(f"\n[🔄 状态切换] 检测到指令变更，正在复位硬件环境...", "yellow", attrs=['bold'])
                        
                        # 1. Enable the reset lock to block the execution thread.
                        reset_event.set()
                        # 2. Clear any queued but unexecuted actions.
                        action_queue.clear()
                        # 3. Run a blocking hardware reset.
                        env.reset()
                        # 4. Release the execution lock.
                        reset_event.clear()
                        
                        # 5. Recalibrate the time origin after reset latency.
                        T0_GLOBAL = time.time()
                        current_obs_tick = 0
                        
                        # 6. Refresh prompt and embedding context.
                        cond_prompt, uncond_prompt, prompt_emb = update_prompt_state(
                            current_task, current_obj, args.t5_emb_dir
                        )
                        cprint(f"✅ [复位完成] Task: {current_task} | Object: {current_obj}", "magenta", attrs=['bold'])
                        cprint(f"➜ 新指令: {cond_prompt}\n", "yellow")
                        
                        # 7. Skip the stale cycle and start from a fresh observation.
                        continue
                    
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
                        
                    infer_start_time = time.time()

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
                    
                    robot_total_dim = len(obs['robot_joints'][-1])
                    full_action_chunk = response["actions"][:EXECUTE_HORIZON, :robot_total_dim]
                    
                    d_actual = math.ceil((infer_elapsed - epsilon) / dt)
                    d_actual = max(1, d_actual)
                    
                    valid_idx = min(d_actual, EXECUTE_HORIZON - 1)
                    next_chunk = full_action_chunk[valid_idx:]
                    
                    base_target_time = target_obs_time + (1 + valid_idx) * dt
                    scheduled_times = base_target_time + np.arange(next_chunk.shape[0]) * dt
                    
                    action_queue.merge(next_chunk, scheduled_times)
                    
                    s_current = d_actual
                    current_obs_tick += s_current

            stop_event.set()
            exec_thread.join()
            
            getattr(env.robot, 'down_hand', lambda: None)()
            env.reset()

        finally:
            if 'image_display_stop_event' in locals():
                image_display_stop_event.set()
            if 'image_displayer' in locals():
                image_displayer.join()
            cv2.destroyAllWindows()
            if 'env' in locals():
                env.stop()

if __name__ == '__main__':
    main()
