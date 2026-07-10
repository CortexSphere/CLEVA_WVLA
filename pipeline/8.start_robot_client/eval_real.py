"""
VLA Real-World Single Task Runner (Async Baseline with PT2 Fusion)
A non-blocking script using original standard inference, achieving smooth 
robotic execution via background threads and PT2 Action Chunk Fusion.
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

# UI and PT2 filtering utilities.
from real_world.utils.data_record_utils import ImageDisplayer
from real_world.utils.filter_algorithm import PT2Filter

from benchmark.prompts import get_obj_description, get_task_instruction, get_task_index
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 5000
SERVER_PORT = 2221
DIM_ACTION = 32      
EXECUTE_HORIZON = 25  
DENOISE_STEPS = 5
NUM_CANDIDATES = 8

# Debug trace logging.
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
                
                # Use the queued head or latest executed action as the blend anchor.
                if self.queue:
                    start_action = self.queue[0][0]
                elif self.last_popped_action is not None:
                    start_action = self.last_popped_action

                if start_action is not None:
                    # ========================================================
                    # Smoothly bridge the old and new chunks with the PT2 filter.
                    # ========================================================
                    if self.pt2 is None:
                        self.pt2 = PT2Filter(initial_pos=start_action, f_cut=self.f_cut, dt=self.dt)
                    else:
                        # Anchor position at the boundary while preserving velocity continuity.
                        self.pt2.pos = np.array(start_action, dtype=np.float64)
                        
                    # Run the new chunk through the filter to form a smooth transition.
                    for i in range(len(now_actions)):
                        now_actions[i] = self.pt2.update(now_actions[i])
                    # ========================================================
                else:
                    if len(now_actions) > 0:
                        self.pt2 = PT2Filter(initial_pos=now_actions[0], f_cut=self.f_cut, dt=self.dt)

            self.queue = deque((np.copy(now_actions[i]), scheduled_times[i]) 
                               for i in range(now_actions.shape[0]))


class BackgroundDataLogger:
    """
    Background recorder for compact video and timestamped robot states.
    The saved stream supports later absolute-time alignment.
    """
    def __init__(self, env, main_cam, fps=30):
        self.env = env
        self.main_cam = main_cam
        self.fps = fps
        self.stop_event = threading.Event()
        
        self.timestamps = []
        self.states = []
        self.frames = []
        
        self.last_ts = -1.0
        self.thread = threading.Thread(target=self._record_loop, daemon=True)

    def start(self):
        log_trace("LOGGER", "Background data logger started.")
        self.thread.start()

    def stop(self, save_dir):
        self.stop_event.set()
        self.thread.join()
        
        if len(self.frames) == 0:
            return
            
        os.makedirs(save_dir, exist_ok=True)
        # 1. Save compact video frames.
        h, w, _ = self.frames[0].shape
        video_path = os.path.join(save_dir, "background_video.mp4")
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (w, h))
        for frame in self.frames:
            # Convert RGB observations to BGR for OpenCV video writing.
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        out.release()
        
        # 2. Save high-frequency state and timestamp data.
        np.savez_compressed(
            os.path.join(save_dir, "background_state.npz"),
            timestamps=np.array(self.timestamps),
            states=np.array(self.states)
        )
        log_trace("LOGGER", f"✅ Background logs saved to: {save_dir}")

    def _record_loop(self):
        # Poll continuously for the newest frame.
        while not self.stop_event.is_set():
            obs = self.env.get_obs()
            current_ts = obs['timestamp'][-1]
            
            # A newer timestamp means a new observation was captured.
            if current_ts > self.last_ts:
                self.timestamps.append(current_ts)
                self.states.append(obs['robot_joints'][-1].copy())
                self.frames.append(obs[f'rgb_{self.main_cam}'][-1].copy())
                self.last_ts = current_ts
                
            time.sleep(1.0 / (self.fps * 2)) # Poll at 2x FPS to avoid missed frames.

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
    parser.add_argument('--headless', type=str2bool, default=True, help="Disable cv2.imshow for SSH environments.")
    parser.add_argument('--cfg_weight', type=float, default=1.5, help="CFG 引导系数")
    parser.add_argument('--t5_emb_dir', type=str, default=None, help="Directory containing T5 embedding .pt files")
    return parser.parse_args()

def main():
    args = get_args()
    
    with open(DEBUG_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=== VLA Async PT2 Baseline Execution Trace Log ===\n")
        
    obj_desc = get_obj_description(args.obj)
    if not obj_desc:
        print(f"[Error] Object ID '{args.obj}' not found.")
        sys.exit(1)
        
    # Build prompts for conditional and unconditional CFG branches.
    base_prompt = get_task_instruction(task_name=args.task, obj_desc=obj_desc, prompt_style="short")
    cond_prompt = f"{base_prompt}. Advantage: positive".strip()
    uncond_prompt = base_prompt.strip()

    log_trace("MAIN", f"📝 Cond Prompt (CFG): {cond_prompt}")
    log_trace("MAIN", f"📝 Uncond Prompt (CFG): {uncond_prompt}")
    
    # Resolve the task index and load its T5 embedding if available.
    prompt_emb = None
    task_idx = get_task_index(args.task, args.obj)
    
    if args.t5_emb_dir and task_idx is not None:
        import torch
        pt_path = os.path.join(args.t5_emb_dir, f"fr3_task_{task_idx}.pt")
        if os.path.exists(pt_path):
            tensor = torch.load(pt_path, map_location="cpu").float()
            # Reduce embedding tensors to a single feature vector.
            if tensor.ndim == 3: 
                tensor = tensor.mean(dim=1).squeeze(0)
            elif tensor.ndim == 2: 
                tensor = tensor.squeeze(0) if tensor.size(0) == 1 else tensor.mean(dim=0)
                
            prompt_emb = tensor.detach().numpy().astype(np.float32)
            log_trace("MAIN", f"✅ Successfully loaded T5 Embedding for Task {task_idx} from {pt_path}")
        else:
            log_trace("MAIN", f"⚠️ T5 Embedding not found at {pt_path}. LeWM Value Evaluation will be skipped!")
    else:
        log_trace("MAIN", "⚠️ No T5 Embedding dir provided or unknown task. LeWM Value Evaluation will be skipped!")
    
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

    # Prepare UI state placeholders.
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
                _ = agent_dp.infer(dummy_example, prev_action_chunk=None, num_steps=DENOISE_STEPS, num_candidates=NUM_CANDIDATES,cfg_weight=args.cfg_weight,uncond_prompt="Warm up uncond prompt")
            log_trace("VLA", "Warm-up Complete.")

            input("\n>>> 🤖 请通过可视化窗口确认环境。按下 [Enter] 开始异步基线执行...\n")
            ui_start_timestamp.value = time.time()  

            global T0_GLOBAL
            T0_GLOBAL = time.time()
            dt = env.dt
            epsilon = 1e-4
            
            # Start the background recorder.
            bg_logger = BackgroundDataLogger(env, main_cam=main_cam, fps=30)
            bg_logger.start()
            
            # Initialize the inference log buffers.
            inference_log = {
                "planning_timestamps": [],   # Absolute time for each planning call.
                "planning_states": [],       # Physical state at planning time.
                "action_candidates": [],     # (N, H, D)
                "trajectory_values": [],     # (N,)
                "best_indices": [],          # ()
                "chosen_actions": []         # (H, D)
            }
            
            # Initialize the PT2-smoothed action queue.
            action_queue = ActionQueue(dt=dt, f_cut=args.arm_f_cut)
            stop_event = threading.Event()
            
            
            # Background execution thread at dt cadence.
            def execution_thread():
                while not stop_event.is_set() and action_idx.value < MAX_EPISODE_STEPS:
                    item = action_queue.get()
                    if item is None:
                        time.sleep(0.001)
                        continue
                    
                    action, target_time = item
                    dispatch_time = target_time - dt
                    
                    if time.time() - dispatch_time > (dt / 2):
                        continue # Drop stale actions.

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
                    
                    # 1. Capture observations on the control clock.
                    target_obs_time = T0_GLOBAL + current_obs_tick * dt
                    precise_wait(target_obs_time, time_func=time.time)

                    obs = env.get_obs()
                    state = obs['robot_joints'][-1].copy()

                    actual_planning_start_time = obs["timestamp"][-1]

                    example = {
                        "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                        "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                        "state": state,
                        "prompt": cond_prompt
                    }
                    if prompt_emb is not None:
                        example["prompt_emb"] = prompt_emb
                    log_trace("STD", f"=== 循环 #{loop_counter} | 开始原生阻塞推理 ===")
                    infer_start_time = time.time()

                    # 2. Run baseline inference without reference correction.
                    response = agent_dp.infer(
                        example, 
                        prev_action_chunk=None,      
                        execute_horizon=EXECUTE_HORIZON, 
                        num_steps=DENOISE_STEPS,
                        num_candidates=NUM_CANDIDATES,
                        cfg_weight=args.cfg_weight,     
                        uncond_prompt=uncond_prompt        
                    )
                    inference_log["planning_timestamps"].append(actual_planning_start_time)
                    inference_log["planning_states"].append(state)
                    inference_log["chosen_actions"].append(response["actions"])

                    if "action_candidates" in response:
                        inference_log["action_candidates"].append(response["action_candidates"])
                        inference_log["trajectory_values"].append(response.get("trajectory_values", []))
                        inference_log["best_indices"].append(response.get("best_candidate_idx", 0))

                    infer_elapsed = time.time() - infer_start_time
                    log_trace("STD", f"推理完成 -> 耗时 {(infer_elapsed*1000):.1f}ms")
                    
                    # 3. Trim stale actions according to inference latency.
                    robot_total_dim = len(obs['robot_joints'][-1])
                    full_action_chunk = response["actions"][:EXECUTE_HORIZON, :robot_total_dim]
                    
                    # Estimate how many control frames elapsed during inference.
                    d_actual = math.ceil((infer_elapsed - epsilon) / dt)
                    d_actual = max(1, d_actual)
                    
                    # Skip the generated prefix that is already stale.
                    valid_idx = min(d_actual, EXECUTE_HORIZON - 1)
                    next_chunk = full_action_chunk[valid_idx:]
                    
                    # Assign absolute timestamps to the remaining actions.
                    base_target_time = target_obs_time + (1 + valid_idx) * dt
                    scheduled_times = base_target_time + np.arange(next_chunk.shape[0]) * dt
                    
                    # 4. Merge valid future actions into the PT2 queue.
                    action_queue.merge(next_chunk, scheduled_times)
                    
                    # 5. Advance the control-clock tick.
                    s_current = max(d_actual,EXECUTE_HORIZON)
                    #s_current = d_actual
                    current_obs_tick += s_current

            stop_event.set()
            exec_thread.join()
            
            log_trace("MAIN", "任务执行完毕，正在复位环境...")
            getattr(env.robot, 'down_hand', lambda: None)()
            env.reset()

        finally:
            # Persist all synchronized logs.
            session_id = f"session_{int(time.time())}"
            save_dir = os.path.join(current_dir, "logs", session_id)
            os.makedirs(save_dir, exist_ok=True)
            
            # Stop and save the continuous background stream.
            if 'bg_logger' in locals():
                bg_logger.stop(save_dir)
                
            # Guard against early failures before inference_log is initialized.
            if 'inference_log' in locals() and len(inference_log.get("planning_timestamps", [])) > 0:
                np.savez_compressed(
                    os.path.join(save_dir, "inference_log.npz"),
                    planning_timestamps=np.array(inference_log["planning_timestamps"]),
                    planning_states=np.array(inference_log["planning_states"]),
                    action_candidates=np.array(inference_log["action_candidates"]),
                    trajectory_values=np.array(inference_log["trajectory_values"]),
                    best_indices=np.array(inference_log["best_indices"]),
                    chosen_actions=np.array(inference_log["chosen_actions"])
                )
                log_trace("MAIN", f"✅ Data fully synchronized and saved to: {save_dir}")
            else:
                log_trace("MAIN", "⚠️ inference_log 为空或未初始化，跳过状态保存。")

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
