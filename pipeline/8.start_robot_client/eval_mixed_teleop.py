"""
Mixed VLA-Teleop Executive Script (Dynamic HG-DAgger / Pure Rollout Mode)
Architecture: Decouples 50Hz data recording/teleop from VLA inference.
Control Logic: Uses Code 2's PT2 Temporal Ensembling and action truncation.
Supports: Toggle modes via '--mode hg_dagger' or '--mode rollout'.
Optimized: Seamless bi-directional smooth filtering on mode transitions.
"""

import os
import sys
import time
import math
import json
import yaml
import argparse
import threading
import concurrent.futures
import multiprocessing as mp
import numpy as np
import cv2
from collections import deque
from multiprocessing.managers import SharedMemoryManager
from termcolor import cprint

from real_world.utils.robot_env import MultimodalRobotEnv
from real_world.utils.precise_sleep import precise_wait
from real_world.utils.keystroke_counter import KeystrokeCounter, Key, KeyCode
from real_world.utils.data_record_utils import ImageDisplayer
from real_world.utils.teleop_controllers import TrackerGloveController

# Prompt helpers for task text and task-index lookup.
from benchmark.prompts import get_obj_description, get_task_instruction, get_task_index
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 5000
SERVER_PORT = 2221
DIM_ACTION = 32      
EXECUTE_HORIZON = 25  
DENOISE_STEPS = 5
NUM_CANDIDATES = 8

def preprocess_image(image): 
    return image

def parse_cfg_value(val, default):
    """Parse YAML config values that may be literal strings."""
    if val is None: 
        return default
    if isinstance(val, str):
        try: 
            return eval(val)
        except Exception: 
            return val
    return val

def str2bool(v):
    if isinstance(v, bool): return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'): return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'): return False
    else: raise argparse.ArgumentTypeError('Boolean value expected.')

class ActionQueue:
    """
    Two-stage action queue for smooth policy execution.
    Stage 1: temporal ensembling across queued chunks.
    Stage 2: PT2 dynamics smoothing for outgoing trajectories.
    """
    def __init__(self, dt, f_cut=1.0, k_ema=0.3):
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
                
    def reset_with_state(self, current_pos, horizon_steps=150):
        """Pre-fill a static hold segment to keep hardware control alive."""
        with self.lock:
            self.queue.clear()
            self.pt2_pos = np.array(current_pos, dtype=np.float64)
            self.pt2_vel = np.zeros_like(self.pt2_pos)
            self.last_popped_item = (np.copy(self.pt2_pos), 0.0, np.copy(self.pt2_vel))
            
            # Use wall-clock timestamps to preserve the 50 Hz control cadence.
            t_base = time.time()
            for i in range(horizon_steps):
                t_target = t_base + (i + 1) * self.dt
                self.queue.append((np.copy(self.pt2_pos), t_target, np.copy(self.pt2_vel)))

    def merge(self, now_actions: np.ndarray, scheduled_times):
        assert now_actions.shape[0] == len(scheduled_times)
        now_actions = np.copy(now_actions) 
        dim_action = now_actions.shape[1]
        
        with self.lock:
            # Stage 1: blend new policy intents with queued holds at matching timestamps.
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

            # Stage 2: run PT2 smoothing over the blended targets.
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

    def clear(self):
        with self.lock: 
            self.queue.clear()
            self.last_popped_item = None

def get_args():
    parser = argparse.ArgumentParser(description="HG-DAgger Teleop / Pure Rollout Client")
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--task', type=str, required=True, choices=['task1', 'task2'])
    parser.add_argument('--obj', type=str, required=True)
    parser.add_argument('--dt', type=float, default=0.02)
    parser.add_argument('--arm_f_cut', type=float, default=3.0)
    parser.add_argument('--headless', type=str2bool, default=True)
    parser.add_argument('--base_dir', type=str, default='/home/meituan/dataset/hg_dagger')
    parser.add_argument('--cfg_weight', type=float, default=1.5)
    parser.add_argument('--t5_emb_dir', type=str, default=None)
    parser.add_argument('--mode', type=str, default='hg_dagger', choices=['hg_dagger', 'rollout'], 
                        help="hg_dagger: 开启数据保存与人工干预接管; rollout: 纯模型闭环自动评估")
    return parser.parse_args()

def get_latest_episode_number(path):
    if not os.path.exists(path): return 0
    episodes = [int(f.split("_")[1]) for f in os.listdir(path) if f.startswith("episode_") and os.path.isdir(os.path.join(path, f))]
    return max(episodes) if episodes else 0

def hg_dagger_save_thread(episode_dir, current_ep, temp_data, record_dt, completion_queue):
    try:
        start_t = time.time()
        v_dir, d_dir = os.path.join(episode_dir, "video"), os.path.join(episode_dir, "data")
        os.makedirs(v_dir, exist_ok=True); os.makedirs(d_dir, exist_ok=True)

        if temp_data:
            fps = int(1.0 / record_dt)
            writers = {}
            for cam_idx, cam_id in enumerate(temp_data[0]['camera_ids'], 1):
                h, w = temp_data[0][f'rgb_{cam_id}'].shape[:2]
                writers[cam_id] = cv2.VideoWriter(os.path.join(v_dir, f"rgb{cam_idx}.mp4"), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
            for frame in temp_data:
                for cid in frame['camera_ids']: 
                    writers[cid].write(cv2.cvtColor(frame[f'rgb_{cid}'], cv2.COLOR_RGB2BGR))
            for w in writers.values(): w.release()

            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as exe:
                def save_frame(idx, fd):
                    fdir = os.path.join(d_dir, f"frame_{idx:06d}")
                    os.makedirs(fdir, exist_ok=True)
                    with open(os.path.join(fdir, "timestamp.txt"), 'w') as f: f.write(str(fd['timestamp']))
                    with open(os.path.join(fdir, "low_dim_data.json"), 'w') as f:
                        json.dump({'robot_joints': fd['robot_joints'].tolist(), 'robot_eef': fd['robot_eef'].tolist(), 'is_expert': fd['is_expert']}, f)
                    for ci, cid in enumerate(fd['camera_ids'], 1):
                        if f'depth_{cid}' in fd: cv2.imwrite(os.path.join(fdir, f"depth{ci}_raw.png"), fd[f'depth_{cid}'])
                exe.map(save_frame, range(len(temp_data)), temp_data)
        completion_queue.put('saved')
        print(f"[Info] Episode {current_ep} annotated & persisted in {time.time()-start_t:.2f}s")
    except Exception as e:
        print(f"[Error] Save failed: {e}")
        completion_queue.put('error')


def main():
    args = get_args()
    data_dir = os.path.join(args.base_dir, args.task, args.obj)
    if args.mode == 'hg_dagger':
        os.makedirs(data_dir, exist_ok=True)
    
    obj_desc = get_obj_description(args.obj)
    base_prompt = get_task_instruction(args.task, obj_desc)
    cond_prompt = f"{base_prompt}. Advantage: positive".strip()
    uncond_prompt = base_prompt.strip()
    
    # Load optional T5 prompt embeddings for value guidance.
    prompt_emb = None
    task_idx = get_task_index(args.task, args.obj)
    if args.t5_emb_dir and task_idx is not None:
        import torch
        pt_path = os.path.join(args.t5_emb_dir, f"fr3_task_{task_idx}.pt")
        if os.path.exists(pt_path):
            tensor = torch.load(pt_path, map_location="cpu").float()
            if tensor.ndim == 3: tensor = tensor.mean(dim=1).squeeze(0)
            elif tensor.ndim == 2: tensor = tensor.squeeze(0) if tensor.size(0) == 1 else tensor.mean(dim=0)
            prompt_emb = tensor.detach().numpy().astype(np.float32)
            print(f"[Info] Successfully loaded T5 Embedding for Task {task_idx}")
            
    with open(args.config, 'r') as f: 
        cfg = yaml.safe_load(f)
        
    cam_ids = parse_cfg_value(cfg.get('camera_ids', '[]'), [])
    wrist_cam, main_cam = cam_ids[0], cam_ids[1] if len(cam_ids) > 1 else cam_ids[0]
    only_rgbs = parse_cfg_value(cfg.get('only_rgbs', '[True, True]'), [True, True])
    sample_dt = args.dt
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

    with SharedMemoryManager() as shm_manager:
        env = MultimodalRobotEnv(
            shm_manager=shm_manager,
            arm_type=arm_type,
            robot_ip=cfg.get('robot_ip', '192.168.58.2'),
            serial_port=cfg.get('serial_port', '/dev/gripper'),
            camera_ids=cam_ids,
            camera_types=parse_cfg_value(cfg.get('camera_types', '[]'), []),
            only_rgbs=only_rgbs,
            resolutions=parse_cfg_value(cfg.get('resolutions', '[]'), []),
            resolutions_depth=parse_cfg_value(cfg.get('resolutions_depth', '[]'), []),
            camera_fps=cfg.get('camera_fps', 60),
            dt=sample_dt,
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
        
        controller = None
        teleop_paused = mp.Value('b', True)
        if args.mode == 'hg_dagger':
            controller = TrackerGloveController(
                shm_manager=shm_manager, 
                frequency=int(1.0 / sample_dt), 
                initial_joints=env.arm_home, 
                gripper_type=cfg.get('gripper_type', 'simple'),
                initial_gripper=env.ee_home, 
                glove_type=cfg.get('glove_type', 'rokoko'),
                hand_type=cfg.get('hand_type', 'right'), 
                glove_ip=cfg.get('glove_ip', '0.0.0.0'), 
                glove_port=cfg.get('glove_port', 14551), 
                tracker_ip=cfg.get('tracker_ip', '0.0.0.0'), 
                tracker_port=cfg.get('tracker_port', 2221),
                m_trans=parse_cfg_value(cfg.get('tracker_m_trans', '[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]'), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                m_rot=parse_cfg_value(cfg.get('tracker_m_rot', '[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]'), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                paused=teleop_paused
            )
            controller.start(); time.sleep(1)

        record_data = []
        rec_state = mp.Value('c', b'I')  # 'I'=Idle, 'R'=Record, 'D'=Decide
        start_timestamp, frame_counter = mp.Value('d', 0.0), mp.Value('i', 0)
        episode_counter = mp.Value('i', get_latest_episode_number(data_dir) + 1 if args.mode == 'hg_dagger' else 1)
        completion_queue = mp.Queue()

        image_display_stop_event = threading.Event()
        image_displayer = ImageDisplayer(
            env, cam_ids, image_display_stop_event, daimon_tac=None, state=rec_state, 
            episode_counter=episode_counter, frame_counter=frame_counter, 
            start_timestamp=start_timestamp, paused=teleop_paused, headless=args.headless
        )
        image_displayer.start()

        agent_dp = WebsocketClientPolicy(host="127.0.0.1", port=SERVER_PORT)
        obs = env.get_obs()
        state = obs['robot_joints'][-1].copy()
        
        # Warmup
        dummy_example = {"image": preprocess_image(obs[f'rgb_{main_cam}'][-1]), "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]), "state": state, "prompt": "warmup"}
        if prompt_emb is not None: dummy_example["prompt_emb"] = prompt_emb
        for _ in range(3): 
            agent_dp.infer(dummy_example, prev_action_chunk=None, num_steps=DENOISE_STEPS, num_candidates=NUM_CANDIDATES, cfg_weight=args.cfg_weight, uncond_prompt="warmup")
        cprint(f"[Info] System Ready. Mode: {args.mode.upper()}", 'green', attrs=['bold'])

        control_state = {'mode': 'POLICY'}
        # Match the ActionQueue timing to the parsed control period.
        action_queue = ActionQueue(dt=sample_dt)
        stop_event = threading.Event()
        
        latest_infer_payload = {}
        payload_lock = threading.Lock()

        # EMA cache used when smoothly switching into teleoperation.
        teleop_ema_state = None

        # Thread 1: dispatch timestamp-aligned physical actions.
        def execution_thread():
            dt = sample_dt
            last_safe_action = None
            while not stop_event.is_set():
                if control_state['mode'] != 'POLICY' or rec_state.value != b'R': 
                    time.sleep(0.01)
                    continue
                item = action_queue.get()
                
                if item is None:
                    # If the queue drains, resend the last safe action to keep control alive.
                    if last_safe_action is not None:
                        t_curr = time.time()
                        env.exec_actions(last_safe_action.reshape(1, -1), np.array([t_curr + dt]), mode=1)
                    time.sleep(0.002)
                    continue
                
                action, target_time = item
                dispatch_time = target_time - dt
                if time.time() - dispatch_time > (dt / 2): continue 
                precise_wait(dispatch_time, time_func=time.time)
                env.exec_actions(action.reshape(1, -1), np.array([target_time]), mode=1)
                last_safe_action = action.copy()  # Track the latest valid smoothed action.
                if args.mode == 'rollout': frame_counter.value += 1
        
        exec_thread = threading.Thread(target=execution_thread, daemon=True)
        exec_thread.start()

        # Thread 2: run inference and trim stale prefix actions.
        def inference_thread():
            dt = sample_dt
            epsilon = 1e-4
            while not stop_event.is_set():
                if control_state['mode'] != 'POLICY' or rec_state.value != b'R':
                    time.sleep(0.01)
                    continue
                with payload_lock:
                    if not latest_infer_payload:
                        time.sleep(0.005)
                        continue
                    payload = latest_infer_payload.copy()
                    latest_infer_payload.clear() 

                example = payload['example']
                obs_time = payload['infer_time']
                infer_start_time = time.time()
                try:
                    response = agent_dp.infer(
                        example, prev_action_chunk=None, execute_horizon=EXECUTE_HORIZON, 
                        num_steps=DENOISE_STEPS, num_candidates=NUM_CANDIDATES,
                        cfg_weight=args.cfg_weight, uncond_prompt=uncond_prompt
                    )
                except Exception as e:
                    print(f"[Inference Error] {e}"); continue

                infer_elapsed = time.time() - infer_start_time
                if control_state['mode'] != 'POLICY' or rec_state.value != b'R': continue
                    
                robot_total_dim = len(state)
                full_action_chunk = response["actions"][:EXECUTE_HORIZON, :robot_total_dim]
                d_actual = max(1, math.ceil((infer_elapsed - epsilon) / dt))
                valid_idx = min(d_actual, EXECUTE_HORIZON - 1)
                next_chunk = full_action_chunk[valid_idx:]
                
                base_target_time = obs_time + (1 + valid_idx) * dt
                scheduled_times = base_target_time + np.arange(next_chunk.shape[0]) * dt
                action_queue.merge(next_chunk, scheduled_times)

        infer_thread = threading.Thread(target=inference_thread, daemon=True)
        infer_thread.start()

        # Main thread: 50 Hz control clock and user interaction.
        try:
            with KeystrokeCounter() as key_counter:
                while not stop_event.is_set():
                    if rec_state.value == b'I':
                        cprint(f"\n>>> 🤖 [{args.mode.upper()}] 按 [Enter] 开始运行...", 'cyan')
                        while rec_state.value == b'I' and not stop_event.is_set():
                            for ks in key_counter.get_press_events():
                                if ks == KeyCode(char='q'): stop_event.set()
                                elif ks == Key.enter:
                                    rec_state.value = b'R'
                                    control_state['mode'] = 'POLICY'
                                    teleop_paused.value = True
                                    action_queue.clear()
                                    with payload_lock: latest_infer_payload.clear()
                                    record_data = []
                                    frame_counter.value = 0
                                    start_timestamp.value = time.time()
                                    cprint(f"\n[Run] Rollout started. Policy in control.", 'green')
                                    break
                            time.sleep(0.05)

                    if stop_event.is_set(): break
                    t_start = time.monotonic() + 0.1
                    iter_idx = 0
                    prev_one = False
                    
                    while rec_state.value == b'R' and not stop_event.is_set():
                        if args.mode == 'rollout' and frame_counter.value >= MAX_EPISODE_STEPS:
                            cprint("\n[Info] 达到最大评估步数，自动结束。", 'green')
                            rec_state.value = b'D'; break

                        t_cycle_end = t_start + (iter_idx + 1) * sample_dt
                        precise_wait(t_cycle_end - 0.01)

                        current_one, enter_pressed = False, False
                        for ks in key_counter.get_press_events():
                            if ks == KeyCode(char='q'): stop_event.set()
                            elif ks == Key.enter: enter_pressed = True
                            elif isinstance(ks, KeyCode) and ks.char == '1': current_one = True
                        
                        if enter_pressed:
                            cprint("\n[Warning] 停止触发，等待数据处理...", 'yellow')
                            rec_state.value = b'D'
                            break

                        # Key "1" toggles between policy and teleop control.
                        if args.mode == 'hg_dagger' and current_one and not prev_one:
                            current_joints = env.get_obs()['robot_joints'][-1].copy()
                            
                            if control_state['mode'] == 'POLICY':
                                action_queue.clear()
                                if controller is not None:
                                    _sync_t0 = time.monotonic()  
                                    controller.sync(env); time.sleep(0.05)
                                    control_state['mode'] = 'TELEOP'
                                    teleop_paused.value = False
                                    # POLICY -> TELEOP: anchor glove EMA at the current robot state.
                                    teleop_ema_state = np.copy(current_joints)
                                    t_start += (time.monotonic() - _sync_t0)
                                    cprint("\n[Info] Teleop Engaged! (Glove EMA active). Press [1] to switch back to Policy.", 'green')
                                    
                            elif control_state['mode'] == 'TELEOP':
                                control_state['mode'] = 'POLICY'
                                teleop_paused.value = True
                                # TELEOP -> POLICY: reset PT2 state and pre-fill a static hold.
                                action_queue.reset_with_state(current_joints)
                                cprint("\n[Info] Policy resumed. (PT2 pre-populated static hold active). Press [1] for Teleop.", 'cyan')
                        prev_one = current_one

                        obs = env.get_obs()
                        
                        # Cache high-frequency data only in hg_dagger mode.
                        if args.mode == 'hg_dagger' and control_state['mode'] in ['POLICY', 'TELEOP']:
                            frame_data = {
                                'timestamp': obs['timestamp'][-1], 'camera_ids': cam_ids,
                                'robot_joints': obs['robot_joints'][-1], 'robot_eef': obs['robot_eef'][-1],
                                'is_expert': (control_state['mode'] == 'TELEOP') 
                            }
                            for idx, cid in enumerate(cam_ids):
                                frame_data[f'rgb_{cid}'] = obs[f'rgb_{cid}'][-1]
                                if not only_rgbs[idx]: frame_data[f'depth_{cid}'] = obs[f'depth_{cid}'][-1]
                            record_data.append(frame_data)
                            frame_counter.value += 1
                        
                        # Dispatch control through policy or teleoperation.
                        if control_state['mode'] == 'POLICY':
                            with payload_lock:
                                raw_state = obs['robot_joints'][-1].copy()
                                latest_infer_payload = {
                                    'example': {"image": preprocess_image(obs[f'rgb_{main_cam}'][-1]), "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]), "state": raw_state, "prompt": cond_prompt},
                                    'infer_time': obs['timestamp'][-1]
                                }
                                if prompt_emb is not None: latest_infer_payload['example']["prompt_emb"] = prompt_emb
                        elif control_state['mode'] == 'TELEOP' and controller is not None:
                            target, ctrl_mode, _ = controller.get_action(obs, sample_dt)
                            if target is not None:
                                # Apply EMA only in joint-position mode to reduce handoff jitter.
                                if ctrl_mode == 1 and teleop_ema_state is not None:
                                    teleop_ema_state = 0.4 * target + 0.6 * teleop_ema_state
                                    exec_target = teleop_ema_state.copy()
                                else:
                                    exec_target = target
                                env.exec_actions(exec_target, t_cycle_end + sample_dt - time.monotonic() + time.time(), mode=ctrl_mode)

                        precise_wait(t_cycle_end); iter_idx += 1

                    # -----------------------------------------------------
                    # Decide whether to save data or reset after a pure rollout.
                    # -----------------------------------------------------
                    if rec_state.value == b'D':
                        if args.mode == 'rollout':
                            cprint("\n[Info] 评估完成，纯 Rollout 模式不落盘数据。", 'green')
                            cprint("[Info] 正在复位环境...", 'cyan')
                            env.reset()
                            rec_state.value = b'I'
                        else:
                            cprint(f"\n>>> ⏸️ [Decision] Episode 结束 (Frames: {frame_counter.value}). 按 [Enter] 保存，按 [b] 丢弃...", 'cyan')
                            decision_made = False
                            while not decision_made and not stop_event.is_set():
                                for ks in key_counter.get_press_events():
                                    if ks == KeyCode(char='q'): stop_event.set(); break
                                    elif ks == Key.enter:
                                        curr_ep = episode_counter.value
                                        threading.Thread(target=hg_dagger_save_thread, args=(os.path.join(data_dir, f"episode_{curr_ep}"), curr_ep, list(record_data), sample_dt, completion_queue), daemon=True).start()
                                        episode_counter.value += 1
                                        decision_made = True
                                        break
                                    elif isinstance(ks, KeyCode) and ks.char == 'b':
                                        cprint("\n[Warning] Data Discarded.", 'red')
                                        decision_made = True
                                        break
                                time.sleep(0.05)
                            
                            # Reset to home after either saving or discarding the episode.
                            if not stop_event.is_set():
                                cprint("[Info] 数据处理完毕，正在复位环境回到原点...", 'cyan')
                                env.reset()
                                rec_state.value = b'I'
                            
        finally:
            stop_event.set()
            exec_thread.join(); infer_thread.join()
            if controller is not None: controller.stop()
            image_display_stop_event.set(); image_displayer.join()
            env.stop()
            cprint("[Info] System Terminated Safely.", 'red')

if __name__ == '__main__':
    main()
