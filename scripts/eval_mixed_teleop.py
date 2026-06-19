"""
Mixed VLA-Teleop Executive Script (HG-DAgger Mode)
Asynchronous RTC Architecture: Decouples 50Hz data recording from ~12.5Hz VLA inference.
Supports Enter to stop & reset, then Enter to save or 'b' to discard.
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
from benchmark.prompts import get_obj_description, get_task_instruction
from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 5000
SERVER_PORT = 8000
DIM_ACTION = 32      
HORIZON = 50         
s_min = 10           

def preprocess_image(image): return image

class ActionQueue:
    def __init__(self):
        self.queue = deque()
        self.lock = threading.Lock()
    def get(self):
        with self.lock: return self.queue.popleft() if self.queue else None
    def merge(self, now_actions: np.ndarray, scheduled_times):
        with self.lock:
            self.queue = deque((np.copy(now_actions[i]), scheduled_times[i]) for i in range(now_actions.shape[0]))
    def get_remaining_actions(self):
        with self.lock: return np.array([item[0] for item in self.queue]) if self.queue else None
    def clear(self):
        with self.lock: self.queue.clear()

def get_args():
    parser = argparse.ArgumentParser(description="HG-DAgger Teleop & Record")
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--task', type=str, required=True, choices=['task1', 'task2'])
    parser.add_argument('--obj', type=str, required=True)
    parser.add_argument('--base_dir', type=str, default='/home/meituan/dataset/hg_dagger')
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
                for cid in frame['camera_ids']: writers[cid].write(cv2.cvtColor(frame[f'rgb_{cid}'], cv2.COLOR_RGB2BGR))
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
    os.makedirs(data_dir, exist_ok=True)
    
    obj_desc = get_obj_description(args.obj)
    prompt = get_task_instruction(args.task, obj_desc)
    
    with open(args.config, 'r') as f: cfg = yaml.safe_load(f)
    cam_ids = eval(cfg['camera_ids'])
    wrist_cam, main_cam = cam_ids[0], cam_ids[1] if len(cam_ids) > 1 else cam_ids[0]
    only_rgbs = eval(cfg.get('only_rgbs', '[True, True]'))
    sample_dt = cfg.get('dt', 0.02)
    
    try: mp.set_start_method('spawn')
    except RuntimeError: pass

    with SharedMemoryManager() as shm_manager:
        # =========================================================
        # 1. 环境初始化 (严格传递全部参数)
        # =========================================================
        env = MultimodalRobotEnv(
            shm_manager=shm_manager,
            arm_type=cfg.get('arm_type', 'FR3'),
            robot_ip=cfg.get('robot_ip', '192.168.58.2'),
            serial_port=cfg.get('serial_port', '/dev/gripper'),
            camera_ids=cam_ids,
            camera_types=eval(cfg.get('camera_types', '["D435", "D435"]')),
            resolutions=eval(cfg.get('resolutions', '[(640, 480), (640, 480)]')),
            resolutions_depth=eval(cfg.get('resolutions_depth', '[(640, 480), (640, 480)]')),
            camera_fps=cfg.get('camera_fps', 60),
            dt=sample_dt,
            n_obs_steps=cfg.get('n_obs_steps', 1),
            max_arm_joints_speed=cfg.get('max_arm_joints_speed', math.radians(90)),
            max_gripper_speed=cfg.get('max_gripper_speed', float('inf')),
            arm_home=np.array(eval(cfg.get('arm_home', '[0.0]*6'))),
            gripper_open=cfg.get('gripper_open', 1.14),
            gripper_close=cfg.get('gripper_close', 0.0),
            gripper_type=cfg.get('gripper_type', 'simple'),
            hand_home=np.array(eval(cfg.get('hand_home', '[60.0]*8'))),
            hand_lib_path=cfg.get('hand_lib_path', '/home/meituan/workspace/policy_env/real_world/utils/hand/libhand_ethercat.so'),
            hand_control_para=eval(cfg.get('hand_control_para', '[0, 0, 0]')),
            arm_frequency=cfg.get('arm_frequency', 125),
            ee_frequency=cfg.get('ee_frequency', 125),
            control_freq=cfg.get('control_freq', None),
            only_rgbs=only_rgbs,
            enable_tac=cfg.get('enable_tac', False),
            sensor_id=cfg.get('sensor_id', '2501130125'),
            tactile_capture_fps=cfg.get('tactile_capture_fps', 120),
            cpu_affinity_map=eval(cfg.get('cpu_affinity_map', 'None')),
            arm_filter_window=cfg.get('arm_filter_window', 40)
        )
        env.start()
        
        teleop_paused = mp.Value('b', True)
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
            m_trans=eval(cfg.get('tracker_m_trans', '[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]')),
            m_rot=eval(cfg.get('tracker_m_rot', '[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]')),
            paused=teleop_paused
        )
        controller.start(); time.sleep(1)

        record_data = []
        rec_state = mp.Value('c', b'I')  # 'I'=Idle, 'R'=Record, 'D'=Decide
        start_timestamp, frame_counter = mp.Value('d', 0.0), mp.Value('i', 0)
        episode_counter = mp.Value('i', get_latest_episode_number(data_dir) + 1)
        completion_queue = mp.Queue()

        image_display_stop_event = threading.Event()
        image_displayer = ImageDisplayer(
            env, cam_ids, image_display_stop_event, daimon_tac=None, state=rec_state, 
            episode_counter=episode_counter, frame_counter=frame_counter, 
            start_timestamp=start_timestamp, paused=teleop_paused
        )
        image_displayer.start()

        agent_dp = WebsocketClientPolicy(host="127.0.0.1", port=SERVER_PORT)
        global DIM_ACTION, HORIZON
        meta = agent_dp.get_server_metadata()
        DIM_ACTION, HORIZON = meta.get('action_dim', 32), meta.get('action_horizon', 50)
        
        obs = env.get_obs()
        state = np.pad(obs['robot_joints'][-1], (0, DIM_ACTION - len(obs['robot_joints'][-1])), mode='constant')
        for _ in range(3): agent_dp.infer({"image": obs[f'rgb_{main_cam}'][-1], "wrist_image": obs[f'rgb_{wrist_cam}'][-1], "state": state, "prompt": "warmup"})
        cprint("[Info] System Ready.", 'green')

        # ---------------------------------------------------------
        # 🌟 线程间共享状态字典 (保障控制模式的安全通信)
        # ---------------------------------------------------------
        control_state = {'mode': 'POLICY'}
        action_queue = ActionQueue()
        stop_event = threading.Event()
        
        # 供推理线程消费的最新帧缓冲
        latest_infer_payload = {}
        payload_lock = threading.Lock()

        # [线程 1] 动作执行线程 (负责把插值后的平滑动作发给机器人)
        def execution_thread():
            while not stop_event.is_set():
                if control_state['mode'] != 'POLICY' or rec_state.value != b'R': 
                    time.sleep(0.01)
                    continue
                item = action_queue.get()
                if item is None or (item[1] - time.time()) < 0.01: continue
                env.exec_actions(item[0].reshape(1, -1), np.array([item[1]]), mode=1)
                precise_wait(item[1], time_func=time.time)
        
        exec_thread = threading.Thread(target=execution_thread, daemon=True)
        exec_thread.start()

        # [线程 2] 独立的异步推理线程
        def inference_thread():
            infer_interval, first_action_chunk, start_offset = 0.1, True, 0.0
            while not stop_event.is_set():
                if control_state['mode'] != 'POLICY' or rec_state.value != b'R':
                    first_action_chunk = True
                    time.sleep(0.01)
                    continue

                with payload_lock:
                    if not latest_infer_payload:
                        time.sleep(0.005)
                        continue
                    payload = latest_infer_payload.copy()
                    latest_infer_payload.clear() 

                example = payload['example']
                infer_time = payload['infer_time']

                start = time.perf_counter()
                prev_action_chunk = action_queue.get_remaining_actions()
                infer_steps = math.ceil(infer_interval / sample_dt) if infer_interval > 0 else 0
                execute_horizon = min(max(s_min, infer_steps), HORIZON)

                try:
                    response = agent_dp.infer(example, prev_action_chunk=prev_action_chunk, inference_delay=infer_steps, execute_horizon=execute_horizon, schedule="exp", max_guidance_weight=5.0, num_steps=10)
                except Exception as e:
                    print(f"[Inference Error] {e}")
                    continue

                inference_elapsed = time.perf_counter() - start
                infer_interval = math.ceil(inference_elapsed / sample_dt) * sample_dt
                if control_state['mode'] != 'POLICY' or rec_state.value != b'R':
                    continue
                if first_action_chunk: 
                    start_offset = infer_interval
                    first_action_chunk = False
                    
                action_chunk = response["actions"][:HORIZON, :7]
                next_chunk = np.concatenate([action_chunk[execute_horizon:], np.zeros((execute_horizon, action_chunk.shape[1]))], axis=0)
                
                scheduled_times = infer_time + np.arange(0, next_chunk.shape[0]) * sample_dt + start_offset
                action_queue.merge(next_chunk, scheduled_times)

        infer_thread = threading.Thread(target=inference_thread, daemon=True)
        infer_thread.start()

        # [主线程] 专注于高频录制、键盘监听和遥操作计算
        try:
            with KeystrokeCounter() as key_counter:
                while not stop_event.is_set():
                    
                    if rec_state.value == b'I':
                        cprint(f"\n>>> 🤖 [Idle] 确认安全后，按 [Enter] 开始录制 Episode {episode_counter.value}...", 'cyan')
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
                                    cprint(f"\n[Record] Episode {episode_counter.value} started. Autonomous Policy in control.", 'green')
                                    break
                            time.sleep(0.05)

                    if stop_event.is_set(): break
                    
                    t_start = time.monotonic() + 0.1
                    iter_idx = 0
                    prev_three = False
                    
                    while rec_state.value == b'R' and not stop_event.is_set():
                        t_cycle_end = t_start + (iter_idx + 1) * sample_dt
                        precise_wait(t_cycle_end - 0.01)

                        current_three, enter_pressed = False, False
                        for ks in key_counter.get_press_events():
                            if ks == KeyCode(char='q'): stop_event.set()
                            elif ks == Key.enter: enter_pressed = True
                            elif isinstance(ks, KeyCode) and ks.char == '3': current_three = True
                        
                        # 1. 强制中断录制 & 硬件复位
                        if enter_pressed:
                            cprint("\n[Warning] [Enter] detected. Stopping record & Resetting robot...", 'yellow')
                            rec_state.value = b'D'
                            env.reset() 
                            break

                        # 2. 状态机切换
                        if current_three and not prev_three:
                            if control_state['mode'] == 'POLICY':
                                control_state['mode'] = 'PAUSED'
                                teleop_paused.value = True
                                action_queue.clear()    
                                cprint("\n[Warning] Policy paused. Press [3] again to start Teleop.", 'yellow')
                            elif control_state['mode'] == 'PAUSED':
                                _sync_t0 = time.monotonic()  
                                controller.sync(env); time.sleep(0.05)
                                control_state['mode'] = 'TELEOP'
                                teleop_paused.value = False
                                t_start += (time.monotonic() - _sync_t0)
                                cprint("\n[Info] Teleop Engaged! (Expert Flag = TRUE).", 'green')
                            elif control_state['mode'] == 'TELEOP':
                                control_state['mode'] = 'POLICY'
                                teleop_paused.value = True
                                cprint("\n[Info] Teleop Released. Policy resumed (Expert Flag = FALSE).", 'cyan')
                        prev_three = current_three

                        obs = env.get_obs()
                        
                        # ==========================================
                        # 高频数据保存 (严格 50Hz)
                        # ==========================================
                        if control_state['mode'] in ['POLICY', 'TELEOP']:
                            frame_data = {
                                'timestamp': obs['timestamp'][-1],
                                'camera_ids': cam_ids,
                                'robot_joints': obs['robot_joints'][-1],
                                'robot_eef': obs['robot_eef'][-1],
                                'is_expert': (control_state['mode'] == 'TELEOP') 
                            }
                            for idx, cid in enumerate(cam_ids):
                                frame_data[f'rgb_{cid}'] = obs[f'rgb_{cid}'][-1]
                                if not only_rgbs[idx]: frame_data[f'depth_{cid}'] = obs[f'depth_{cid}'][-1]
                            record_data.append(frame_data)
                            frame_counter.value += 1
                        
                        # ==========================================
                        # 任务分发：根据模式调度控制权
                        # ==========================================
                        if control_state['mode'] == 'POLICY':
                            with payload_lock:
                                state = np.pad(obs['robot_joints'][-1], (0, DIM_ACTION - len(obs['robot_joints'][-1])), mode='constant')
                                latest_infer_payload = {
                                    'example': {"image": preprocess_image(obs[f'rgb_{main_cam}'][-1]), "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]), "state": state, "prompt": prompt},
                                    'infer_time': time.time()
                                }
                        elif control_state['mode'] == 'TELEOP':
                            target, ctrl_mode, _ = controller.get_action(obs, sample_dt)
                            if target is not None:
                                env.exec_actions(target, t_cycle_end + sample_dt - time.monotonic() + time.time(), mode=ctrl_mode)

                        precise_wait(t_cycle_end); iter_idx += 1

                    # -----------------------------------------------------
                    # 🌟 Decision 判决循环
                    # -----------------------------------------------------
                    if rec_state.value == b'D':
                        cprint(f"\n>>> ⏸️ [Decision] Episode 结束 (Frames: {frame_counter.value}).", 'cyan')
                        cprint(">>> 按 [Enter] 保存数据，按 [b] 丢弃数据...", 'cyan')
                        
                        decision_made = False
                        while not decision_made and not stop_event.is_set():
                            for ks in key_counter.get_press_events():
                                if ks == KeyCode(char='q'): 
                                    stop_event.set(); break
                                elif ks == Key.enter:
                                    curr_ep = episode_counter.value
                                    episode_dir = os.path.join(data_dir, f"episode_{curr_ep}")
                                    temp_data = list(record_data)
                                    record_data = []
                                    cprint(f"\n[Info] Saving Episode {curr_ep}...", 'green')
                                    threading.Thread(target=hg_dagger_save_thread, args=(episode_dir, curr_ep, temp_data, sample_dt, completion_queue), daemon=True).start()
                                    
                                    episode_counter.value += 1
                                    rec_state.value = b'I'
                                    decision_made = True
                                    break
                                elif isinstance(ks, KeyCode) and ks.char == 'b':
                                    cprint("\n[Warning] Data Discarded.", 'red')
                                    record_data = []
                                    rec_state.value = b'I'
                                    decision_made = True
                                    break
                            time.sleep(0.05)
                            
        finally:
            stop_event.set()
            exec_thread.join()
            infer_thread.join()
            controller.stop()
            image_display_stop_event.set()
            image_displayer.join()
            env.stop()
            cprint("[Info] System Terminated Safely.", 'red')

if __name__ == '__main__':
    main()