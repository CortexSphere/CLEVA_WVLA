"""
VLA Real-World Benchmark Runner (RTC Enabled)
Integrates OpenPI websocket client with the Modular RobotEnv and Evaluation Suite.
"""

import os
import sys
import time
import math
import yaml
import argparse
import threading
import multiprocessing as mp
import numpy as np
from collections import deque
from multiprocessing.managers import SharedMemoryManager

from real_world.utils.robot_env import MultimodalRobotEnv
from real_world.utils.precise_sleep import precise_wait
from real_world.utils.keystroke_counter import KeystrokeCounter, KeyCode

from benchmark.prompts import get_obj_description, get_task_instruction, get_advanced_instruction
from benchmark.suite_generator import BenchmarkSuite
from benchmark.logger import BenchmarkLogger

from openpi_client.websocket_client_policy import WebsocketClientPolicy

# Constants
MAX_EPISODE_STEPS = 5000
SERVER_PORT = 8000
DIM_ACTION = 32      
HORIZON = 50         
s_min = 10           


def preprocess_image(image):
    """图像预处理占位符"""
    return image


class ActionQueue:
    """线程安全的动作队列，专为 RTC (Real-Time Control) 设计"""
    def __init__(self):
        self.queue = deque()
        self.lock = threading.Lock()
        self.start_time = time.time()

    def get(self):
        with self.lock:
            if self.queue:
                return self.queue.popleft() 
            else:
                return None

    def merge(self, now_actions: np.ndarray, scheduled_times):
        """覆盖式合并最新的 action chunk"""
        assert now_actions.shape[0] == len(scheduled_times)
        with self.lock:
            self.queue = deque((np.copy(now_actions[i]), scheduled_times[i]) 
                               for i in range(now_actions.shape[0]))

    def get_remaining_actions(self):
        """获取剩余的计划动作，作为下一次推理的 prev_action_chunk"""
        with self.lock:
            if not self.queue:
                return None
            return np.array([item[0] for item in self.queue])


def get_args():
    parser = argparse.ArgumentParser(description="Run VLA Benchmark Evaluation")
    parser.add_argument('--config', type=str, required=True, help="Path to hardware YAML config")
    parser.add_argument('--mode', type=str, choices=['basic', 'advanced', 'all'], default='all', 
                        help="Benchmark suite mode to run")
    return parser.parse_args()


def main():
    args = get_args()
    
    # 1. 初始化 Benchmark 调度器和日志记录器
    suite = BenchmarkSuite()
    if args.mode in ['basic', 'all']: 
        suite.generate_basic_suite()
    if args.mode in ['advanced', 'all']: 
        suite.generate_advanced_suite()
        
    trials_to_run = suite.get_all_trials()
    logger = BenchmarkLogger()
    
    print(f"[Benchmark] Suite initialized. Total trials to run: {len(trials_to_run)}")
    
    # 2. 解析硬件配置
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    cam_ids = eval(cfg['camera_ids'])
    wrist_cam = cam_ids[0]
    main_cam = cam_ids[1] if len(cam_ids) > 1 else cam_ids[0]
    
    try: 
        mp.set_start_method('spawn')
    except RuntimeError: 
        pass

    with SharedMemoryManager() as shm_manager:
        # 3. 拉起多模态硬件环境
        env = MultimodalRobotEnv(
            shm_manager=shm_manager,
            robot_ip=cfg.get('robot_ip', '192.168.58.2'),
            serial_port=cfg.get('serial_port', '/dev/gripper'),
            camera_ids=cam_ids,
            camera_types=eval(cfg.get('camera_types', '["D435", "D435"]')),
            only_rgbs=eval(cfg.get('only_rgbs', '[True, True]')),
            resolutions=eval(cfg.get('resolutions', '[(640, 480), (640, 480)]')),
            resolutions_depth=eval(cfg.get('resolutions_depth', '[(640, 480), (640, 480)]')),
            camera_fps=cfg.get('camera_fps', 60),
            dt=cfg.get('dt', 0.02),
            n_obs_steps=cfg.get('n_obs_steps', 1),
            max_arm_joints_speed=math.radians(90),
            max_gripper_speed=float('inf'),
            arm_home=np.array(eval(cfg.get('arm_home', '[0.0]*6'))),
            gripper_type=cfg.get('gripper_type', 'simple'),
            gripper_open=cfg.get('gripper_open', 1.14),
            gripper_close=cfg.get('gripper_close', 0.0),
            arm_frequency=cfg.get('arm_frequency', 125),
            control_freq=cfg.get('control_freq', None),
            enable_tac=cfg.get('enable_tac', False),
            sensor_id=cfg.get('sensor_id', ''),
            tactile_capture_fps=cfg.get('tactile_capture_fps', 120),
            arm_filter_window=cfg.get('arm_filter_window', 50)
        )
        print("[Info] Starting Multimodal Environment...")
        env.start()

        try:
            # 4. 连接 VLA 服务端并预热
            agent_dp = WebsocketClientPolicy(host="127.0.0.1", port=SERVER_PORT)
            server_meta = agent_dp.get_server_metadata()
            
            global DIM_ACTION, HORIZON
            DIM_ACTION = server_meta.get('action_dim', 32)
            HORIZON = server_meta.get('action_horizon', 50)

            print(f"[Info] Connected to VLA Server. Action Dim: {DIM_ACTION}, Horizon: {HORIZON}")

            # --- Dummy inference for warm-up ---
            obs = env.get_obs()
            state = obs['robot_joints'][-1]
            if len(state) < DIM_ACTION:
                state = np.pad(state, (0, DIM_ACTION - len(state)), mode='constant')

            example = {
                "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                "state": state,
                "prompt": "Warm up prompt."
            }
            dummy_prev = np.zeros((1, HORIZON, DIM_ACTION))
            print("[Info] Warming up VLA Model...")
            for _ in range(3):
                _ = agent_dp.infer(example, prev_action_chunk=None)
                _ = agent_dp.infer(example, prev_action_chunk=dummy_prev[0], inference_delay=5, execute_horizon=10)
            print("[Info] Warm-up Complete.\n")

            # =======================================================
            # 5. 核心 Benchmark 轮询
            # =======================================================
            for current_trial_idx, trial_info in enumerate(trials_to_run, 1):
                
                # 构建动态 Prompt
                if trial_info["category"].startswith("Basic"):
                    desc = get_obj_description(trial_info["obj"])
                    prompt = get_task_instruction(trial_info["task"], desc)
                else:
                    prompt = get_advanced_instruction(trial_info["task"], trial_info["obj"])

                print("="*80)
                print(f"🌟 Progress: [{current_trial_idx}/{len(trials_to_run)}]")
                print(f"📦 Category: {trial_info['category']} | Trial {trial_info['trial_num']}/5")
                print(f"⚙️  Setup:    {trial_info['setup']}")
                print(f"📝 Prompt:   {prompt}")
                print("="*80)
                
                # 交互阻塞：等待人员摆放测试环境
                input(">>> 🤖 请确认机器人处于 Home 位置。按照上方提示摆放好物体后，按下 [Enter] 开始 Rollout...")

                # 每一轮 Trial 独立初始化控制流变量
                action_queue = ActionQueue()
                action_idx = mp.Value('i', 0)
                stop_event = threading.Event()

                def execution_thread():
                    while not stop_event.is_set() and action_idx.value < MAX_EPISODE_STEPS:
                        item = action_queue.get()
                        if item is None:
                            time.sleep(0.001)
                            continue
                        
                        action, scheduled_time = item
                        actual_current_time = time.time()
                        
                        if (scheduled_time - actual_current_time) < 0.01:
                            continue

                        action_np = action.reshape(1, -1)
                        action_timestamps = np.array([scheduled_time])
                        
                        env.exec_actions(action_np, action_timestamps, mode=1)
                        action_idx.value += 1
                        precise_wait(scheduled_time, time_func=time.time)

                exec_thread = threading.Thread(target=execution_thread, daemon=True)
                exec_thread.start()

                infer_interval = 0.1
                prev_action_chunk = None
                first_action_chunk = True
                
                print("\n[Rollout] 执行中... (按下 'q' 键提前结束当前 Trial，进入打分环节)")

                with KeystrokeCounter() as key_counter:
                    while action_idx.value < MAX_EPISODE_STEPS and not stop_event.is_set():
                        
                        # 监听强制中断
                        for ks in key_counter.get_press_events():
                            if ks == KeyCode(char='q'):
                                print("[Info] Manual stop requested.")
                                stop_event.set()
                                break
                        if stop_event.is_set():
                            break

                        # 获取观测数据
                        obs = env.get_obs()
                        state = obs['robot_joints'][-1]
                        if len(state) < DIM_ACTION: 
                            state = np.pad(state, (0, DIM_ACTION - len(state)), mode='constant')

                        example = {
                            "image": preprocess_image(obs[f'rgb_{main_cam}'][-1]),
                            "wrist_image": preprocess_image(obs[f'rgb_{wrist_cam}'][-1]),
                            "state": state,
                            "prompt": prompt
                        }

                        infer_time = time.time()
                        start = time.perf_counter()
                        prev_action_chunk = action_queue.get_remaining_actions()
                        
                        # RTC 动态调度参数
                        infer_steps = math.ceil(infer_interval / env.dt) if infer_interval > 0 else 0
                        inference_delay = infer_steps
                        execute_horizon = min(max(s_min, infer_steps), HORIZON)

                        # VLA 推理
                        response = agent_dp.infer(
                            example, 
                            prev_action_chunk=prev_action_chunk,
                            inference_delay=inference_delay, 
                            execute_horizon=execute_horizon,
                            schedule="exp", 
                            max_guidance_weight=5.0, 
                            num_steps=10
                        )
                        
                        inference_elapsed = time.perf_counter() - start
                        dt = env.dt
                        infer_interval = math.ceil(inference_elapsed / dt) * dt
                        
                        if first_action_chunk: 
                            start_offset = infer_interval
                            first_action_chunk = False
                            
                        # 提取物理执行动作 (前7维)
                        action_chunk = response["actions"][:HORIZON, :7]
                        next_chunk = np.concatenate([
                            action_chunk[execute_horizon:], 
                            np.zeros((execute_horizon, action_chunk.shape[1]))
                        ], axis=0)
                        
                        action_merge_time = infer_time + execute_horizon * env.dt
                        scheduled_times = infer_time + np.arange(0, next_chunk.shape[0]) * dt + start_offset
                        
                        action_queue.merge(next_chunk, scheduled_times)
                        precise_wait(action_merge_time, time_func=time.time)

                # 结束当前 Trial 的控制线程
                stop_event.set()
                exec_thread.join()
                
                # 机器人复位与打分
                print("\n[Info] Rollout 结束，请使用示教器或外部程序将机械臂复位至 Home 点。")
                
                while True:
                    result = input(">>> ✅ 任务是否成功? (y: 成功 / n: 失败): ").strip().lower()
                    if result in ['y', 'n']: break
                
                is_success = (result == 'y')
                logger.log_trial(trial_info, is_success, action_idx.value)
                env.reset()

        finally:
            env.stop()
            print("[Info] Benchmark Evaluation Terminated Safely.")

if __name__ == '__main__':
    main()