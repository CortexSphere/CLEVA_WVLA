import collections
import dataclasses
import logging
import math
import pathlib
import time  
import json
import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro
import gymnasium
from gymnasium import spaces
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
import os
import sys
from contextlib import contextmanager
import datetime
# ==========================================
# 🌟 全局静音设置：屏蔽底层警告和无用输出
# ==========================================
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["GYM_DISABLE_ENV_CHECK"] = "True"

@contextmanager
def suppress_stdout_stderr():
    """上下文管理器：将标准输出和标准错误重定向到黑洞，用于屏蔽第三方库中硬编码的 print"""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

LIBERO_DUMMY_ACTION = np.array([0.0] * 6 + [-1.0], dtype=np.float32)
LIBERO_ENV_RESOLUTION = 256  
SUITE_MAP = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger('libero').setLevel(logging.WARNING)  

@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    ports: list[int] = dataclasses.field(default_factory=lambda: [8000])
    resize_size: int = 224
    replan_steps: int = 5
    task_suite_names: list[str] = dataclasses.field(default_factory=lambda: ["libero_spatial"]) 
    num_steps_wait: int = 10  
    num_trials_per_task: int = 50  
    num_env: int = 50  
    gpus: list[int] = dataclasses.field(default_factory=lambda: [0])  
    video_out_path: str = "data/libero/videos"  
    seed: int = 7  


class ObservationWrapperLibero(gymnasium.Env):
    def __init__(self, env, suite_id, task_id, init_state, obs_dim=8, action_dim=7):
        self.env = env
        self.suite_id = suite_id
        self.task_id = task_id
        self.init_state = init_state
        
        self.is_done = False
        self.last_obs = None
        self.last_info = {}
        
        self.action_space = spaces.Box(low=-np.ones(action_dim), high=np.ones(action_dim), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8),
                "wrist_image": spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8),
                "state": spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
                "suite_id": spaces.Box(low=0, high=3, shape=(1,), dtype=np.int32),
                "task_id": spaces.Box(low=0, high=500, shape=(1,), dtype=np.int32),
            }
        )

    def seed(self, seed=None):
        self.env.seed(seed)

    def reset(self, **kwargs):
        seed = kwargs.get("seed", None)
        if seed is not None:
            self.seed(seed)
        _ = self.env.reset()  
        raw_obs = self.env.set_init_state(self.init_state)
        obs = self._flatten_obs(raw_obs)
        
        self.is_done = False
        self.last_obs = obs
        self.last_info = {}
        return obs, {}  

    def step(self, action):
        if self.is_done:
            return self.last_obs, 0.0, False, False, self.last_info

        raw_next_obs, reward, done, info = self.env.step(action)
        obs = self._flatten_obs(raw_next_obs)
        
        self.is_done = done
        self.last_obs = obs
        self.last_info = info
        return obs, reward, done, False, info

    def set_init_state(self, init_state):
        self.init_state = init_state

    def force_done(self):
        self.is_done = True

    def _flatten_obs(self, obs):
        state = np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        )
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
        wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, 224, 224))
        return {
            "image": img,
            "wrist_image": wrist_img,
            "state": state,
            "suite_id": np.array([self.suite_id], dtype=np.int32),
            "task_id": np.array([self.task_id], dtype=np.int32),
        }

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

def eval_single_task(suite_name, task_id, args, port):
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, port)
    np.random.seed(args.seed + task_id)  
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[suite_name]()
    task = task_suite.get_task(task_id)
    task_description = task.language
    initial_states = task_suite.get_task_init_states(task_id)
    num_states = len(initial_states)
    
    if num_states == 0:
        raise ValueError(f"No initial states for task {task_id} in suite {suite_name}")
        
    task_segment = task_description.replace(" ", "_")
    suite_video_dir = pathlib.Path(args.video_out_path) / suite_name
    task_video_dir = suite_video_dir / task_segment
    
    if task_video_dir.exists():
        existing_videos = list(task_video_dir.glob("rollout_*.mp4"))
        
        if len(existing_videos) == args.num_trials_per_task:
            successes = sum(1 for v in existing_videos if "_success_" in v.name)
            logging.info(f"[Resume] Task '{task_description}' already completed. Loaded {successes}/{args.num_trials_per_task} from disk.")
            return task_description, successes, args.num_trials_per_task
            
        elif len(existing_videos) > 0:
            logging.info(f"[Resume] Found incomplete results for '{task_description}' ({len(existing_videos)}/{args.num_trials_per_task} videos). Cleaning up and re-evaluating...")
            for v in existing_videos:
                try:
                    v.unlink()
                except Exception as e:
                    logging.warning(f"Failed to delete partial video {v}: {e}")
    # ==========================================

    task_video_dir.mkdir(parents=True, exist_ok=True)
    
    if suite_name == "libero_spatial": max_steps = 220
    elif suite_name == "libero_object": max_steps = 280
    elif suite_name == "libero_goal": max_steps = 300
    elif suite_name == "libero_10": max_steps = 520
    elif suite_name == "libero_90": max_steps = 400
    else: raise ValueError(f"Unknown task suite: {suite_name}")
    
    suite_id = SUITE_MAP.index(suite_name)
    assert args.num_trials_per_task % args.num_env == 0, "num_trials_per_task must be divisible by num_env"
    
    num_repeats = args.num_trials_per_task // args.num_env
    num_trials = args.num_trials_per_task
    all_trial_states = [initial_states[k % num_states] for k in range(num_trials)]
    env_init_states = [all_trial_states[i :: args.num_env] for i in range(args.num_env)]

    def make_libero_env(init_state, seed_offset, gpu):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env_args = {
            "bddl_file_name": task_bddl_file,
            "camera_heights": LIBERO_ENV_RESOLUTION,
            "camera_widths": LIBERO_ENV_RESOLUTION,
        }
        
        # 🌟 屏蔽第三方库初始化时的硬编码 print 输出
        with suppress_stdout_stderr():
            env = OffScreenRenderEnv(**env_args)
            env.seed(args.seed + seed_offset)
            vis_settings = {"grippers": False, "pose_indicators": False, "env": True, "robots": True}
            env.env.visualize(vis_settings=vis_settings)
            env = ObservationWrapperLibero(env, suite_id, task_id, init_state)
            
        return env

    env_fns = [
        lambda i=i: make_libero_env(env_init_states[i][0], i, args.gpus[i % len(args.gpus)]) for i in range(args.num_env)
    ]
    vec_env = SubprocVecEnv(env_fns)
    obs = vec_env.reset()
    
    dummy_actions = np.tile(LIBERO_DUMMY_ACTION, (args.num_env, 1))
    for _ in range(args.num_steps_wait):
        vec_env.step(dummy_actions)
        
    current_trial = [0] * args.num_env  
    per_episode_steps = [0] * args.num_env  
    wait_steps_left = [0] * args.num_env  
    action_plans = [collections.deque() for _ in range(args.num_env)]
    replay_images = [[[] for _ in range(num_repeats)] for _ in range(args.num_env)]
    episode_dones = [False] * args.num_env
    episode_success = [[] for _ in range(args.num_env)]
    
    logging.info(f"\nSuite: {suite_name} | Task: {task_description}")
    logging.info(f"Starting {args.num_trials_per_task} trials in parallel with {args.num_env} envs...")

    def all_finished():
        return all(current_trial[i] == num_repeats for i in range(args.num_env))

    task_successes = 0
    task_episodes = args.num_trials_per_task
    
    try:
        while not all_finished():
            active_mask = np.array(
                [
                    wait_steps_left[j] == 0
                    and not episode_dones[j]
                    and current_trial[j] < num_repeats
                    for j in range(args.num_env)
                ]
            )
            active_indices = np.where(active_mask)[0]
            
            for i in active_indices:
                replay_images[i][current_trial[i]].append(obs["image"][i])
                
            need_replan_mask = (np.array([len(action_plans[i]) == 0 for i in range(args.num_env)]) & active_mask)
            need_replan_indices = np.where(need_replan_mask)[0]
            
            if len(need_replan_indices) > 0:
                obs_list = []
                for i in need_replan_indices:
                    element = {
                        "observation/image": obs["image"][i],
                        "observation/wrist_image": obs["wrist_image"][i],
                        "observation/state": obs["state"][i],
                        "prompt": str(task_description),
                    }
                    obs_list.append(element)
                    
                batch_results = client.infer_batch(obs_list)
                
                for j, i in enumerate(need_replan_indices):
                    action_chunk = batch_results[j]["actions"]
                    action_plans[i].extend(action_chunk[: args.replan_steps])
                    
            actions = np.tile(LIBERO_DUMMY_ACTION, (args.num_env, 1))
            for i in active_indices:
                actions[i] = action_plans[i].popleft()
                
            next_obs, rewards, dones, infos = vec_env.step(actions)
            
            for i in active_indices:
                per_episode_steps[i] += 1
                
            for i in range(args.num_env):
                if wait_steps_left[i] > 0:
                    wait_steps_left[i] -= 1
                    
                if not episode_dones[i]:
                    if dones[i] or per_episode_steps[i] >= max_steps:
                        episode_dones[i] = True
                        success = rewards[i] == 1 if dones[i] else False
                        episode_success[i].append(success)
                        current_trial[i] += 1
                        
                        action_plans[i].clear()  
                        per_episode_steps[i] = 0
                        
                        if current_trial[i] < num_repeats:
                            init_state = env_init_states[i][current_trial[i]]
                            vec_env.env_method("set_init_state", init_state, indices=[i])
                            new_obs_single, _ = vec_env.env_method("reset", indices=[i])[0]
                            for key in obs:
                                obs[key][i] = new_obs_single[key]
                            episode_dones[i] = False
                            wait_steps_left[i] = args.num_steps_wait
                        else:
                            episode_dones[i] = True
                            wait_steps_left[i] = 0
                            vec_env.env_method("force_done", indices=[i])
            obs = next_obs
            
    except Exception as e:
        logging.error(f"Task '{task_description}' failed unexpectedly: {e}")
        
    finally:
        try:
            vec_env.close()
        except Exception:
            pass

        for i in range(args.num_env):
            for j in range(num_repeats):
                if j >= len(episode_success[i]):
                    continue
                    
                success = episode_success[i][j]
                if success:
                    task_successes += 1
                    
                if j < len(replay_images[i]) and len(replay_images[i][j]) > 0:
                    global_i = i + j * args.num_env
                    suffix = "success" if success else "failure"
                    try:
                        imageio.mimwrite(
                            task_video_dir / f"rollout_{task_segment}_{suffix}_{global_i}.mp4",
                            [np.asarray(x) for x in replay_images[i][j]],
                            fps=50,
                        )
                    except Exception as vid_e:
                        logging.error(f"Failed to save video for {task_segment} [{global_i}]: {vid_e}")

        logging.info(f"Task '{task_description}' complete. Rate: {task_successes}/{task_episodes}")
        return task_description, task_successes, task_episodes

def eval_libero(args: Args) -> None:
    np.random.seed(args.seed)
    num_clients = len(args.ports)
    all_tasks = []
    
    for suite_name in args.task_suite_names:
        benchmark_dict = benchmark.get_benchmark_dict()
        task_suite = benchmark_dict[suite_name]()
        num_tasks_in_suite = task_suite.n_tasks
        logging.info(f"Task suite: {suite_name} with {num_tasks_in_suite} tasks")
        pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
        for task_id in range(num_tasks_in_suite):
            all_tasks.append((suite_name, task_id, args, args.ports[len(all_tasks) % num_clients]))
            
    total_episodes, total_successes = 0, 0
    report_dict = {}  
    
    with ProcessPoolExecutor(max_workers=num_clients) as executor:
        futures = [executor.submit(eval_single_task, *task) for task in all_tasks]
        pbar = tqdm.tqdm(as_completed(futures), total=len(all_tasks), desc="Overall Progress")
        start_time = time.time()
        for future in pbar:
            task_desc, task_successes, task_episodes = future.result()
            total_successes += task_successes
            total_episodes += task_episodes
            
            report_dict[task_desc] = {
                "successes": task_successes,
                "episodes": task_episodes,
                "success_rate": task_successes / task_episodes if task_episodes > 0 else 0.0
            }
            
            elapsed = time.time() - start_time
            completed = pbar.n + 1
            eta = (elapsed / completed) * (len(all_tasks) - completed) if completed > 0 else 0
            pbar.set_postfix({"ETA": f"{eta / 60:.2f} min", "Success Rate": f"{total_successes / total_episodes:.3f}" if total_episodes > 0 else "N/A"})
            
    final_sr = float(total_successes) / float(total_episodes) if total_episodes > 0 else 0.0
    logging.info(f"Final success rate: {final_sr:.3f}")
    logging.info(f"Total episodes: {total_episodes}")
    
    # ==========================================
    # 🌟 新增功能：自动导出 JSON 报表
    # ==========================================
    report_data = {
        "overall_summary": {
            "total_successes": total_successes,
            "total_episodes": total_episodes,
            "overall_success_rate": final_sr
        },
        "per_task_details": report_dict
    }
    
    report_file_path = pathlib.Path(args.video_out_path) / "evaluation_report.json"
    try:
        with open(report_file_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=4, ensure_ascii=False)
        logging.info(f"Evaluation JSON report saved successfully to: {report_file_path}")
    except Exception as e:
        logging.error(f"Failed to save JSON report: {e}")

def _quat2axisangle(quat):
    if quat[3] > 1.0: quat[3] = 1.0
    elif quat[3] < -1.0: quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0): return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)