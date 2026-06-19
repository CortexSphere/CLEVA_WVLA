from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy."""
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(
        self,
        obs: dict,
        *,
        noise: np.ndarray | None = None,
        prev_action_chunk: np.ndarray | None = None,  
        **rtc_kwargs  
    ) -> dict:  # type: ignore[misc]
        
        # 🌟 拦截 CFG 参数
        uncond_prompt = rtc_kwargs.pop("uncond_prompt", None)
        cfg_weight = rtc_kwargs.pop("cfg_weight", 1.0)
        has_cfg = (uncond_prompt is not None)
        
        # 处理主输入 (条件分支)
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        
        # 处理无条件分支 (如果有 CFG)
        if has_cfg:
            uncond_obs = jax.tree.map(lambda x: x, obs)
            uncond_obs["prompt"] = uncond_prompt
            uncond_inputs = self._input_transform(uncond_obs)

        # 批次维度转换与设备挂载
        if not self._is_pytorch_model:
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            if has_cfg:
                uncond_inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], uncond_inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            if has_cfg:
                uncond_inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], uncond_inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions or realtime_sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)
            if noise.ndim == 2:
                noise = noise[None, ...]
            sample_kwargs["noise"] = noise

        # 🌟 组装 CFG 引导对象传递给底层
        if has_cfg:
            sample_kwargs["observation_uncond"] = _model.Observation.from_dict(uncond_inputs)
            sample_kwargs["cfg_weight"] = cfg_weight

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        
        if self._is_pytorch_model and prev_action_chunk is not None:
            prev_action_chunk = torch.from_numpy(prev_action_chunk).to(self._pytorch_device)
            if prev_action_chunk.ndim == 2:
                prev_action_chunk = prev_action_chunk[None, ...]
                
            rtc_combined_kwargs = dict(sample_kwargs)
            rtc_combined_kwargs.update(rtc_kwargs)
            
            actions_out = self._model.realtime_sample_actions(
                sample_rng_or_pytorch_device, observation, prev_action_chunk=prev_action_chunk, **rtc_combined_kwargs
            )
            logging.info("RTC mode enabled for smoother trajectory.")  
        else:
            standard_kwargs = dict(sample_kwargs)
            safe_keys = ["num_steps", "num_candidates", "guidance_scale"]
            for key in safe_keys:
                if key in rtc_kwargs:
                    standard_kwargs[key] = rtc_kwargs[key]
                    
            actions_out = self._sample_actions(sample_rng_or_pytorch_device, observation, **standard_kwargs)
            
        model_time = time.monotonic() - start_time
        
        # 安全拆包底层模型返回的字典
        if isinstance(actions_out, dict):
            actions = actions_out["action"]
            action_candidates = actions_out.get("action_candidates")
            traj_values = actions_out.get("trajectory_values")
            best_idx = actions_out.get("best_candidate_idx")
        else:
            actions = actions_out
            action_candidates = None
            traj_values = None
            best_idx = None

        outputs = {
            "state": inputs["state"],
            "actions": actions, 
        }
        
        # 挂载新增的数据特征
        if action_candidates is not None: outputs["action_candidates"] = action_candidates
        if traj_values is not None: outputs["trajectory_values"] = traj_values
        if best_idx is not None: outputs["best_candidate_idx"] = best_idx

        # 转换 outputs 为 numpy
        if self._is_pytorch_model:
            outputs = jax.tree.map(
                lambda x: np.asarray(x[0, ...].detach().to(torch.float32).cpu()), 
                outputs
            )
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        normalized_actions = outputs["actions"]

        outputs = self._output_transform(outputs)
        outputs["normalized_actions"] = normalized_actions
        outputs["policy_timing"] = {"infer_ms": model_time * 1000}
        
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results