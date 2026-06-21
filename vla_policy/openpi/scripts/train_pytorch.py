"""
PyTorch training entrypoint for PI0/PI05 with multi-GPU and multi-node (DDP) support.
This script mirrors the behavior of the JAX trainer (`scripts/train.py`) but runs
entirely in PyTorch using the `PI0Pytorch` model and your existing config/data
pipeline from `src/openpi/training/config.py` and `src/openpi/training/data_loader.py`.

Usage
Single GPU:
  python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>
  Example:
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume  # Resume from latest checkpoint
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume
Multi-Node Training:
    torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>

"""

import dataclasses
import gc
import logging
import os
import platform
import shutil
import time

import jax
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb

# ==============================================================================
# OpenPI Models & Components
# ==============================================================================
import openpi.models.pi0_config
import openpi.models_pytorch.pi0_pytorch
import openpi.models_pytorch.lewm_pi0_pytorch
import openpi.models_pytorch.lewm_pi06_pytorch  
import openpi.models_pytorch.cleva_wvla           
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

        # Set up debugging environment variables for DDP issues
        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def build_datasets(config: _config.TrainConfig):
    # Use the unified data loader with PyTorch framework
    data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    return data_loader, data_loader.data_config()


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return (
        model.module.state_dict()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return (
        model.module.parameters()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.parameters()
    )


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config):
    """Save a checkpoint with model state, optimizer state, and metadata."""
    if not is_main:
        return

    # Only save if it's time to save or if it's the final step
    if (global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps - 1:
        # Create temporary directory for atomic checkpoint saving
        final_ckpt_dir = config.checkpoint_dir / f"{global_step}"
        tmp_ckpt_dir = config.checkpoint_dir / f"tmp_{global_step}"

        # Remove any existing temp directory and create new one
        if tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir)
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save model state using safetensors (handle shared tensors)
        model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "model.safetensors")

        # Save optimizer state using PyTorch format
        torch.save(optimizer.state_dict(), tmp_ckpt_dir / "optimizer.pt")

        # Save training metadata (avoid saving full config to prevent JAX/Flax compatibility issues)
        metadata = {
            "global_step": global_step,
            "config": dataclasses.asdict(config),
            "timestamp": time.time(),
        }
        torch.save(metadata, tmp_ckpt_dir / "metadata.pt")

        # save norm stats
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(tmp_ckpt_dir / "assets" / data_config.asset_id, norm_stats)

        # Atomically move temp directory to final location
        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)

        logging.info(f"Saved checkpoint at step {global_step} -> {final_ckpt_dir}")

        # Log checkpoint to wandb
        if config.wandb_enabled:
            wandb.log({"checkpoint_step": global_step}, step=global_step)


def load_checkpoint(model, optimizer, checkpoint_dir, device):
    """Load the latest checkpoint and return the global step."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]

    if not checkpoint_steps:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step = max(checkpoint_steps)
    ckpt_dir = checkpoint_dir / f"{latest_step}"

    # Clear memory before loading checkpoints
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    try:
        # Load model state with error handling
        logging.info("Loading model state...")
        safetensors_path = ckpt_dir / "model.safetensors"

        if safetensors_path.exists():
            model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))
            logging.info("Loaded model state from safetensors format")
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_model")

        # Load optimizer state with error handling
        logging.info("Loading optimizer state...")
        optimizer_path = ckpt_dir / "optimizer.pt"

        if optimizer_path.exists():
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            logging.info("Loaded optimizer state from pt format")
        else:
            raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")

        optimizer.load_state_dict(optimizer_state_dict)
        del optimizer_state_dict
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_optimizer")

        # Load metadata
        logging.info("Loading metadata...")
        metadata = torch.load(ckpt_dir / "metadata.pt", map_location=device, weights_only=False)
        global_step = metadata.get("global_step", latest_step)
        del metadata
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_metadata")

        logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            # Clear memory and provide detailed error message
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            log_memory_usage(device, latest_step, "after_oom_error")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]
    return max(checkpoint_steps) if checkpoint_steps else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


def train_loop(config: _config.TrainConfig):
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)

    # Initialize checkpoint directory and wandb
    resuming = False
    if config.resume:
        # Find checkpoint directory based on experiment name
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            # Use validation to find the latest working checkpoint
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(
                    f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}"
                )
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif config.overwrite and config.checkpoint_dir.exists():
        shutil.rmtree(config.checkpoint_dir)
        logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    # Create checkpoint directory with experiment name
    if not resuming:
        # For new runs, create experiment-specific checkpoint directory
        exp_checkpoint_dir = config.checkpoint_dir
        exp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Created experiment checkpoint directory: {exp_checkpoint_dir}")
    else:
        # For resume, checkpoint_dir is already set to the experiment directory
        logging.info(f"Using existing experiment checkpoint directory: {config.checkpoint_dir}")

    # Initialize wandb (only on main process)
    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    # Build data loader using the unified data loader
    world_size = torch.distributed.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(
        f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})"
    )

    loader, data_config = build_datasets(config)

    # Log sample images to wandb on first batch
    if is_main and config.wandb_enabled and not resuming:
        # Create a separate data loader for sample batch to avoid consuming the main loader
        sample_data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=False)
        sample_batch = next(iter(sample_data_loader))
        observation, actions = sample_batch
        sample_batch = observation.to_dict()
        sample_batch["actions"] = actions

        images_to_log = []
        batch_size = next(iter(sample_batch["image"].values())).shape[0]
        for i in range(min(5, batch_size)):
            img_concatenated = torch.cat([img[i].permute(1, 2, 0) for img in sample_batch["image"].values()], axis=1)
            img_concatenated = img_concatenated.cpu().numpy()
            images_to_log.append(wandb.Image(img_concatenated))

        wandb.log({"camera_views": images_to_log}, step=0)

        del sample_batch, observation, actions, images_to_log, img_concatenated
        del sample_data_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Cleared sample batch and data loader from memory")

    # Build model
    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
            pytorch_model_class=getattr(config.model, "pytorch_model_class", "PI0Pytorch"),
            lewm_weight_path=getattr(config.model, "lewm_weight_path", None),
            distill_layer_idx=getattr(config.model, "distill_layer_idx", 24),
            distill_weight=getattr(config.model, "distill_weight", 0.1),
            guidance_max_gamma=getattr(config.model, "guidance_max_gamma", 0.5),
            guidance_threshold=getattr(config.model, "guidance_threshold", 0.3),
            num_stages=getattr(config.model, "num_stages", 10),       
            stage_loss_weight=getattr(config.model, "stage_loss_weight", 0.5), 
        )
    else:
        model_cfg = config.model
        object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    model_class_name = getattr(model_cfg, "pytorch_model_class", "PI0Pytorch")
    
    if model_class_name == "LeWMPI0Pytorch":
        model = openpi.models_pytorch.lewm_pi0_pytorch.LeWMPI0Pytorch(model_cfg).to(device)
        if is_main:
            logging.info(f"🧠 [Architecture] Initialized LeWMPI0Pytorch model with Physical Dynamics Engine.")
    # 🌟 新增路由：LeWMPI06Pytorch
    elif model_class_name == "LeWMPI06Pytorch":
        model = openpi.models_pytorch.lewm_pi06_pytorch.LeWMPI06Pytorch(model_cfg).to(device)
        if is_main:
            logging.info(f"🧠 [Architecture] Initialized LeWMPI06Pytorch (RECAP + Physical Distillation).")
    # 🌟 新增路由：LaVaVLA
    elif model_class_name == "CLEVA_WVLA":
        model = openpi.models_pytorch.cleva_wvla.CLEVA_WVLA(model_cfg).to(device)
        if is_main:
            logging.info(f"🧠 [Architecture] Initialized CLEVA_WVLA.")
    else:
        model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
        if is_main:
            logging.info(f"🧠 [Architecture] Initialized standard PI0Pytorch model.")

    # ============================================================
    # 🌟 Log LeWM-specific parameters (norm stats & distill weights)
    # ============================================================
    # 将新的含有 LeWM 引擎的类加入 tuple 统一判定
    lewm_classes = (
        openpi.models_pytorch.lewm_pi0_pytorch.LeWMPI0Pytorch,
        openpi.models_pytorch.lewm_pi06_pytorch.LeWMPI06Pytorch,
        openpi.models_pytorch.cleva_wvla.CLEVA_WVLA,
    )
    
    if is_main and (isinstance(model, lewm_classes) or 
                    (isinstance(model, torch.nn.parallel.DistributedDataParallel) and 
                     isinstance(model.module, lewm_classes))):
        lewm_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model

        # Action normalization statistics
        if hasattr(lewm_model, 'lewm_action_mean'):
            mean_list = lewm_model.lewm_action_mean.cpu().tolist()
            logging.info(f"LeWM action mean: {mean_list}")
            if config.wandb_enabled:
                wandb.log({"lewm/action_mean": mean_list}, step=0)
        if hasattr(lewm_model, 'lewm_action_std'):
            std_list = lewm_model.lewm_action_std.cpu().tolist()
            logging.info(f"LeWM action std: {std_list}")
            if config.wandb_enabled:
                wandb.log({"lewm/action_std": std_list}, step=0)

        # OpenPI quantile bounds
        if hasattr(lewm_model, 'openpi_action_q01'):
            q01_list = lewm_model.openpi_action_q01.cpu().tolist()
            logging.info(f"OpenPI action q01: {q01_list}")
            if config.wandb_enabled:
                wandb.log({"lewm/openpi_q01": q01_list}, step=0)
        if hasattr(lewm_model, 'openpi_action_q99'):
            q99_list = lewm_model.openpi_action_q99.cpu().tolist()
            logging.info(f"OpenPI action q99: {q99_list}")
            if config.wandb_enabled:
                wandb.log({"lewm/openpi_q99": q99_list}, step=0)

        # Distillation loss weights & Value loss weights
        w_traj = getattr(lewm_model.config, "distill_traj_weight", 0.05)
        w_td = getattr(lewm_model.config, "distill_td_weight", 0.05)
        w_val = getattr(lewm_model.config, "value_loss_weight", 0.0) # 仅 LaVaVLA 有非零值
        
        log_msg = f"Distill weights: traj={w_traj}, td={w_td}"
        wandb_dict = {
            "lewm/distill_traj_weight": w_traj, 
            "lewm/distill_td_weight": w_td
        }
        
        if w_val > 0:
            log_msg += f", value={w_val}"
            wandb_dict["lewm/value_loss_weight"] = w_val
            
        logging.info(log_msg)
        if config.wandb_enabled:
            wandb.log(wandb_dict, step=0)

    if hasattr(model, "gradient_checkpointing_enable"):
        enable_gradient_checkpointing = True
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing for memory optimization")
    else:
        enable_gradient_checkpointing = False
        logging.info("Gradient checkpointing is not supported for this model")

    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
            static_graph=world_size >= 8,
        )

    if config.pytorch_weight_path is not None:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")
        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")
        target_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        safetensors.torch.load_model(target_model, model_path, strict=False)
        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

    vlm_lora = "lora" in getattr(model_cfg, "paligemma_variant", "")
    expert_lora = "lora" in getattr(model_cfg, "action_expert_variant", "")

    debug_counts = {"total": 0, "trainable": 0, "frozen": 0, "vlm_frozen": 0, "expert_frozen": 0}

    for name, param in model.named_parameters():
        trainable = True
        name_lower = name.lower()

        # 根据参数名前缀区分模块
        is_vlm = name.startswith("paligemma_with_expert.paligemma")
        is_expert = name.startswith("paligemma_with_expert.action_expert")

        if is_vlm and vlm_lora and "lora" not in name_lower:
            trainable = False
            debug_counts["vlm_frozen"] += 1
        elif is_expert and expert_lora and "lora" not in name_lower:
            trainable = False
            debug_counts["expert_frozen"] += 1

        # 绝对白名单
        if "value_head" in name_lower or "text_pma_pooler" in name_lower:
            trainable = True

        param.requires_grad = trainable

        if is_main:
            if not trainable:
                print(f"[FREEZE] {name}")
            debug_counts["total"] += 1
            if trainable:
                debug_counts["trainable"] += 1
            else:
                debug_counts["frozen"] += 1

    if is_main:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"🧊 [Freeze Filter] Trainable: {trainable_params:,} / Total: {total_params:,} ({trainable_params/total_params*100:.2f}%)")
        logging.info(f"🧊 [Freeze Debug] Total tensors: {debug_counts['total']}, trainable: {debug_counts['trainable']}, frozen: {debug_counts['frozen']}")
        logging.info(f"   VLM frozen: {debug_counts['vlm_frozen']}, Expert frozen: {debug_counts['expert_frozen']}")
        
    # =========================================================================
    # 🌟 核心修改 1：优雅的参数路由分发 (Parameter Routing)
    # =========================================================================
    backbone_params = []
    value_head_params = []
    
    # 如果你在 config 中定义了 value_lr_multiplier，就会读取它；否则默认放大 10 倍
    value_lr_multiplier = getattr(model_cfg, "value_lr_multiplier", 10.0)
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        # 拦截新加的随机初始化（From Scratch）的旁路模块
        if "value_head" in name or "text_pma_pooler" in name:
            value_head_params.append(param)
        else:
            backbone_params.append(param)
            
    # 构建分组字典
    param_groups = [
        {"params": backbone_params, "lr_multiplier": 1.0}
    ]
    
    if value_head_params:
        param_groups.append({
            "params": value_head_params, 
            "lr_multiplier": value_lr_multiplier
        })
        if is_main:
            logging.info(f"🚀 [Optimizer] Isolated {len(value_head_params)} Value Head tensors with {value_lr_multiplier}x learning rate multiplier.")

    # =========================================================================

    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    optim = torch.optim.AdamW(
        param_groups,
        lr=peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )

    global_step = 0
    if resuming:
        global_step = load_checkpoint(model, optim, config.checkpoint_dir, device)
        logging.info(f"Resumed training from step {global_step}")

    def lr_schedule(step: int):
        if step < warmup_steps:
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []
    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, num_train_steps={config.num_train_steps}"
        )
        logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: {type(config.optimizer).__name__}, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        logging.info("EMA is not supported for PyTorch training")
        logging.info(f"Training precision: {model_cfg.dtype}")

    pbar = (
        tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main)
        if is_main
        else None
    )

    while global_step < config.num_train_steps:
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step // len(loader))

        for observation, actions in loader:
            if global_step >= config.num_train_steps:
                break

            observation = jax.tree.map(lambda x: x.to(device), observation)
            actions = actions.to(torch.float32).to(device)

            current_base_lr = lr_schedule(global_step)
            for pg in optim.param_groups:
                # 获取该组专属的乘子（没有的话默认为 1.0）
                multiplier = pg.get("lr_multiplier", 1.0)
                # 计算出它真正的学习率
                pg["lr"] = current_base_lr * multiplier

            outputs = model(observation, actions)
            
            if isinstance(outputs, tuple):
                loss, loss_metrics = outputs
            else:
                loss = outputs.mean()
                loss_metrics = {"fm_loss": loss.item()}
            
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optimizer.clip_gradient_norm)

            optim.step()
            optim.zero_grad(set_to_none=True)

            if is_main:
                info_entry = {
                    "loss": loss.item(),
                    "learning_rate": optim.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                }
                info_entry.update(loss_metrics)
                infos.append(info_entry)

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time

                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)
                
                avg_fm = sum(info.get("fm_loss", 0) for info in infos) / len(infos)
                avg_traj_loss = sum(info.get("distill_traj_loss", 0) for info in infos) / len(infos)
                avg_td_loss = sum(info.get("distill_td_loss", 0) for info in infos) / len(infos)
                avg_value_loss = sum(info.get("value_loss", 0) for info in infos) / len(infos) # 🌟 解析新模型的 Value Loss
                avg_cos_sim = sum(info.get("distill_cos_sim", 0) for info in infos) / len(infos)
                avg_stage = sum(info.get("stage_loss", 0) for info in infos) / len(infos)

                avg_grad_norm = None
                vals = [info["grad_norm"] for info in infos if info.get("grad_norm") is not None]
                if vals: 
                    avg_grad_norm = sum(vals) / len(vals)

                # Dynamic log string
                log_str = f"step={global_step} loss={avg_loss:.4f} fm={avg_fm:.4f}"
                if avg_traj_loss > 0 or avg_td_loss > 0:
                    log_str += f" traj={avg_traj_loss:.4f} td={avg_td_loss:.4f}"
                if avg_value_loss > 0:
                    log_str += f" val={avg_value_loss:.4f}"
                if avg_cos_sim > 0:
                    log_str += f" cos={avg_cos_sim:.4f}"
                if avg_stage > 0:
                    log_str += f" stage_loss={avg_stage:.4f}"
                log_str += f" lr={avg_lr:.2e} time={elapsed:.1f}s"
                logging.info(log_str)

                if config.wandb_enabled and len(infos) > 0:
                    log_payload = {
                        "train/loss": avg_loss,
                        "train/fm_loss": avg_fm,
                        "train/learning_rate": avg_lr,
                        "train/step": global_step,
                        "train/time_per_step": elapsed / config.log_interval,
                    }
                    if avg_traj_loss > 0 or avg_td_loss > 0:
                        log_payload["train/distill_traj_loss"] = avg_traj_loss
                        log_payload["train/distill_td_loss"] = avg_td_loss
                    if avg_value_loss > 0:
                        log_payload["train/value_loss"] = avg_value_loss
                    if avg_cos_sim > 0:
                        log_payload["train/distill_cos_sim"] = avg_cos_sim
                    if avg_stage > 0:
                        log_payload["train/stage_loss"] = avg_stage
                    if avg_grad_norm is not None:
                        log_payload["train/grad_norm"] = avg_grad_norm
                    
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []

            global_step += 1
            save_checkpoint(model, optim, global_step, config, is_main, data_config)

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "lr": f"{optim.param_groups[0]['lr']:.2e}", "step": global_step}
                )

    if pbar is not None:
        pbar.close()

    if is_main and config.wandb_enabled:
        wandb.finish()

    cleanup_ddp()


def main():
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()