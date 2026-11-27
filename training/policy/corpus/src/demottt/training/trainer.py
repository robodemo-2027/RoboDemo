# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Jinhui YE / HKUST University] in [2025].


"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).  
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.  
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).  
"""

# Training must enter through the checked public CLI before importing Accelerate.
if __name__ == "__main__":
    raise SystemExit("Use: torchrun training/train_policy.py --help")

# Standard Library
import argparse
import gc
import json
import math
import os
from pathlib import Path
from typing import Tuple
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
import re

# Third-Party Libraries
import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
import yaml
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from demottt._vendor.starvla.training.trainer_utils.trainer_tools import normalize_dotlist_args
from demottt._vendor.starvla.model.framework import build_framework
from demottt._vendor.starvla.training.trainer_utils.trainer_tools import TrainerUtils
from demottt._vendor.starvla.training.trainer_utils.trainer_tools import build_param_lr_groups
from demottt._vendor.starvla.training.trainer_utils.config_tracker import wrap_config, AccessTrackedConfig
from demottt.training.checkpoint import retain_owned_checkpoints, save_weights_atomic
from demottt.training.diagnostics import record_cuda_memory
from demottt.training.continuation import (
    continuation_step, load_continuation_weights, position_scheduler,
    set_data_epoch, write_continuation_receipt, source_schedule_steps, extend_cosine_schedule,
    continuation_data_epoch,
)
from demottt.training.maintenance import RankZeroMaintenance

_distributed_backend = os.environ.get("STARVLA_DISTRIBUTED_BACKEND", "deepspeed")
if _distributed_backend not in {"deepspeed", "ddp"}:
    raise ValueError(
        "STARVLA_DISTRIBUTED_BACKEND must be 'deepspeed' or 'ddp', "
        f"got {_distributed_backend!r}"
    )
deepspeed_plugin = DeepSpeedPlugin() if _distributed_backend == "deepspeed" else None
_ddp_find_unused = os.environ.get("STARVLA_DDP_FIND_UNUSED_PARAMETERS", "0") == "1"
ddp_kwargs = (
    [DistributedDataParallelKwargs(find_unused_parameters=_ddp_find_unused)]
    if _distributed_backend == "ddp"
    else None
)
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin, kwargs_handlers=ddp_kwargs)
accelerator.print(accelerator.state)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# Initialize Overwatch =>> Wraps `logging.Logger`
from accelerate.logging import get_logger

logger = get_logger(__name__)


def load_fast_tokenizer():
    fast_tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    return fast_tokenizer


def setup_directories(cfg) -> Path:
    """create output directory and save config"""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        # create output directory and checkpoint directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

        # # save config
        # OmegaConf.save(cfg, output_dir / "config.yaml")
        # with open(output_dir / "config.yaml", "r") as f_yaml, open(output_dir / "config.json", "w") as f_json:
        #     yaml_cfg = yaml.safe_load(f_yaml)
        #     json.dump(yaml_cfg, f_json, indent=2)

    return output_dir


def build_model(cfg) -> torch.nn.Module:
    """build model framework"""
    logger.info(f"Loading Base VLM `{cfg.framework.qwenvl.base_vlm}` from ID/Path")
    model = build_framework(cfg)

    return model


# here changes need to 📦 encapsulate Dataloader
from demottt._vendor.starvla.dataloader import build_dataloader


def prepare_data(cfg, accelerator, output_dir) -> Tuple[DataLoader, DataLoader]:
    """prepare training data"""
    # VLA data loader
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()

    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """set optimizer and scheduler"""
    # initialize optimizer
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
        fused=bool(cfg.trainer.optimizer.get("fused", False)),
    )

    # print optimizer group info
    if dist.is_initialized() and dist.get_rank() == 0:
        for i, group in enumerate(optimizer.param_groups):
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # ------------------------------------------------------------------
    # Compensate for accelerator.prepare wrapping this scheduler with
    # AcceleratedScheduler. When split_batches=False (the default), the
    # wrapper calls the underlying scheduler.step() `num_processes` times
    # per optimizer step (see accelerate.scheduler.AcceleratedScheduler.step).
    # If we naively pass num_training_steps=cfg.trainer.max_train_steps, the
    # cosine schedule hits min_lr after only max_train_steps/num_processes
    # optimizer steps and then oscillates back and forth for the rest of
    # training. Same story for warmup: it finishes in
    # num_warmup_steps/num_processes optimizer steps.
    #
    # Fix: pre-multiply both counts by num_processes so the underlying
    # scheduler sees the correct target after all AcceleratedScheduler
    # amplifications. gradient_accumulation_steps=1 in yaml already, so no
    # additional scaling needed on that axis.
    # ------------------------------------------------------------------
    num_processes = 1
    try:
        if dist.is_initialized():
            num_processes = dist.get_world_size()
    except Exception:
        pass
    scaled_warmup = int(cfg.trainer.num_warmup_steps) * num_processes
    source_total = source_schedule_steps(cfg)
    scaled_total = source_total * num_processes
    if dist.is_initialized() and dist.get_rank() == 0:
        logger.info(
            f"[lr] num_processes={num_processes}  "
            f"num_warmup_steps: {cfg.trainer.num_warmup_steps} -> {scaled_warmup}  "
            f"max_train_steps: {cfg.trainer.max_train_steps} -> {scaled_total}  "
            f"(pre-scaled for AcceleratedScheduler.split_batches=False)"
        )

    # initialize learning rate scheduler
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=scaled_warmup,
        num_training_steps=scaled_total,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,  # minimum learning rate
    )
    if continuation_step(cfg):
        extend_cosine_schedule(
            lr_scheduler, resume_step=continuation_step(cfg), original_total=source_total,
            target_total=int(cfg.trainer.max_train_steps), world_size=num_processes,
        )

    return optimizer, lr_scheduler


def compute_max_train_steps(cfg, accelerator, vla_train_dataloader, max_train_epochs: int) -> Tuple[int, int, int]:
    """compute max_train_steps from epochs and data size"""
    per_device_batch_size = cfg.datasets.vla_data.per_device_batch_size
    total_batch_size = (
        per_device_batch_size
        * accelerator.num_processes
        * accelerator.gradient_accumulation_steps
    )
    dataset_size = None
    if hasattr(vla_train_dataloader, "dataset") and vla_train_dataloader.dataset is not None:
        try:
            dataset_size = len(vla_train_dataloader.dataset)
        except TypeError:
            dataset_size = None
    if dataset_size is None:
        dataset_size = len(vla_train_dataloader) * per_device_batch_size
    if bool(cfg.datasets.vla_data.get("pad_episode_lanes", False)):
        # Episode-preserving lanes may replay a small tail; count actual waves.
        steps_per_epoch = math.ceil(len(vla_train_dataloader) / accelerator.num_processes)
    else:
        steps_per_epoch = math.ceil(dataset_size / total_batch_size)
    max_train_steps = steps_per_epoch * max_train_epochs
    return max_train_steps, dataset_size, total_batch_size


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        # training status tracking
        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()
        self._owned_checkpoint_paths = []
        self.full_state_checkpoints = cfg.trainer.get("checkpoint_format", "weights_only") == "ddp_full_state"
        self.vla_epoch_count = 0
        self.batches_in_epoch = 0
        self.pending_resume_rng = None
        self.checkpoint_boundary_rng = None
        self._last_full_checkpoint_step = None
        self._last_full_checkpoint_path = None
        if self.full_state_checkpoints:
            from demottt.training.state_checkpoint import training_contract
            self.resume_contract = training_contract(cfg._cfg if isinstance(cfg, AccessTrackedConfig) else cfg)
    
    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # load pretrained weights
        self._init_checkpointing() # TODO merge with load pretrained weights

        # NOTE: LR scheduler resume catch-up runs AFTER accelerator.prepare
        # below, not here. When the scheduler is prepared by accelerator with
        # gradient_accumulation_steps > 1, each scheduler.step() call only
        # actually advances the underlying scheduler every grad_accum calls,
        # so we need the wrapped scheduler to catch up properly.

        # freeze parameters
        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)

        #  print model trainable parameters:
        self.print_trainable_parameters(self.model)

        # initialize distributed training components
        # Include lr_scheduler in the prepare call so accelerator can gate
        # scheduler.step() advancement by gradient_accumulation_steps. Without
        # this the raw scheduler advances every mini-batch while the optimizer
        # only advances every grad_accum steps, so the cosine curve reaches
        # min_lr at completed_steps = max_train_steps / grad_accum and then
        # enters a second period, sending lr back up to the base value.
        (
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
            self.lr_scheduler,
        ) = self.setup_distributed_training(
            self.accelerator,  # must be the first param
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
            self.lr_scheduler,
        )

        # Now that the scheduler is wrapped, catch it up to completed_steps.
        self.maintenance = RankZeroMaintenance(
            int(self.config.trainer.get("maintenance_timeout_seconds", 1800)),
        )
        resume = self.config.trainer.get("resume_from")
        if resume:
            from demottt.training.state_checkpoint import load_training_state
            metadata = load_training_state(
                self, resume, contract=self.resume_contract,
                verify_tensors=bool(self.config.trainer.get("verify_resume_tensors", False)),
            )
            self.maintenance.run("resume-receipt", lambda: Path(
                self.config.output_dir, "resume.json"
            ).write_text(json.dumps({
                "source_checkpoint": str(resume), "completed_steps": self.completed_steps,
                "restored": metadata["resume_kind"], "world_size": metadata["world_size"],
                "learning_rates": self.lr_scheduler.get_last_lr(),
                "data_epoch": self.vla_epoch_count, "batches_in_epoch": self.batches_in_epoch,
            }, indent=2) + "\n"))
            logger.info("Restored model/Adam/scheduler and per-rank state at step %d", self.completed_steps)
        else:
            self._adjust_lr_scheduler_for_resume()

        if getattr(self.config.trainer, "use_torch_compile", False):
            logger.info("Applying torch.compile to model...")
            self.model = torch.compile(
                self.model,
                mode="max-autotune",
                fullgraph=False,
                dynamic=True,
                disable=lambda fn: "flash_attn" in str(fn),
            )
            logger.info("✅ Model compiled with torch.compile (flash_attn excluded, max-autotune mode)")

        self._init_wandb()


    def _adjust_lr_scheduler_for_resume(self):
        """根据已完成的步数调整学习率调度器状态

        Called AFTER accelerator.prepare wraps the scheduler. When
        gradient_accumulation_steps > 1, the wrapped scheduler only
        advances its underlying counter every grad_accum calls, so we
        need to call step() (completed_steps * grad_accum) times to
        catch up to the same lr point.
        """
        if self.completed_steps > 0:
            if continuation_step(self.config):
                self.continuation_scheduler_state = position_scheduler(
                    self.lr_scheduler, self.completed_steps, self.accelerator.num_processes,
                )
                logger.warning(
                    "Weights-only continuation at step %d: optimizer/RNG/TBPTT state is reset; LR=%s",
                    self.completed_steps, self.lr_scheduler.get_last_lr(),
                )
                return
            grad_accum = max(1, int(getattr(self.accelerator, "gradient_accumulation_steps", 1)))
            catch_up = self.completed_steps * grad_accum
            logger.info(
                f"Adjusting LR scheduler for resume: completed_steps={self.completed_steps}, "
                f"grad_accum={grad_accum}, calling scheduler.step() x {catch_up}"
            )

            for _ in range(catch_up):
                self.lr_scheduler.step()

            logger.info(f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}")

    def _calculate_total_batch_size(self):
        """calculate global batch size"""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """initialize TensorBoard"""
        if self.accelerator.is_main_process:
            log_dir = os.path.join(self.config.output_dir, "tensorboard")
            self.writer = SummaryWriter(log_dir)
            logger.info(f"TensorBoard writer initialized at {log_dir}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        if self.config.trainer.get("resume_from"):
            # Restore after accelerator.prepare wraps the optimizer/scheduler.
            return

        # 获取预训练检查点和是否恢复训练的标志
        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint
        step = continuation_step(self.config)
        if step:
            load_continuation_weights(self.model, pretrained_checkpoint)
            self.completed_steps = step
            logger.warning("Strict weights load complete; continuing the original step budget from %d", step)
            return
        # TODO retinking resume and load from pretrained_checkpoint
        if is_resume:
            # 恢复训练状态
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}")
                return None
            else:
                logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
                self.completed_steps = 0

        # 加载预训练权重
        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            # try:
            #     self.completed_steps = int(re.search(r"steps_(\d+)_pytorch_model\.pt", pretrained_checkpoint).group(1))
            # except AttributeError:
            #     logger.warning(f"Could not parse steps from pretrained checkpoint: {pretrained_checkpoint}")
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info(
                "No trainer resume checkpoint provided; using framework initialization "
                "(including any configured pretrained backbone weights)."
            )
            self.completed_steps = 0
    

    def _load_checkpoint(self, checkpoint_path):
        """load checkpoint"""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    @staticmethod
    def _release_train_memory():
        """Best-effort release of cached CPU/GPU memory before memory-heavy ops (e.g. checkpoint)."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _is_checkpoint_step(self) -> bool:
        save_interval = int(self.config.trainer.save_interval)
        extra = tuple(self.config.trainer.get("save_at_steps", []))
        return self.completed_steps > 0 and (
            self.completed_steps % save_interval == 0 or self.completed_steps in extra
        )

    def _save_checkpoint(self):
        """Save the configured format at a completed optimizer boundary."""
        self._release_train_memory()
        if getattr(self, "full_state_checkpoints", False):
            from demottt.training.state_checkpoint import capture_rng, restore_rng, save_training_state
            rng = self.checkpoint_boundary_rng or capture_rng(self.accelerator.device)
            try:
                started = time.perf_counter()
                destination = save_training_state(self, contract=self.resume_contract, rng_state=rng)
                self._last_full_checkpoint_step = self.completed_steps
                self._last_full_checkpoint_path = destination
                def record_state_checkpoint():
                    with open(Path(self.config.output_dir) / "summary.jsonl", "a") as handle:
                        handle.write(json.dumps({
                            "steps": self.completed_steps, "checkpoint_kind": "ddp_full_state",
                            "path": str(destination),
                            "retention": ("latest_full_and_milestone_weights"
                                          if int(self.config.trainer.get("checkpoint_keep_last", 0)) == 1
                                          else "keep_all"),
                            "retention_actions": getattr(self, "last_retention_actions", []),
                        }) + "\n")
                self.maintenance.run("record-state-checkpoint", record_state_checkpoint)
                logger.info("Full DDP checkpoint saved: %s (%.2fs)", destination, time.perf_counter() - started)
            finally:
                # Rich hyperlink formatting can consume Python's global RNG.
                # Checkpoint I/O and its logging must not perturb training.
                restore_rng(rng, self.accelerator.device)
            return

        def save():
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
            state_dict = self.accelerator.get_state_dict(self.model)
            weights_path = Path(checkpoint_path + "_pytorch_model.pt")
            save_weights_atomic(state_dict, weights_path)
            del state_dict
            self._release_train_memory()
            self._owned_checkpoint_paths.append(weights_path)
            retain_owned_checkpoints(
                self._owned_checkpoint_paths, int(self.config.trainer.get("checkpoint_keep_last", 0)),
            )

            summary_data = {
                "steps": self.completed_steps,
                "checkpoint_kind": "weights_only",
                "exact_resume": False,
            }
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(
                    output_dir / "accessed-config.yaml",
                    use_original_values=False,
                )
                logger.info("✅ Configuration files saved")

        started = time.perf_counter()
        self.maintenance.run(f"checkpoint-{self.completed_steps}", save)
        logger.info("Checkpoint maintenance completed in %.2fs", time.perf_counter() - started)

    def _log_metrics(self, metrics):
        """record training metrics"""
        if self.completed_steps % self.config.trainer.logging_frequency == 0:
            if self.accelerator.is_main_process:
                # add learning rate 
                metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0] # see lr group in yaml.trainer.learning_rate

                # add epoch info
                metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
                with open(Path(self.config.output_dir) / "metrics.jsonl", "a") as handle:
                    handle.write(json.dumps({"step": self.completed_steps, **metrics}) + "\n")

                # record to TensorBoard
                for key, value in metrics.items():
                    self.writer.add_scalar(key, value, self.completed_steps)
                # debug output
                logger.info(f"Step {self.completed_steps}, Loss: {metrics}")

    def _create_data_iterators(self):
        """create data iterators"""
        if self.full_state_checkpoints:
            from accelerate import skip_first_batches
            if self.batches_in_epoch == len(self.vla_train_dataloader):
                # An exhausted DataLoaderShard can yield None when all its
                # batches are skipped. Start the next real epoch instead.
                self.vla_epoch_count += 1
                self.batches_in_epoch = 0
                self.accelerator.unwrap_model(self.model).motion_ttt.reset_training_execution_state()
            set_data_epoch(self.vla_train_dataloader, self.vla_epoch_count)
            active = self.vla_train_dataloader
            if self.batches_in_epoch:
                active = skip_first_batches(active, self.batches_in_epoch)
                set_data_epoch(active, self.vla_epoch_count)
            self.vla_iter = iter(active)
            return
        if continuation_step(self.config):
            # The old weights-only checkpoint has no live episode fast state.
            # Replay the current epoch from a valid episode boundary.
            self.vla_epoch_count = continuation_data_epoch(self.config, self.vla_train_dataloader)
            set_data_epoch(self.vla_train_dataloader, self.vla_epoch_count)
            self.accelerator.unwrap_model(self.model).motion_ttt.reset_training_execution_state()
            self.maintenance.run("continuation-receipt", lambda: write_continuation_receipt(
                self.config, self.continuation_scheduler_state, self.vla_epoch_count,
            ))
        self.vla_iter = iter(self.vla_train_dataloader)
        # self.vlm_iter = iter(self.vlm_train_dataloader)

    def _get_next_batch(self):
        """Keep deterministic data fetching separate from model RNG streams."""
        if not self.full_state_checkpoints:
            return self._get_next_batch_impl()
        from demottt.training.state_checkpoint import capture_rng, restore_rng
        rng = self.pending_resume_rng or capture_rng(self.accelerator.device)
        try:
            return self._get_next_batch_impl()
        finally:
            # Fresh worker construction and persistent-worker epoch resets
            # consume different seed draws. Neither may alter model randomness.
            restore_rng(rng, self.accelerator.device)
            self.pending_resume_rng = None

    def _get_next_batch_impl(self):
        """Get the next batch, advancing the explicit IG epoch/cursor."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if str(self.config.datasets.vla_data.dataset_py) == "demottt_imitationgame":
                # Padding can leave a partial replay alive; no fast state crosses epochs.
                self.accelerator.unwrap_model(self.model).motion_ttt.reset_training_execution_state()
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            if self.full_state_checkpoints or continuation_step(self.config):
                set_data_epoch(self.vla_train_dataloader, self.vla_epoch_count + 1)
            self.batches_in_epoch = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        self.batches_in_epoch += 1
        return batch_vla

    def train(self):
        """execute training loop"""
        # print training config
        self._log_training_config()

        # prepare data iterators
        self._create_data_iterators()
        if (not self.config.trainer.get("disable_periodic_probes", False)
                and not self.config.trainer.get("resume_from")):
            self._run_fixed_probe()

        # create progress bar
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
            dynamic_ncols=False,
            ncols=80,
            miniters=max(1, int(self.config.trainer.logging_frequency)),
        )

        # main training loop
        stop_after = self.config.trainer.get("stop_after_steps")
        target = min(int(self.config.trainer.max_train_steps), int(stop_after)) if stop_after else self.config.trainer.max_train_steps
        while self.completed_steps < target:
            # get data batch
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            # execute training step
            t_start_model = time.perf_counter()
            profile_step = int(self.config.trainer.get("profile_at_step", -1))
            if self.completed_steps == profile_step:
                import cProfile
                import pstats
                profiler = cProfile.Profile()
                profiler.enable()
                try:
                    step_metrics = self._train_step(batch_vla)
                finally:
                    profiler.disable()
                rank = self.accelerator.process_index
                path = Path(self.config.output_dir) / f"cpu_profile_step{profile_step}_rank{rank}.txt"
                with path.open("w") as handle:
                    for key in ("cumulative", "tottime"):
                        pstats.Stats(profiler, stream=handle).sort_stats(key).print_stats(40)
            else:
                step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()
            if self.full_state_checkpoints:
                from demottt.training.state_checkpoint import capture_rng
                self.checkpoint_boundary_rng = capture_rng(self.accelerator.device)

            # update progress
            if self.accelerator.sync_gradients:
                self.completed_steps += 1
                if self.accelerator.is_local_main_process:
                    postfix = {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                    if self.completed_steps % self.config.trainer.logging_frequency == 0:
                        if "vlm_fast_loss" in step_metrics and "diffusion_action_loss" in step_metrics:
                            postfix["total"] = f"{step_metrics['action_loss']:.4f}"
                            postfix["fast"] = f"{step_metrics['vlm_fast_loss']:.4f}"
                            postfix["diff"] = f"{step_metrics['diffusion_action_loss']:.4f}"
                        else:
                            postfix["loss"] = f"{step_metrics.get('action_dit_loss', step_metrics['action_loss']):.4f}"
                    progress_bar.set_postfix(postfix, refresh=False)
                progress_bar.update(1)

                is_checkpoint_step = self._is_checkpoint_step()

                # evaluate model (skip on checkpoint steps to avoid eval + save memory spike)
                if self.completed_steps % self.config.trainer.eval_interval == 0 and not is_checkpoint_step:
                    step_metrics = self.eval_action_model(step_metrics)
                elif (
                    is_checkpoint_step
                    and self.completed_steps % self.config.trainer.eval_interval == 0
                    and self.accelerator.is_main_process
                ):
                    logger.info(
                        "Skipping eval at step %d (checkpoint save step; reducing peak memory).",
                        self.completed_steps,
                    )

                # Record, evaluate, and checkpoint only at optimizer-step boundaries.
                step_metrics["data_time"] = t_end_data - t_start_data
                step_metrics["model_time"] = t_end_model - t_start_model
                self._log_metrics(step_metrics)

                probe_interval = int(self.config.trainer.get("fixed_probe_interval", 0))
                if (not self.config.trainer.get("disable_periodic_probes", False)
                        and probe_interval and self.completed_steps % probe_interval == 0):
                    self._run_fixed_probe()
                if is_checkpoint_step:
                    self._save_checkpoint()

            if self.checkpoint_boundary_rng is not None:
                from demottt.training.state_checkpoint import restore_rng
                restore_rng(self.checkpoint_boundary_rng, self.accelerator.device)
                self.checkpoint_boundary_rng = None

            # check termination condition
            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        # training end processing
        self._finalize_training()

        # execute evaluation step

    def _run_fixed_probe(self):
        if self.config.trainer.get("disable_periodic_probes", False):
            return
        if not int(self.config.trainer.get("fixed_probe_interval", 0)):
            return
        from demottt.training.probe import fixed_training_probe
        def probe():
            model = self.accelerator.unwrap_model(self.model)
            result = fixed_training_probe(model, self.vla_train_dataloader.dataset)
            result["step"] = self.completed_steps
            with open(Path(self.config.output_dir) / "fixed_probe.jsonl", "a") as handle:
                handle.write(json.dumps(result) + "\n")
            logger.info("Fixed training probe: %s", result)
        self.maintenance.run(f"fixed-probe-{self.completed_steps}", probe)

    def eval_action_model(self, step_metrics: dict = None) -> float:
        """
        Evaluate the model on the given dataset using the specified metric function.

        :param eval_dataset: List of evaluation samples, each containing 'image', 'instruction', and 'action'.
        :param metric_fn: Function to compute the distance between predicted and ground truth actions.
        :return: Average metric score across the evaluation dataset.
        """

        examples = self._get_next_batch()
        score = 0.0
        num_samples = len(examples)
        actions = [example["action"] for example in examples]  # label
        # Extract action_mask if it exists
        action_masks = [example.get("action_mask", None) for example in examples]
        has_action_mask = any(mask is not None for mask in action_masks)
        if has_action_mask:
            action_masks = np.array(action_masks)
        else:
            action_masks = None

        # Predict actions using the model
        output_dict = self.model.predict_action(
            examples=examples, use_ddim=True, num_ddim_steps=20
        )

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]  # B, T, D
            actions = np.array(actions)  # convert actions to numpy.ndarray

            if action_masks is not None:
                # Apply action_mask: only compute score for valid actions (mask=1)
                num_pots = np.sum(action_masks)
                # Compute the metric score with mask applied
                score = TrainerUtils.euclidean_distance(
                    normalized_actions * action_masks, actions * action_masks
                )
            else:
                # B, Chunk, dim = actions.shape
                num_pots = np.prod(actions.shape)
                # Compute the metric score
                score = TrainerUtils.euclidean_distance(normalized_actions, actions)

            average_score = score / num_pots
            step_metrics["mse_score"] = average_score

        del examples
        if dist.is_initialized():
            dist.barrier()  # ensure all initialized distributed processes are synchronized
        return step_metrics

    def _log_training_config(self):
        """record training config"""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    @staticmethod
    def _extract_step_metrics(output_dict: dict) -> dict:
        """从 model.forward 返回值中提取可记录的标量 loss。"""
        metrics = {}
        action_loss = output_dict["action_loss"]
        metrics["action_loss"] = action_loss.item()

        if "diffusion_action_loss" in output_dict:
            metrics["diffusion_action_loss"] = output_dict["diffusion_action_loss"].item()
            metrics["action_dit_loss"] = metrics["diffusion_action_loss"]
        else:
            metrics["action_dit_loss"] = metrics["action_loss"]

        if "vlm_fast_loss" in output_dict:
            metrics["vlm_fast_loss"] = output_dict["vlm_fast_loss"].item()

        # 兼容 QwenFastPerceiver 等框架的命名
        if "fast_token_loss" in output_dict:
            metrics["vlm_fast_loss"] = output_dict["fast_token_loss"].item()
        if "flowmatching_loss" in output_dict:
            metrics["diffusion_action_loss"] = output_dict["flowmatching_loss"].item()
            metrics["action_dit_loss"] = metrics["diffusion_action_loss"]

        for name in (
            "retrieval_ttt_gate",
            "execution_ttt_gate",
            "execution_memory_age",
            "effective_prefix_age",
            "retrieval_fast_weight_delta",
            "execution_fast_weight_delta",
            "retrieval_score",
            "retrieval_consistency",
            "retrieval_visual_consistency",
            "retrieval_visual_confidence",
            "retrieval_confidence",
            "retrieval_task_compatibility",
            "retrieval_route_entropy",
            "retrieval_phase_index",
            "negative_retrieval_consistency",
            "negative_retrieval_visual_consistency",
            "base_action_loss",
            "phase_routing_loss",
            "retrieval_consistency_loss",
            "constraint_pair_loss",
            "constraint_pair_gap",
            "constraint_pair_locality",
        ):
            if name in output_dict:
                value = output_dict[name]
                metrics[name] = value.item() if torch.is_tensor(value) else float(value)

        return metrics

    def _train_step(self, batch_vla, batch_vlm=None):
        interval = int(self.config.trainer.get("cuda_memory_log_interval", 0))
        sampled = interval > 0 and (self.completed_steps < 2 or (self.completed_steps + 1) % interval == 0)

        def record(phase):
            record_cuda_memory(
                self.config.output_dir, rank=self.accelerator.process_index,
                step=self.completed_steps + 1, phase=phase, device=self.accelerator.device,
            )

        if sampled:
            record("before_step")
        try:
            metrics = self._train_step_impl(batch_vla, batch_vlm)
        except torch.OutOfMemoryError:
            try:
                record("oom")
            except Exception:
                logger.exception("Could not record CUDA OOM diagnostics")
            raise
        if sampled:
            record("after_step")
        return metrics

    def _train_step_impl(self, batch_vla, batch_vlm=None):
        """execute single training step"""
        gradient_norm = None
        start = time.perf_counter()
        with self.accelerator.accumulate(self.model):
            # VLA task forward propagation
            with torch.autocast("cuda", dtype=torch.bfloat16):
                forward_kwargs = {}
                if str(self.config.framework.name) == "DemoTTT":
                    forward_kwargs["global_step"] = int(self.completed_steps)
                output_dict = self.model.forward(batch_vla, **forward_kwargs)

                action_loss = output_dict["action_loss"]
                total_loss = action_loss
                if not torch.isfinite(total_loss).all():
                    raise FloatingPointError("Non-finite training loss; optimizer step refused")

            # VLA backward propagation
            forward_done = time.perf_counter()
            self.accelerator.backward(total_loss)

            # gradient clipping
            if self.accelerator.sync_gradients and self.config.trainer.gradient_clipping is not None:
                gradient_norm = self.accelerator.clip_grad_norm_(
                    self.model.parameters(), self.config.trainer.gradient_clipping
                )
                if not torch.isfinite(gradient_norm):
                    raise FloatingPointError("Non-finite gradient norm; optimizer step refused")

            # optimizer step
            backward_done = time.perf_counter()
            update_audit = []
            audit_interval = int(self.config.trainer.get("update_audit_interval", 0))
            if audit_interval and (
                self.completed_steps in (0, 1) or (self.completed_steps + 1) % audit_interval == 0
            ):
                audit_names = {id(p): name for name, p in self.model.named_parameters()}
                for group in self.optimizer.param_groups:
                    name = str(group.get("name", ""))
                    if name not in {"pretrained_backbone_decay", "ttt_slow_decay"}:
                        continue
                    candidates = [p for p in group["params"] if p.ndim >= 2]
                    preferred = [
                        p for p in candidates
                        if ".base_layer.attn." in audit_names[id(p)]
                    ]
                    parameter = (preferred or candidates)[0]
                    update_audit.append((name, parameter, parameter.detach().flatten()[:1024].clone()))
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()

        metrics = self._extract_step_metrics(output_dict)
        if gradient_norm is not None:
            metrics["gradient_norm"] = float(gradient_norm)
        metrics["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        metrics["forward_wall_s"] = forward_done - start
        metrics["backward_wall_s"] = backward_done - forward_done
        metrics["optimizer_metrics_wall_s"] = time.perf_counter() - backward_done
        if update_audit and self.accelerator.is_main_process:
            names = {id(p): name for name, p in self.model.named_parameters()}
            rows = []
            for group, parameter, before in update_audit:
                delta = parameter.detach().flatten()[:1024] - before
                rows.append({
                    "group": group, "parameter": names[id(parameter)], "dtype": str(parameter.dtype),
                    "max_abs_update": float(delta.abs().max()),
                    "changed_fraction": float((delta != 0).float().mean()),
                })
            with open(Path(self.config.output_dir) / "parameter_updates.jsonl", "a") as handle:
                handle.write(json.dumps({"step": self.completed_steps + 1, "representatives": rows}) + "\n")
        return metrics

    def _finalize_training(self):
        """training end processing"""
        # save final model
        skip_final_checkpoint = bool(getattr(self.config.trainer, "skip_final_checkpoint", False))
        if (self.full_state_checkpoints and not skip_final_checkpoint
                and self._last_full_checkpoint_step != self.completed_steps):
            self._save_checkpoint()
        def finish():
            if not skip_final_checkpoint and self.full_state_checkpoints:
                final = Path(self._last_full_checkpoint_path)
                Path(self.config.output_dir, "final_checkpoint.json").write_text(json.dumps({
                    "step": self.completed_steps, "checkpoint": str(final),
                    "model": str(final / "pytorch_model.pt"), "resumable": True,
                }, indent=2) + "\n")
                logger.info("Training complete. Final full-state checkpoint: %s", final)
            elif not skip_final_checkpoint:
                final_checkpoint = os.path.join(self.config.output_dir, "final_model")
                os.makedirs(final_checkpoint, exist_ok=True)
                state_dict = self.accelerator.get_state_dict(self.model)
                save_weights_atomic(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
                logger.info(f"Training complete. Final model saved at {final_checkpoint}")
            else:
                logger.info("Training complete. Final checkpoint skipped by trainer.skip_final_checkpoint=true")
            self.writer.close()
        self.maintenance.run("final-checkpoint", finish)
        self.maintenance.close()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")
    memory_budget = float(cfg.trainer.get("cuda_memory_budget_gib", 0))
    if memory_budget:
        device = accelerator.device
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = memory_budget * 2**30 / total
        if not 0 < fraction < 1:
            raise ValueError("CUDA allocator budget must be positive and below device capacity")
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, device=device_index)
        logger.info("Per-process CUDA allocator budget: %.2f GiB", memory_budget)
    # Seed new adapter/TTT parameters before construction, not only the training loop.
    set_seed(int(cfg.seed))

    #  Wrap config to enable access tracking
    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    # create output directory and save config
    output_dir = setup_directories(cfg=cfg)
    # build model
    vla = build_framework(cfg)
    # prepare data
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    # compute max_train_steps from max_train_epochs if provided
    max_train_epochs = getattr(cfg.trainer, "max_train_epochs", None)
    if max_train_epochs is not None:
        cfg.trainer.max_train_steps, dataset_size, total_batch_size = compute_max_train_steps(
            cfg=cfg,
            accelerator=accelerator,
            vla_train_dataloader=vla_train_dataloader,
            max_train_epochs=max_train_epochs,
        )
        if accelerator.is_main_process:
            logger.info(
                f"Computed max_train_steps={cfg.trainer.max_train_steps} "
                f"from max_train_epochs={max_train_epochs}, "
                f"dataset_size={dataset_size}, total_batch_size={total_batch_size}"
            )

    # set optimizer and scheduler
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    # create trainer
    # Run VLA Training
    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    # execute training preparation
    trainer.prepare_training()
    # execute training
    trainer.train()

    # And... we're done!
    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
