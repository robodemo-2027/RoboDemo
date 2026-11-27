"""Explicit weights/step/LR continuation, never advertised as exact resume."""

import hashlib
import json
import math
import os
from pathlib import Path
import re

from omegaconf import OmegaConf
import torch


MODE = "weights_step_lr"


def continuation_step(config):
    trainer = config.trainer
    mode = trainer.get("continuation_mode", "none")
    step = trainer.get("continuation_step", 0)
    if mode == "none":
        if step:
            raise ValueError("continuation_step requires explicit continuation_mode")
        return 0
    if mode != MODE:
        raise ValueError(f"Unsupported continuation_mode: {mode}")
    if trainer.get("is_resume", False):
        raise ValueError("Weights-only continuation is not exact resume; is_resume must remain false")
    if config.datasets.vla_data.dataset_py != "demottt_imitationgame":
        raise ValueError("Weights/step/LR continuation is restricted to ImitationGame")
    if isinstance(step, bool) or not isinstance(step, int) or not 0 < step < int(trainer.max_train_steps):
        raise ValueError("continuation_step must be an integer inside the original total-step budget")
    if trainer.get("max_train_epochs") is not None or int(trainer.gradient_accumulation_steps) != 1:
        raise ValueError("Continuation requires a step budget and gradient_accumulation_steps=1")
    if trainer.get("reload_modules"):
        raise ValueError("Continuation requires a strict full-model weight load")
    path = Path(str(trainer.get("pretrained_checkpoint", "")))
    match = re.fullmatch(r"steps_(\d+)_pytorch_model\.pt", path.name)
    if match is None or int(match[1]) != step:
        raise ValueError("Explicit checkpoint filename does not match continuation_step")
    digest = trainer.get("continuation_checkpoint_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
        raise ValueError("Continuation requires a verified checkpoint SHA-256")
    return step


def verify_source_config(config):
    step = continuation_step(config)
    if not step:
        return
    checkpoint = Path(str(config.trainer.pretrained_checkpoint))
    source = checkpoint.parent.parent
    original = OmegaConf.load(source / "launch-config.yaml")
    for key in (
        "seed", "components", "framework", "datasets",
        "trainer.num_warmup_steps",
        "trainer.learning_rate", "trainer.lr_scheduler_type",
        "trainer.scheduler_specific_kwargs", "trainer.optimizer",
        "trainer.gradient_accumulation_steps", "trainer.gradient_clipping",
    ):
        old, new = OmegaConf.select(original, key), OmegaConf.select(config, key)
        if OmegaConf.is_config(old):
            old = OmegaConf.to_container(old, resolve=True)
        if OmegaConf.is_config(new):
            new = OmegaConf.to_container(new, resolve=True)
        if old != new:
            raise ValueError(f"Continuation changes source training contract: {key}")
    if int(config.trainer.max_train_steps) < int(original.trainer.max_train_steps):
        raise ValueError("Continuation may extend, but not shorten, the source step budget")
    if (int(config.trainer.max_train_steps) != int(original.trainer.max_train_steps)
            and config.trainer.lr_scheduler_type != "cosine_with_min_lr"):
        raise ValueError("Budget extension currently requires cosine_with_min_lr")
    destination = Path(str(config.run_root_dir)) / str(config.run_id)
    if destination.resolve() == source.resolve():
        raise ValueError("Continuation must use a new output directory, preserving the source run")


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_continuation_weights(model, path):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Expected a nonempty tensor-only full-model state_dict")
    model.load_state_dict(state, strict=True)


def position_scheduler(scheduler, completed_steps, world_size):
    """Match Accelerate's un-split batch LR clock without a 480k-call replay."""
    wrapped = hasattr(scheduler, "scheduler")
    inner = scheduler.scheduler if wrapped else scheduler
    if not isinstance(inner, torch.optim.lr_scheduler.LambdaLR):
        raise TypeError("Weights/step/LR continuation supports LambdaLR schedules only")
    factor = world_size if wrapped and scheduler.step_with_optimizer and not scheduler.split_batches else 1
    epoch = int(completed_steps) * factor
    inner.last_epoch = epoch
    inner._step_count = epoch + 1
    values = [base * function(epoch) for base, function in zip(inner.base_lrs, inner.lr_lambdas, strict=True)]
    for group, value in zip(inner.optimizer.param_groups, values, strict=True):
        group["lr"] = value
    inner._last_lr = values
    return {"optimizer_step": completed_steps, "scheduler_step": epoch, "learning_rates": values}


def source_schedule_steps(config):
    if not continuation_step(config):
        return int(config.trainer.max_train_steps)
    source = Path(str(config.trainer.pretrained_checkpoint)).parent.parent / "launch-config.yaml"
    return int(OmegaConf.load(source).trainer.max_train_steps)


def extend_cosine_schedule(scheduler, *, resume_step, original_total, target_total, world_size):
    """Keep the checkpoint LR, then decay to the old floor over the added budget."""
    if target_total == original_total:
        return
    if target_total < original_total or not 0 < resume_step < original_total:
        raise ValueError("Cosine extension requires an unfinished source schedule and a larger target")
    pivot = resume_step * world_size
    end = target_total * world_size
    def extended(original):
        start_value, floor = original(pivot), original(original_total * world_size)
        def value(step):
            if step <= pivot:
                return original(step)
            progress = min(1.0, (step - pivot) / (end - pivot))
            return floor + (start_value - floor) * (1 + math.cos(math.pi * progress)) / 2
        return value
    scheduler.lr_lambdas = [extended(function) for function in scheduler.lr_lambdas]


def set_data_epoch(dataloader, epoch):
    """Propagate through Accelerate's BatchSamplerShard to episode samplers."""
    pending, visited = [dataloader], set()
    while pending:
        item = pending.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        if callable(getattr(item, "set_epoch", None)):
            item.set_epoch(epoch)
        for name in ("batch_sampler", "sampler"):
            child = getattr(item, name, None)
            if child is not None:
                pending.append(child)


def source_world_size(config):
    source = Path(str(config.trainer.pretrained_checkpoint)).parent.parent
    launch = json.loads((source / "launch.json").read_text())
    # Older single-node launch receipts only recorded physical CUDA IDs.
    world = launch.get("world_size") or len(launch["cuda_visible_devices"].split(","))
    if world not in (8, 16):
        raise ValueError("Unrecognized source world size in the immutable launch receipt")
    return world


def continuation_data_epoch(config, dataloader):
    """Locate the old epoch using its old batch, not the new 16-rank batch."""
    from demottt.training.imitationgame_plan import count_schedule
    plan = count_schedule(
        dataloader.dataset.tbptt_episode_sequences,
        batch_size=int(config.datasets.vla_data.per_device_batch_size),
        world_size=source_world_size(config),
        steps=continuation_step(config), seed=int(config.seed),
    )
    return plan["complete_epochs"]


def write_continuation_receipt(config, scheduler_state, data_epoch):
    output = Path(str(config.output_dir)) / "continuation.json"
    with output.open("x") as handle:
        json.dump({
            "mode": MODE, "exact_resume": False,
            "source_checkpoint": str(config.trainer.pretrained_checkpoint),
            "source_checkpoint_sha256": str(config.trainer.continuation_checkpoint_sha256),
            "completed_steps": int(config.trainer.continuation_step),
            "target_steps": int(config.trainer.max_train_steps),
            "optimizer_restored": False, "rng_restored": False, "tbptt_state_restored": False,
            "data_position": "replay_current_epoch_from_boundary", "data_epoch": data_epoch,
            "scheduler": scheduler_state,
            "source_world_size": source_world_size(config),
            "current_world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "source_global_batch": source_world_size(config) * int(config.datasets.vla_data.per_device_batch_size),
            "current_global_batch": int(os.environ.get("WORLD_SIZE", "1")) * int(config.datasets.vla_data.per_device_batch_size),
            "data_epoch_basis": "source_world_size_and_source_batch",
            "source_schedule_steps": source_schedule_steps(config),
            "lr_extension": "checkpoint_lr_to_original_floor_cosine" if (
                int(config.trainer.max_train_steps) > source_schedule_steps(config)
            ) else "original_schedule",
        }, handle, indent=2)
        handle.write("\n")
