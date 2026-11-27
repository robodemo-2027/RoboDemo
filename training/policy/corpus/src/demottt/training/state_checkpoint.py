"""Complete DDP checkpoints, committed only after every rank has saved."""

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import traceback
import uuid

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from demottt.memory.ttt import FastWeights
from demottt.training.checkpoint import save_weights_atomic


SCHEMA = "demottt-ddp-training-state-v1"
CONTRACT_KEYS = (
    "seed", "components", "framework", "datasets",
    "trainer.max_train_steps", "trainer.num_warmup_steps", "trainer.learning_rate",
    "trainer.lr_scheduler_type", "trainer.scheduler_specific_kwargs",
    "trainer.optimizer", "trainer.gradient_accumulation_steps",
    "trainer.gradient_clipping", "trainer.loss_scale", "trainer.freeze_modules",
)


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def training_contract(config):
    return {key: OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
            for key in CONTRACT_KEYS for value in (OmegaConf.select(config, key),)}


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [cpu_tree(v) for v in value]
    return value


def capture_rng(device):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state((state["numpy"][0], np.asarray(state["numpy"][1], dtype=np.uint32),
                         *state["numpy"][2:]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        if state["cuda"] is None:
            raise ValueError("CUDA continuation requires the saved CUDA RNG state")
        torch.cuda.set_rng_state(state["cuda"], device)
    elif state["cuda"] is not None:
        raise ValueError("A CUDA checkpoint cannot be resumed as a CPU run")


def capture_tbptt(model):
    dit = model.motion_ttt
    if dit._context is not None:
        raise RuntimeError("Checkpoint requires a completed forward/backward boundary")
    return [{
        "states": {key: [cpu_tree(t) for t in state]
                   for key, state in layer._training_execution_states.items()},
        "ages": dict(layer._training_execution_ages),
        "next_chunks": dict(layer._training_execution_next_chunks),
        "last_execution_age": cpu_tree(layer.last_execution_age),
    } for layer in dit.layers]


def restore_tbptt(model, saved, device):
    dit = model.motion_ttt
    if dit._context is not None or len(dit.layers) != len(saved):
        raise ValueError("Saved TBPTT layers do not match the inactive model")
    for layer, state in zip(dit.layers, saved, strict=True):
        keys = set(state["states"])
        if keys != set(state["ages"]) or keys != set(state["next_chunks"]):
            raise ValueError("Incomplete per-episode TBPTT state")
        layer.reset_training_execution_state()
        layer._training_execution_states = {
            key: FastWeights(*(t.to(device) for t in tensors))
            for key, tensors in state["states"].items()
        }
        layer._training_execution_ages = dict(state["ages"])
        layer._training_execution_next_chunks = dict(state["next_chunks"])
        layer.last_execution_age = state["last_execution_age"].to(device)


def optimizer_names(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [[{"name": names[id(p)], "shape": list(p.shape), "dtype": str(p.dtype)}
             for p in group["params"]] for group in optimizer.param_groups]


def assert_state_equal(actual, expected, label):
    """Diagnostic equality check before the first resumed optimizer update."""
    if torch.is_tensor(expected):
        if (not torch.is_tensor(actual) or actual.shape != expected.shape
                or actual.dtype != expected.dtype or not torch.equal(actual.detach().cpu(), expected.cpu())):
            raise ValueError(f"Restored tensor differs from its saved value: {label}")
        return 1
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Restored state keys differ: {label}")
        return sum(assert_state_equal(actual[k], expected[k], f"{label}.{k}") for k in expected)
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise ValueError(f"Restored state sequence differs: {label}")
        return sum(assert_state_equal(a, b, f"{label}[{i}]")
                   for i, (a, b) in enumerate(zip(actual, expected)))
    if actual != expected:
        raise ValueError(f"Restored state value differs: {label}")
    return 0


def _collective(action, group):
    """Propagate a failed write/load before permitting any rank to continue."""
    result, error = None, None
    try:
        result = action()
    except Exception:
        error = traceback.format_exc()
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error, group=group)
    else:
        errors = [error]
    if any(errors):
        raise RuntimeError("Checkpoint operation failed:\n" + "\n".join(e for e in errors if e))
    return result


def _share(value, group):
    data = [value]
    if dist.is_initialized():
        dist.broadcast_object_list(data, src=0, group=group)
    return data[0]


def _write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def validate_checkpoint(path, *, contract, world_size):
    path = Path(path)
    if (path / "WEIGHTS_ONLY.json").exists():
        raise ValueError("Milestone weights cannot resume training; use the latest full-state checkpoint")
    metadata = json.loads((path / "COMPLETE.json").read_text())
    if (metadata["schema"] != SCHEMA or metadata["world_size"] != world_size
            or metadata["training_contract"] != contract or metadata["step"] <= 0):
        raise ValueError("Checkpoint training contract/world size does not match")
    required = {"pytorch_model.pt", "optimizer.pt", "scheduler.pt"}
    required |= {f"rank_{rank:04d}.pt" for rank in range(world_size)}
    if metadata["has_scaler"]:
        required.add("scaler.pt")
    if set(metadata["files"]) != required:
        raise ValueError("Checkpoint inventory is incomplete or contains unexpected files")
    for name, record in metadata["files"].items():
        item = path / name
        if item.is_symlink() or item.stat().st_size != record["bytes"] or file_digest(item) != record["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    return metadata


def save_training_state(trainer, *, contract, rng_state=None):
    accelerator = trainer.accelerator
    model = accelerator.unwrap_model(trainer.model)
    rank, world = accelerator.process_index, accelerator.num_processes
    group = trainer.maintenance.group
    rng_state = capture_rng(accelerator.device) if rng_state is None else rng_state
    if world > 1 and group is None:
        raise ValueError("DDP checkpointing requires the maintenance Gloo group")
    destination = Path(trainer.checkpoint_dir) / f"steps_{trainer.completed_steps}"
    staged = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.partial" if rank == 0 else None

    def prepare():
        if rank == 0:
            if destination.exists():
                raise FileExistsError(f"Checkpoint already exists: {destination}")
            # Include the model, Adam moments and all rank-local fast states.
            model_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
            optimizer_bytes = sum(v.numel() * v.element_size()
                                  for state in trainer.optimizer.state.values()
                                  for v in state.values() if torch.is_tensor(v))
            fast_bytes = sum(t.numel() * t.element_size()
                             for layer in model.motion_ttt.layers
                             for state in layer._training_execution_states.values() for t in state)
            need = int(1.15 * (model_bytes + optimizer_bytes + fast_bytes * world)) + 2 * 2**30
            if shutil.disk_usage(destination.parent).free < need:
                raise OSError(f"Insufficient checkpoint space; need at least {need} bytes")
            staged.mkdir()
    _collective(prepare, group)
    staged = Path(_share(str(staged) if rank == 0 else None, group))

    def save_rank():
        local = {
            "schema": SCHEMA, "rank": rank, "world_size": world,
            "step": trainer.completed_steps, "data_epoch": trainer.vla_epoch_count,
            "batches_in_epoch": trainer.batches_in_epoch,
            "rng": rng_state, "tbptt": capture_tbptt(model),
        }
        files = [f"rank_{rank:04d}.pt"]
        save_weights_atomic(local, staged / files[0])
        if rank == 0:
            optimizer = trainer.optimizer.state_dict()
            if not optimizer["state"]:
                raise ValueError("Cannot publish a training checkpoint with empty Adam state")
            for state in optimizer["state"].values():
                if not {"step", "exp_avg", "exp_avg_sq"} <= set(state):
                    raise ValueError("Expected complete Adam/AdamW state")
            save_weights_atomic(accelerator.get_state_dict(trainer.model), staged / "pytorch_model.pt")
            save_weights_atomic(optimizer, staged / "optimizer.pt")
            save_weights_atomic(trainer.lr_scheduler.state_dict(), staged / "scheduler.pt")
            files += ["pytorch_model.pt", "optimizer.pt", "scheduler.pt"]
            if accelerator.scaler is not None:
                save_weights_atomic(accelerator.scaler.state_dict(), staged / "scaler.pt")
                files.append("scaler.pt")
        return {name: {"sha256": file_digest(staged / name), "bytes": (staged / name).stat().st_size}
                for name in files}
    own = _collective(save_rank, group)
    inventories = [own]
    if dist.is_initialized():
        inventories = [None] * world
        dist.all_gather_object(inventories, own, group=group)

    def commit():
        if rank == 0:
            metadata = {
                "schema": SCHEMA, "step": trainer.completed_steps, "world_size": world,
                "training_contract": contract,
                "optimizer_parameters": optimizer_names(model, trainer.optimizer),
                "has_scaler": accelerator.scaler is not None,
                "files": {k: v for inventory in inventories for k, v in inventory.items()},
                "resume_kind": "model_adam_scheduler_rng_data_cursor_tbptt",
                "frozen_reference_caches": "recomputed_on_first_use",
            }
            _write_json(staged / "COMPLETE.json", metadata)
            fd = os.open(staged, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            if destination.exists():
                raise FileExistsError(destination)
            os.rename(staged, destination)
            fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    _collective(commit, group)
    owned = getattr(trainer, "_owned_full_state_checkpoints", [])
    owned.append(destination.absolute())
    trainer._owned_full_state_checkpoints = owned
    settings = getattr(getattr(trainer, "config", None), "trainer", {})
    if int(settings.get("checkpoint_keep_last", 0)) == 1:
        from demottt.training.checkpoint_retention import retain_training_checkpoints

        actions = _collective(lambda: retain_training_checkpoints(
            owned, destination, every=int(settings["checkpoint_keep_every"]),
            contract=contract, world_size=world,
        ) if rank == 0 else None, group)
        trainer._owned_full_state_checkpoints = [destination.absolute()]
        trainer.last_retention_actions = actions
    restore_rng(rng_state, accelerator.device)
    return destination


def load_training_state(trainer, path, *, contract, verify_tensors=False):
    accelerator = trainer.accelerator
    model = accelerator.unwrap_model(trainer.model)
    group = trainer.maintenance.group
    rank, world = accelerator.process_index, accelerator.num_processes
    if world > 1 and group is None:
        raise ValueError("DDP restore requires the maintenance Gloo group")
    path = Path(path)
    metadata = _collective(
        lambda: validate_checkpoint(path, contract=contract, world_size=world) if rank == 0 else None,
        group,
    )
    metadata = _share(metadata, group)

    def restore():
        if metadata["optimizer_parameters"] != optimizer_names(model, trainer.optimizer):
            raise ValueError("Adam parameter order/names/shapes/dtypes differ from checkpoint")
        if metadata["has_scaler"] != (accelerator.scaler is not None):
            raise ValueError("AMP scaler configuration changed")
        model.load_state_dict(torch.load(path / "pytorch_model.pt", mmap=True,
                                         weights_only=True, map_location="cpu"), strict=True)
        # Adam can retain CPU tensors verbatim. Do not keep its source file
        # mapped: the next successful save must be able to unlink it on NFS.
        trainer.optimizer.load_state_dict(torch.load(path / "optimizer.pt",
                                                      weights_only=True, map_location="cpu"))
        trainer.lr_scheduler.load_state_dict(torch.load(path / "scheduler.pt",
                                                         weights_only=True, map_location="cpu"))
        if accelerator.scaler is not None:
            accelerator.scaler.load_state_dict(torch.load(path / "scaler.pt",
                                                           weights_only=True, map_location="cpu"))
        local = torch.load(path / f"rank_{rank:04d}.pt", weights_only=True, map_location="cpu")
        if (local["schema"] != SCHEMA or local["rank"] != rank or local["world_size"] != world
                or local["step"] != metadata["step"]):
            raise ValueError("Rank-local checkpoint belongs to another rank or step")
        if local["data_epoch"] < 0 or not 0 <= local["batches_in_epoch"] <= len(trainer.vla_train_dataloader):
            raise ValueError("Invalid saved data cursor")
        restore_tbptt(model, local["tbptt"], accelerator.device)
        trainer.completed_steps = metadata["step"]
        trainer.vla_epoch_count = local["data_epoch"]
        trainer.batches_in_epoch = local["batches_in_epoch"]
        # DataLoader iterator construction can consume RNG; restore after
        # obtaining the first resumed batch, immediately before model forward.
        trainer.pending_resume_rng = local["rng"]
        if verify_tensors:
            counts = {}
            for name, current in (
                ("pytorch_model.pt", model.state_dict()),
                ("optimizer.pt", trainer.optimizer.state_dict()),
                ("scheduler.pt", trainer.lr_scheduler.state_dict()),
            ):
                saved = torch.load(path / name, mmap=True, weights_only=True, map_location="cpu")
                counts[name] = assert_state_equal(current, saved, name)
                del saved
            counts["tbptt"] = assert_state_equal(capture_tbptt(model), local["tbptt"], "tbptt")
            counts["pending_rng"] = assert_state_equal(trainer.pending_resume_rng, local["rng"], "rng")
            _write_json(Path(trainer.checkpoint_dir).parent / f"restore-verification-rank{rank:04d}.json", {
                "rank": rank, "world_size": world, "completed_steps": trainer.completed_steps,
                "source_checkpoint": str(path), "verified_before_resumed_update": True,
                "all_saved_tensors_equal": True, "tensor_counts": counts,
            })
        return local
    _collective(restore, group)
    # The explicitly loaded source is part of this continuation's retention
    # chain. It stays intact until a newer full checkpoint commits successfully.
    trainer._owned_full_state_checkpoints = [path.absolute()]
    trainer._last_full_checkpoint_step = trainer.completed_steps
    trainer._last_full_checkpoint_path = path.absolute()
    return metadata
