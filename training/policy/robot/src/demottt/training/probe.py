"""Deterministic training-set diagnostics, isolated from live TBPTT state."""

from contextlib import contextmanager

import torch


@contextmanager
def isolated_probe_state(model, seed):
    dit = model.motion_ttt
    if dit._context is not None:
        raise RuntimeError("A diagnostic probe cannot interrupt an active training context")
    fields = (
        "_training_execution_states", "_training_execution_ages",
        "_training_execution_next_chunks", "last_execution_age",
    )
    saved = [{key: getattr(layer, key) for key in fields} for layer in dit.layers]
    metadata_dropout = model.metadata_dropout
    metrics = model._last_metrics
    auxiliary = model._last_auxiliary_losses
    device = next(model.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    try:
        for layer in dit.layers:
            for key in fields[:3]:
                setattr(layer, key, {})
        model.metadata_dropout = 0.0
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        dit.clear_context()
        for layer, previous in zip(dit.layers, saved, strict=True):
            for key, value in previous.items():
                setattr(layer, key, value)
        model.metadata_dropout = metadata_dropout
        model._last_metrics = metrics
        model._last_auxiliary_losses = auxiliary


def fixed_training_probe(model, dataset, seed=20260926):
    """One fixed real starting window per task; not held-out evaluation."""
    rows = []
    for task in sorted(dataset.manifest["humans"]):
        robot_index = next(i for i, episode in enumerate(dataset.robots) if episode["task"] == task)
        index = dataset.tbptt_episode_sequences[robot_index][0]
        example = dict(dataset[index])
        example["tbptt_terminal"] = True
        with isolated_probe_state(model, seed), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model([example], global_step=0)
        values = {
            key: float(output[key].detach())
            for key in (
                "action_loss", "flowmatching_loss", "backbone_frequency_loss",
                "diffusion_action_loss", "action_dit_loss",
            )
            if key in output
        }
        if not all(torch.isfinite(torch.tensor(value)) for value in values.values()):
            raise FloatingPointError("Non-finite fixed-probe loss")
        rows.append({
            "task": task, "robot_episode": example["tbptt_episode_id"],
            "human_episode": example["demonstration_episode_id"], **values,
        })
    return {"seed": seed, "scope": "fixed_training_windows_not_held_out", "tasks": rows}
