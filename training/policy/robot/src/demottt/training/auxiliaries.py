"""Independent auxiliary training is separate from DemoTTT policy optimization."""

import torch
from torch import nn


class FrozenAuxiliary(nn.Module):
    """Keep a separately loaded auxiliary evaluated even when its parent calls train()."""

    def __init__(self, module):
        super().__init__()
        self.module = module.requires_grad_(False).eval()
        super().train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, *args, **kwargs):
        if self.module.training or any(p.requires_grad for p in self.module.parameters()):
            raise RuntimeError("a frozen auxiliary was manually re-enabled")
        with torch.no_grad():
            return self.module(*args, **kwargs)


def validate_auxiliary_contract(config):
    """A freeze declaration is required, but it never fabricates component readiness."""
    for name, component in (("refreward", "selector"), ("goal_router", "router")):
        if str(config.components[component]) != name:
            continue
        spec = config.get("auxiliaries", {}).get(name, {})
        if spec.get("training_stage") != "independent" or spec.get("frozen") is not True:
            raise ValueError(f"{name} must be trained independently and frozen before DemoTTT training")
    if str(config.components.router) == "goal_router":
        memory = config.framework.demottt
        if any(float(memory[key]) != 0 for key in (
            "phase_routing_loss_weight", "consistency_loss_weight",
            "phase_teacher_start_probability", "phase_teacher_end_probability",
        )):
            raise ValueError("the independently trained Goal Router is not optimized or teacher-forced by DemoTTT")
