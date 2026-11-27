from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import RefReward, RewardOutput
from .retrieval import Calibration


@dataclass
class Targets:
    ordinal: Tensor
    gates: Tensor
    factors: Tensor
    evidence: Tensor
    preference: Tensor | None = None


def masked_mean(loss, known):
    return (loss * known).sum() / known.sum().clamp_min(1)


def _known(value, low, high):
    if torch.isinf(value).any():
        raise ValueError("infinite labels are invalid; only NaN denotes unknown")
    finite = torch.isfinite(value)
    if (finite & ((value < low) | (value > high))).any():
        raise ValueError("target outside allowed range")
    return finite


def losses(model: RefReward, output: RewardOutput, target: Targets, other_reward=None):
    r = output.reward.float()
    y = target.ordinal.float()
    known = _known(y, 1, 5)
    if (known & (y != y.round())).any():
        raise ValueError("ordinal labels must be integers")
    thresholds = model.thresholds().float()
    ordinal_target = torch.nan_to_num(y)[:, None] > torch.arange(1, 5, device=r.device)
    ordinal = F.binary_cross_entropy_with_logits(r[:, None] - thresholds, ordinal_target.float(), reduction="none").mean(-1)
    result = {"ordinal": masked_mean(ordinal, known)}
    for name, logits in (("gates", output.gate_logits), ("factors", output.factor_logits)):
        raw = getattr(target, name).float()
        known = _known(raw, 0 if name == "gates" else 1, 1 if name == "gates" else 5)
        if (known & (raw != raw.round())).any():
            raise ValueError("categorical gate/factor targets must be integral")
        y = torch.nan_to_num(raw)
        if name == "factors":
            y = (y - 1) / 4
        value = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
        result[name] = masked_mean(value, known)
    evidence = target.evidence.float()
    if torch.isinf(evidence).any():
        raise ValueError("infinite evidence weights are invalid")
    if (torch.isfinite(evidence) & (evidence < 0)).any():
        raise ValueError("evidence weights must be nonnegative")
    support = torch.nan_to_num(evidence) * (output.evidence.detach() > 0)
    total = support.sum(-1)
    support = support / total[:, None].clamp_min(1e-12)
    value = -(support * output.evidence.float().clamp_min(1e-12).log()).sum(-1)
    result["evidence"] = masked_mean(value, total > 0)
    result["pairwise"] = r.sum() * 0
    if target.preference is not None:
        if other_reward is None:
            raise ValueError("pairwise targets require a second reward")
        y = target.preference.float()
        known = _known(y, 0, 1)
        if (known & ~((y == 0) | (y == 0.5) | (y == 1))).any():
            raise ValueError("preferences must be A/B/tie or NaN, not arbitrary probabilities")
        value = F.binary_cross_entropy_with_logits(r - other_reward.float(), torch.nan_to_num(y), reduction="none")
        result["pairwise"] = masked_mean(value, known)
    result["total"] = (result["pairwise"] + result["ordinal"] + 0.5 * result["gates"]
                       + 0.25 * result["factors"] + 0.1 * result["evidence"])
    return result


def optimizer(model, steps, *, lr=1e-4, weight_decay=1e-2):
    if steps < 1:
        raise ValueError("positive step count required")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup = max(1, math.ceil(0.05 * steps))
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, steps - warmup))))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def train_step(model, query, candidate, target, opt, *, other=None, bf16=False):
    if not model.training:
        raise ValueError("training must recompute trainable candidate transforms")
    known_pointwise = any(torch.isfinite(getattr(target, name)).any() for name in ("ordinal", "gates", "factors"))
    known_support = (torch.isfinite(target.evidence) & (target.evidence > 0)).any()
    if not (known_pointwise or known_support) and (
        target.preference is None or not torch.isfinite(target.preference).any()
    ):
        raise ValueError("no supervision: an unknown-only batch must not update parameters")
    opt.zero_grad(set_to_none=True)
    with torch.autocast(query.g.device.type, dtype=torch.bfloat16, enabled=bf16):
        out = model(query, candidate)
        other_reward = model(query, other).reward if other is not None else None
        parts = losses(model, out, target, other_reward)
    parts["total"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return {k: float(v.detach()) for k, v in parts.items()}


def wilson_upper(errors, n, z=1.96):
    if n == 0:
        return 1.0
    p = errors / n
    return (p + z*z/(2*n) + z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)


def calibrate_gates(probabilities, labels, required_valid, *, split, validation_hash,
                    max_false_accept=0.05, min_accepted=20):
    """Joint accepted-set risk; unknown labels never count as a correct acceptance."""
    if split != "validation" or not validation_hash:
        raise ValueError("calibration requires identified held-out validation labels")
    if probabilities.shape != labels.shape or probabilities.shape[-1] != 2:
        raise ValueError("expected Nx2 gate arrays")
    if not torch.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("calibration requires probabilities in [0,1]")
    _known(labels, 0, 1)
    if (torch.isfinite(labels) & (labels != labels.round())).any():
        raise ValueError("gate labels must be binary or unknown")
    if required_valid.shape != probabilities.shape[:1] or required_valid.dtype != torch.bool:
        raise ValueError("required evidence mask must be a boolean vector")
    if not 0 <= max_false_accept <= 1 or min_accepted < 1:
        raise ValueError("invalid gate calibration target")
    known = torch.isfinite(labels).all(-1)
    best = None
    grid = torch.linspace(0, 1, 101, device=probabilities.device)
    for c in grid:
        for e in grid:
            accepted = required_valid & (probabilities[:, 0] >= c) & (probabilities[:, 1] >= e)
            n = int(accepted.sum())
            if n < min_accepted:
                continue
            bad = int((accepted & (~known | (torch.nan_to_num(labels) == 0).any(-1))).sum())
            risk = wilson_upper(bad, n)
            if risk <= max_false_accept and (best is None or n > best.accepted_count):
                best = Calibration("gate-joint-wilson-v1", float(c), float(e), validation_hash, n, risk)
    return best
