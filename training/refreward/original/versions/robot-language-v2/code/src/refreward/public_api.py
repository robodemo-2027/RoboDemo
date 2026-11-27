"""Host-independent inference and checkpoint I/O for external users."""

from dataclasses import fields
from pathlib import Path

import torch
from safetensors.torch import load_file

from .features import CandidateFeatures, InitialFeatures, stack_features
from .model import RefReward
from .schema import file_hash


def load_checkpoint(path, *, expected_sha256, device="cpu", dino_dim=1280):
    path = Path(path)
    if not expected_sha256 or file_hash(path) != expected_sha256:
        raise ValueError("trained checkpoint checksum mismatch")
    model = RefReward(dino_dim=dino_dim).to(device)
    model.load_state_dict(load_file(path, device=str(device)), strict=True)
    return model.freeze()


def load_features(path, *, query=False):
    values = load_file(path)
    cls = InitialFeatures if query else CandidateFeatures
    if set(values) != {f.name for f in fields(cls)}:
        raise ValueError("query files must be initial-only; candidate files must include process tensors")
    return cls(**values).validate()


@torch.inference_mode()
def rank_candidates(model, query, candidates, candidate_ids, *, chunk_size=8):
    """Reward-only research ranking. Not a calibrated decision to execute a robot."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("use a frozen trained checkpoint for ranking")
    if type(query) is not InitialFeatures or len(query.g) != 1:
        raise ValueError("exactly one initial-only query required")
    if (not candidates or len(candidates) != len(candidate_ids)
            or len(set(candidate_ids)) != len(candidate_ids) or chunk_size < 1):
        raise ValueError("nonempty distinct candidate IDs and valid chunk size required")
    query.validate()
    device = next(model.parameters()).device
    qkv = model.encode(query.to(device, torch.float32))
    scores = []
    for start in range(0, len(candidates), chunk_size):
        candidate = stack_features(candidates[start:start + chunk_size]).to(device, torch.float32)
        out = model.score_kv(qkv, model.encode(candidate, candidate=True))
        for i, reward, gates, valid in zip(
                candidate_ids[start:start + chunk_size], out.reward.tolist(),
                out.gate_logits.sigmoid().tolist(), out.required_evidence_valid.tolist()):
            scores.append({"candidate_id": i, "reward": reward, "gate_probabilities": gates,
                           "required_evidence_valid": valid})
    return sorted(scores, key=lambda r: (-r["reward"], str(r["candidate_id"])))
