from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .model import RewardOutput
from .schema import Episode


@dataclass(frozen=True)
class BankEntry:
    episode_hash: str
    duplicate_group: str
    split: str
    camera_group: str
    media_valid: bool
    grouping_verified: bool

    @classmethod
    def from_episode(cls, episode: Episode):
        return cls(episode.episode_hash, episode.duplicate_group, episode.split,
                   episode.evidence.camera_group, True, episode.grouping_verified)


@dataclass
class RecallResult:
    text_pool: list[int]
    joint_pool: list[int]
    excluded: dict[str, str]


def legal_candidates(query: BankEntry, bank: list[BankEntry], *, smoke=False):
    allowed, excluded = [], {}
    seen_groups = {query.duplicate_group}
    for i in sorted(range(len(bank)), key=lambda i: bank[i].episode_hash):
        c = bank[i]
        reason = None
        if c.episode_hash == query.episode_hash:
            reason = "self"
        elif c.duplicate_group in seen_groups:
            reason = "duplicate_group"
        elif c.split != ("smoke" if smoke else "train"):
            reason = "illegal_bank_split"
        elif not smoke and (not c.grouping_verified or not query.grouping_verified):
            reason = "unverified_grouping"
        elif c.camera_group != query.camera_group:
            reason = "camera_mismatch"
        elif not c.media_valid:
            reason = "missing_media"
        if reason:
            excluded[c.episode_hash] = reason
        else:
            allowed.append(i)
            seen_groups.add(c.duplicate_group)
    return allowed, excluded


def exact_recall(query: BankEntry, bank: list[BankEntry], gq, zq, g, z, *, m=256, k=100, smoke=False):
    if m < 1 or not 1 <= k <= m:
        raise ValueError("recall budgets must satisfy 1 <= K <= M")
    if len({x.episode_hash for x in bank}) != len(bank):
        raise ValueError("duplicate bank episode IDs")
    if g.shape != z.shape or g.shape != (len(bank), 2048) or gq.numel() != 2048 or zq.numel() != 2048:
        raise ValueError("recall feature shape mismatch")
    for x in (gq, zq, g, z):
        if not torch.isfinite(x).all() or (x.float().norm(dim=-1) < 1e-8).any():
            raise ValueError("invalid recall embeddings")
    allowed, excluded = legal_candidates(query, bank, smoke=smoke)
    norm = lambda x: torch.nn.functional.normalize(x.float(), dim=-1)
    text = (norm(g) @ norm(gq).reshape(-1)).tolist()
    text_pool = sorted(allowed, key=lambda i: (-text[i], bank[i].episode_hash))[:m]
    # Joint recall is restricted to M text-selected candidates, not the full bank.
    # Row-wise reduction preserves identical-vector ties across pool sizes.
    joint = dict(zip(text_pool, (norm(z[text_pool]) * norm(zq).reshape(-1)).sum(dim=-1).tolist()))
    joint_pool = sorted(text_pool, key=lambda i: (-joint[i], bank[i].episode_hash))[:k]
    return RecallResult(text_pool, joint_pool, excluded)


@dataclass(frozen=True)
class Calibration:
    version: str
    compatibility_threshold: float
    sufficiency_threshold: float
    validation_hash: str
    accepted_count: int
    risk_upper_bound: float

    def __post_init__(self):
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (
            self.compatibility_threshold, self.sufficiency_threshold, self.risk_upper_bound
        )):
            raise ValueError("invalid calibrated thresholds/risk")
        if not self.version or not self.validation_hash or self.accepted_count <= 0:
            raise ValueError("calibration must identify nonempty validation evidence")


def select_reference(output: RewardOutput, entries: list[BankEntry], calibration: Calibration | None):
    if calibration is None:
        return None, "uncalibrated"
    if len(entries) != len(output.reward):
        raise ValueError("candidate/output count mismatch")
    probs = output.gate_logits.detach().float().sigmoid()
    eligible = output.required_evidence_valid & torch.isfinite(output.reward)
    eligible &= (probs[:, 0] >= calibration.compatibility_threshold)
    eligible &= (probs[:, 1] >= calibration.sufficiency_threshold)
    indices = eligible.nonzero().flatten().tolist()
    if not indices:
        return None, "no_eligible_candidate"
    # Similarities are intentionally not accepted by this API.
    best = min(indices, key=lambda i: (-float(output.reward[i]), entries[i].episode_hash))
    return entries[best].episode_hash, "selected_by_reward"


def recall_coverage(result: RecallResult, relevant: set[int]):
    if not relevant:
        return {"text_recall": None, "joint_recall": None}
    return {"text_recall": len(set(result.text_pool) & relevant) / len(relevant),
            "joint_recall": len(set(result.joint_pool) & relevant) / len(relevant)}
