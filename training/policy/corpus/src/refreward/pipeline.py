"""Deployment boundary: recall, learned reranking, calibrated gates, video lookup."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .features import CandidateFeatures, InitialFeatures, stack_features
from .model import KV, RefReward, RewardOutput
from .retrieval import BankEntry, Calibration, exact_recall, select_reference


@dataclass
class Selection:
    episode_hash: str | None
    video_path: str | None
    enable_reference: bool
    reason: str
    text_pool: list[str]
    joint_pool: list[str]
    rewards: dict[str, float]
    excluded: dict[str, str]


def concatenate_outputs(outputs):
    if not outputs:
        raise ValueError("empty score batch")
    return RewardOutput(**{
        name: torch.cat([getattr(x, name) for x in outputs]) for name in RewardOutput.__dataclass_fields__
    })


class Selector:
    def __init__(self, model: RefReward, entries, g, z, *, raw=None, deployed=None,
                 signature=None, cache_signature=None, calibration: Calibration | None,
                 video_paths: dict[str, str], chunk_size=8, smoke=False):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("deployment requires a frozen eval RefReward checkpoint")
        if (raw is None) == (deployed is None):
            raise ValueError("provide exactly one raw or deployed candidate source")
        if deployed is not None and (not signature or signature != cache_signature):
            raise ValueError("deployed cache signature missing or stale")
        if len(entries) != len(g) or len(g) != len(z) or chunk_size < 1:
            raise ValueError("bank shape or chunk size mismatch")
        self.model, self.entries, self.g, self.z = model, entries, g, z
        self.raw, self.deployed = raw, deployed
        self.calibration, self.video_paths = calibration, video_paths
        self.chunk_size, self.smoke = chunk_size, smoke

    @torch.inference_mode()
    def select(self, query_metadata: BankEntry, query_features: InitialFeatures):
        if type(query_features) is not InitialFeatures or len(query_features.g) != 1:
            raise TypeError("exactly one initial-only query required")
        query_features.validate()
        recall = exact_recall(query_metadata, self.entries, query_features.g[0], query_features.z[0],
                              self.g, self.z, smoke=self.smoke)
        text_ids = [self.entries[i].episode_hash for i in recall.text_pool]
        joint_ids = [self.entries[i].episode_hash for i in recall.joint_pool]
        if not recall.joint_pool:
            return Selection(None, None, False, "empty_legal_recall_pool", text_ids, joint_ids, {}, recall.excluded)
        query_kv = self.model.encode(query_features)
        outputs = []
        for start in range(0, len(recall.joint_pool), self.chunk_size):
            indices = recall.joint_pool[start:start + self.chunk_size]
            if self.raw is not None:
                features = stack_features([self.raw[i] for i in indices]).to(query_features.g.device, query_features.g.dtype)
                candidate = self.model.encode(features, candidate=True)
            else:
                candidate = KV(
                    self.deployed.k[indices].to(query_features.g.device, query_features.g.dtype),
                    self.deployed.v[indices].to(query_features.g.device, query_features.g.dtype),
                    self.deployed.mask[indices].to(query_features.g.device),
                )
            outputs.append(self.model.score_kv(query_kv, candidate))
        scores = concatenate_outputs(outputs)
        entries = [self.entries[i] for i in recall.joint_pool]
        selected, reason = select_reference(scores, entries, self.calibration)
        video = self.video_paths.get(selected) if selected else None
        if selected and not video:
            selected, reason = None, "selected_video_missing"
        return Selection(selected, video, selected is not None, reason, text_ids, joint_ids,
                         {e.episode_hash: float(r) for e, r in zip(entries, scores.reward)}, recall.excluded)


def demottt_reference_adapter(selection: Selection):
    """A narrow integration contract, not a claim of a completed policy rollout."""
    return {"use_reference": selection.enable_reference, "reference_video": selection.video_path,
            "reference_id": selection.episode_hash, "selection_reason": selection.reason}

