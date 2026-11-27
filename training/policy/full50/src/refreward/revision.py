"""Explicit development revision; the original model module remains immutable."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .features import CandidateFeatures
from .model import D, KV, RefReward
from .model import position_encoding
from .training import losses


@dataclass
class RevisionKV(KV):
    g: torch.Tensor
    z: torch.Tensor


class RefRewardRevision(RefReward):
    def __init__(self, *, balanced=False, joint_prior=False, dino_dim=1280):
        super().__init__(dino_dim=dino_dim)
        self.balanced, self.joint_prior = balanced, joint_prior
        if joint_prior:
            self.joint_log_scale = nn.Parameter(torch.tensor(math.log(math.expm1(20.))))
            nn.init.zeros_(self.head[-1].weight)

    def encode(self, features, *, candidate=False):
        if not self.balanced:
            base = super().encode(features, candidate=candidate)
        else:
            if features.dino_dim != self.dino_dim:
                raise ValueError("feature/model DINO width mismatch")
            if candidate != isinstance(features, CandidateFeatures):
                raise TypeError("queries must be initial-only")
            p = self.projections
            unit = lambda value: (F.normalize(value.float(), dim=-1) * math.sqrt(D)).to(value.dtype)
            xy = features.P[..., :2]
            delta = xy[:, :, None, :] - xy[:, None, :, :]
            bias = self.relative_bias(torch.cat((delta, delta.abs()), -1)).permute(0, 3, 1, 2)
            x = unit(p["F"](F.normalize(features.F.float(), dim=-1).to(features.F.dtype)))
            x = x + .25 * unit(p["C"](features.C)) + .25 * unit(p["P"](features.P))
            x = x * features.spatial_mask.unsqueeze(-1)
            for block in self.spatial:
                x = block(x, features.spatial_mask, bias)
            m = 16 * self.roles_modalities
            parts = [
                unit(p["g"](features.g)).unsqueeze(1) + m[0],
                unit(p["z"](features.z)).unsqueeze(1) + m[1],
                unit(p["T"](features.T)) + .25 * position_encoding(features.text_position).to(x.dtype) + m[2],
                x + m[3],
            ]
            masks = [features.global_mask, features.text_mask, features.spatial_mask]
            if candidate:
                parts.append(unit(p["z"](features.U))
                             + .25 * position_encoding(features.process_time).to(x.dtype) + m[4])
                masks.append(features.process_mask)
            evidence = torch.cat(parts, 1) + m[6 if candidate else 5]
            mask = torch.cat(masks, 1)
            evidence = self.evidence_norm(evidence) * mask.unsqueeze(-1)
            base = KV(self.key(evidence), self.value(evidence), mask)
        return RevisionKV(base.k, base.v, base.mask,
                          F.normalize(features.g.float(), dim=-1),
                          F.normalize(features.z.float(), dim=-1))

    def score_kv(self, query, candidate):
        output = super().score_kv(query, candidate)
        if self.joint_prior:
            if not isinstance(query, RevisionKV) or not isinstance(candidate, RevisionKV):
                raise TypeError("joint-prior cached scoring needs raw normalized globals")
            similarity = (query.z.expand_as(candidate.z) * candidate.z).sum(-1)
            output.reward = output.reward + F.softplus(self.joint_log_scale) * (similarity - .9)
        return output


def ordinal_contrast_loss(rewards, ratings, text_similarity, *, temperature=.1):
    if not (rewards.ndim == ratings.ndim == text_similarity.ndim == 1
            and rewards.shape == ratings.shape == text_similarity.shape):
        raise ValueError("one aligned query group required")
    if (temperature <= 0 or not torch.isfinite(text_similarity).all()
            or not torch.isfinite(rewards).all() or torch.isinf(ratings).any()):
        raise ValueError("finite similarities and positive temperature required")
    known = torch.isfinite(ratings)
    if (known & ((ratings < 1) | (ratings > 5) | (ratings != ratings.round()))).any():
        raise ValueError("known ratings must be ordinal integers in [1,5]")
    rows, columns = torch.triu_indices(len(ratings), len(ratings), 1, device=rewards.device)
    valid = known[rows] & known[columns] & (ratings[rows] != ratings[columns])
    a, b = rows[valid], columns[valid]
    if len(a) == 0:
        return rewards.sum() * 0
    direction = (ratings[a] - ratings[b]).sign()
    # Semantic hardness is computed from frozen instruction similarities, never task IDs.
    maximum = text_similarity.max()
    weights = ((text_similarity[a] + text_similarity[b] - 2 * maximum) / temperature).exp().detach()
    weights = weights * (ratings[a] - ratings[b]).abs().detach()
    values = F.softplus(-direction * (rewards[a].float() - rewards[b].float()))
    return (weights * values).sum() / weights.sum().clamp_min(1e-12)


def query_losses(model, output, target, pairs, text_similarity, *, ordinal_weight=.5):
    if target.preference is not None:
        raise ValueError("pointwise target must not contain pairwise preferences")
    result = losses(model, output, target)
    if pairs:
        if any(type(a) is not int or type(b) is not int or a == b
               or min(a, b) < 0 or max(a, b) >= len(output.reward) for a, b, _ in pairs):
            raise ValueError("pair indices must reference distinct candidates in the query group")
        a = torch.tensor([p[0] for p in pairs], device=output.reward.device)
        b = torch.tensor([p[1] for p in pairs], device=output.reward.device)
        y = torch.tensor([p[2] for p in pairs], device=output.reward.device, dtype=torch.float32)
        if not torch.isin(y, y.new_tensor([0., .5, 1.])).all():
            raise ValueError("known pair preferences must be binary or ties")
        result["pairwise"] = F.binary_cross_entropy_with_logits(
            output.reward[a].float() - output.reward[b].float(), y)
    result["ordinal_contrast"] = ordinal_contrast_loss(
        output.reward, target.ordinal, text_similarity)
    result["total"] = (result["ordinal"] + result["pairwise"] + .5 * result["gates"]
                       + .25 * result["factors"] + .1 * result["evidence"]
                       + ordinal_weight * result["ordinal_contrast"])
    return result
