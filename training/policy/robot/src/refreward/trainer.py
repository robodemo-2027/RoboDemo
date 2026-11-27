"""Small supervised fit API. It refuses unaudited splits and unlabeled fitting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random

import torch
from safetensors.torch import save_file

from .features import CandidateFeatures, InitialFeatures, stack_features
from .model import RefReward
from .runtime import remote_only
from .schema import Episode, assert_split_integrity, digest
from .training import Targets, calibrate_gates, losses, optimizer


@dataclass
class Example:
    query_episode: Episode
    candidate_episode: Episode
    query: InitialFeatures
    candidate: CandidateFeatures
    targets: Targets
    annotation_hashes: tuple[str, str, str]
    adjudication_required: bool
    other_episode: Episode | None = None
    other: CandidateFeatures | None = None

    def validate(self, split):
        if self.query_episode.split != split or self.candidate_episode.split != "train":
            raise ValueError("training/validation query split or reference-bank leakage")
        episodes = [self.query_episode, self.candidate_episode]
        if self.other_episode is not None:
            if self.other is None or self.other_episode.split != "train":
                raise ValueError("invalid pair candidate bank split")
            episodes.append(self.other_episode)
        elif self.other is not None:
            raise ValueError("pair features lack a source episode")
        if len({x.duplicate_group for x in episodes}) != len(episodes):
            raise ValueError("self/duplicate pair")
        if any(not x.grouping_verified for x in episodes):
            raise ValueError("near-duplicate/scene grouping is not verified")
        if len(set(self.annotation_hashes)) != 3 or self.adjudication_required:
            raise ValueError("three distinct accepted judgments and resolved adjudication required")
        if type(self.query) is not InitialFeatures or len(self.query.g) != 1 or len(self.candidate.g) != 1:
            raise ValueError("each example needs one initial-only query and candidate")
        self.query.validate()
        self.candidate.validate()
        return self


def batches(examples, *, seed, budget=32):
    if budget < 2:
        raise ValueError("effective evaluation budget must be at least two")
    groups = {}
    for e in examples:
        groups.setdefault(e.query_episode.episode_hash, []).append(e)
    rng = random.Random(seed)
    keys = list(groups)
    rng.shuffle(keys)
    current, cost = [], 0
    for key in keys:
        group = groups[key].copy()
        rng.shuffle(group)
        for example in group:
            size = 1 + (example.other is not None)
            if cost + size > budget:
                yield current
                current, cost = [], 0
            current.append(example)
            cost += size
    if current:
        yield current


def collate(examples, device):
    q = stack_features([x.query for x in examples]).to(device, torch.float32)
    c = stack_features([x.candidate for x in examples]).to(device, torch.float32)
    target = Targets(**{name: torch.cat([getattr(x.targets, name) for x in examples]).to(device) for name in
                        ("ordinal", "gates", "factors", "evidence")})
    target.preference = torch.cat([
        x.targets.preference if x.targets.preference is not None else torch.tensor([float("nan")])
        for x in examples
    ]).to(device)
    return q, c, target


def score_batch(model, examples, device, bf16):
    q, c, target = collate(examples, device)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
        out = model(q, c)
        pair_indices = [i for i, e in enumerate(examples) if e.other is not None]
        other_reward = out.reward.new_zeros(len(examples))
        if pair_indices:
            other_q = stack_features([examples[i].query for i in pair_indices]).to(device, torch.float32)
            other_c = stack_features([examples[i].other for i in pair_indices]).to(device, torch.float32)
            values = model(other_q, other_c).reward
            other_reward = other_reward.index_copy(0, torch.tensor(pair_indices, device=device), values)
        parts = losses(model, out, target, other_reward)
    return out, other_reward, target, parts


@torch.inference_mode()
def evaluate(model, examples, device, *, validation_hash, max_false_accept=0.05):
    model.eval()
    preferences, absolute_errors = [], []
    probs, gates, valid = [], [], []
    for batch in batches(examples, seed=0):
        out, other, target, _ = score_batch(model, batch, device, False)
        known = torch.isfinite(target.ordinal)
        predicted = 1 + (out.reward[:, None] > model.thresholds()).sum(-1)
        absolute_errors.extend((predicted[known] - target.ordinal[known]).abs().tolist())
        pair_known = torch.isfinite(target.preference)
        margin = out.reward - other
        prediction = torch.where(margin.abs() <= 1e-6, 0.5, (margin > 0).float())
        preferences.extend((prediction[pair_known] == target.preference[pair_known]).float().tolist())
        probs.append(out.gate_logits.sigmoid().cpu())
        gates.append(target.gates.cpu())
        valid.append(out.required_evidence_valid.cpu())
    if not probs:
        raise ValueError("empty validation set")
    calibration = calibrate_gates(torch.cat(probs), torch.cat(gates), torch.cat(valid),
                                  split="validation", validation_hash=validation_hash,
                                  max_false_accept=max_false_accept)
    metrics = {
        "preference_accuracy": sum(preferences) / len(preferences) if preferences else None,
        "ordinal_mae": sum(absolute_errors) / len(absolute_errors) if absolute_errors else None,
        "preference_count": len(preferences), "ordinal_count": len(absolute_errors),
        "gate_operating_point_found": calibration is not None,
    }
    return metrics, calibration


def fit(model: RefReward, training: list[Example], validation: list[Example], output, *,
        device="cpu", seed=0, max_epochs=20, patience=3, max_false_accept=0.05):
    output = remote_only(output)
    output.mkdir(parents=True, exist_ok=True)
    if not training or not validation or not 1 <= max_epochs <= 20:
        raise ValueError("nonempty leakage-safe train/validation sets and <=20 epochs required")
    all_episodes = {}
    for split, examples in (("train", training), ("validation", validation)):
        for example in examples:
            example.validate(split)
            for episode in (example.query_episode, example.candidate_episode, example.other_episode):
                if episode is not None:
                    previous = all_episodes.setdefault(episode.episode_hash, episode)
                    if previous != episode:
                        raise ValueError("episode identity has inconsistent provenance/split")
    assert_split_integrity(list(all_episodes.values()))
    torch.manual_seed(seed)
    model.to(device).train().requires_grad_(True)
    steps = len(list(batches(training, seed=seed))) * max_epochs
    opt, schedule = optimizer(model, steps)
    validation_hash = digest([list(x.annotation_hashes) for x in validation])
    best, stale, history, chosen = None, 0, [], None
    for epoch in range(max_epochs):
        model.train()
        for batch in batches(training, seed=seed + epoch):
            opt.zero_grad(set_to_none=True)
            out, other, target, parts = score_batch(model, batch, device, str(device).startswith("cuda"))
            known = any(torch.isfinite(getattr(target, k)).any() for k in ("ordinal", "gates", "factors", "preference"))
            known = known or bool((torch.nan_to_num(target.evidence) > 0).any())
            if not known:
                continue
            parts["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        metrics, calibration = evaluate(model, validation, device, validation_hash=validation_hash,
                                         max_false_accept=max_false_accept)
        history.append({"epoch": epoch, **metrics})
        candidate = (metrics["preference_accuracy"] if metrics["preference_accuracy"] is not None else -1,
                     -metrics["ordinal_mae"] if metrics["ordinal_mae"] is not None else -math.inf)
        if calibration is not None and candidate[1] != -math.inf and (best is None or candidate > best):
            best, stale, chosen = candidate, 0, calibration
            save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, output / "best.safetensors")
        else:
            stale += 1
        if stale >= patience:
            break
    import json
    report = {"seed": seed, "history": history, "deployment_checkpoint_selected": chosen is not None,
              "calibration": asdict(chosen) if chosen else None,
              "control_success_measured": False, "validation_hash": validation_hash}
    (output / "training-report.json").write_text(json.dumps(report, indent=2))
    if chosen is not None:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(output / "best.safetensors"))
        model.freeze()
    return report
