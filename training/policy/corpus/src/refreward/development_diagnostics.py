"""Train/validation-only perturbations; never an execution-authorized selector."""

from collections import defaultdict
import math
import statistics

import torch

from .features import CandidateFeatures


VARIANTS = (
    "baseline",
    "query_removed",
    "query_same_instruction_swap",
    "query_different_instruction_swap",
    "candidate_process_removed",
    "candidate_process_reversed",
    "candidate_process_initial_repeated",
    "candidate_appearance_removed",
    "candidate_color_removed",
    "candidate_position_removed",
    "query_appearance_removed",
    "query_color_removed",
    "query_position_removed",
    "joint_globals_removed",
    "text_tokens_removed",
    "candidate_layout_misaligned",
    "query_layout_misaligned",
)


def check_role(role):
    if role not in ("train", "validation"):
        raise ValueError("development may read only train/validation targets")


def perturb(features, variant, *, candidate):
    if variant not in VARIANTS:
        raise ValueError("unknown predeclared perturbation")
    if candidate != isinstance(features, CandidateFeatures):
        raise TypeError("query must be initial-only and candidate must contain process")
    # Never mutate tensors owned by the immutable archive's LRU cache.
    values = {name: tensor.clone() for name, tensor in features.tensors().items()}
    side = "candidate" if candidate else "query"
    if variant == "query_removed" and not candidate:
        for name in ("global_mask", "text_mask", "spatial_mask"):
            values[name].zero_()
    if variant == "candidate_process_removed" and candidate:
        values["process_mask"].zero_()
    if variant == "candidate_process_reversed" and candidate:
        values["U"] = values["U"].flip(1)
    if variant == "candidate_process_initial_repeated" and candidate:
        values["U"] = values["z"][:, None, :].expand_as(values["U"]).clone()
    for factor, field in (("appearance", "F"), ("color", "C"), ("position", "P")):
        if variant == f"{side}_{factor}_removed":
            values[field].zero_()
    if variant == "joint_globals_removed":
        values["global_mask"][:, 1] = False
    if variant == "text_tokens_removed":
        values["global_mask"][:, 0] = False
        values["text_mask"].zero_()
    if variant == f"{side}_layout_misaligned":
        for name in ("F", "C"):
            values[name] = values[name].roll(128, dims=1)
    return type(features)(**values).validate()


def average_ranks(values):
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("finite nonempty values required")
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        for i in ordered[start:end]:
            ranks[i] = (start + end - 1) / 2
        start = end
    return ranks


def correlation(a, b, *, ranked=False):
    if len(a) != len(b) or len(a) < 2:
        return None
    if ranked:
        a, b = average_ranks(a), average_ranks(b)
    a0, b0 = statistics.mean(a), statistics.mean(b)
    da, db = [v - a0 for v in a], [v - b0 for v in b]
    denominator = math.sqrt(sum(v * v for v in da) * sum(v * v for v in db))
    return sum(x * y for x, y in zip(da, db)) / denominator if denominator else None


def sensitivity(base, changed):
    by_key = {(r["query"], r["candidate"]): r for r in base}
    other = {(r["query"], r["candidate"]): r for r in changed}
    if len(by_key) != len(base) or set(by_key) != set(other):
        raise ValueError("paired diagnostics require identical query/candidate keys")
    grouped = defaultdict(list)
    for key, row in by_key.items():
        grouped[row["query"]].append(key)
    deltas, correlations, agreements, margins = [], [], [], []
    for keys in grouped.values():
        a = [by_key[k]["reward"] for k in keys]
        b = [other[k]["reward"] for k in keys]
        deltas.extend(abs(x - y) for x, y in zip(a, b))
        rho = correlation(a, b, ranked=True)
        if rho is not None:
            correlations.append(rho)
        best = lambda rows: sorted(keys, key=lambda k: (-rows[k]["reward"], str(k[1])))[0]
        agreements.append(best(by_key) == best(other))
        if len(keys) > 1:
            ranked = sorted(a, reverse=True)
            margins.append(ranked[0] - ranked[1])
    return {
        "query_count": len(grouped), "candidate_scores": len(by_key),
        "mean_absolute_reward_change": statistics.mean(deltas),
        "max_absolute_reward_change": max(deltas),
        "mean_within_query_spearman": statistics.mean(correlations) if correlations else None,
        "defined_spearman_queries": len(correlations),
        "top1_agreement": statistics.mean(agreements),
        "baseline_mean_top1_margin": statistics.mean(margins) if margins else None,
        "changed_required_evidence_valid_count": sum(r["required_valid"] for r in changed),
    }
