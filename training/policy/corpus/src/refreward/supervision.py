"""Convert verified observable teacher labels into masked student targets."""

import torch

from .schema import EvidencePacket, PointwiseLabel
from .teacher import aggregate_pairwise, aggregate_pointwise
from .training import Targets

FACTORS = ("object_goal", "attribute", "layout", "procedure", "quality", "visibility")


def pointwise_targets(packet: EvidencePacket, labels: list[PointwiseLabel]):
    for label in labels:
        packet.validate_label(label)
    aggregate = aggregate_pointwise(labels)
    if aggregate["adjudication_required"]:
        raise ValueError("unresolved teacher disagreement cannot become supervised targets")
    number = lambda x: float("nan") if x is None else float(x)
    gate = {"yes": 1.0, "no": 0.0, "unknown": float("nan")}
    support = torch.zeros(1, 32)
    slots = {frame.frame_id: i for i, frame in enumerate(packet.candidates[0].process)}
    for label in labels:
        cited = {frame for s in label.supports if s.packet == "candidate" for frame in s.frame_ids}
        for frame_id in cited:
            support[0, slots[frame_id]] += 1
    if support.sum() > 0:
        support /= support.sum()
    return Targets(
        ordinal=torch.tensor([number(aggregate["rating"])]),
        gates=torch.tensor([[gate[aggregate["compatibility"]], gate[aggregate["sufficient_evidence"]]]]),
        factors=torch.tensor([[number(aggregate["factors"][name]) for name in FACTORS]]),
        evidence=support,
    )


def pairwise_target(labels, swapped, packets):
    result = aggregate_pairwise(labels, swapped, packets)
    if result["adjudication_required"]:
        raise ValueError("unresolved preference disagreement requires adjudication")
    return torch.tensor([float("nan") if result["preference"] is None else result["preference"]])
