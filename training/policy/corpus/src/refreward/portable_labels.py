"""Recompute public targets; remapped evidence views are not new API outputs."""

import json
from pathlib import Path

from .adjudication import AdjudicationLabel, adjudicated_preference
from .corpus_supervision import empty_targets, masked_pointwise
from .schema import CandidateEvidence, EvidencePacket, InitialEvidence, PairwiseLabel, PointwiseLabel, digest, file_hash
from .teacher import aggregate_pairwise


def rederive_targets(record, episodes):
    condition = record["condition"]
    q = episodes[condition["query"]]
    packet = EvidencePacket(
        query=InitialEvidence(**{k: getattr(q, k) for k in InitialEvidence.model_fields}),
        candidates=[episodes[i] for i in condition["candidates"]])
    votes = record["votes"]
    if (len(votes) != 3 or [v["repetition"] for v in votes] != [0, 1, 2]
            or len({v["source_accepted_sha256"] for v in votes}) != 3):
        raise ValueError("three distinct ordered public votes required")
    labels, swaps, packets = [], [], []
    schema = PointwiseLabel if len(packet.candidates) == 1 else PairwiseLabel
    for vote in votes:
        swap = vote["swapped"]
        if type(swap) is not bool or (schema is PointwiseLabel and swap):
            raise ValueError("invalid public presentation mapping")
        presented = EvidencePacket(query=packet.query, candidates=(
            packet.candidates[::-1] if swap else packet.candidates))
        # Only the in-memory derived binding changes; the exported API label stays intact.
        source = schema.model_validate(vote["label"])
        derived = source.model_copy(update={"evidence_sha256": digest(presented)})
        labels.append(presented.validate_label(derived))
        swaps.append(swap)
        packets.append(presented)
    if schema is PointwiseLabel:
        return masked_pointwise(packet, labels)
    targets = empty_targets()
    aggregate = aggregate_pairwise(labels, swaps, packets)
    if not aggregate["adjudication_required"]:
        targets["preference"] = aggregate["preference"]
    elif record["teacher_review"] is not None:
        review = AdjudicationLabel.model_validate(record["teacher_review"]["label"])
        packet.validate_label(review.model_copy(update={"evidence_sha256": digest(packet)}))
        if review.resolution != "unresolved":
            targets["preference"] = adjudicated_preference(review)
    return targets


def audit_public_targets(root):
    root = Path(root)
    episodes = {}
    for line in (root / "data/episodes.jsonl").read_text().splitlines():
        value = json.loads(line)
        i = value["source_episode"]
        if i in episodes or digest(value["portable_evidence"]) != value["portable_evidence_sha256"]:
            raise ValueError("public episode identity mismatch")
        episodes[i] = CandidateEvidence.model_validate(value["portable_evidence"])
    records, derived = {}, {}
    for line in (root / "data/annotations.jsonl").read_text().splitlines():
        record = json.loads(line)
        key = record["condition"]["id"]
        if key in records:
            raise ValueError("duplicate public condition")
        records[key] = record
        derived[key] = rederive_targets(record, episodes)
    manifest = json.loads((root / "supervision/manifest.json").read_text())
    counts = {}
    for role in ("train", "validation", "calibration", "test"):
        path = root / "supervision" / (role + ".json")
        if file_hash(path) != manifest["partitions"][role]["sha256"]:
            raise ValueError("public supervision checksum mismatch")
        partition = json.loads(path.read_text())
        if (partition["role"] != role or partition["plan_sha256"] != manifest["plan_sha256"]
                or partition["protocol_sha256"] != manifest["protocol_sha256"]):
            raise ValueError("public partition identity mismatch")
        for row in partition["rows"]:
            record = records.get(row["id"])
            if (record is None or any(row.get(k) != v for k, v in record["condition"].items())
                    or row["result_sha256"] != record["source_result_sha256"]
                    or row["annotation_hashes"] != [v["source_accepted_sha256"] for v in record["votes"]]
                    or row["targets"] != derived[row["id"]]):
                raise ValueError("public target differs from the preserved votes")
        counts[role] = len(partition["rows"])
    return {"schema": "refreward-public-derived-target-audit-v1",
            "public_conditions_checked": len(records), "supervision_conditions_checked": counts,
            "targets_exactly_reproduced": True, "original_service_labels_modified": False,
            "derived_view": "in-memory evidence-path rebinding only",
            "frame_and_presentation_semantics_checked": True,
            "raw_service_packet_hash_recomputed": False,
            "provider_signature_verified": False, "human_ground_truth": False,
            "source_media_required": False, "teacher_calls": 0}
