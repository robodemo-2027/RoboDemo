"""Accepted-vote provenance and balanced continuation, without rewriting old labels."""

import json
from pathlib import Path
import random

from .schema import EvidencePacket, digest, file_hash
from .teacher import has_refusal, prepare_request


def repeat_presentations(packet, first_swapped, seed):
    if len(packet.candidates) == 1:
        if first_swapped:
            raise ValueError("pointwise evidence cannot be swapped")
        swaps = [False] * 3
    else:
        swaps = [first_swapped, not first_swapped, bool(random.Random(seed).getrandbits(1))]
    return [(EvidencePacket(query=packet.query, candidates=(
        packet.candidates[::-1] if swap else packet.candidates)), swap) for swap in swaps]


def accepted_vote(directory, packet, repetition, policy, wire_version):
    directory = Path(directory)
    record = json.loads((directory / "accepted.json").read_text())
    variant = record["request"].get("schema_variant")
    if variant not in (None, "request-bound-evidence-v1"):
        raise ValueError("unknown accepted request schema variant")
    key, metadata, schema = prepare_request(
        packet, repetition, policy, image_wire_version=wire_version,
        bind_evidence_hash=variant is not None,
        request_generation=record["request"].get("request_generation", 0))
    raw = json.loads((directory / "response.json").read_text())
    if (directory.name != key or record["request"] != metadata
            or record["response_sha256"] != file_hash(directory / "response.json")
            or record["route_verification_sha256"] != policy.verify_route()
            or raw.get("model") not in policy.expected_response_models
            or raw.get("model") != record.get("actual_model")
            or "user_accepted_http" not in record or "upstream_tls_verified" not in record
            or record["user_accepted_http"] is not policy.user_accepted_http
            or record["upstream_tls_verified"] is not policy.upstream_tls_verified
            or raw.get("status") != "completed" or has_refusal(raw)):
        raise ValueError("accepted vote provenance mismatch")
    text = "".join(p["text"] for item in raw.get("output", [])
                   for p in item.get("content", []) if p.get("type") == "output_text")
    label = packet.validate_label(schema.model_validate_json(text))
    if label.model_dump() != record["label"] or digest(label) != record["label_sha256"]:
        raise ValueError("accepted vote differs from actual service output")
    return label, {"request_sha256": key, "accepted_path": str(directory / "accepted.json"),
                   "accepted_sha256": file_hash(directory / "accepted.json"),
                   "response_sha256": file_hash(directory / "response.json"),
                   "evidence_sha256": digest(packet), "repetition": repetition}
