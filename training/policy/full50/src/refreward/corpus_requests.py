"""Bounded, independently keyed replacements; failed/ambiguous source requests remain immutable."""

import json
from pathlib import Path

from .review import accepted_vote
from .teacher import Teacher, prepare_request

WIRE = "png-panels2-v1"


def annotate_vote(root, packet, repetition, policy, *, request_timeout=180):
    root = Path(root)
    legacy, _, _ = prepare_request(packet, repetition, policy, image_wire_version=WIRE)
    if (root / legacy / "accepted.json").exists():
        label, ref = accepted_vote(root / legacy, packet, repetition, policy, WIRE)
        return label, {**ref, "replacements": []}
    replacements = []
    if (root / legacy / "request.lock").exists():
        # The prior corpus run is closed under its exclusive run lock before resumption.
        dispatches = list((root / legacy).glob("dispatch-*.json"))
        if any(json.loads(p.read_text())["outcome"] == "in_flight" for p in dispatches):
            raise RuntimeError("prior dispatch is still in flight; no concurrent replacement")
        replacements.append({"request_sha256": legacy, "reason": "legacy_failed_or_rejected",
                             "possible_prior_charge": True})
    for generation in range(3):
        key, _, _ = prepare_request(packet, repetition, policy, image_wire_version=WIRE,
                                    bind_evidence_hash=True, request_generation=generation)
        directory = root / key
        if (directory / "accepted.json").exists():
            label, ref = accepted_vote(directory, packet, repetition, policy, WIRE)
            return label, {**ref, "replacements": replacements}
        if (directory / "request.lock").exists():
            dispatches = [json.loads(p.read_text()) for p in directory.glob("dispatch-*.json")]
            if not dispatches or any(d["outcome"] == "in_flight" for d in dispatches):
                raise RuntimeError("unfinished dispatch must be reconciled before replacement")
            replacements.append({"request_sha256": key, "reason": "retained_terminal_failure",
                                 "possible_prior_charge": True})
            continue
        teacher = Teacher(root, policy=policy, image_wire_version=WIRE,
                          bind_evidence_hash=True, request_generation=generation,
                          request_timeout=request_timeout)
        try:
            teacher.annotate(packet, repetition)
            label, ref = accepted_vote(directory, packet, repetition, policy, WIRE)
            return label, {**ref, "replacements": replacements}
        except RuntimeError:
            dispatches = [json.loads(p.read_text()) for p in directory.glob("dispatch-*.json")]
            if not dispatches or any(d["outcome"] == "in_flight" for d in dispatches):
                raise
            rejected_path = directory / "rejected.json"
            rejected = json.loads(rejected_path.read_text()) if rejected_path.exists() else {}
            last = sorted(dispatches, key=lambda d: d["attempt"])[-1]
            transient = last.get("http_status") in (408, 429, 500, 502, 503, 504)
            invalid_evidence = rejected.get("reason") == "schema_or_evidence"
            if not (transient or invalid_evidence):
                raise
            replacements.append({"request_sha256": key,
                                 "reason": "terminal_transient_or_invalid_output",
                                 "possible_prior_charge": True})
        finally:
            teacher.client.close()
    raise RuntimeError("bounded replacement generations exhausted; all prior failures retained")
