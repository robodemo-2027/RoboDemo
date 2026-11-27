"""Audited real votes -> field-masked supervision; dissent is never relabelled consensus."""

from collections import Counter
import json
from pathlib import Path
import statistics

from .adjudication import adjudicated_preference, audit_adjudication
from .corpus import ROLES, verify_condition
from .review import accepted_vote, repeat_presentations
from .schema import digest, file_hash
from .teacher import aggregate_pairwise
from .teacher_policy import TeacherPolicy

FACTORS = ("object_goal", "attribute", "layout", "procedure", "quality", "visibility")
TARGET_VERSION = "refreward-field-masked-supervision-v1"


def ordinal_consensus(values):
    known = [v for v in values if v is not None]
    if len(known) < 2 or max(known) - min(known) > 1:
        return None
    median = statistics.median(known)
    return int(median) if median == int(median) else None


def gate_consensus(values):
    known = [v for v in values if v != "unknown"]
    return {"yes": 1., "no": 0.}[known[0]] if len(known) >= 2 and len(set(known)) == 1 else None


def masked_pointwise(packet, labels):
    if len(labels) != 3:
        raise ValueError("three real judgments required")
    for label in labels:
        packet.validate_label(label)
    evidence = [0.] * 32
    slots = {f.frame_id: i for i, f in enumerate(packet.candidates[0].process)}
    for label in labels:
        cited = {f for s in label.supports if s.packet == "candidate" for f in s.frame_ids}
        for f in cited:
            evidence[slots[f]] += 1
    if sum(evidence):
        total = sum(evidence)
        evidence = [v / total for v in evidence]
    targets = {
        "ordinal": ordinal_consensus([l.rating for l in labels]),
        "gates": [gate_consensus([getattr(l, name) for l in labels])
                  for name in ("compatibility", "sufficient_evidence")],
        "factors": [ordinal_consensus([getattr(l.factors, name) for l in labels]) for name in FACTORS],
        "evidence": evidence, "preference": None}
    return targets


def empty_targets():
    return {"ordinal": None, "gates": [None] * 2, "factors": [None] * 6,
            "evidence": [0.] * 32, "preference": None}


def known_supervision(targets):
    return (targets["ordinal"] is not None or targets["preference"] is not None
            or any(v is not None for v in targets["gates"] + targets["factors"])
            or any(targets["evidence"]))


def audited_row(path, condition, plan, protocol, archive):
    saved = json.loads(Path(path).read_text())
    verify_condition(condition, protocol["assignments"])
    if (saved["condition"] != condition or saved["plan_sha256"] != plan["sha256"]
            or saved["human_audited"] is not False or saved["query_future_used"] is not False):
        raise ValueError("corpus condition identity/scope mismatch")
    packet = archive.packet(condition["query"], condition["candidates"])
    if digest(packet) != saved["canonical_evidence_sha256"]:
        raise ValueError("condition no longer binds current canonical evidence")
    policy = TeacherPolicy.model_validate(saved["policy"])
    refs = saved["votes"]
    if len(refs) != 3 or len({r["request_sha256"] for r in refs}) != 3:
        raise ValueError("three distinct accepted annotation hashes required")
    seed = int(condition["id"][:8], 16)
    presentations = repeat_presentations(
        packet, bool(seed % 2) if condition["kind"] == "pairwise" else False, seed)
    labels = []
    for repetition, ((presented, swapped), ref) in enumerate(zip(presentations, refs)):
        if ref["repetition"] != repetition or ref["swapped"] != swapped:
            raise ValueError("repetition/presentation identity mismatch")
        if file_hash(ref["accepted_path"]) != ref["accepted_sha256"]:
            raise ValueError("accepted annotation mutated")
        label, actual = accepted_vote(
            Path(ref["accepted_path"]).parent, presented, repetition, policy, "png-panels2-v1")
        if any(actual[k] != ref[k] for k in actual):
            raise ValueError("accepted vote provenance mismatch")
        labels.append(label)
    if [l.model_dump() for l in labels] != saved["labels"]:
        raise ValueError("corpus labels differ from real service responses")
    if condition["kind"] == "pointwise":
        targets = masked_pointwise(packet, labels)
    else:
        targets = empty_targets()
        aggregate = aggregate_pairwise(labels, [s for _, s in presentations], [p for p, _ in presentations])
        if aggregate["adjudication_required"]:
            review = saved.get("teacher_review")
            if review:
                if file_hash(review["accepted_path"]) != review["accepted_sha256"]:
                    raise ValueError("accepted adjudication mutated")
                label = audit_adjudication(Path(review["accepted_path"]).parent, packet, refs, policy)
                if label.model_dump() != review["label"]:
                    raise ValueError("review differs from service response")
                if label.resolution != "unresolved":
                    targets["preference"] = adjudicated_preference(label)
        else:
            targets["preference"] = aggregate["preference"]
    return {
        "schema": TARGET_VERSION, **condition, "targets": targets,
        "annotation_hashes": [r["accepted_sha256"] for r in refs],
        "result_sha256": file_hash(path), "protocol_sha256": protocol["sha256"],
        "plan_sha256": plan["sha256"], "has_supervision": known_supervision(targets),
        "uncertainties": [l.uncertainty for l in labels],
        "original_disagreement": saved["aggregate"]["adjudication_required"],
        "disagreement_policy": "mask disputed fields; retain all votes; no fabricated consensus",
        "teacher_reviewed": saved.get("teacher_review") is not None,
        "human_audited": False}


def export_supervision(root, output, archive, plan, protocol):
    from .frozen_bank import commit_json

    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    partitions = {role: [] for role in ROLES}
    missing = []
    for condition in plan["conditions"]:
        path = root / "results" / (condition["id"] + ".json")
        if not path.is_file():
            missing.append(condition["id"])
            continue
        row = audited_row(path, condition, plan, protocol, archive)
        partitions[condition["role"]].append(row)
    reports = {}
    for role, rows in partitions.items():
        value = {"schema": TARGET_VERSION, "role": role, "plan_sha256": plan["sha256"],
                 "protocol_sha256": protocol["sha256"], "rows": rows}
        commit_json(output / (role + ".json"), value)
        reports[role] = {"conditions": len(rows), "queries": len({r["query"] for r in rows}),
                         "usable_conditions": sum(r["has_supervision"] for r in rows),
                         "pointwise_ratings": sum(r["targets"]["ordinal"] is not None for r in rows),
                         "pairwise_preferences": sum(r["targets"]["preference"] is not None for r in rows),
                         "disputed_conditions_retained": sum(r["original_disagreement"] for r in rows),
                         "sha256": file_hash(output / (role + ".json"))}
    report = {"schema": TARGET_VERSION, "partitions": reports, "missing_conditions": missing,
              "complete": not missing, "real_service_votes_verified": 3 * sum(map(len, partitions.values())),
              "teacher_adjudications_verified": sum(r["teacher_reviewed"] for rows in partitions.values() for r in rows),
              "teacher_is_not_human_truth": True, "protocol_sha256": protocol["sha256"],
              "plan_sha256": plan["sha256"], "api_dispatches": 0}
    commit_json(output / "manifest.json", report)
    return report
