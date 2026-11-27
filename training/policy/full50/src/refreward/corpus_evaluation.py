"""Evaluation provenance checks that require features, not private media paths."""

import json
from pathlib import Path

from .corpus import CORPUS_VERSION, validate_protocol, verify_condition
from .corpus_training import load_partition
from .schema import digest, file_hash


def validate_training_supervision(report, root, protocol, archive_index):
    """Bind evaluation to the same train/validation bytes, even after a full export."""
    root = Path(root)
    contract = report["contract"]
    manifest = json.loads((root / "manifest.json").read_text())
    if (contract["archive_index"] != archive_index
            or contract["protocol_sha256"] != protocol["sha256"]
            or manifest["protocol_sha256"] != protocol["sha256"]
            or contract["test_read"] or contract["calibration_read"]):
        raise ValueError("training/evaluation scope mismatch")
    for role, key in (("train", "train_sha256"), ("validation", "validation_sha256")):
        actual = file_hash(root / (role + ".json"))
        if actual != contract[key] or actual != manifest["partitions"][role]["sha256"]:
            raise ValueError("evaluation train/validation differs from the trained supervision snapshot")


def read_feature_plan(path, archive, protocol):
    from .expansion import EXPANSION_VERSION, validate_expansion_plan

    plan = json.loads(Path(path).read_text())
    if (digest({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]
            or plan["schema"] not in (CORPUS_VERSION, EXPANSION_VERSION)
            or plan["protocol_sha256"] != protocol["sha256"]
            or plan["archive_index"] != archive.index_key or plan["repetitions"] != 3):
        raise ValueError("feature evaluation plan provenance mismatch")
    assignments = validate_protocol(protocol, archive.entries, archive.index_key)
    if plan["schema"] == EXPANSION_VERSION:
        validate_expansion_plan(plan, archive, protocol)
    seen = set()
    for condition in plan["conditions"]:
        verify_condition(condition, assignments)
        expected = digest({"protocol": protocol["sha256"],
                           **{k: v for k, v in condition.items() if k != "id"}})
        if condition["id"] != expected or condition["id"] in seen:
            raise ValueError("condition identity mismatch")
        seen.add(condition["id"])
        expected_kind = "pointwise" if len(condition["candidates"]) == 1 else "pairwise"
        if (condition["kind"] != expected_kind
                or condition["query"] not in plan["queries"][condition["role"]]):
            raise ValueError("condition query scope mismatch")
    # Feature archives retain the source identity; this is not a fresh RGB audit.
    return plan


def evaluation_partition(root, role, plan, protocol):
    if role not in ("test", "calibration"):
        raise ValueError("evaluation requires a held-out role")
    root = Path(root)
    path = root / (role + ".json")
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest["plan_sha256"] != plan["sha256"]
            or manifest["protocol_sha256"] != protocol["sha256"]
            or manifest["partitions"][role]["sha256"] != file_hash(path)):
        raise ValueError("held-out supervision manifest mismatch")
    rows = load_partition(path, role, protocol)
    conditions = {c["id"]: c for c in plan["conditions"] if c["role"] == role}
    if not rows:
        raise ValueError("no held-out labels; do not report empty-pool performance")
    for row in rows:
        condition = conditions.get(row["id"])
        if condition is None or any(row.get(k) != v for k, v in condition.items()):
            raise ValueError("held-out row differs from fixed plan")
    return rows, {
        "observed_conditions": len(rows), "planned_conditions": len(conditions),
        "missing_conditions": len(conditions) - len(rows),
        "observed_queries": len({r["query"] for r in rows}),
        "planned_queries": len(plan["queries"][role]),
        "source_manifest_sha256": file_hash(root / "manifest.json"),
    }
