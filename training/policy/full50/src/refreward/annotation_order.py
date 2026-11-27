"""Predeclare label-first collection without pretending an untrained model is frozen."""

from collections import Counter
import json
from pathlib import Path

from .experiment import validate_amendment
from .schema import digest, file_hash

ORDER_VERSION = "refreward-annotation-first-order-v1"
EXPECTED_COUNTS = {"train": 2520, "validation": 630, "calibration": 3710, "test": 3710}


def implementation_hashes(root):
    root = Path(root)
    paths = [*sorted((root / "src/refreward").glob("*.py")),
             *sorted((root / "scripts").glob("*.py")),
             *sorted((root / "configs").glob("*.json")),
             *sorted((root / "configs").glob("*.yaml"))]
    return {str(path.relative_to(root)): file_hash(path) for path in paths}


def make_order(plan, amendment, sources, created_utc):
    validate_amendment(plan, amendment)
    if (dict(Counter(c["role"] for c in plan["conditions"])) != EXPECTED_COUNTS
            or len({c["id"] for c in plan["conditions"]}) != 10570
            or plan["ordinary_request_count"] != 31710):
        raise ValueError("annotation-first order requires the fixed 10570-condition plan")
    if not sources or not created_utc:
        raise ValueError("predeclared source hashes and creation time required")
    body = {
        "schema": ORDER_VERSION, "plan_sha256": plan["sha256"],
        "protocol_sha256": plan["protocol_sha256"], "archive_index": plan["archive_index"],
        "single_model_amendment": amendment, "created_utc": created_utc,
        "reason": "user requires all 10570 annotations before training; server currently in use",
        "target_conditions": 10570, "ordinary_judgments": 31710,
        "training_recipe": amendment["training_recipe"], "training_seeds": [0],
        "stage_order": ["all_annotations", "full_audit", "explicit_gpu_release", "train_seed0"],
        "automatic_training": False, "gpu_release_required": True,
        "weights_frozen": False, "recipe_frozen_before_heldout_collection": True,
        "heldout_results_present_at_creation": False,
        "test_used_for_training_or_selection": False,
        "calibration_used_for_training_or_selection": False,
        "training_reads_only": ["train", "validation"],
        "checkpoint_selection": "minimum validation masked loss",
        "annotation_plan_changed": False, "source_config_sha256": sources,
    }
    return {**body, "sha256": digest(body)}


def verify_order(plan, path, root):
    path, root = Path(path), Path(root).resolve()
    order = json.loads(path.read_text())
    expected = make_order(plan, order["single_model_amendment"],
                          order["source_config_sha256"], order["created_utc"])
    if order != expected:
        raise ValueError("annotation-first order identity or scope changed")
    for name, expected_hash in order["source_config_sha256"].items():
        source = (root / name).resolve()
        if not source.is_relative_to(root) or file_hash(source) != expected_hash:
            raise ValueError("predeclared annotation-first implementation changed")
    return order


def collection_gate(plan, roles, path, root):
    order = verify_order(plan, path, root)
    if not roles or not set(roles) <= set(EXPECTED_COUNTS):
        raise ValueError("invalid label collection roles")
    return {"schema": ORDER_VERSION, "path": str(path), "sha256": file_hash(path),
            "plan_sha256": plan["sha256"], "weights_frozen": False,
            "recipe_frozen": True, "training_authorized": False,
            "order_sha256": order["sha256"]}


def verify_annotation_completion(plan, order, receipt_path, root):
    """Verify coverage and exported bytes, not held-out target values or metrics."""
    receipt = json.loads(Path(receipt_path).read_text())
    if (receipt.get("completed") is not True or receipt.get("completed_conditions") != 10570
            or receipt.get("verified_ordinary_judgments") != 31710
            or receipt.get("plan_sha256") != plan["sha256"]
            or receipt.get("annotation_order_sha256") != order["sha256"]
            or receipt.get("training_started") is not False):
        raise ValueError("all 10570 annotations must pass their label-first audit before training")
    supervision = Path(receipt["supervision"]).resolve()
    if not supervision.is_relative_to(Path(root).resolve()):
        raise ValueError("annotation supervision escapes the project")
    manifest_path = supervision / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (file_hash(manifest_path) != receipt["supervision_manifest_sha256"]
            or manifest["plan_sha256"] != plan["sha256"]
            or manifest["protocol_sha256"] != plan["protocol_sha256"]
            or manifest["complete"] is not True or manifest["missing_conditions"]
            or manifest["real_service_votes_verified"] != 31710
            or manifest["api_dispatches"] != 0):
        raise ValueError("complete zero-gap annotation audit is required before training")
    for role, count in EXPECTED_COUNTS.items():
        partition = manifest["partitions"][role]
        if (partition["conditions"] != count
                or file_hash(supervision / (role + ".json")) != partition["sha256"]):
            raise ValueError("audited annotation partition changed or is incomplete")
    return receipt, manifest


def training_gate(plan, order_path, root, receipt_path, gpu_released, supervision):
    order = verify_order(plan, order_path, root)
    if receipt_path is None:
        raise ValueError("all 10570 labels and a full audited completion receipt are required")
    receipt, full = verify_annotation_completion(plan, order, receipt_path, root)
    exit_path = Path(receipt_path).parent / "exit.json"
    if not exit_path.exists() or json.loads(exit_path.read_text()).get("returncode") != 0:
        raise ValueError("annotation-only controller must finish its audit successfully")
    if not gpu_released:
        raise ValueError("GPU training remains on hold until the user confirms availability")
    train = json.loads((Path(supervision) / "manifest.json").read_text())
    if train["plan_sha256"] != plan["sha256"]:
        raise ValueError("training supervision belongs to another plan")
    for role in ("train", "validation"):
        if (train["partitions"][role]["sha256"] != full["partitions"][role]["sha256"]
                or file_hash(Path(supervision) / (role + ".json"))
                != full["partitions"][role]["sha256"]):
            raise ValueError("training targets differ from the full annotation audit")
    return {"order_sha256": order["sha256"], "receipt_sha256": file_hash(receipt_path),
            "full_supervision_manifest_sha256": receipt["supervision_manifest_sha256"],
            "all_annotations_audited_before_training": True,
            "heldout_target_values_read_by_gate": False, "explicit_gpu_release": True}
