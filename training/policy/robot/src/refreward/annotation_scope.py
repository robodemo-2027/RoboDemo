"""Bounded dispatch scopes and a fail-closed gate for new held-out annotation."""

import json
from pathlib import Path

from .corpus import ROLES
from .expansion import EXPANSION_VERSION
from .experiment import frozen_seeds, validate_amendment
from .schema import digest, file_hash


def select_conditions(plan, roles, *, offset=0, limit=None):
    if (not roles or len(set(roles)) != len(roles) or any(r not in ROLES for r in roles)
            or type(offset) is not int or offset < 0
            or (limit is not None and (type(limit) is not int or limit < 1))):
        raise ValueError("invalid bounded annotation scope")
    selected = set()
    for role in roles:
        ids = plan["queries"][role][offset:None if limit is None else offset + limit]
        if not ids:
            raise ValueError(f"empty {role} query slice")
        selected.update(ids)
    conditions = [c for c in plan["conditions"] if c["query"] in selected]
    return selected, conditions


def verify_heldout_freeze(plan, roles, suite_path):
    if plan["schema"] != EXPANSION_VERSION or not set(roles).intersection(("calibration", "test")):
        return None
    if suite_path is None:
        raise ValueError("expansion held-out annotation requires the predeclared frozen model suite")
    path = Path(suite_path)
    suite = json.loads(path.read_text())
    seeds = frozen_seeds(suite, plan)
    if (suite.get("plan_sha256") != plan["sha256"]
            or suite["shared_contract"]["protocol_sha256"] != plan["protocol_sha256"]
            or suite["shared_contract"]["archive_index"] != plan["archive_index"]
            or suite["primary_seed"] != 0 or suite["seed_selection_uses_test"] is not False
            or suite["shared_contract"]["test_read"] is not False
            or suite["shared_contract"]["calibration_read"] is not False
            or sorted(m["seed"] for m in suite["models"]) != seeds):
        raise ValueError("held-out training freeze identity mismatch")
    for row in suite["models"]:
        root = Path(row["training"])
        report = root / "training-report.json"
        if (file_hash(root / "best.safetensors") != row["checkpoint_sha256"]
                or file_hash(report) != row["training_report_sha256"]):
            raise ValueError("held-out freeze checkpoint/report changed")
        if len(seeds) == 1:
            saved = json.loads(report.read_text())
            sidecar = json.loads((root / "experiment-amendment.json").read_text())
            if (sidecar != suite["experiment_amendment"]
                    or saved["contract"] != {**suite["shared_contract"], "seed": row["seed"]}
                    or saved["checkpoint_sha256"] != row["checkpoint_sha256"]):
                raise ValueError("single-model training freeze binding mismatch")
    return {"path": str(path), "sha256": file_hash(path), "plan_sha256": plan["sha256"]}


def verify_recall_audit(plan, path):
    if plan["schema"] != EXPANSION_VERSION:
        return None
    path = Path(path)
    audit = json.loads(path.read_text())
    expected = [{"query": s["query"], "role": s["role"],
                 "text_pool_sha256": digest(s["text_pool"]),
                 "joint_pool_sha256": digest(s["joint_pool"]),
                 "candidate_count": len(s["joint_pool"])} for s in plan["selections"]]
    if (audit["schema"] != "refreward-expansion-recall-parity-v1"
            or audit["plan_sha256"] != plan["sha256"]
            or audit["protocol_sha256"] != plan["protocol_sha256"]
            or audit["archive_index"] != plan["archive_index"]
            or audit["all_pools_equal"] is not True
            or audit["queries_checked"] != len(expected) or audit["checks"] != expected
            or audit["labels_read"] is not False or audit["weights_updated"] is not False
            or audit["reward_scores_used_to_choose_candidates"] is not False
            or audit["retriever_source_sha256"] != file_hash(Path(__file__).with_name("research_bank.py"))
            or audit["planner_source_sha256"] != file_hash(Path(__file__).with_name("expansion.py"))):
        raise ValueError("expansion requires full deployed recall parity for current source")
    return {"path": str(path), "sha256": file_hash(path), "queries_checked": len(expected)}


def verify_expansion_training(plan, supervision, *, seed, epochs, budget, amendment=None):
    if plan["schema"] != EXPANSION_VERSION:
        return
    recipe = plan["training_recipe"]
    seeds = validate_amendment(plan, amendment) if amendment is not None else recipe["seeds"]
    if seed not in seeds or epochs != recipe["epochs"] or budget != recipe["budget"]:
        raise ValueError("new expansion training must use its predeclared recipe")
    root = Path(supervision)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["plan_sha256"] != plan["sha256"]:
        raise ValueError("new expansion supervision belongs to another plan")
    for role in ("train", "validation"):
        path = root / (role + ".json")
        value = json.loads(path.read_text())
        if (file_hash(path) != manifest["partitions"][role]["sha256"]
                or not isinstance(value.get("rows"), list)):
            raise ValueError("complete fixed expansion train/validation conditions required")
        expected = {c["id"] for c in plan["conditions"] if c["role"] == role}
        observed = [row["id"] for row in value["rows"]]
        if (file_hash(path) != manifest["partitions"][role]["sha256"]
                or value["plan_sha256"] != plan["sha256"]
                or value["protocol_sha256"] != plan["protocol_sha256"]
                or len(observed) != len(expected) or set(observed) != expected):
            raise ValueError("complete fixed expansion train/validation conditions required")
