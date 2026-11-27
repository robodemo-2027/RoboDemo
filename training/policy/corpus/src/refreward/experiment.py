"""An explicit single-model amendment that does not rewrite accepted label plans."""

from .schema import digest

AMENDMENT_VERSION = "refreward-single-model-amendment-v1"
SINGLE_FREEZE_VERSION = "refreward-frozen-training-suite-v2"
SINGLE_EVALUATION_VERSION = "refreward-complete-evaluation-suite-v2"


def make_amendment(plan, retained_results):
    if plan.get("schema") != "refreward-recall-expansion-v1":
        raise ValueError("single-model amendment requires an expansion plan")
    if digest({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]:
        raise ValueError("annotation plan checksum mismatch")
    body = {
        "schema": AMENDMENT_VERSION, "plan_sha256": plan["sha256"],
        "protocol_sha256": plan["protocol_sha256"], "archive_index": plan["archive_index"],
        "reason": "explicit user request: train and release one primary model, no seed ensemble",
        "seeds": [0], "primary_seed": 0,
        "training_recipe": {**plan["training_recipe"], "seeds": [0]},
        "evaluation": {**plan["evaluation"], "report_all_seeds": False},
        "annotation_plan_changed": False, "prior_results": retained_results,
        "heldout_results_present_at_amendment": False,
        "legacy_results_preserved": True, "seed_selection_uses_test": False,
    }
    return {**body, "sha256": digest(body)}


def validate_amendment(plan, amendment):
    expected = make_amendment(plan, amendment.get("prior_results", []))
    if amendment != expected:
        raise ValueError("single-model amendment identity or scope mismatch")
    conditions = {c["id"]: c for c in plan["conditions"]}
    seen = set()
    for row in amendment["prior_results"]:
        c = conditions.get(row.get("condition_id"))
        checksum = row.get("sha256", "")
        if (c is None or c["role"] not in ("train", "validation")
                or row["condition_id"] in seen or len(checksum) != 64
                or any(ch not in "0123456789abcdef" for ch in checksum)):
            raise ValueError("invalid retained train/validation result in amendment")
        seen.add(row["condition_id"])
    return [0]


def frozen_seeds(suite, plan):
    if suite.get("schema") == "refreward-frozen-training-suite-v1":
        return [0, 1, 2]
    if suite.get("schema") != SINGLE_FREEZE_VERSION:
        raise ValueError("unknown training freeze schema")
    return validate_amendment(plan, suite["experiment_amendment"])
