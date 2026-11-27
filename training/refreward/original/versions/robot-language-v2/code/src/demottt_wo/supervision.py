"""Full-corpus audit and query-grouped targets, with unknowns explicitly masked."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import torch

from demottt_wo import annotate
from demottt_wo.common import ROOT, read_json, sha, verify_host, write_json
from demottt_wo.features import load_evidence, raw_initial
from refreward.schema import EvidencePacket, PairwiseLabel, PointwiseLabel
from refreward.training import Targets


def label_path(condition):
    cid = condition["condition_id"]
    return ROOT / "artifacts/labels" / cid[:2] / f"{cid}.json"


def has_supervision(target):
    return (target["ordinal"] is not None or target["preference"] is not None
            or any(x is not None for x in target["gates"] + target["factors"])
            or any(x > 0 for x in target["evidence"]))


def audit_condition(condition, expected_hash, plan_hash):
    path = label_path(condition)
    if sha(path) != expected_hash:
        raise ValueError("Supervision checksum mismatch")
    result = read_json(path)
    if result["condition"] != condition or result["plan_sha256"] != plan_hash:
        raise ValueError("Supervision scope mismatch")
    if len(result["votes"]) != 3 or len(result["reviews"]) not in (0, 1):
        raise ValueError("Three ordinary judgments and at most one review are required")
    query = raw_initial(load_evidence(condition["query"]))
    candidates = [load_evidence(i) for i in condition["candidates"]]
    schema = PointwiseLabel if len(candidates) == 1 else PairwiseLabel
    labels, packets, ids = [], [], []
    for index, vote in enumerate(result["votes"] + result["reviews"]):
        accepted_path = (ROOT / vote["path"]).resolve()
        if not accepted_path.is_relative_to(ROOT / "artifacts/teacher"):
            raise ValueError("Teacher receipt path escape")
        if sha(accepted_path) != vote["sha256"]:
            raise ValueError("Teacher receipt checksum mismatch")
        receipt = read_json(accepted_path)
        response_path = accepted_path.parent / "response.json.gz"
        if sha(response_path) != receipt["response_sha256"]:
            raise ValueError("Raw teacher response changed")
        with gzip.open(response_path, "rt") as f:
            raw = json.load(f)
        if annotate.safety_error(raw) or annotate.has_refusal(raw):
            raise ValueError("A provider refusal must never enter supervision")
        if (raw.get("status") != "completed" or raw.get("model") != "gpt-6-astra"
                or raw.get("id") != vote["response_id"] or receipt["response_id"] != vote["response_id"]):
            raise ValueError("Teacher envelope/receipt identity mismatch")
        label = schema.model_validate_json(annotate.output_text(raw))
        if label.model_dump(mode="json") != receipt["label"]:
            raise ValueError("Exported teacher label differs from the raw response")
        swapped = result["presentations_swapped"][index] if index < 3 else False
        packet = EvidencePacket(query=query, candidates=candidates[::-1] if swapped else candidates)
        packet.validate_label(label)
        labels.append(label)
        packets.append(packet)
        ids.append(vote["response_id"])
    aggregate = (annotate.aggregate_pointwise(labels[:3]) if len(candidates) == 1 else
                 annotate.aggregate_pairwise(labels[:3], result["presentations_swapped"], packets[:3]))
    if aggregate != result["aggregate_before_review"] or bool(result["reviews"]) != aggregate["adjudication_required"]:
        raise ValueError("Adjudication accounting mismatch")
    review = labels[3] if len(labels) == 4 else None
    if len(candidates) == 1:
        expected = annotate.targets(EvidencePacket(query=query, candidates=candidates), labels[:3], aggregate, review)
    else:
        expected = {
            "ordinal": None, "gates": [None, None], "factors": [None] * 6, "evidence": [0.] * 32,
            "preference": annotate.normalize_preference(review.preference, False) if review else aggregate["preference"],
        }
    if result["targets"] != expected:
        raise ValueError("Recomputed aggregate targets differ")
    return ids, has_supervision(expected)


def require_audit():
    path = ROOT / "artifacts/supervision-audit.json"
    value = read_json(path)
    if (not value["all_conditions_audited"] or value["failed_conditions"] != 0
            or value["plan_sha256"] != sha(ROOT / "artifacts/annotation-plan.json")
            or value["completion_sha256"] != sha(ROOT / "artifacts/annotation-completion.json")):
        raise ValueError("The full independent supervision audit has not passed")
    return value


def load_groups(role):
    if role not in {"train", "validation", "calibration", "test"}:
        raise ValueError("Unknown held-out role")
    require_audit()
    plan = read_json(ROOT / "artifacts/annotation-plan.json")
    receipt = read_json(ROOT / "artifacts/annotation-completion.json")
    result = {}
    for q in plan["queries"]:
        if q["role"] == role:
            result[q["query"]] = {"query": q["query"], "candidates": q["candidates"], "pointwise": {}, "pairs": []}
    for condition in plan["conditions"]:
        if condition["role"] != role:
            continue
        if sha(label_path(condition)) != receipt["labels"][condition["condition_id"]]:
            raise ValueError("Audited label changed before training/evaluation")
        target = read_json(label_path(condition))["targets"]
        group = result[condition["query"]]
        if condition["kind"] == "pointwise":
            group["pointwise"][condition["candidates"][0]] = target
        elif target["preference"] is not None:
            a, b = [group["candidates"].index(i) for i in condition["candidates"]]
            group["pairs"].append((a, b, target["preference"]))
    for group in result.values():
        if set(group["pointwise"]) != set(group["candidates"]):
            raise ValueError("Incomplete query supervision")
        group["usable"] = (any(has_supervision(v) for v in group["pointwise"].values()) or bool(group["pairs"]))
    return result


def pointwise_targets(group, device):
    rows = [group["pointwise"][i] for i in group["candidates"]]
    number = lambda value: float("nan") if value is None else float(value)
    vector = lambda key: torch.tensor([[number(v) for v in r[key]] for r in rows], device=device)
    return Targets(torch.tensor([number(r["ordinal"]) for r in rows], device=device),
                   vector("gates"), vector("factors"), vector("evidence"), None)


def main():
    verify_host()
    plan_path = ROOT / "artifacts/annotation-plan.json"
    plan, completion = read_json(plan_path), read_json(ROOT / "artifacts/annotation-completion.json")
    if (completion["plan_sha256"] != sha(plan_path) or not completion["all_passed"]
            or completion["failed"] or completion["complete"] != plan["condition_count"]
            or set(completion["labels"]) != {c["condition_id"] for c in plan["conditions"]}):
        raise ValueError("Full annotation accounting must pass first")
    ids, usable, complete = set(), 0, 0
    plan_hash = sha(plan_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = (pool.submit(audit_condition, c, completion["labels"][c["condition_id"]], plan_hash)
                for c in plan["conditions"])
        # Bound submission to avoid hundreds of thousands of retained futures.
        while True:
            batch = []
            for _ in range(64):
                job = next(jobs, None)
                if job is None:
                    break
                batch.append(job)
            if not batch:
                break
            for job in batch:
                found, known = job.result()
                if len(set(found)) != len(found) or ids.intersection(found):
                    raise ValueError("Service responses were reused as independent judgments")
                ids.update(found)
                usable += int(known)
                complete += 1
            if complete % 1024 == 0:
                print({"audited_conditions": complete, "total": plan["condition_count"]}, flush=True)
    value = {
        "schema": "demottt-wo-full-supervision-audit-v1", "all_conditions_audited": True,
        "failed_conditions": 0, "audited_conditions": complete,
        "usable_supervision_conditions": usable, "unknown_only_conditions": complete - usable,
        "unknown_is_successful_rating": False, "distinct_response_ids": len(ids),
        "plan_sha256": plan_hash, "completion_sha256": sha(ROOT / "artifacts/annotation-completion.json"),
        "human_media_used": False, "human_labels_used": False,
    }
    write_json(ROOT / "artifacts/supervision-audit.json", value, immutable=True)
    print(value, flush=True)


if __name__ == "__main__":
    main()
