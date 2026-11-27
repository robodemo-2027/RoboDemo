"""Frozen selected6000 reference metadata; no retrieval or policy-input changes."""

from collections import Counter
import hashlib
import json
from pathlib import Path


SCHEMA = "demottt-imitationgame-wo-task-subset-v1"
RETRIEVER_SHA256 = "c8e11deeba6a1f1dbec5e193514f67ef35bf2c31b0ff2cda32c6a73609beb6c4"
PROJECTION_SHA256 = "7704053811c3e3a2b553d72fa0adf5fec4dd8bca5ad56a87872c7ef2a089455c"
MAPPING_SHA256 = "c4cf5d6ce7c8dd0f36275fc3d2971a85c820d79949c42015ac035b57b4e1d255"
SOURCE_CONTRACT = {
    "kind": "robot_simulation",
    "selected_step": 6000,
    "retriever_sha256": RETRIEVER_SHA256,
    "projection_complete_sha256": PROJECTION_SHA256,
    "mapping_complete_sha256": MAPPING_SHA256,
    "query_contract": "initial_rgb_and_audited_robot_instruction_only",
    "policy_language": "unchanged_chat2_manifest",
    "selection": "frozen_same_task_original_train_robot_top1",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_bound(ref):
    path = Path(ref["path"])
    require(path.is_file() and not path.is_symlink(), f"Missing/non-regular bound metadata: {path}")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == ref["sha256"], f"Changed frozen metadata: {path}")
    return json.loads(raw)


def validate_wo_manifest(manifest):
    require(manifest["schema"] == SCHEMA, "This wo consumer requires a wo manifest; no human fallback")
    require(manifest.get("reference_source") == SOURCE_CONTRACT, "Frozen reference source changed")
    require("humans" not in manifest and "human_count" not in manifest, "Human reference pool in wo manifest")
    robots = manifest["robots"]
    by_uid = {row["uid"]: row for row in robots}
    require(len(by_uid) == len(robots), "Duplicate policy robot UID")
    mapping = manifest["frozen_reference_map"]
    require(set(mapping) == set(by_uid), "Missing/extra frozen reference mapping; no sample skipping")
    resolved = {}
    for uid, selection in mapping.items():
        require(selection["reference_uid"] in by_uid, "Reference outside this policy training split")
        query, ref = by_uid[uid], by_uid[selection["reference_uid"]]
        require(ref["uid"] != uid and query["task"] == ref["task"], "Self/cross-task reference")
        require(selection["query_id"] != selection["reference_id"]
                and selection["query_replay_group"] != selection["reference_replay_group"],
                "Self/replay-group reference")
        require(selection["query_initial_frame"] == 0 and selection["eligible_reference_count"] == 199,
                "Non-initial-only query or changed candidate pool")
        require(selection["selected_evidence_valid"] is True
                and selection["ig_original_split"] == selection["policy_role"] == "train",
                "Unqualified or evaluation reference")
        for row in (query, ref):
            require(row["repo"].startswith("imitator_sim_v1_zed2i/")
                    and "/imitator_sim_v1_zed2i/" in row["video"]
                    and "/imitator_human" not in row["video"], "Non-robot video")
        resolved[uid] = ref
    return resolved


def load_frozen_sources(spec, *, verify_model=False):
    """Read the completed mapping, not a new retriever invocation or projection."""
    complete = read_bound(spec["projection"])
    require(complete["status"] == "passed" and complete["fixture_kind"] == "benchmark"
            and complete["episodes"] == complete["references"] == 10000,
            "Incomplete/non-benchmark frozen projection")
    root = Path(spec["projection"]["path"]).parent
    documents = {}
    for name in ("inventory", "mapping", "pins"):
        member = complete[name]
        require(member["file"] == name + ".json", "Unexpected projection member")
        documents[name] = read_bound({"path": str(root / member["file"]), "sha256": member["sha256"]})
    inventory, mapping, pins = (documents[k] for k in ("inventory", "mapping", "pins"))
    require(canonical_hash(inventory) == mapping["inventory_sha256"] == pins["inventory_sha256"]
            and canonical_hash(mapping) == pins["mapping_sha256"], "Projection canonical binding mismatch")
    require(complete["policy_pool200"]["retriever_checkpoint_sha256"] == RETRIEVER_SHA256
            and complete["policy_pool200"]["mapping_complete_sha256"] == MAPPING_SHA256,
            "Projection uses another retriever/mapping")
    mapped = read_bound(spec["mapping"])
    require(mapped["status"] == "mapping_completed" and mapped["queries"] == 10000
            and mapped["ranked_pairs"] == 1990000
            and mapped["binding"]["checkpoint_sha256"] == RETRIEVER_SHA256,
            "Frozen mapping is incomplete or uses another model")
    pair_member = mapped["selected_pairs"]
    require(pair_member["file"] == "selected-pairs.json", "Unexpected selected-pairs member")
    pairs = read_bound({
        "path": str(Path(spec["mapping"]["path"]).parent / pair_member["file"]),
        "sha256": pair_member["sha256"],
    })
    require(mapping["query_contract"] == SOURCE_CONTRACT["query_contract"], "Retrieval used non-initial inputs")
    rows = inventory["robots"]
    require(len(rows) == 10000 and [r["id"] for r in rows] == list(range(10000))
            and len({r["uid"] for r in rows}) == 10000, "Incomplete robot inventory")
    banks = {}
    for row in rows:
        role = inventory["role_assignments"][str(row["id"])]
        require(row["source_kind"] == "robot_simulation" and row["archive_role"] == "benchmark_training"
                and role["ig_original_split"] == role["policy_role"] == "train"
                and role["retriever_role"] == row["retriever_role"], "Changed original/policy roles")
        banks.setdefault(row["task"], []).append(row["id"])
    require(len(banks) == 50 and all(len(v) == 200 for v in banks.values()), "Incomplete task banks")
    require(all(Counter(rows[i]["level"] for i in ids) == {0: 50, 1: 50, 2: 50, 3: 50}
                for ids in banks.values()), "Incomplete four-level banks")
    selections = {r["query_id"]: r for r in mapping["records"]}
    compact = {r["query"]: r for r in pairs}
    require(len(mapping["records"]) == len(pairs) == 10000
            and set(selections) == set(compact) == set(range(10000)), "Missing/duplicate mapping queries")
    for qid, row in selections.items():
        query = rows[qid]
        eligible = [i for i in banks[query["task"]] if i != qid and rows[i]["uid"] != query["uid"]
                    and rows[i]["replay_group"] != query["replay_group"]]
        require(len(eligible) == row["eligible_reference_count"] == 199
                and canonical_hash(eligible) == row["eligible_reference_ids_sha256"]
                and row["reference_id"] in eligible, "Illegal reference candidate")
        require(row["query_initial_frame"] == 0 and row["selected_evidence_valid"] is True
                and row["query_initial_rgb_sha256"] == query["language_audit"]["initial_rgb_sha256"]
                and row["query_language_sha256"] == query["language_audit"]["instruction_sha256"],
                "Retrieval query/evidence binding changed")
        require(compact[qid]["selected"] == row["reference_id"]
                and compact[qid]["bank_count"] == 199, "Projection differs from frozen Top-1 pairs")
    registration = read_bound(spec["registration"])
    selection = read_bound(spec["selection"])
    require(registration["selected_step"] == 6000
            and registration["model"] == spec["model"]
            and registration["selection"]["sha256"] == spec["selection"]["sha256"],
            "Default retriever registration changed")
    require(bool(selection), "Empty selected retriever registration")
    if verify_model:
        require(file_hash(spec["model"]["path"]) == RETRIEVER_SHA256, "Selected6000 model payload changed")
    return inventory, mapping


def verify_reference_assets(spec, manifest):
    """Bounded metadata checks and path availability, without decoding or model loading."""
    load_frozen_sources(spec, verify_model=True)
    validate_wo_manifest(manifest)
    seen = set()
    for row in manifest["robots"]:
        for key in ("video", "data"):
            path = Path(row[key])
            if path not in seen:
                require(path.is_file(), f"Missing robot {key}: {path}")
                seen.add(path)
    return {"robot_files_present": len(seen), "retriever_payload_sha256": RETRIEVER_SHA256}
