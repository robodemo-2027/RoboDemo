"""Lossless, typed annotation tables; canonical JSONL and split hashes stay authoritative."""

import json
from pathlib import Path

from .frozen_bank import commit_json
from .release_integrity import contained_file
from .schema import digest, file_hash


ROLES = ("train", "validation", "calibration", "test")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def annotation_row(record, supervision, line_number):
    condition = record["condition"]
    if (record["source_result_sha256"] != supervision["result_sha256"]
            or condition["id"] != supervision["id"]
            or condition["role"] not in ROLES
            or any(supervision.get(key) != value for key, value in condition.items())
            or len(record["votes"]) != 3
            or [v["source_accepted_sha256"] for v in record["votes"]] != supervision["annotation_hashes"]):
        raise ValueError("canonical annotation and supervision provenance disagree")
    targets = supervision["targets"]
    if len(targets["gates"]) != 2 or any(x not in (None, 0., 1.) for x in targets["gates"]):
        raise ValueError("binary-or-unknown gates required")
    if any(v["label"]["model"] != "gpt-6-astra" for v in record["votes"]):
        raise ValueError("teacher service-reported identity differs from retained corpus")
    return {
        "condition_id": condition["id"], "split": condition["role"], "kind": condition["kind"],
        "query_episode": condition["query"], "candidate_episodes": condition["candidates"],
        "rating": targets["ordinal"],
        "compatible": None if targets["gates"][0] is None else bool(targets["gates"][0]),
        "sufficient_evidence": None if targets["gates"][1] is None else bool(targets["gates"][1]),
        "pairwise_preference": targets["preference"], "factor_targets": targets["factors"],
        "process_support_distribution": targets["evidence"],
        "all_targets_masked": (targets["ordinal"] is None and targets["preference"] is None
                               and all(x is None for x in targets["gates"])
                               and all(x is None for x in targets["factors"])
                               and not any(targets["evidence"])),
        "canonical_jsonl_line_1based": line_number,
        "source_result_sha256": record["source_result_sha256"],
        "ordinary_vote_count": 3, "adjudication_count": int(record["teacher_review"] is not None),
        "service_reported_teacher_model": "gpt-6-astra",
        "annotation_record_json": canonical(record), "target_record_json": canonical(targets),
    }


def arrow_schema():
    import pyarrow as pa
    return pa.schema([
        pa.field("condition_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("query_episode", pa.int64(), nullable=False),
        pa.field("candidate_episodes", pa.list_(pa.field("element", pa.int64())), nullable=False),
        pa.field("rating", pa.int8()), pa.field("compatible", pa.bool_()),
        pa.field("sufficient_evidence", pa.bool_()), pa.field("pairwise_preference", pa.float64()),
        pa.field("factor_targets", pa.list_(pa.field("element", pa.float64())), nullable=False),
        pa.field("process_support_distribution", pa.list_(pa.field("element", pa.float64())), nullable=False),
        pa.field("all_targets_masked", pa.bool_(), nullable=False),
        pa.field("canonical_jsonl_line_1based", pa.int64(), nullable=False),
        pa.field("source_result_sha256", pa.string(), nullable=False),
        pa.field("ordinary_vote_count", pa.int8(), nullable=False),
        pa.field("adjudication_count", pa.int8(), nullable=False),
        pa.field("service_reported_teacher_model", pa.string(), nullable=False),
        pa.field("annotation_record_json", pa.string(), nullable=False),
        pa.field("target_record_json", pa.string(), nullable=False),
    ], metadata={b"scope": b"retained conditions, not robot rollouts",
                 b"teacher_identity": b"service-reported, not independent backend attestation"})


def write_table(rows, path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = Path(path)
    if path.exists() or not rows:
        raise ValueError("nonempty partition and new output required")
    table = pa.Table.from_pylist(rows, schema=arrow_schema())
    with path.open("xb") as stream:
        pq.write_table(table, stream, compression="zstd", row_group_size=128,
                       write_page_index=True, version="2.6")
    read = pq.read_table(path)
    if not read.schema.equals(arrow_schema(), check_metadata=True) or read.to_pylist() != rows:
        raise ValueError("Parquet roundtrip changed canonical values or unknown masks")
    return {"file": path.name, "rows": len(rows), "bytes": path.stat().st_size,
            "sha256": file_hash(path), "row_groups": pq.ParquetFile(path).metadata.num_row_groups}


def export_tables(dataset, output):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.is_relative_to(dataset) or dataset.is_relative_to(output):
        raise ValueError("table export must not modify the immutable dataset")
    upload_path = contained_file(dataset, "upload-manifest.json")
    upload = json.loads(upload_path.read_text())
    if digest({k: v for k, v in upload.items() if k != "sha256"}) != upload["sha256"]:
        raise ValueError("source dataset manifest checksum mismatch")
    files = {row["path"]: row for row in upload["files"]}
    required = ["data/annotations.jsonl", "data/retained-coverage.json", "supervision/manifest.json",
                *["supervision/" + role + ".json" for role in ROLES]]
    for name in required:
        if name not in files or file_hash(contained_file(dataset, name)) != files[name]["sha256"]:
            raise ValueError("table input differs from immutable release manifest")
    coverage = json.loads((dataset / "data/retained-coverage.json").read_text())
    manifest = json.loads((dataset / "supervision/manifest.json").read_text())
    supervision = {}
    partitions = {role: [] for role in ROLES}
    for role in ROLES:
        path = dataset / "supervision" / (role + ".json")
        if file_hash(path) != manifest["partitions"][role]["sha256"]:
            raise ValueError("source supervision partition checksum mismatch")
        partition = json.loads(path.read_text())
        if partition["role"] != role:
            raise ValueError("source split role mismatch")
        for row in partition["rows"]:
            if row["id"] in supervision or row["role"] != role:
                raise ValueError("duplicate condition or cross-split contamination")
            supervision[row["id"]] = row
    seen, vote_hashes = set(), set()
    with (dataset / "data/annotations.jsonl").open() as stream:
        for number, line in enumerate(stream, 1):
            record = json.loads(line)
            key = record["condition"]["id"]
            if key in seen or key not in supervision:
                raise ValueError("duplicate or unpartitioned canonical annotation")
            seen.add(key)
            hashes = [vote["source_accepted_sha256"] for vote in record["votes"]]
            if len(set(hashes)) != 3 or vote_hashes.intersection(hashes):
                raise ValueError("ordinary votes must remain distinct across conditions")
            vote_hashes.update(hashes)
            row = annotation_row(record, supervision[key], number)
            partitions[row["split"]].append(row)
    if (seen != set(supervision) or len(seen) != coverage["retained_completed_conditions"]
            or coverage["excluded_condition"]["id"] in seen
            or len(vote_hashes) != coverage["ordinary_votes"]
            or {role: len(rows) for role, rows in partitions.items()} != coverage["partitions"]):
        raise ValueError("retained-scope partition coverage mismatch")
    output.mkdir(parents=True, exist_ok=False)
    tables = {role: write_table(rows, output / (role + ".parquet")) for role, rows in partitions.items()}
    source_refs = {name: files[name]["sha256"] for name in required}
    body = {
        "schema": "refreward-portable-retained-parquet-tables-v1",
        "source_upload_manifest_sha256": file_hash(upload_path), "source_inputs": source_refs,
        "partitions": tables, "total_conditions": len(seen), "ordinary_votes": len(vote_hashes),
        "teacher_reviews": sum(r["adjudication_count"] for rows in partitions.values() for r in rows),
        "all_masked_conditions": sum(r["all_targets_masked"] for rows in partitions.values() for r in rows),
        "exclusions_are_not_rows": True, "original_scope": coverage["original_planned_conditions"],
        "excluded_condition_count": coverage["excluded_condition_count"],
        "fresh_confirmation_included": False, "raw_api_wire_cache_included": False,
        "source_labels_or_splits_modified": False, "lossless_roundtrip_verified": True,
        "robot_success_measured": False, "all_files_remote_during_build": True,
    }
    commit_json(output / "table-manifest.json", {**body, "sha256": digest(body)})
    return body
