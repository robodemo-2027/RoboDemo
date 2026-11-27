"""Reconstruct successor training groups from the bundled, existing labels."""
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def masked_target():
    return {"ordinal": None, "gates": [None, None], "factors": [None] * 6,
            "evidence": [0.0] * 32, "preference": None}


def load_groups(directory=ROOT / "resources/refreward/data"):
    directory = Path(directory)
    queries = json.loads((directory / "queries.json").read_text())
    metadata = json.loads((directory / "metadata.json").read_text())
    groups = {
        row["query"]: {
            "query": row["query"], "candidates": row["candidates"],
            "original_role": row["role"], "optimization_role": "train_all15093",
            "pointwise": {}, "pairs": [], "retained_condition_ids": [],
            "missing_condition_ids": [], "usable": False,
        } for row in queries
    }
    with gzip.open(directory / "annotations.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 15093 or len({r["condition_id"] for r in rows}) != 15093:
        raise ValueError("Expected all 15,093 distinct retained annotation conditions")
    if Counter(r["kind"] for r in rows) != {"pointwise": 12994, "pairwise": 2099}:
        raise ValueError("Retained condition kinds differ")
    missing = metadata["unavailable_conditions"]
    if len(missing) != 7:
        raise ValueError("The seven unavailable conditions must remain separate")
    # Public IDs preserve plan order. Pair order determines floating-point sums.
    for row in sorted(rows + missing, key=lambda r: r["condition_id"]):
        group = groups[row["query"]]
        absent = "targets" not in row
        if row["source_role"] != group["original_role"]:
            raise ValueError("Condition role differs from its original query role")
        if not set(row["candidates"]) <= set(group["candidates"]):
            raise ValueError("Condition contains a foreign candidate")
        target = masked_target() if absent else deepcopy(row["targets"])
        group["missing_condition_ids" if absent else "retained_condition_ids"].append(row["condition_id"])
        if row["kind"] == "pointwise":
            candidate, = row["candidates"]
            if candidate in group["pointwise"]:
                raise ValueError("Duplicate pointwise target")
            group["pointwise"][candidate] = target
        elif target["preference"] is not None:
            a, b = [group["candidates"].index(i) for i in row["candidates"]]
            group["pairs"].append((a, b, target["preference"]))
    for group in groups.values():
        if set(group["pointwise"]) != set(group["candidates"]):
            raise ValueError("Missing pointwise slots, including explicit unknown masks")
        group["usable"] = bool(group["pairs"]) or any(
            t["ordinal"] is not None or any(v is not None for v in t["gates"] + t["factors"])
            or any(v > 0 for v in t["evidence"]) for t in group["pointwise"].values())
    return groups


if __name__ == "__main__":
    groups = load_groups()
    print(json.dumps({"queries": len(groups),
                      "retained": sum(len(g["retained_condition_ids"]) for g in groups.values()),
                      "missing": sum(len(g["missing_condition_ids"]) for g in groups.values()),
                      "usable_queries": sum(g["usable"] for g in groups.values())}, indent=2))
