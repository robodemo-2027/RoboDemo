"""Conservative exact-evidence groups and a PROVISIONAL, nontraining split proposal."""

from collections import Counter
import hashlib

import numpy as np

from .schema import digest

GROUP_VERSION = "refreward-exact-group-audit-v1"
SMOKE_EPISODES = frozenset({0, 35, 97, 101, 202, 2401})


def array_identity(array):
    array = np.asarray(array)
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("trajectory arrays must be finite numeric data")
    canonical = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    return {"shape": list(canonical.shape), "dtype": canonical.dtype.str,
            "sha256": hashlib.sha256(canonical.tobytes()).hexdigest()}


def trajectory_identity(state, action, timestamps):
    state, action, timestamps = (np.asarray(v) for v in (state, action, timestamps))
    if (state.ndim != 2 or state.shape != action.shape or state.shape[1] != 14
            or timestamps.shape != (len(state),) or len(state) < 2
            or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0)):
        raise ValueError("invalid complete state/action/time trajectory")
    # Episode/global/task indices and the common initial robot pose are NOT group keys.
    identity = {"schema": "exact-state-action-relative-time-v1",
                "state": array_identity(state), "action": array_identity(action),
                "relative_time": array_identity(timestamps - timestamps[0])}
    return digest(identity), identity


def group_records(records):
    by_id = {r["episode_index"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate audit episode")
    parent = {i: i for i in by_id}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for kind in ("video_sha256", "trajectory_sha256", "initial_rgb_sha256"):
        seen = {}
        for index in sorted(by_id):
            value = by_id[index].get(kind)
            if not value:
                raise ValueError("missing exact group evidence")
            if value not in seen:
                seen[value] = index
                continue
            other = seen[value]
            a, b = find(index), find(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
            edges.append({"kind": kind, "sha256": value, "episodes": [other, index]})
    groups = {}
    for index in sorted(by_id):
        groups.setdefault(find(index), []).append(index)
    return [{"group_id": digest({"version": GROUP_VERSION, "members": members,
                                 "evidence": [{k: by_id[i][k] for k in (
                                     "video_sha256", "trajectory_sha256", "initial_rgb_sha256")} for i in members]}),
             "episodes": members, "grouping_verified": False}
            for members in sorted(groups.values())], edges


def proposed_split(groups, *, seed=20260921, quarantine=SMOKE_EPISODES):
    assignments, seen = [], set()
    for group in sorted(groups, key=lambda g: g["group_id"]):
        if seen.intersection(group["episodes"]):
            raise ValueError("group member occurs twice")
        seen.update(group["episodes"])
        u = int(digest({"seed": seed, "group": group["group_id"]})[:16], 16) / 2**64
        split = "quarantine" if set(group["episodes"]) & set(quarantine) else (
            "train" if u < 0.70 else "validation" if u < 0.85 else "test")
        assignments.extend({"episode_index": i, "provisional_group_id": group["group_id"],
                            "proposed_query_split": split, "proposed_candidate_bank_member": split == "train",
                            "grouping_verified": False, "scientific_eligibility": False}
                           for i in group["episodes"])
    return {"schema_version": "refreward-provisional-split-v1", "seed": seed,
            "status": "provisional_not_scientifically_verified", "assignments": assignments,
            "counts": dict(Counter(r["proposed_query_split"] for r in assignments)),
            "roles": {"train_queries": "proposed train bank, excluding self/group",
                      "validation_queries": "proposed train bank only",
                      "test_queries": "proposed train bank only", "quarantine": "no scientific use"},
            "task_id_retrieval": False, "existing_episode_records_modified": False}


def proposed_pair_eligible(query, candidate, *, scientific=True):
    if scientific and (not query["grouping_verified"] or not candidate["grouping_verified"]):
        return False
    return (query["proposed_query_split"] in {"train", "validation", "test"}
            and candidate["proposed_query_split"] == "train"
            and candidate["proposed_candidate_bank_member"]
            and query["episode_index"] != candidate["episode_index"]
            and query["provisional_group_id"] != candidate["provisional_group_id"])
