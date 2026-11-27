"""Versioned, query-conditioned corpus planning over an immutable frozen archive."""

from collections import Counter, OrderedDict, defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .cache import AtomicStore
from .frozen_bank import commit_json, load_raw
from .frozen_provenance import FrozenBankProvenance
from .schema import CandidateEvidence, EvidencePacket, InitialEvidence, digest, file_hash

PROTOCOL_VERSION = "refreward-observed-groups-v1"
CORPUS_VERSION = "refreward-corpus-v1"
QUARANTINE = frozenset({0, 35, 97, 101, 202, 2401})
ROLES = ("train", "validation", "calibration", "test")


class FrozenArchive:
    """Read-only archive adapter; partitions are separate from frozen cache identities."""

    def __init__(self, root, *, feature_cache_size=128):
        self.root = Path(root)
        self.provenance = FrozenBankProvenance.model_validate_json(
            (self.root / "provenance.json").read_text())
        index = json.loads((self.root / "index.json").read_text())
        self.index_key = index["key"]
        if digest(index["metadata"]) != self.index_key:
            raise ValueError("recall index metadata hash mismatch")
        tensors, _ = AtomicStore(self.root / "recall").get(
            self.index_key, dependencies=index["metadata"])
        self.g = torch.nn.functional.normalize(tensors["g"].float(), dim=-1)
        self.z = torch.nn.functional.normalize(tensors["z"].float(), dim=-1)
        self.entries = {}
        self.rows = {}
        for row_number, row in enumerate(index["metadata"]["rows"]):
            i = row["episode_index"]
            path = self.root / "entries" / f"{i:06d}.json"
            if file_hash(path) != row["entry_file_sha256"] or i in self.entries:
                raise ValueError("entry inventory/checksum mismatch")
            wrapped = json.loads(path.read_text())
            entry = wrapped["entry"]
            evidence = CandidateEvidence.model_validate(entry["evidence"])
            if (digest(entry) != wrapped["entry_sha256"] or entry["episode_index"] != i
                    or digest(evidence) != row["evidence_sha256"]
                    or entry["raw_key"] != row["raw_key"]
                    or entry["provenance_sha256"] != digest(self.provenance)):
                raise ValueError("archive evidence/provenance mismatch")
            self.entries[i] = entry
            self.rows[i] = row_number
        if self.g.shape != (len(self.entries), 2048) or self.z.shape != self.g.shape:
            raise ValueError("archive index shape mismatch")
        self._features = OrderedDict()
        self.feature_cache_size = feature_cache_size

    def evidence(self, i):
        return CandidateEvidence.model_validate(self.entries[i]["evidence"])

    def packet(self, query, candidates):
        q = self.evidence(query)
        return EvidencePacket(
            query=InitialEvidence(**{k: getattr(q, k) for k in InitialEvidence.model_fields}),
            candidates=[self.evidence(i) for i in candidates])

    def features(self, i):
        if i not in self._features:
            entry = self.entries[i]
            self._features[i] = load_raw(
                self.root / "raw", entry["raw_key"], self.provenance, entry["evidence_sha256"])
        self._features.move_to_end(i)
        while len(self._features) > self.feature_cache_size:
            self._features.popitem(last=False)
        return self._features[i]


def observed_components(ids, exact_groups, edges):
    ids = sorted(ids)
    parent = {i: i for i in ids}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        if a not in parent or b not in parent:
            raise ValueError("unknown grouping member")
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    seen = set()
    for members in exact_groups:
        if not members or seen.intersection(members):
            raise ValueError("empty/overlapping exact group")
        seen.update(members)
        for i in members:
            union(members[0], i)
    if seen != set(ids):
        raise ValueError("exact groups must cover the archive")
    for edge in edges:
        union(*edge["episodes"])
    groups = defaultdict(list)
    for i in ids:
        groups[find(i)].append(i)
    return list(groups.values())


def partition_components(groups, *, seed, source_hash):
    assignments = {}
    for members in groups:
        members = sorted(members)
        group = digest({"schema": PROTOCOL_VERSION, "source": source_hash, "members": members})
        u = int(digest({"seed": seed, "group": group})[:16], 16) / 2**64
        role = ("quarantine" if QUARANTINE.intersection(members) else
                "train" if u < .65 else "validation" if u < .80 else
                "calibration" if u < .90 else "test")
        for i in members:
            if str(i) in assignments:
                raise ValueError("overlapping observed components")
            assignments[str(i)] = {"group": group, "role": role}
    return assignments


def validate_protocol(protocol, archive_ids=None, index_key=None):
    body = {k: v for k, v in protocol.items() if k != "sha256"}
    if (digest(body) != protocol.get("sha256") or protocol["schema"] != PROTOCOL_VERSION
            or protocol["latent_scene_seed_verified"] is not False
            or protocol["observed_group_audit_complete"] is not True
            or protocol["task_id_retrieval"] is not False):
        raise ValueError("protocol identity or scientific scope mismatch")
    if index_key is not None and protocol["archive_index"] != index_key:
        raise ValueError("protocol belongs to another frozen archive")
    assignments = protocol["assignments"]
    if archive_ids is not None and set(map(int, assignments)) != set(archive_ids):
        raise ValueError("protocol inventory mismatch")
    groups = {}
    for i, row in assignments.items():
        if row["role"] not in (*ROLES, "quarantine"):
            raise ValueError("invalid protocol role")
        if groups.setdefault(row["group"], row["role"]) != row["role"]:
            raise ValueError("observed duplicate group crosses partitions")
        if int(i) in QUARANTINE and row["role"] != "quarantine":
            raise ValueError("historical pilot must remain quarantined")
    for edge in protocol["near_duplicate_edges"]:
        a, b = [assignments[str(i)] for i in edge["episodes"]]
        if a["group"] != b["group"]:
            raise ValueError("observed near duplicate crosses groups")
    return assignments


def verify_condition(condition, assignments):
    q, candidates = condition["query"], condition["candidates"]
    if len(candidates) not in (1, 2) or len(set([q, *candidates])) != len(candidates) + 1:
        raise ValueError("invalid/self reference condition")
    rows = [assignments[str(i)] for i in [q, *candidates]]
    if rows[0]["role"] not in ROLES or any(r["role"] != "train" for r in rows[1:]):
        raise ValueError("query/reference split leakage")
    if len({r["group"] for r in rows}) != len(rows):
        raise ValueError("duplicate group in reference condition")
    if condition["role"] != rows[0]["role"]:
        raise ValueError("condition role differs from protocol")


def choose_queries(archive, assignments, limits, seed):
    selected = {}
    for role in ROLES:
        by_text = defaultdict(list)
        for i in archive.entries:
            if assignments[str(i)]["role"] == role:
                text = archive.entries[i]["evidence"]["instruction_sha256"]
                by_text[text].append(i)
        rng = random.Random(seed + ROLES.index(role))
        texts = sorted(by_text)
        rng.shuffle(texts)
        for text in texts:
            rng.shuffle(by_text[text])
        order, depth = [], 0
        while len(order) < min(limits[role], sum(map(len, by_text.values()))):
            for text in texts:
                if depth < len(by_text[text]):
                    order.append(by_text[text][depth])
                    if len(order) >= limits[role]:
                        break
            depth += 1
        selected[role] = order
    return selected


def choose_candidates(archive, assignments, query, seed):
    group = assignments[str(query)]["group"]
    seen = {group}
    allowed = []
    for i in sorted(archive.entries, key=lambda j: archive.entries[j]["evidence_sha256"]):
        row = assignments[str(i)]
        if row["role"] == "train" and row["group"] not in seen:
            allowed.append(i)
            seen.add(row["group"])
    if len(allowed) < 6:
        raise ValueError("six independent train reference groups required")
    qr = archive.rows[query]
    text = {i: float(archive.g[archive.rows[i]] @ archive.g[qr]) for i in allowed}
    joint = {i: float(archive.z[archive.rows[i]] @ archive.z[qr]) for i in allowed}
    text_rank = sorted(allowed, key=lambda i: (-text[i], archive.entries[i]["evidence_sha256"]))
    text_pool = text_rank[:256]
    joint_rank = sorted(text_pool, key=lambda i: (-joint[i], archive.entries[i]["evidence_sha256"]))
    global_joint = sorted(allowed, key=lambda i: (-joint[i], archive.entries[i]["evidence_sha256"]))
    random_pool = allowed.copy()
    random.Random(seed).shuffle(random_pool)
    pools = [("high_text_high_joint", joint_rank, 2),
             ("high_text_lower_joint", list(reversed(joint_rank)), 2),
             ("high_joint_lower_text", [i for i in global_joint if i not in set(text_pool)], 1),
             ("seeded_random", random_pool, 1)]
    selected = []
    for stratum, pool, quota in pools:
        added = 0
        for i in pool:
            if i not in [r["episode"] for r in selected]:
                selected.append({"episode": i, "stratum": stratum,
                                 "text_cosine": text[i], "joint_cosine": joint[i]})
                added += 1
                if added == quota:
                    break
    for i in random_pool:
        if len(selected) >= 6:
            break
        if i not in [r["episode"] for r in selected]:
            selected.append({"episode": i, "stratum": "shortage_refill",
                             "text_cosine": text[i], "joint_cosine": joint[i]})
    return selected, text_pool, joint_rank[:100]


def make_plan(archive, protocol, *, limits, seed=20260921):
    assignments = validate_protocol(protocol, archive.entries, archive.index_key)
    queries = choose_queries(archive, assignments, limits, seed)
    conditions, selections = [], []
    for role, ids in queries.items():
        for q in ids:
            candidates, text_pool, joint_pool = choose_candidates(archive, assignments, q, seed + q)
            cs = [r["episode"] for r in candidates]
            selections.append({"query": q, "role": role, "candidates": candidates,
                               "text_pool": text_pool, "joint_pool": joint_pool})
            pairs = [(cs[0], cs[1]), (cs[0], cs[4]), (cs[2], cs[3])]
            for values in [[i] for i in cs] + [list(p) for p in pairs]:
                packet = archive.packet(q, values)
                condition = {"query": q, "candidates": values, "role": role,
                             "evidence_sha256": digest(packet),
                             "kind": "pointwise" if len(values) == 1 else "pairwise"}
                verify_condition(condition, assignments)
                condition["id"] = digest({"protocol": protocol["sha256"], **condition})
                conditions.append(condition)
    body = {"schema": CORPUS_VERSION, "protocol_sha256": protocol["sha256"],
            "archive_index": archive.index_key, "seed": seed, "limits": limits,
            "queries": queries, "selections": selections, "conditions": conditions,
            "ordinary_request_count": 3 * len(conditions), "repetitions": 3,
            "human_ground_truth": False, "query_future_used": False,
            "query_sampling": "seeded round robin over exact instruction strings, not task IDs",
            "candidate_sampling": "frozen instruction/joint cosine; train groups only",
            "claim_scope": "observed-group held-out teacher preference; not seed-independent or control success"}
    return {**body, "sha256": digest(body)}


def read_plan(path, archive, protocol):
    from .expansion import EXPANSION_VERSION, validate_expansion_plan

    plan = json.loads(Path(path).read_text())
    body = {k: v for k, v in plan.items() if k != "sha256"}
    if (digest(body) != plan["sha256"] or plan["protocol_sha256"] != protocol["sha256"]
            or plan["archive_index"] != archive.index_key
            or plan["schema"] not in (CORPUS_VERSION, EXPANSION_VERSION) or plan["repetitions"] != 3):
        raise ValueError("corpus plan provenance mismatch")
    assignments = validate_protocol(protocol, archive.entries, archive.index_key)
    if plan["schema"] == EXPANSION_VERSION:
        validate_expansion_plan(plan, archive, protocol)
    ids = set()
    for condition in plan["conditions"]:
        verify_condition(condition, assignments)
        if condition["id"] in ids:
            raise ValueError("duplicate planned condition")
        ids.add(condition["id"])
        if digest(archive.packet(condition["query"], condition["candidates"])) != condition["evidence_sha256"]:
            raise ValueError("planned teacher/student evidence changed")
    return plan


def rgb_near_duplicate_metrics(a, b):
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError("aligned RGB images required for observed-scene grouping")
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"mean_absolute_rgb_difference": float(delta.mean() / 255),
            "fraction_pixels_changed_over_8": float((delta.max(-1) > 8).mean())}


def is_rgb_near_duplicate(metrics):
    return (metrics["mean_absolute_rgb_difference"] <= .004
            and metrics["fraction_pixels_changed_over_8"] <= .01)


def audit_observed_groups(archive, exact_group_file, *, seed=20260921):
    from PIL import Image

    exact = json.loads(Path(exact_group_file).read_text())
    ids = sorted(archive.entries)
    for i in ids:
        if exact["records"][str(i)] != archive.entries[i]["audit_record_sha256"]:
            raise ValueError("exact grouping does not bind this archive")
    descriptors = []
    pixels = OrderedDict()

    def image(i):
        if i not in pixels:
            frame = archive.evidence(i).initial
            if file_hash(frame.original_image_path) != frame.original_image_sha256:
                raise ValueError("initial original RGB checksum changed")
            with Image.open(frame.original_image_path) as source:
                pixels[i] = np.asarray(source.convert("RGB")).copy()
        pixels.move_to_end(i)
        while len(pixels) > 128:
            pixels.popitem(last=False)
        return pixels[i]

    for i in ids:
        array = image(i)
        if array.shape != (480, 640, 3):
            raise ValueError("v1 observed grouping is restricted to aligned 640x480 camera RGB")
        # Exact 40x40 block averages: Jensen's inequality makes the L1 prefilter lossless.
        thumbnail = array.reshape(12, 40, 16, 40, 3).mean(axis=(1, 3)) / 255
        descriptors.append(thumbnail.reshape(-1))
    desc = torch.from_numpy(np.asarray(descriptors)).float()
    pairs = []
    for start in range(0, len(ids), 64):
        distances = torch.cdist(desc[start:start + 64], desc, p=1) / desc.shape[1]
        for offset, j in (distances <= .0040001).nonzero().tolist():
            i = start + offset
            if i < j:
                pairs.append((ids[i], ids[j]))
    edges = []
    for n, (a, b) in enumerate(pairs):
        metrics = rgb_near_duplicate_metrics(image(a), image(b))
        if is_rgb_near_duplicate(metrics):
            edges.append({"episodes": [a, b], **metrics})
        if (n + 1) % 500 == 0:
            print(json.dumps({"near_duplicate_pairs_checked": n + 1,
                              "prefilter_pairs": len(pairs), "edges": len(edges)}), flush=True)
    groups = observed_components(ids, [g["episodes"] for g in exact["groups"]], edges)
    assignments = partition_components(groups, seed=seed, source_hash=archive.index_key)
    body = {"schema": PROTOCOL_VERSION, "archive_index": archive.index_key,
            "exact_group_sha256": digest(exact), "seed": seed, "assignments": assignments,
            "near_duplicate_edges": edges, "prefilter_pairs": len(pairs),
            "full_rgb_pairs_checked": len(pairs), "groups": len(groups),
            "group_size_histogram": dict(Counter(map(len, groups))),
            "counts": dict(Counter(r["role"] for r in assignments.values())),
            "observed_group_audit_complete": True, "latent_scene_seed_verified": False,
            "task_id_retrieval": False, "legacy_bank_assignments_modified": False,
            "policy": {"scope": "exact video/trajectory/initial RGB plus initial RGB near duplicates",
                       "all_pairs_prefilter": "16x12 RGB exact block means, L1 <= 0.0040001",
                       "full_resolution_mae_max": .004, "changed_pixel_threshold": 8,
                       "changed_pixel_fraction_max": .01, "transitive_components": True,
                       "thresholds_chosen_before_teacher_labels": True},
            "limitations": ["Unknown scene/seed/replay provenance remains unknown.",
                           "Not invariant to viewpoint, lighting, substantial re-rendering or paraphrase lineage.",
                           "Known-instruction episode holdout, not unseen-task generalization.",
                           "Teacher agreement is not execution success or human ground truth."]}
    result = {**body, "sha256": digest(body)}
    validate_protocol(result, ids, archive.index_key)
    return result
