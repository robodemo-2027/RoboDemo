"""Predeclared recall-pool expansion; no labels, task IDs or query futures."""

from collections import Counter, defaultdict
import random

import torch

from .corpus import ROLES, validate_protocol, verify_condition
from .research_bank import train_members
from .schema import digest

EXPANSION_VERSION = "refreward-recall-expansion-v1"
TRAINING_RECIPE = {
    "seeds": [0, 1, 2], "primary_seed": 0, "epochs": 20, "patience": 5, "budget": 8,
    "dino_dim": 1280, "architecture_changed": False, "encoder_training": False,
    "checkpoint_selection": "minimum validation masked loss", "legacy_labels_merged": False,
}
EVALUATION_RULE = {
    "primary_metric": "query-mean NDCG@5 on known ratings",
    "primary_comparator": "image-text similarity on identical full recall pools",
    "report_all_seeds": True, "unknown_top1_counts_required": True,
    "full_pool_top1_before_label_filter": True, "heldout_dispatch_after_training_suite_freeze": True,
}


def checked_body(value):
    body = {k: v for k, v in value.items() if k != "sha256"}
    if digest(body) != value.get("sha256"):
        raise ValueError("expansion identity mismatch")
    return body


def exposed_groups(previous_plans, protocol):
    groups, sources = set(), []
    assignments = protocol["assignments"]
    if not previous_plans:
        raise ValueError("explicit prior exposure plans are required")
    for plan in previous_plans:
        checked_body(plan)
        if (plan["protocol_sha256"] != protocol["sha256"]
                or plan["archive_index"] != protocol["archive_index"]):
            raise ValueError("exposure plan belongs to another protocol/archive")
        queries = sorted({q for ids in plan["queries"].values() for q in ids})
        for role, ids in plan["queries"].items():
            if role not in ROLES or any(assignments[str(q)]["role"] != role for q in ids):
                raise ValueError("exposure query role mismatch")
        groups.update(assignments[str(q)]["group"] for q in queries)
        sources.append({"plan_sha256": plan["sha256"], "queries": queries})
    if len({s["plan_sha256"] for s in sources}) != len(sources):
        raise ValueError("duplicate exposure plan")
    return sorted(groups), sorted(sources, key=lambda s: s["plan_sha256"])


def instruction_hash(entry):
    return (entry["instruction_sha256"] if "instruction_sha256" in entry
            else entry["evidence"]["instruction_sha256"])


def select_queries(archive, assignments, excluded, limits, seed):
    if (set(limits) != set(ROLES)
            or any(type(n) is not int or n < 1 for n in limits.values())):
        raise ValueError("four positive integer query limits required")
    excluded = set(excluded)
    result, available = {}, {}
    for role in ROLES:
        by_text = defaultdict(list)
        seen = set(excluded)
        for i in sorted(archive.entries, key=lambda j: archive.entries[j]["evidence_sha256"]):
            row = assignments[str(i)]
            if row["role"] == role and row["group"] not in seen:
                by_text[instruction_hash(archive.entries[i])].append(i)
                seen.add(row["group"])
        available[role] = sum(map(len, by_text.values()))
        if limits[role] > available[role]:
            raise ValueError(f"insufficient unexposed {role} groups")
        rng = random.Random(seed + ROLES.index(role))
        texts = sorted(by_text)
        rng.shuffle(texts)
        for text in texts:
            rng.shuffle(by_text[text])
        order, depth = [], 0
        while len(order) < limits[role]:
            for text in texts:
                if depth < len(by_text[text]):
                    order.append(by_text[text][depth])
                    if len(order) == limits[role]:
                        break
            depth += 1
        result[role] = order
    return result, available


class RecallPlanner:
    """Mirror the deployed FP32 recall operations without loading a reward model."""

    def __init__(self, archive, protocol):
        self.archive, self.protocol = archive, protocol
        self.members = train_members(archive, protocol)
        rows = [archive.rows[i] for i in self.members]
        self.g, self.z = archive.g[rows].cpu().float(), archive.z[rows].cpu().float()

    @torch.inference_mode()
    def recall(self, query, *, m=256, k=100):
        if type(m) is not int or type(k) is not int or not 1 <= k <= m:
            raise ValueError("recall budgets require integer 1 <= K <= M")
        assignments = self.protocol["assignments"]
        excluded = assignments[str(query)]["group"]
        allowed = [r for r, i in enumerate(self.members)
                   if assignments[str(i)]["group"] != excluded]
        # Normalize original FP16 globals once, exactly as ResearchRetriever.rank.
        initial = self.archive.features(query).initial()
        norm = lambda x: torch.nn.functional.normalize(x.cpu().float(), dim=-1)[0]
        text = (self.g @ norm(initial.g)).tolist()
        first = sorted(allowed, key=lambda r: (-text[r], r))[:m]
        joint = dict(zip(first, (self.z[first] * norm(initial.z)).sum(-1).tolist()))
        recalled = sorted(first, key=lambda r: (-joint[r], r))[:k]
        return {"text_pool": [self.members[r] for r in first],
                "joint_pool": [self.members[r] for r in recalled],
                "scores": {self.members[r]: {"text_cosine": text[r], "joint_cosine": joint[r]}
                           for r in recalled}}


def sampled_candidates(recall, role, seed):
    pool = recall["joint_pool"]
    if len(pool) < 12:
        raise ValueError("expansion requires at least twelve independent recalled references")
    if role in ("calibration", "test"):
        return [{"episode": i, "joint_rank": rank + 1, "stratum": "complete_recall",
                 **recall["scores"][i]} for rank, i in enumerate(pool)]
    if role not in ("train", "validation"):
        raise ValueError("unknown expansion role")
    selected = [(i, "top4") for i in pool[:4]]
    rng = random.Random(seed)
    # Two disjoint, exhaustive rank strata after the top four; four per stratum.
    tail = pool[4:]
    middle = (len(tail) + 1) // 2
    for name, stratum in (("upper_recall", tail[:middle]), ("lower_recall", tail[middle:])):
        selected.extend((i, name) for i in rng.sample(stratum, 4))
    return [{"episode": i, "joint_rank": pool.index(i) + 1, "stratum": name,
             **recall["scores"][i]} for i, name in selected]


def paired_candidates(candidates, seed):
    ids = [row["episode"] for row in candidates]
    anchor = ids[:4]
    remaining = ids[4:]
    random.Random(seed).shuffle(remaining)
    # Head-to-head plus seeded within-pool contrasts, without observing labels.
    return [[anchor[0], anchor[1]], [anchor[2], anchor[3]],
            [anchor[0], remaining[0]], [anchor[1], remaining[1]],
            [remaining[2], remaining[3]], [remaining[4], remaining[5]]]


def selection_for(planner, query, role, seed):
    recall = planner.recall(query)
    candidates = sampled_candidates(recall, role, seed + query)
    return {"query": query, "role": role, "candidates": candidates,
            "pairs": paired_candidates(candidates, seed + query),
            "text_pool": recall["text_pool"], "joint_pool": recall["joint_pool"]}


def make_expansion_plan(archive, protocol, previous_plans, *, limits, seed=20260922):
    assignments = validate_protocol(protocol, archive.entries, archive.index_key)
    excluded, exposures = exposed_groups(previous_plans, protocol)
    queries, available = select_queries(archive, assignments, excluded, limits, seed)
    planner = RecallPlanner(archive, protocol)
    selections, conditions = [], []
    for role in ROLES:
        for query in queries[role]:
            selection = selection_for(planner, query, role, seed)
            selections.append(selection)
            for ids in ([[c["episode"]] for c in selection["candidates"]] + selection["pairs"]):
                condition = {"query": query, "candidates": ids, "role": role,
                             "evidence_sha256": digest(archive.packet(query, ids)),
                             "kind": "pointwise" if len(ids) == 1 else "pairwise"}
                verify_condition(condition, assignments)
                condition["id"] = digest({"protocol": protocol["sha256"], **condition})
                conditions.append(condition)
    body = {
        "schema": EXPANSION_VERSION, "protocol_sha256": protocol["sha256"],
        "archive_index": archive.index_key, "seed": seed, "limits": limits,
        "queries": queries, "selections": selections, "conditions": conditions,
        "ordinary_request_count": 3 * len(conditions), "repetitions": 3,
        "excluded_query_groups": excluded, "prior_exposure": exposures,
        "available_unexposed_groups": available, "recall": {"m": 256, "k": 100},
        "query_sampling": "one query per unexposed observed group, exact-instruction round robin",
        "candidate_sampling": "top4 plus 4 upper and 4 lower recall ranks for train/validation",
        "heldout_sampling": "every candidate in actual initial-only top100 recall",
        "pair_sampling": "six predeclared head and seeded within-recall pairs",
        "training_recipe": dict(TRAINING_RECIPE),
        "evaluation": dict(EVALUATION_RULE),
        "human_ground_truth": False, "query_future_used": False, "task_id_retrieval": False,
        "claim_scope": "observed-group known-instruction teacher utility, not control success",
    }
    return {**body, "sha256": digest(body)}


def validate_expansion_plan(plan, archive, protocol):
    checked_body(plan)
    if (plan["schema"] != EXPANSION_VERSION or plan["repetitions"] != 3
            or plan["protocol_sha256"] != protocol["sha256"]
            or plan["archive_index"] != archive.index_key
            or plan["recall"] != {"m": 256, "k": 100}
            or plan["training_recipe"] != TRAINING_RECIPE
            or plan["evaluation"] != EVALUATION_RULE
            or plan["human_ground_truth"] is not False
            or plan["query_future_used"] is not False or plan["task_id_retrieval"] is not False):
        raise ValueError("expansion scope mismatch")
    assignments = validate_protocol(protocol, archive.entries, archive.index_key)
    exposures = plan["prior_exposure"]
    if (not exposures
            or len({e["plan_sha256"] for e in exposures}) != len(exposures)
            or any(len(e["plan_sha256"]) != 64 for e in exposures)):
        raise ValueError("invalid prior exposure identities")
    excluded = sorted({assignments[str(q)]["group"] for e in exposures for q in e["queries"]})
    if excluded != plan["excluded_query_groups"]:
        raise ValueError("exposed query group exclusion mismatch")
    queries, available = select_queries(archive, assignments, excluded, plan["limits"], plan["seed"])
    if queries != plan["queries"] or available != plan["available_unexposed_groups"]:
        raise ValueError("unexposed query sampling mismatch")
    planner = RecallPlanner(archive, protocol)
    expected_selections = [selection_for(planner, q, role, plan["seed"])
                           for role in ROLES for q in queries[role]]
    if plan["selections"] != expected_selections:
        raise ValueError("planned candidates differ from actual deterministic recall/sampling")
    expected_rows = [(s["query"], s["role"], ids) for s in expected_selections
                     for ids in ([[c["episode"]] for c in s["candidates"]] + s["pairs"])]
    rows = [(c["query"], c["role"], c["candidates"]) for c in plan["conditions"]]
    if rows != expected_rows or plan["ordinary_request_count"] != 3 * len(rows):
        raise ValueError("expansion condition coverage mismatch")
    seen = set()
    for c in plan["conditions"]:
        verify_condition(c, assignments)
        if (c["id"] != digest({"protocol": protocol["sha256"],
                              **{k: v for k, v in c.items() if k != "id"}})
                or c["id"] in seen
                or c["kind"] != ("pointwise" if len(c["candidates"]) == 1 else "pairwise")):
            raise ValueError("expansion condition identity mismatch")
        seen.add(c["id"])
    return {"queries": {role: len(ids) for role, ids in queries.items()},
            "conditions": dict(Counter(c["role"] for c in plan["conditions"])),
            "ordinary_requests": plan["ordinary_request_count"],
            "maximum_teacher_reviews": sum(c["kind"] == "pairwise" for c in plan["conditions"]),
            "available_unexposed_groups": available, "excluded_query_groups": len(excluded),
            "full_recall_heldout_queries": len(queries["calibration"]) + len(queries["test"]),
            "encoder_forwards": 0, "teacher_dispatches": 0}
