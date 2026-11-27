"""Bounded, in-memory adapter for the prospective all-15093 optimization role.

Main must authenticate the fixed plan/audit with AuditedSupervision before this
call. ``load_label(condition, expected_sha)`` must verify the original label
bytes and return the full original label dict; ``validate_target`` is the legacy
target validator. This module performs no I/O, imports no model, and neither
authenticates source bytes nor qualifies historical evaluations.
"""

from collections import Counter, defaultdict
import hashlib
import json
import re


PLAN_SHA = "d420812107335430406d51375365fc0601e1782e9f9f73cd1676c874ba39a1a9"
AUDIT_SHA = "159ad3cbcc459e396fe8b4cffaad6a2b176b5542d6ae7c622f51fc598b81b2ea"
MISSING_IDS = frozenset({
    "050fc3580a8a0c1f03cb2d09748818ea1da5de591d32110288dac6b61a620ec6",
    "3bf47b04574f66921df7691eaca3f8dff85e3fc57f2735002172d4d9fe88e3a7",
    "466281c7f15732bec8440e531e935a2725a0958d36cd57e1dda94eaf18ea2dda",
    "4ef7ef4f8221427f3716afdf5b3dedfa55c4cae3511e55507e027b4d36ce6888",
    "6de74d5e0a9c03c8c2a0dd94df14a173e592b4b6613ad7791671b868e492925b",
    "b5c2a0dbd5f4acf7b6297eaf8fbba9f0f48973423815d9e3f3e7b9459b1baac1",
    "fec2c29add0d939f54302a4f33b9cd33bc60b1b7f9d00da9cc5411723116abb4",
})
CONDITION_COUNT = 15100
QUERY_COUNT = 350
LABEL_COUNT = 15093
QUERY_COUNTS = {"train": 200, "validation": 50, "calibration": 50, "test": 50}
CANDIDATE_COUNTS = {"train": 12, "validation": 12, "calibration": 100, "test": 100}
CONDITION_COUNTS = {"train": 3600, "validation": 900, "calibration": 5300, "test": 5300}
MISSING_ROLES = {"train": 1, "validation": 0, "calibration": 1, "test": 5}
KIND_COUNTS = {"pointwise": 13000, "pairwise": 2100}
PAIRS_PER_QUERY = 6
OPTIMIZATION_ROLE = "train_all15093"


class SupervisionError(ValueError):
    """Invalid metadata or binding, not a substituted unknown observation."""

    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def _require(ok, code, detail):
    if not ok:
        raise SupervisionError(code, detail)


def _object(value, fields, where):
    _require(type(value) is dict and set(fields) <= value.keys(),
             "schema", f"{where}: missing required object fields")


def _count(value, expected, where):
    _require(type(value) is int and value == expected,
             "count", f"{where}: expected {expected}")


def _hex(value, where):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "identity", f"{where}: expected canonical SHA256")


def _episode(value):
    return type(value) is int and 0 <= value < 10000


def _candidates(value, where):
    _require(type(value) is list and all(_episode(v) for v in value)
             and len(value) == len(set(value)),
             "candidates", f"{where}: invalid/duplicate episode IDs")


def _canonical(value, where):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SupervisionError("schema", f"{where}: invalid canonical JSON") from exc


def _masked_target():
    return {"ordinal": None, "gates": [None, None], "factors": [None] * 6,
            "evidence": [0.] * 32, "preference": None}


def _validate_metadata(plan, label_hashes):
    _object(plan, ("condition_count", "query_count", "queries", "conditions"), "plan")
    _count(plan["condition_count"], CONDITION_COUNT, "plan.condition_count")
    _count(plan["query_count"], QUERY_COUNT, "plan.query_count")
    _require(type(plan["queries"]) is list and type(plan["conditions"]) is list,
             "schema", "plan queries/conditions must be lists")
    _count(len(plan["queries"]), QUERY_COUNT, "plan.queries")
    _count(len(plan["conditions"]), CONDITION_COUNT, "plan.conditions")
    queries = {}
    for query in plan["queries"]:
        _object(query, ("query", "role", "candidates"), "query")
        qid, role = query["query"], query["role"]
        _require(_episode(qid) and qid not in queries, "query", "invalid/duplicate query ID")
        _require(type(role) is str and role in QUERY_COUNTS, "role", "invalid query role")
        _candidates(query["candidates"], f"query {qid}")
        _count(len(query["candidates"]), CANDIDATE_COUNTS[role], f"query {qid}: candidates")
        _require(qid not in query["candidates"], "candidates", "query cannot be its own candidate")
        queries[qid] = query
    _require(Counter(q["role"] for q in queries.values()) == QUERY_COUNTS,
             "role", "query role counts changed")

    index, pointwise, pairs = {}, defaultdict(set), defaultdict(set)
    candidate_sets = {qid: set(q["candidates"]) for qid, q in queries.items()}
    for condition in plan["conditions"]:
        _object(condition, ("condition_id", "query", "role", "kind", "candidates"), "condition")
        cid, qid = condition["condition_id"], condition["query"]
        _hex(cid, "condition ID")
        _require(cid not in index, "condition", "duplicate condition ID")
        _require(_episode(qid) and qid in queries, "condition", f"{cid}: invalid query")
        role, kind = condition["role"], condition["kind"]
        _require(type(role) is str and role == queries[qid]["role"],
                 "condition", f"{cid}: role differs from query")
        _require(type(kind) is str and kind in KIND_COUNTS, "condition", f"{cid}: invalid kind")
        _candidates(condition["candidates"], cid)
        _count(len(condition["candidates"]), 1 if kind == "pointwise" else 2, cid)
        _require(set(condition["candidates"]) <= candidate_sets[qid],
                 "condition", f"{cid}: candidate outside query scope")
        if kind == "pointwise":
            slot = condition["candidates"][0]
            _require(slot not in pointwise[qid], "coverage", f"{cid}: duplicate pointwise slot")
            pointwise[qid].add(slot)
        else:
            pair = tuple(sorted(condition["candidates"]))
            _require(pair not in pairs[qid], "condition", f"{cid}: duplicate/reversed pair")
            pairs[qid].add(pair)
        index[cid] = condition
    for qid in queries:
        _require(pointwise[qid] == candidate_sets[qid],
                 "coverage", f"query {qid}: lost pointwise slots")
        _count(len(pairs[qid]), PAIRS_PER_QUERY, f"query {qid}: pair slots")
    _require(Counter(c["role"] for c in index.values()) == CONDITION_COUNTS,
             "role", "condition role counts changed")
    _require(Counter(c["kind"] for c in index.values()) == KIND_COUNTS,
             "condition", "condition kind counts changed")

    _require(type(label_hashes) is dict, "schema", "label_hashes must be the complete hash object")
    _count(len(label_hashes), LABEL_COUNT, "label_hashes")
    for cid, sha in label_hashes.items():
        _hex(cid, "label condition ID")
        _hex(sha, f"{cid}: label SHA")
    _require(not label_hashes.keys() - index.keys()
             and index.keys() - label_hashes.keys() == MISSING_IDS,
             "missing_scope", "saved/missing IDs differ from the exact retained scope")
    missing_roles = Counter(index[cid]["role"] for cid in MISSING_IDS)
    _require({role: missing_roles[role] for role in QUERY_COUNTS} == MISSING_ROLES,
             "missing_scope", "missing-role distribution changed")
    _require(all(index[cid]["kind"] == "pointwise" for cid in MISSING_IDS
                 if index[cid]["role"] in ("train", "validation")),
             "missing_scope", "training/validation pairs cannot be missing")
    # Identity-digest authentication belongs to Main's AuditedSupervision.
    # Snapshot these identities before callbacks so in-place changes fail closed.
    identities = {cid: _canonical(c, cid) for cid, c in index.items()}
    return queries, index, identities


def _scalar_counts():
    return dict.fromkeys(("ordinal", "gates", "factors", "preference"), 0)


def _target_counts(target, kind):
    values = ({"ordinal": [target["ordinal"]], "gates": target["gates"],
               "factors": target["factors"]} if kind == "pointwise"
              else {"preference": [target["preference"]]})
    known, unknown = _scalar_counts(), _scalar_counts()
    for field, entries in values.items():
        known[field] = sum(v is not None for v in entries)
        unknown[field] = len(entries) - known[field]
    evidence = kind == "pointwise" and any(v > 0 for v in target["evidence"])
    return known, unknown, evidence


def build_groups(plan, label_hashes, load_label, validate_target):
    """Return ``(groups_by_query_id, summary)`` without reading source assets.

    Every retained ID appears once, including labels with no known target.
    Pointwise slots and candidate order are unchanged. Like the legacy loss
    input, ``pairs`` contains only known preferences, with original orientation
    and candidate indices; unknown/missing pairs remain accounted for by ID.
    Nulls in inapplicable fields (e.g. pairwise ordinal) are not unknown scalars.
    Zero evidence is counted separately, never as 32 known negative targets.
    Target presence and ``usable`` do not establish nonzero gradients.

    Metadata and loader/validator errors propagate; there are no retries,
    fallback labels, optimization budgets, selection, or qualification decisions.
    """
    _require(callable(load_label) and callable(validate_target),
             "callback", "load_label and validate_target must be callable")
    queries, conditions, identities = _validate_metadata(plan, label_hashes)
    hashes = label_hashes.copy()
    groups = {
        qid: {"query": qid, "candidates": q["candidates"].copy(), "pointwise": {},
              "pairs": [], "missing_condition_ids": [], "retained_condition_ids": [],
              "original_role": q["role"], "optimization_role": OPTIMIZATION_ROLE,
              "usable": False}
        for qid, q in queries.items()
    }
    positions = {qid: {episode: i for i, episode in enumerate(g["candidates"])}
                 for qid, g in groups.items()}
    retained_roles, missing_roles = Counter(), Counter()
    retained_kinds, missing_kinds = Counter(), Counter()
    known_scalars, unknown_scalars, masked_scalars = (_scalar_counts() for _ in range(3))
    evidence_counts = {"retained_nonzero": 0, "retained_zero": 0, "missing_masked": 0}
    supervised_kinds, unknown_kinds = Counter(), Counter()
    for cid, condition in conditions.items():
        _require(_canonical(condition, cid) == identities[cid],
                 "binding", f"{cid}: condition changed after metadata validation")
        qid, role, kind = condition["query"], condition["role"], condition["kind"]
        group = groups[qid]
        missing = cid not in hashes
        if missing:
            target = _masked_target()
            group["missing_condition_ids"].append(cid)
            missing_roles[role] += 1
            missing_kinds[kind] += 1
        else:
            label = load_label(condition, hashes[cid])
            _object(label, ("condition", "plan_sha256", "targets"), cid)
            _require(_canonical(condition, cid) == identities[cid]
                     and _canonical(label["condition"], cid) == identities[cid]
                     and type(label["plan_sha256"]) is str and label["plan_sha256"] == PLAN_SHA,
                     "binding", f"{cid}: label condition/plan binding changed")
            target = label["targets"]
            validate_target(target, kind, cid)
            target = {key: value.copy() if type(value) is list else value
                      for key, value in target.items()}
            group["retained_condition_ids"].append(cid)
            retained_roles[role] += 1
            retained_kinds[kind] += 1

        known, unknown, evidence = _target_counts(target, kind)
        has_supervision = bool(sum(known.values()) or evidence)
        if missing:
            for field in masked_scalars:
                masked_scalars[field] += unknown[field]
            if kind == "pointwise":
                evidence_counts["missing_masked"] += 1
        else:
            for field in known_scalars:
                known_scalars[field] += known[field]
                unknown_scalars[field] += unknown[field]
            if kind == "pointwise":
                evidence_counts["retained_nonzero" if evidence else "retained_zero"] += 1
            (supervised_kinds if has_supervision else unknown_kinds)[kind] += 1
        if kind == "pointwise":
            group["pointwise"][condition["candidates"][0]] = target
        elif target["preference"] is not None:
            a, b = (positions[qid][candidate] for candidate in condition["candidates"])
            group["pairs"].append((a, b, target["preference"]))
        group["usable"] = group["usable"] or has_supervision

    retained_ids = [cid for g in groups.values() for cid in g["retained_condition_ids"]]
    missing_ids = [cid for g in groups.values() for cid in g["missing_condition_ids"]]
    _require(len(retained_ids) == LABEL_COUNT and set(retained_ids) == set(hashes),
             "coverage", "retained conditions must appear exactly once")
    _require(len(missing_ids) == len(MISSING_IDS) and set(missing_ids) == MISSING_IDS,
             "coverage", "missing conditions must appear exactly once")
    for group in groups.values():
        _require(set(group["pointwise"]) == set(group["candidates"]),
                 "coverage", "training view lost a candidate slot")
    summary = {
        "optimization_role": OPTIMIZATION_ROLE,
        "query_count": len(groups),
        "condition_count": len(conditions),
        "retained_condition_count": len(retained_ids),
        "missing_condition_count": len(missing_ids),
        "original_query_role_counts": QUERY_COUNTS.copy(),
        "original_condition_role_counts": CONDITION_COUNTS.copy(),
        "retained_condition_role_counts": {role: retained_roles[role] for role in QUERY_COUNTS},
        "missing_condition_role_counts": {role: missing_roles[role] for role in QUERY_COUNTS},
        "original_kind_counts": KIND_COUNTS.copy(),
        "retained_kind_counts": {kind: retained_kinds[kind] for kind in KIND_COUNTS},
        "missing_kind_counts": {kind: missing_kinds[kind] for kind in KIND_COUNTS},
        "retained_known_scalars": known_scalars,
        "retained_unknown_scalars": unknown_scalars,
        "missing_masked_scalars": masked_scalars,
        "pointwise_evidence_target_counts": evidence_counts,
        "supervision_bearing_retained_kind_counts": {
            kind: supervised_kinds[kind] for kind in KIND_COUNTS},
        "all_unknown_retained_kind_counts": {kind: unknown_kinds[kind] for kind in KIND_COUNTS},
        "usable_query_count": sum(g["usable"] for g in groups.values()),
        "unusable_query_count": sum(not g["usable"] for g in groups.values()),
        "missing_condition_ids": sorted(missing_ids),
        "source_bindings": {
            "plan_sha256": PLAN_SHA,
            "audit_sha256": AUDIT_SHA,
            "label_hashes_sha256": hashlib.sha256(
                _canonical(hashes, "label_hashes").encode("utf-8")).hexdigest(),
            "label_hash_count": len(hashes),
            "metadata_authentication": "caller_AuditedSupervision",
            "label_byte_authentication": "caller_load_label",
            "retained_label_identity_checks": len(retained_ids),
            "retained_target_validator_calls": len(retained_ids),
        },
        "gradient_coverage_established": False,
        "consumed_evaluations_requalified": False,
        "scientific_validity_established": False,
    }
    return groups, summary
