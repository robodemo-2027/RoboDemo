"""Immutable, initial-only RefReward decisions for policy DataLoader workers."""

import json
import math
from pathlib import Path

import numpy as np

from refreward.policy_reference import PolicyReference
from refreward.reference_assets import ReferenceCatalog
from refreward.schema import digest, file_hash


SCHEMA = "demottt-frozen-refreward-selections-v1"
BINDINGS = (
    "model_manifest_sha256", "dataset_manifest_sha256", "checkpoint_sha256",
    "catalog_sha256", "protocol_sha256", "candidate_cache_key",
)


def selection_output(path, options):
    """Keep policy decisions outside immutable inputs and SDK-managed caches."""
    from refreward.runtime import remote_only

    output = remote_only(path)
    protected = [Path(options[k]).resolve() for k in ("model", "dataset", "features", "runtime", "requests")]
    protected += [Path(p).resolve() for p in options["dataset_roots"].values()]
    protected.append(Path(options["catalog"]).resolve().parent)
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in protected):
        raise ValueError("selection output must be separate from immutable inputs and runtime caches")
    if output.exists():
        raise FileExistsError("use a new selection manifest; never replace frozen training decisions")
    return output


def require_hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("explicit SHA-256 identity required")
    return value


def validate_selections(value, *, expected_sha256, expected_bindings, expected_role):
    require_hash(expected_sha256)
    if value.get("schema") != SCHEMA or value.get("sha256") != expected_sha256:
        raise ValueError("selection manifest identity or schema mismatch")
    if digest({k: v for k, v in value.items() if k != "sha256"}) != expected_sha256:
        raise ValueError("selection manifest content changed")
    bindings = value["bindings"]
    if set(bindings) != set(BINDINGS):
        raise ValueError("complete frozen selection bindings required")
    for key, checksum in bindings.items():
        require_hash(checksum)
    if not expected_bindings or any(bindings.get(k) != require_hash(v) for k, v in expected_bindings.items()):
        raise ValueError("selections were built with a different frozen component")
    if (value["query_role"] != expected_role or expected_role not in ("train", "validation", "calibration", "test")
            or value["method"] != "refreward" or value["query_future_used"] is not False
            or value["fallback_performed"] is not False or value["frozen"] is not True
            or value["teacher_calls"] != 0 or value.get("recall") != {"m": 256, "k": 100}):
        raise ValueError("only frozen, initial-only, role-bound RefReward selections are accepted")
    candidates, seen = value["candidate_groups"], set()
    if not candidates or any(not k.isdigit() or str(int(k)) != k or not isinstance(g, str) or not g
                             for k, g in candidates.items()):
        raise ValueError("canonical candidate IDs and observed groups required")
    if not value["selections"]:
        raise ValueError("empty selection manifest")
    for row in value["selections"]:
        query, reference = row["query_episode"], row["reference_episode"]
        if (type(query) is not int or query < 0 or query in seen
                or type(reference) is not int or reference < 0
                or not isinstance(row["query_group"], str) or not row["query_group"]
                or str(reference) not in candidates
                or candidates[str(reference)] == row["query_group"] or query == reference
                or type(row["reward"]) not in (int, float) or not math.isfinite(row["reward"])):
            raise ValueError("duplicate, invalid, self/group-leaking or nonfinite selection")
        seen.add(query)
        for key in ("receipt_sha256", "query_feature_sha256"):
            require_hash(row[key])
    return value


def build_selections(selector, query_ids, *, query_role):
    """Prepare after auxiliary training; no labels or policy gradients enter selection."""
    selector._check_frozen()
    session, setup = selector.session, selector.initialization
    protocol = session.retriever.protocol
    queries = list(query_ids)
    if (query_role not in ("train", "validation", "calibration", "test")
            or not queries or any(type(i) is not int or i < 0 for i in queries)
            or len(queries) != len(set(queries))):
        raise ValueError("distinct nonnegative query IDs required")
    if any(protocol["assignments"].get(str(i), {}).get("role") != query_role for i in queries):
        raise ValueError("requested query IDs do not belong to the declared split")
    candidates = {
        str(i): protocol["assignments"][str(i)]["group"] for i in session.retriever.members
    }
    rows = []
    for query in queries:
        reference, result = selector.retrieve_cached(
            query, request_id=f"policy-{query_role}-{query:06d}",
        )
        rows.append({
            "query_episode": query, "query_group": protocol["assignments"][str(query)]["group"],
            "reference_episode": reference.episode_id, "reward": reference.combined_score,
            "receipt_sha256": result["sha256"], "query_feature_sha256": result["query_feature_sha256"],
        })
    body = {
        "schema": SCHEMA, "method": "refreward", "frozen": True, "query_role": query_role,
        "recall": {"m": 256, "k": 100},
        "query_future_used": False, "fallback_performed": False, "teacher_calls": 0,
        "bindings": {
            **{k: setup[k] for k in BINDINGS if k != "protocol_sha256"},
            "protocol_sha256": protocol["sha256"],
        },
        "candidate_groups": candidates, "selections": rows,
    }
    result = {**body, "sha256": digest(body)}
    return validate_selections(
        result, expected_sha256=result["sha256"],
        expected_bindings=result["bindings"], expected_role=query_role,
    )


class FrozenEpisodeSelections:
    """Dataset-compatible lookup, with no models or similarity fallback in workers."""

    selection_backend = "refreward"

    def __init__(self, manifest, *, expected_sha256, expected_bindings, catalog,
                 dataset_roots, expected_role="train"):
        self.path = Path(manifest)
        self.document_sha256 = file_hash(self.path)
        self.value = validate_selections(
            json.loads(self.path.read_text()), expected_sha256=expected_sha256,
            expected_bindings=expected_bindings, expected_role=expected_role,
        )
        self.catalog = ReferenceCatalog(
            catalog, dataset_roots, expected_sha256=self.value["bindings"]["catalog_sha256"],
        )
        if set(self.catalog.roots) != {"joint", "eef"}:
            raise ValueError("paired joint/EEF reference assets required")
        self.rows = {r["query_episode"]: r for r in self.value["selections"]}
        declared = set(self.rows) | {int(i) for i in self.value["candidate_groups"]}
        if not declared <= set(self.catalog.entries):
            raise ValueError("selection IDs do not belong to the verified source catalog")
        self.query_episode_ids = frozenset(self.rows)
        self.episode_ids = np.array(sorted(self.catalog.entries), dtype=np.int64)
        self.prompts = [self.catalog.entries[int(i)]["instruction"] for i in self.episode_ids]
        self.dataset_root = self.catalog.roots["eef"]

    def verify(self):
        if file_hash(self.path) != self.document_sha256:
            raise ValueError("frozen selection manifest changed after loading")
        if digest({k: v for k, v in self.value.items() if k != "sha256"}) != self.value["sha256"]:
            raise ValueError("in-memory frozen selections changed")
        self.catalog.verify_metadata()

    def retrieve_episode(self, episode_id, *, top_k=1):
        if type(episode_id) is not int or episode_id not in self.rows or type(top_k) is not int or top_k != 1:
            raise ValueError("an explicitly cached query and its single frozen Top1 are required")
        self.verify()
        row = self.rows[episode_id]
        selected = row["reference_episode"]
        handle = self.catalog.resolve(selected)
        return [PolicyReference(
            episode_id=selected, prompt=handle.instruction, length=handle.length,
            video_path=str(handle.video_paths[handle.primary_camera]),
            combined_score=row["reward"], score_kind="learned_refreward",
            receipt_sha256=row["receipt_sha256"], catalog_sha256=handle.catalog_sha256,
        )]


def load_training_selections(config, *, eef_root, joint_root):
    """Enforce source identity before the policy dataset enumerates query segments."""
    from demottt.training.auxiliaries import validate_auxiliary_contract

    validate_auxiliary_contract(config)
    spec = config.auxiliaries.refreward
    roots = {"joint": Path(joint_root).resolve(), "eef": Path(eef_root).resolve()}
    index = FrozenEpisodeSelections(
        spec.selections, expected_sha256=spec.selections_sha256,
        expected_bindings={
            key: str(spec[key]) for key in (
                "model_manifest_sha256", "dataset_manifest_sha256", "checkpoint_sha256", "catalog_sha256",
            )
        },
        catalog=spec.catalog, dataset_roots=roots, expected_role="train",
    )
    return index
