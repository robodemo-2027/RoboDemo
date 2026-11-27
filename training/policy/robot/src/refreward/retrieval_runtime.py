"""Long-lived, initial-only retrieval with explicit identities and fail-closed assets."""

import copy
import hashlib
import json
from pathlib import Path
import re
import threading
import time

from PIL import Image
import torch

from .features import InitialFeatures
from .frozen_bank import commit_json
from .portable_observation import prepare_observation
from .revision_bank import RevisionRetriever, revision_contract
from .schema import digest, file_hash


class QueryInputError(ValueError):
    """The caller supplied an invalid initial query; no reference was selected."""


def feature_digest(query):
    if type(query) is not InitialFeatures:
        raise QueryInputError("only InitialFeatures are accepted; query process tokens are forbidden")
    query.validate()
    h = hashlib.sha256()
    for name, value in sorted(query.tensors().items()):
        value = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(value.shape), str(value.dtype))).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def validate_initial_query(query):
    if type(query) is not InitialFeatures or query.g.shape[0] != 1:
        raise QueryInputError("one initial-only query required")
    query.validate()
    if (not bool(query.global_mask.all()) or not bool(query.text_mask.any())
            or not bool(query.spatial_mask.any())
            or torch.linalg.vector_norm(query.g.float()).item() <= 1e-8
            or torch.linalg.vector_norm(query.z.float()).item() <= 1e-8):
        raise QueryInputError("query is missing required initial text/global/visual evidence")


def _options(query_episode, m, k, method):
    if type(m) is not int or type(k) is not int or not 1 <= k <= m:
        raise QueryInputError("integer budgets with 1 <= K <= M required")
    if method not in ("refreward", "joint"):
        raise QueryInputError("explicit refreward or joint comparison mode required")
    if query_episode is not None and (type(query_episode) is not int or query_episode < 0):
        raise QueryInputError("exact cached-query episode must be a nonnegative integer")


def _backbone_versions(encoder):
    if encoder is None:
        return None
    result = {}
    for name in ("qwen", "dino"):
        module = getattr(encoder, name)
        if module.training or any(p.requires_grad for p in module.parameters()):
            raise RuntimeError("initial encoders must remain frozen in evaluation mode")
        result[name] = {k: (v._version, tuple(v.shape), str(v.dtype), str(v.device))
                        for k, v in module.state_dict(keep_vars=True).items()}
    return result


class RetrievalRuntime:
    """Serialize a fixed retriever and retain one immutable selection per request ID."""

    def __init__(self, retriever, *, camera_group, output, catalog=None, encoder=None):
        if not isinstance(retriever, RevisionRetriever):
            raise TypeError("the frozen selected RevisionRetriever is required")
        if not isinstance(camera_group, str) or not camera_group.strip():
            raise ValueError("explicit camera identity required")
        if catalog is not None and catalog.value["camera_group"] != camera_group:
            raise ValueError("reference catalog and query camera group differ")
        if encoder is not None and encoder.provenance.camera_group != camera_group:
            raise ValueError("encoder and query camera group differ")
        self.retriever, self.camera_group = retriever, camera_group
        self.catalog, self.encoder = catalog, encoder
        self.output = Path(output).resolve()
        self.lock = threading.RLock()
        self.protocol_sha256 = digest(retriever.protocol)
        self.members = tuple(retriever.members)
        self.source_sha256 = file_hash(__file__)
        self.encoder_versions = _backbone_versions(encoder)
        self.tensor_versions = {
            k: (v._version, tuple(v.shape), v.dtype) for k, v in retriever.tensors.items()
        }
        self.binding = {
            "schema": "refreward-retrieval-runtime-v1",
            "candidate_cache_key": digest(revision_contract(
                retriever.model, retriever.archive, retriever.protocol)),
            "protocol_sha256": retriever.protocol["sha256"],
            "camera_group": camera_group,
            "catalog_sha256": catalog.value["sha256"] if catalog is not None else None,
            "source_sha256": self.source_sha256, "chunk_size": retriever.chunk_size,
            "initial_encoder_available": encoder is not None,
            "checkpoint_training_performed": False, "execution_authorized": False,
        }
        self.identity = digest(self.binding)
        self.output.mkdir(parents=True, exist_ok=True)
        commit_json(self.output / "runtime-binding.json",
                    {**self.binding, "sha256": self.identity})

    def _unchanged(self):
        model = self.retriever.model
        if (file_hash(__file__) != self.source_sha256
                or digest(self.retriever.protocol) != self.protocol_sha256
                or tuple(self.retriever.members) != self.members
                or model.training or any(p.requires_grad for p in model.parameters())
                or any(v._version != self.retriever.state_versions[name]
                       for name, v in model.state_dict(keep_vars=True).items())
                or _backbone_versions(self.encoder) != self.encoder_versions
                or self.tensor_versions != {
                    k: (v._version, tuple(v.shape), v.dtype)
                    for k, v in self.retriever.tensors.items()}):
            raise RuntimeError("runtime code, protocol, reference membership or cached tensors changed")
        path = self.output / "runtime-binding.json"
        expected = {**self.binding, "sha256": self.identity}
        if json.loads(path.read_text()) != expected or digest(self.binding) != self.identity:
            raise RuntimeError("runtime binding changed")
        if self.catalog is not None:
            self.catalog.verify_metadata()

    def _request(self, request_id, inputs):
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", request_id):
            raise QueryInputError("request ID must be a portable 1-96 character identifier")
        self._unchanged()
        request = {
            "schema": "refreward-runtime-request-v1", "runtime_sha256": self.identity,
            "request_id": request_id, "inputs": inputs,
        }
        key = digest(request)
        root = self.output / "requests" / request_id
        if (root.is_symlink() or root.parent.is_symlink()
                or not root.resolve().is_relative_to(self.output)
                or (root.exists() and not root.is_dir())):
            raise ValueError("invalid request artifact directory")
        if root.exists():
            if not (root / "request.json").is_file() or json.loads(
                    (root / "request.json").read_text()) != {**request, "sha256": key}:
                raise QueryInputError("request ID already belongs to different input or method")
            path = root / "result.json"
            if not path.is_file():
                raise RuntimeError("prior request is incomplete; preserve it and use a new explicit request ID")
            result = json.loads(path.read_text())
            if (result.get("request_sha256") != key
                    or digest({k: v for k, v in result.items() if k != "sha256"}) != result.get("sha256")):
                raise RuntimeError("completed request receipt changed")
            self._validate_reference(result)
            return root, key, result
        root.mkdir(parents=True, exist_ok=False)
        commit_json(root / "request.json", {**request, "sha256": key})
        return root, key, None

    def _validate_reference(self, result):
        selected = result["research_top1"]
        if selected is None:
            if result["selected_reference"] is not None or result["raw_reference_ready"]:
                raise RuntimeError("empty ranking has a spurious reference")
            return
        if type(selected) is not int or selected not in self.members:
            raise RuntimeError("selected reference is outside the frozen training bank")
        if self.catalog is not None:
            actual = self.catalog.resolve(selected).receipt()
            if result["selected_reference"] != actual or not result["raw_reference_ready"]:
                raise RuntimeError("selected reference no longer matches its source assets")
        elif result["selected_reference"] is not None or result["raw_reference_ready"]:
            raise RuntimeError("reference readiness claimed without a bound catalog")

    @torch.inference_mode()
    def _rank(self, query, *, query_episode, m, k, method):
        validate_initial_query(query)
        _options(query_episode, m, k, method)
        if query_episode is not None and (type(query_episode) is not int
                                           or query_episode not in self.retriever.archive.entries):
            raise QueryInputError("unknown exact cached-query episode")
        started = time.perf_counter()
        ranked = self.retriever.rank(query, query_episode=query_episode, m=m, k=k)
        if (len(set(ranked["text_pool"])) != len(ranked["text_pool"])
                or len(set(ranked["joint_pool"])) != len(ranked["joint_pool"])
                or not set(ranked["joint_pool"]) <= set(ranked["text_pool"]) <= set(self.members)
                or set(r["episode"] for r in ranked["ranking"]) != set(ranked["joint_pool"])):
            raise RuntimeError("retriever returned an inconsistent recall/ranking inventory")
        original = ranked["research_top1"]
        if method == "joint":
            ranked["research_top1"] = ranked["joint_pool"][0] if ranked["joint_pool"] else None
            ranked["selection_rule"] = "explicit frozen joint-similarity comparator, not RefReward"
        selected = ranked["research_top1"]
        reference = self.catalog.resolve(selected).receipt() if (
            self.catalog is not None and selected is not None) else None
        value = {
            **ranked, "method": method, "refreward_top1": original,
            "joint_similarity_top1": ranked["joint_pool"][0] if ranked["joint_pool"] else None,
            "selected_reference": reference, "raw_reference_ready": reference is not None,
            "policy_actions_normalized": False, "control_success_measured": False,
            "query_feature_sha256": feature_digest(query),
            "query_episode": query_episode, "query_future_used": False,
            "effective_text_candidates": len(ranked["text_pool"]),
            "effective_joint_candidates": len(ranked["joint_pool"]),
            "fallback_performed": False, "teacher_calls": 0,
            "status": "selected" if selected is not None else "no_eligible_reference",
        }
        self._unchanged()
        self._validate_reference(value)
        value["retrieval_and_asset_verify_ms"] = 1000 * (time.perf_counter() - started)
        return value

    def _commit(self, root, key, value):
        body = {
            "schema": "refreward-runtime-result-v1", "runtime_sha256": self.identity,
            "request_sha256": key, **value,
        }
        result = {**body, "sha256": digest(body)}
        commit_json(root / "result.json", result)
        return copy.deepcopy(result)

    def select_features(self, query, *, request_id, query_episode=None, m=256, k=100,
                        method="refreward"):
        """Cached-input research/engineering path; not an online RGB timing claim."""
        with self.lock:
            validate_initial_query(query)
            _options(query_episode, m, k, method)
            if query_episode is not None and query_episode not in self.retriever.archive.entries:
                raise QueryInputError("unknown exact cached-query episode")
            inputs = {"kind": "cached_initial_features", "feature_sha256": feature_digest(query),
                      "query_episode": query_episode, "m": m, "k": k, "method": method}
            root, key, previous = self._request(request_id, inputs)
            if previous is not None:
                return copy.deepcopy(previous)
            value = self._rank(query, query_episode=query_episode, m=m, k=k, method=method)
            value["input_kind"] = "cached_initial_features"
            return self._commit(root, key, value)

    def select_rgb(self, instruction, image, *, request_id, camera_group, m=256, k=100,
                   method="refreward"):
        """One caller-designated initial observation; source episode IDs are not inferred."""
        with self.lock:
            _options(None, m, k, method)
            if self.encoder is None:
                raise RuntimeError("initial RGB encoders were not loaded for this runtime")
            if (not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 16384
                    or camera_group != self.camera_group):
                raise QueryInputError("nonempty unchanged instruction and matching camera identity required")
            if (not isinstance(image, Image.Image) or image.mode != "RGB"
                    or min(image.size) < 1 or max(image.size) > 8192
                    or image.getexif().get(274, 1) != 1):
                raise QueryInputError("one upright RGB initial observation is required")
            inputs = {
                "kind": "initial_rgb", "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                "source_rgb_pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "source_rgb_shape": [image.height, image.width, 3],
                "camera_group": camera_group, "m": m, "k": k, "method": method,
                "initial_observation_designated_by_caller": True,
            }
            root, key, previous = self._request(request_id, inputs)
            if previous is not None:
                return copy.deepcopy(previous)
            evidence = prepare_observation(instruction, image, camera_group, root / "initial")
            started = time.perf_counter()
            query = self.encoder.initial(evidence).to("cpu", torch.float16)
            encoder_ms = 1000 * (time.perf_counter() - started)
            value = self._rank(query, query_episode=None, m=m, k=k, method=method)
            value.update(
                input_kind="initial_rgb", initial_encoder_ms=encoder_ms,
                initial_evidence_record_sha256=file_hash(root / "initial/initial-evidence.json"),
                query_source_episode_inferred=False, initial_observation_designated_by_caller=True,
            )
            return self._commit(root, key, value)
