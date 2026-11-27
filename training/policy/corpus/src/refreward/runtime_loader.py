"""Load verified releases once, retaining frozen encoders and reference K/V in memory."""

import json
from pathlib import Path
import time

import torch

from .frozen_bank import commit_json
from .frozen_provenance import FrozenBankProvenance
from .portable_archive import PortableArchive
from .portable_encoders import load_release_extractors
from .reference_assets import ReferenceCatalog
from .release_integrity import contained_file, verify_tree
from .retrieval_runtime import RetrievalRuntime
from .revision_bank import RevisionRetriever, build_revision_bank
from .revision_public import load_revision_release
from .runtime import device_setup, remote_only
from .schema import file_hash


def verify_feature_binding(dataset, features):
    released = contained_file(dataset, "features/portable-archive.json")
    extracted = contained_file(features, "portable-archive.json")
    if file_hash(released) != file_hash(extracted):
        raise ValueError("extracted features do not belong to the verified companion dataset")


def load_runtime(*, model, dataset, features, runtime, requests, expected_model_manifest,
                 expected_dataset_manifest, catalog=None, expected_catalog=None,
                 dataset_roots=None, device="cpu", with_encoders=True, chunk_size=8):
    started = time.perf_counter()
    model, dataset, features = (Path(p).resolve() for p in (model, dataset, features))
    runtime, requests = remote_only(runtime), remote_only(requests)
    source_roots = [model, dataset, features, *[Path(p).resolve() for p in (dataset_roots or {}).values()]]
    if any(path.is_relative_to(source) or source.is_relative_to(path)
           for path in (runtime, requests) for source in source_roots):
        raise ValueError("runtime/request output must be separate from all immutable input roots")
    if runtime == requests or runtime.is_relative_to(requests) or requests.is_relative_to(runtime):
        raise ValueError("runtime caches and request artifacts need separate sibling roots")
    if type(with_encoders) is not bool:
        raise ValueError("explicit encoder-loading choice required")
    verified_model = verify_tree(model, kind="model")
    verified_data = verify_tree(dataset, kind="dataset")
    if (verified_model["sha256"] != expected_model_manifest
            or verified_data["sha256"] != expected_dataset_manifest):
        raise ValueError("release differs from its explicitly trusted manifest identity")
    addon = json.loads(contained_file(model, "observation-addon.json").read_text())
    if addon["companion_dataset_manifest_sha256"] != verified_data["sha256"]:
        raise ValueError("model and dataset are not the declared release pair")
    verify_feature_binding(dataset, features)
    archive = PortableArchive(features, feature_cache_size=40)
    protocol = json.loads(contained_file(dataset, "data/protocol.json").read_text())
    provenance = FrozenBankProvenance.model_validate_json(
        contained_file(model, "model/frozen-provenance.json").read_text())
    if (catalog is None) != (expected_catalog is None) or (
            catalog is None and dataset_roots) or (catalog is not None and not dataset_roots):
        raise ValueError("catalog, trusted catalog hash and exact source roots must be supplied together")
    references = ReferenceCatalog(catalog, dataset_roots, expected_sha256=expected_catalog,
                                  archive=archive) if catalog is not None else None
    actual_device = device_setup(device)
    reward = load_revision_release(model, device=actual_device)
    cache = runtime / "candidate-kv"
    key = build_revision_bank(reward, archive, protocol, cache)
    retriever = RevisionRetriever(reward, archive, protocol, cache, key, chunk_size=chunk_size)
    encoder = load_release_extractors(
        model, runtime / "encoder-snapshots", device=actual_device,
        dtype=torch.bfloat16) if with_encoders else None
    session = RetrievalRuntime(
        retriever, camera_group=provenance.camera_group, output=requests,
        catalog=references, encoder=encoder)
    setup = {
        "schema": "refreward-runtime-initialization-v1",
        "runtime_sha256": session.identity, "model_manifest_sha256": verified_model["sha256"],
        "dataset_manifest_sha256": verified_data["sha256"],
        "checkpoint_sha256": file_hash(model / "model/best.safetensors"),
        "portable_features_sha256": archive.portable_identity,
        "catalog_sha256": expected_catalog, "candidate_cache_key": key,
        "candidate_episodes": len(retriever.members),
        "frozen_initial_encoders_loaded": with_encoders,
        "initialization_seconds": time.perf_counter() - started,
        "initialization_includes_full_release_and_feature_verification": True,
        "device": str(actual_device), "source_sha256": file_hash(__file__),
        "teacher_calls": 0, "training_performed": False, "execution_authorized": False,
    }
    # Initialization timing is deliberately not an immutable identity field.
    sequence = len(list(runtime.glob("initialization-*.json")))
    commit_json(runtime / f"initialization-{sequence:06d}.json", setup)
    return session, setup
