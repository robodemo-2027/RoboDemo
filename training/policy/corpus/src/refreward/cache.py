"""Immutable, content-addressed shards committed as atomic directories."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import load_file, save_file

from .features import CandidateFeatures
from .model import KV, RefReward
from .schema import Provenance, digest, file_hash


def checkpoint_hash(model: RefReward):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        x = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(x.shape), x.dtype)).encode())
        h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def feature_key(provenance: Provenance, evidence_hash: str):
    return digest({"provenance": provenance.model_dump(), "evidence": evidence_hash})


def deployment_signature(model, calibration_version, provenance: Provenance):
    if model.dino_dim != provenance.dino_feature_dim:
        raise ValueError("DINO model/provenance mismatch")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("candidate K/V caching requires a frozen eval checkpoint")
    if not calibration_version:
        raise ValueError("calibration version is required, including explicit uncalibrated-smoke")
    return digest({
        "checkpoint": checkpoint_hash(model), "calibration": calibration_version,
        "features": provenance.model_dump(), "encoding": "roles-time-sinusoidal-v1",
    })


def _sync(path):
    with open(path, "rb") as f:
        os.fsync(f.fileno())


class AtomicStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key, tensors, metadata):
        if len(key) != 64 or any(x not in "0123456789abcdef" for x in key):
            raise ValueError("cache key must be sha256")
        target = self.root / key
        cpu = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        if target.exists():
            old, meta = self.get(key)
            if meta["dependencies"] != metadata or any(
                k not in old or not torch.equal(v, old[k]) for k, v in cpu.items()
            ) or set(old) != set(cpu):
                raise ValueError("immutable cache collision")
            return target
        temporary = Path(tempfile.mkdtemp(prefix=".partial-", dir=self.root))
        try:
            tensor_file = temporary / "tensors.safetensors"
            save_file(cpu, tensor_file)
            manifest = {
                "key": key, "dependencies": metadata, "tensor_sha256": file_hash(tensor_file),
                "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype),
                                "payload_bytes": v.numel() * v.element_size()} for k, v in cpu.items()},
            }
            (temporary / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2))
            _sync(tensor_file)
            _sync(temporary / "manifest.json")
            try:
                os.rename(temporary, target)
            except OSError:
                if not target.exists():
                    raise
                existing, meta = self.get(key)
                if meta != manifest or any(not torch.equal(cpu[k], existing[k]) for k in cpu):
                    raise ValueError("concurrent immutable cache collision") from None
            fd = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return target

    def get(self, key, *, dependencies=None):
        if len(key) != 64 or any(x not in "0123456789abcdef" for x in key):
            raise ValueError("cache key must be sha256")
        directory = self.root / key
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["key"] != key:
            raise ValueError("cache key mismatch")
        if dependencies is not None and manifest["dependencies"] != dependencies:
            raise ValueError("stale cache dependencies")
        tensor_file = directory / "tensors.safetensors"
        if file_hash(tensor_file) != manifest["tensor_sha256"]:
            raise ValueError("corrupt/incomplete tensor shard")
        tensors = load_file(tensor_file)
        if set(tensors) != set(manifest["tensors"]):
            raise ValueError("tensor field mismatch")
        for k, v in tensors.items():
            info = manifest["tensors"][k]
            if info["shape"] != list(v.shape) or info["dtype"] != str(v.dtype):
                raise ValueError("tensor shape/dtype mismatch")
        return tensors, manifest


def store_raw(store, features: CandidateFeatures, provenance: Provenance, evidence_hash: str):
    features.validate()
    if features.dino_dim != provenance.dino_feature_dim:
        raise ValueError("DINO feature/provenance mismatch")
    if features.g.shape[0] != 1:
        raise ValueError("v1 raw shard is one episode")
    key = feature_key(provenance, evidence_hash)
    data = features.to(device="cpu", dtype=torch.float16).tensors()
    store.put(key, data, {"provenance": provenance.model_dump(), "evidence": evidence_hash})
    return key


def load_raw(store, key, *, provenance=None):
    tensors, manifest = store.get(key)
    stored = Provenance.model_validate(manifest["dependencies"]["provenance"])
    if provenance is not None and stored != provenance:
        raise ValueError("DINO cache/provenance mismatch")
    features = CandidateFeatures(**tensors).validate()
    if features.dino_dim != stored.dino_feature_dim:
        raise ValueError("DINO tensor/cache schema mismatch")
    return features


def store_deployed(store, model, features, provenance, evidence_hash, calibration_version, dtype=torch.float16):
    if features.dino_dim != provenance.dino_feature_dim:
        raise ValueError("DINO feature/provenance mismatch")
    signature = deployment_signature(model, calibration_version, provenance)
    with torch.inference_mode():
        kv = model.encode(features, candidate=True)
    key = digest({"signature": signature, "evidence": evidence_hash, "dtype": str(dtype)})
    tensors = {"k": kv.k.to(dtype), "v": kv.v.to(dtype), "mask": kv.mask,
               "g": features.g.to(dtype), "z": features.z.to(dtype)}
    store.put(key, tensors, {"signature": signature, "evidence": evidence_hash})
    return key, signature


def load_deployed(store, key, signature, *, device="cpu", dtype=torch.float32):
    tensors, manifest = store.get(key)
    if manifest["dependencies"]["signature"] != signature:
        raise ValueError("selector/provenance/calibration changed; regenerate deployed cache")
    return KV(tensors["k"].to(device=device, dtype=dtype),
              tensors["v"].to(device=device, dtype=dtype), tensors["mask"].to(device))
