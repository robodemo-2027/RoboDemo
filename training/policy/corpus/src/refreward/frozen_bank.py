"""Atomic FP16 raw bank and recall index, never a trained deployed K/V bank."""

import json
import os
from pathlib import Path

import torch

from .cache import AtomicStore
from .features import CandidateFeatures
from .frozen_provenance import FrozenBankProvenance
from .schema import CandidateEvidence, digest, file_hash


def raw_key(provenance, evidence_sha256):
    return digest({"kind": "refreward-frozen-raw-entry-v1",
                   "provenance": provenance.model_dump(mode="json"), "evidence_sha256": evidence_sha256})


def save_raw(root, features, provenance, evidence_sha256):
    features.validate()
    if features.dino_dim != 1280 or features.g.shape[0] != 1:
        raise ValueError("production raw entry requires one H+ episode")
    key = raw_key(provenance, evidence_sha256)
    AtomicStore(root).put(key, features.to(device="cpu", dtype=torch.float16).tensors(),
                          {"kind": "refreward-frozen-raw-entry-v1", "provenance": provenance.model_dump(mode="json"),
                           "evidence_sha256": evidence_sha256})
    return key


def load_raw(root, key, provenance, evidence_sha256):
    if key != raw_key(provenance, evidence_sha256):
        raise ValueError("raw provenance/evidence key mismatch")
    tensors, manifest = AtomicStore(root).get(key, dependencies={
        "kind": "refreward-frozen-raw-entry-v1", "provenance": provenance.model_dump(mode="json"),
        "evidence_sha256": evidence_sha256})
    FrozenBankProvenance.model_validate(manifest["dependencies"]["provenance"])
    if any(t.dtype != (torch.bool if name.endswith("mask") else torch.float16) for name, t in tensors.items()):
        raise ValueError("raw bank dtype mismatch")
    return CandidateFeatures(**tensors).validate()


def commit_json(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError("immutable bank record collision")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.partial")
    with temporary.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    except FileExistsError:
        if json.loads(path.read_text()) != value:
            raise ValueError("concurrent bank record collision") from None
    finally:
        temporary.unlink()
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_entry(root, index, provenance, assignment, *, verify_rgb=False):
    path = Path(root) / "entries" / f"{index:06d}.json"
    wrapped = json.loads(path.read_text())
    entry = wrapped["entry"]
    if (wrapped["entry_sha256"] != digest(entry) or entry["episode_index"] != index
            or entry["provenance_sha256"] != digest(provenance)):
        raise ValueError("episode commit identity mismatch")
    if (entry["assignment"] != assignment or assignment["grouping_verified"] is not False
            or assignment["scientific_eligibility"] is not False):
        raise ValueError("provisional assignment changed")
    if index in {0, 35, 97, 101, 202, 2401} and (
            assignment["proposed_query_split"] != "quarantine" or assignment["proposed_candidate_bank_member"]):
        raise ValueError("historical smoke must remain quarantined")
    evidence = CandidateEvidence.model_validate(entry["evidence"])
    if digest(evidence) != entry["evidence_sha256"]:
        raise ValueError("entry evidence identity mismatch")
    if verify_rgb:
        for frame in evidence.process:
            if (file_hash(frame.image_path) != frame.image_sha256
                    or file_hash(frame.original_image_path) != frame.original_image_sha256):
                raise ValueError("referenced original/canonical RGB checksum changed")
    features = load_raw(Path(root) / "raw", entry["raw_key"], provenance, digest(evidence))
    prefix = (torch.arange(32) < len(evidence.process))[None]
    if (not torch.equal(features.z, features.U[:, 0])
            or not torch.equal(features.process_mask, prefix)
            or torch.count_nonzero(features.U[~prefix]) or torch.count_nonzero(features.process_time[~prefix])
            or not torch.equal(features.process_time[0, :len(evidence.process)],
                               torch.tensor([f.normalized_time for f in evidence.process], dtype=torch.float16))):
        raise ValueError("initial/process masks/times differ from evidence")
    return features, entry


def verify_inventory(root, assignments, *, complete=True):
    directory = Path(root) / "entries"
    expected = {f"{index:06d}.json": index for index in assignments}
    actual = {path.name for path in directory.iterdir() if path.suffix == ".json"}
    extras, missing = actual - expected.keys(), expected.keys() - actual
    if extras or (complete and missing):
        raise ValueError(f"bank entry inventory mismatch: extras={sorted(extras)}, missing={sorted(missing)}")
    for name in actual:
        wrapped = json.loads((directory / name).read_text())
        if wrapped["entry"]["episode_index"] != expected[name]:
            raise ValueError("bank filename/episode-ID inventory mismatch")
    return sorted(expected[name] for name in actual)


def recall_index(root, provenance, assignments):
    verify_inventory(root, assignments)
    rows, g, z, payload = [], [], [], 0
    for index in sorted(assignments):
        features, entry = verify_entry(root, index, provenance, assignments[index])
        path = Path(root) / "entries" / f"{index:06d}.json"
        rows.append({"episode_index": index, "entry_file_sha256": file_hash(path),
                     "raw_key": entry["raw_key"], "evidence_sha256": entry["evidence_sha256"],
                     **assignments[index]})
        g.append(features.g)
        z.append(features.z)
        payload += sum(t.numel() * t.element_size() for t in features.tensors().values())
    metadata = {"kind": "refreward-frozen-recall-index-v1", "provenance_sha256": digest(provenance),
                "rows": rows, "scientific_eligibility": False, "no_trained_KV": True}
    key = digest(metadata)
    tensors = {"g": torch.cat(g), "z": torch.cat(z)}
    AtomicStore(Path(root) / "recall").put(key, tensors, metadata)
    commit_json(Path(root) / "index.json", {"key": key, "metadata": metadata,
                                          "raw_tensor_payload_bytes": payload})
    return key, payload
