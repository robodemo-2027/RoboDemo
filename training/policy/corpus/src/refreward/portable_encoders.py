"""Relocate exact frozen snapshots without modifying released or original files."""

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch

from .batched_extractors import BatchedFrozenExtractors
from .extractors import verify_snapshot
from .frozen_bank import commit_json
from .frozen_provenance import FrozenBankProvenance, extraction_dependencies
from .release_integrity import contained_file, relative_name
from .schema import digest, file_hash


def _copy_exact(source, target, checksum):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.is_symlink() or not target.is_file() or file_hash(target) != checksum:
            raise ValueError("runtime snapshot collision")
        return
    try:
        os.link(source, target)
    except OSError:
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
    if file_hash(target) != checksum:
        raise ValueError("runtime snapshot copy checksum mismatch")


def prepare_encoder_snapshots(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("runtime snapshots must be outside the immutable release")
    provenance_file = contained_file(root, "model/frozen-provenance.json")
    provenance = FrozenBankProvenance.model_validate_json(provenance_file.read_text())
    sidecar = json.loads(contained_file(root, "encoders/auxiliary-provenance.json").read_text())
    if (sidecar["schema"] != "refreward-portable-encoder-auxiliary-v1"
            or sidecar["source_provenance_sha256"] != file_hash(provenance_file)):
        raise ValueError("portable encoder sidecar provenance mismatch")
    auxiliary = {}
    for row in sidecar["files"]:
        name = relative_name(row["path"])
        if name not in ("dinov3-hplus/.msc", "dinov3-hplus/.mv") or name in auxiliary:
            raise ValueError("only the two exact opaque source metadata files are allowed")
        value = base64.b64decode(row["base64"], validate=True)
        if len(value) > 65536 or hashlib.sha256(value).hexdigest() != row["sha256"]:
            raise ValueError("opaque metadata checksum/size mismatch")
        auxiliary[name] = value
    if set(auxiliary) != {"dinov3-hplus/.msc", "dinov3-hplus/.mv"}:
        raise ValueError("source snapshot auxiliary metadata missing")
    # These metadata bytes are reproduced verbatim, never unpickled or executed.
    for label, files in (("qwen", provenance.qwen_files), ("dinov3-hplus", provenance.dino_files)):
        for name, checksum in files.items():
            relative_name(name)
            key = label + "/" + name
            if key in auxiliary:
                if hashlib.sha256(auxiliary[key]).hexdigest() != checksum:
                    raise ValueError("opaque metadata differs from frozen source identity")
            elif file_hash(contained_file(root / "encoders" / label, name)) != checksum:
                raise ValueError("released encoder differs from frozen source identity")
    output.mkdir(parents=True, exist_ok=True)
    if any(p.is_symlink() for p in output.rglob("*")):
        raise ValueError("runtime snapshot tree contains symlinks")
    for label, files in (("qwen", provenance.qwen_files), ("dinov3-hplus", provenance.dino_files)):
        for name, checksum in files.items():
            target, key = output / label / name, label + "/" + name
            if key in auxiliary:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if target.read_bytes() != auxiliary[key]:
                        raise ValueError("runtime auxiliary metadata collision")
                else:
                    with target.open("xb") as stream:
                        stream.write(auxiliary[key])
            else:
                _copy_exact(contained_file(root / "encoders" / label, name), target, checksum)
    qwen = {"model_id": provenance.qwen_model, "revision": provenance.qwen_revision,
            "files": provenance.qwen_files}
    dino = {"model_id": provenance.dino_model, "revision": None, "source_type": "local_snapshot",
            "snapshot_path": str(output / "dinov3-hplus"), "files": provenance.dino_files,
            "content_sha256": provenance.dino_content_sha256}
    if dino["content_sha256"] != digest({"model_id": dino["model_id"], "files": dino["files"]}):
        raise ValueError("original DINO content-addressed identity mismatch")
    commit_json(output / "qwen/refreward_source.json", qwen)
    commit_json(output / "dino-source.json", dino)
    verify_snapshot(output / "qwen", provenance.qwen_model, provenance.qwen_revision)
    verify_snapshot(output / "dinov3-hplus", provenance.dino_model,
                    manifest_path=output / "dino-source.json")
    return {"qwen": str(output / "qwen"), "dino": str(output / "dinov3-hplus"),
            "dino_manifest": str(output / "dino-source.json"),
            "source_provenance_sha256": file_hash(provenance_file),
            "dino_content_sha256": provenance.dino_content_sha256}


def load_release_extractors(root, runtime, *, device="cpu", dtype=torch.bfloat16):
    root = Path(root).resolve()
    provenance = FrozenBankProvenance.model_validate_json(
        contained_file(root, "model/frozen-provenance.json").read_text())
    if extraction_dependencies() != provenance.extraction_dependencies:
        raise ValueError("installed extraction code differs from frozen feature provenance")
    paths = prepare_encoder_snapshots(root, runtime)
    return BatchedFrozenExtractors(paths["qwen"], paths["dino"], provenance,
                                  dino_manifest=paths["dino_manifest"], device=device, dtype=dtype)
