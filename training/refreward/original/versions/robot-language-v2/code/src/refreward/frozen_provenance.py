"""Versioned extraction-only identity; legacy all-module source identities stay untouched."""

import ast
import importlib.metadata
import json
from pathlib import Path
from typing import Literal

from .schema import Hash, Revision, StrictModel, digest, file_hash

EXTRACTION_FILES = (
    "extractors.py", "batched_extractors.py", "preprocessing.py", "features.py", "bank_evidence.py",
    "data.py", "frozen_provenance.py", "frozen_bank.py",
)
SCHEMA_SYMBOLS = (
    "Hash", "Revision", "Unit", "StrictModel", "Frame", "InitialEvidence", "CandidateEvidence",
    "digest", "file_hash",
)


def symbol_hashes(path, names):
    tree = ast.parse(Path(path).read_text())
    values = {}
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
        if name in names:
            values[name] = digest(ast.dump(node, include_attributes=False))
    if set(values) != set(names):
        raise ValueError("scoped dependency symbol missing")
    return values


def extraction_dependencies(source_dir=None):
    root = Path(source_dir) if source_dir is not None else Path(__file__).parent
    return {
        "scope": "refreward-frozen-extraction-dependencies-v1",
        "files": {name: file_hash(root / name) for name in EXTRACTION_FILES},
        "schema_symbols": symbol_hashes(root / "schema.py", SCHEMA_SYMBOLS),
        "schema_imports": digest([ast.dump(n, include_attributes=False) for n in
                                  ast.parse((root / "schema.py").read_text()).body
                                  if isinstance(n, (ast.Import, ast.ImportFrom))]),
        "backbone_symbols": symbol_hashes(root / "backbones.py", ("DINO_B", "DINO_H", "DINO_SPECS")),
        "storage_symbols": symbol_hashes(root / "cache.py", ("AtomicStore", "_sync")),
    }


class FrozenBankProvenance(StrictModel):
    schema_version: Literal["refreward-frozen-raw-v1-dinohplus"] = "refreward-frozen-raw-v1-dinohplus"
    dependency_scope: Literal["frozen-extraction-only-v1"] = "frozen-extraction-only-v1"
    qwen_model: Literal["Qwen/Qwen3-VL-Embedding-2B"] = "Qwen/Qwen3-VL-Embedding-2B"
    qwen_revision: Revision
    dino_model: Literal["facebook/dinov3-vith16plus-pretrain-lvd1689m"] = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    dino_revision: None = None
    dino_feature_dim: Literal[1280] = 1280
    dino_content_sha256: Hash
    qwen_files: dict[str, Hash]
    dino_files: dict[str, Hash]
    processor_sha256: Hash
    template_sha256: Hash
    camera_group: str
    extraction_dependencies: dict
    execution: dict
    software: dict[str, str]


def production_provenance(qwen_path, dino_manifest, camera_group, execution):
    import av
    import torch
    from transformers import AutoProcessor
    qwen = json.loads((Path(qwen_path) / "refreward_source.json").read_text())
    dino = json.loads(Path(dino_manifest).read_text())
    if (qwen["model_id"] != "Qwen/Qwen3-VL-Embedding-2B"
            or dino["model_id"] != "facebook/dinov3-vith16plus-pretrain-lvd1689m"
            or dino["source_type"] != "local_snapshot"):
        raise ValueError("production bank requires exact existing Qwen/H+")
    processor = AutoProcessor.from_pretrained(qwen_path, local_files_only=True)
    return FrozenBankProvenance(
        qwen_revision=qwen["revision"], dino_content_sha256=dino["content_sha256"],
        qwen_files=qwen["files"], dino_files=dino["files"],
        processor_sha256=digest({name: {k: v for k, v in value["files"].items()
                                              if not k.endswith(".safetensors")}
                                 for name, value in (("qwen", qwen), ("dino", dino))}),
        template_sha256=digest(processor.chat_template), camera_group=camera_group,
        extraction_dependencies=extraction_dependencies(), execution=execution,
        software={**{name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "numpy", "Pillow", "av", "tokenizers", "safetensors", "pydantic", "pyarrow")},
                  "linked_ffmpeg": json.dumps(av.library_versions, sort_keys=True),
                  "torch_cuda": str(torch.version.cuda)},
    )
