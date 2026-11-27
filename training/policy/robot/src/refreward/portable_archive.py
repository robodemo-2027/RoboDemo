"""Path-independent raw tensors for external training; source and portable identities stay distinct."""

from collections import OrderedDict
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .features import CandidateFeatures
from .frozen_bank import commit_json
from .schema import digest, file_hash


class PortableArchive:
    def __init__(self, root, *, feature_cache_size=128):
        self.root = Path(root)
        manifest = json.loads((self.root / "portable-archive.json").read_text())
        if digest({k: v for k, v in manifest.items() if k != "sha256"}) != manifest["sha256"]:
            raise ValueError("portable archive manifest checksum mismatch")
        if manifest["schema"] != "refreward-portable-feature-archive-v1":
            raise ValueError("unknown portable feature archive")
        self.portable_identity = manifest["sha256"]
        self.index_key = manifest["source_archive_index"]
        self.entries, self.rows = {}, {}
        self._features = OrderedDict()
        self.feature_cache_size = feature_cache_size
        gs, zs = [], []
        for row, entry in enumerate(manifest["entries"]):
            i = entry["episode_index"]
            if i in self.entries:
                raise ValueError("duplicate portable episode")
            self.entries[i] = entry
            self.rows[i] = row
            path = self.root / entry["tensor_file"]
            if not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError("portable tensor path escape")
            if file_hash(path) != entry["tensor_sha256"]:
                raise ValueError("portable raw tensor checksum mismatch")
            with safe_open(path, framework="pt") as f:
                gs.append(f.get_tensor("g"))
                zs.append(f.get_tensor("z"))
        self.g = torch.nn.functional.normalize(torch.cat(gs).float(), dim=-1)
        self.z = torch.nn.functional.normalize(torch.cat(zs).float(), dim=-1)

    def features(self, i):
        if i not in self._features:
            entry = self.entries[i]
            path = self.root / entry["tensor_file"]
            if file_hash(path) != entry["tensor_sha256"]:
                raise ValueError("portable raw tensor checksum mismatch")
            self._features[i] = CandidateFeatures(**load_file(path)).validate()
        self._features.move_to_end(i)
        while len(self._features) > self.feature_cache_size:
            self._features.popitem(last=False)
        return self._features[i]


def open_feature_archive(root):
    if (Path(root) / "portable-archive.json").is_file():
        return PortableArchive(root)
    from .corpus import FrozenArchive
    return FrozenArchive(root)


def export_portable_archive(archive, output):
    output = Path(output)
    (output / "features").mkdir(parents=True, exist_ok=True)
    entries = []
    total = 0
    for i, entry in sorted(archive.entries.items()):
        source = archive.root / "raw" / entry["raw_key"]
        stored = json.loads((source / "manifest.json").read_text())
        tensor_sha = stored["tensor_sha256"]
        name = f"features/episode-{i:06d}.safetensors"
        target = output / name
        if target.exists():
            if file_hash(target) != tensor_sha:
                raise ValueError("portable feature collision")
        else:
            if file_hash(source / "tensors.safetensors") != tensor_sha:
                raise ValueError("source tensor changed")
            shutil.copyfile(source / "tensors.safetensors", target)
            if file_hash(target) != tensor_sha:
                raise ValueError("copied feature checksum mismatch")
        total += target.stat().st_size
        entries.append({"episode_index": i, "tensor_file": name, "tensor_sha256": tensor_sha,
                        "source_raw_key": entry["raw_key"], "evidence_sha256": entry["evidence_sha256"],
                        "instruction_sha256": entry["evidence"]["instruction_sha256"]})
        if len(entries) % 500 == 0:
            print(json.dumps({"portable_feature_entries": len(entries), "bytes": total}), flush=True)
    body = {"schema": "refreward-portable-feature-archive-v1",
            "source_archive_index": archive.index_key, "entries": entries,
            "source_identity_preserved_not_restamped": True, "tensor_bytes": total,
            "raw_media_included": False, "encoder_weights_included": False,
            "redistribution_review": "pending"}
    commit_json(output / "portable-archive.json", {**body, "sha256": digest(body)})
    return {**body, "sha256": digest(body)}
