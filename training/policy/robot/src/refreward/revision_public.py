"""Portable loader for the one selected, explicitly versioned revision model."""

import json
from pathlib import Path

from safetensors.torch import load_file

from .revision import RefRewardRevision
from .schema import file_hash


def load_revision_release(root, *, device="cpu"):
    root = Path(root).resolve()
    manifest = json.loads((root / "refreward-model.json").read_text())
    if (manifest["schema"] != "refreward-selected-revision-release-v1"
            or manifest["architecture"] != {"balanced": True, "joint_prior": True}
            or manifest["dino_dim"] != 1280 or manifest["ensemble"] is not False):
        raise ValueError("unsupported selected revision manifest")
    checkpoint = (root / manifest["checkpoint_file"]).resolve()
    if not checkpoint.is_relative_to(root) or file_hash(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("selected checkpoint path or checksum mismatch")
    model = RefRewardRevision(**manifest["architecture"], dino_dim=manifest["dino_dim"])
    model.load_state_dict(load_file(checkpoint), strict=True)
    if model.parameter_count() != manifest["parameters"]:
        raise ValueError("selected checkpoint parameter count mismatch")
    return model.to(device).freeze()
