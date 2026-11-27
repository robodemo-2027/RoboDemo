"""Retain the newest full state and milestone weights from registered saves."""

import json
import os
from pathlib import Path
import uuid

from demottt.training.state_checkpoint import SCHEMA, file_digest, validate_checkpoint


WEIGHTS_SCHEMA = "demottt-milestone-weights-v1"


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_json(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(path)
        os.rename(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def retain_training_checkpoints(owned_paths, latest, *, every, contract, world_size):
    """Never scan other runs; prune only saves registered by this trainer."""
    if every <= 0:
        raise ValueError("Milestone interval must be positive")
    latest = Path(latest).absolute()
    paths = [Path(path).absolute() for path in owned_paths]
    if len(set(paths)) != len(paths) or latest not in paths:
        raise ValueError("Retention requires unique registered paths including the newest save")
    for path in paths:
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Refusing checkpoint retention through a symlink: {path}")
    # Verify the new full state before deleting even one byte of its predecessor.
    current = validate_checkpoint(latest, contract=contract, world_size=world_size)
    candidates = []
    for path in paths:
        if path == latest:
            continue
        metadata = validate_checkpoint(path, contract=contract, world_size=world_size)
        if metadata["step"] >= current["step"] or path.name != f"steps_{metadata['step']}":
            raise ValueError(f"Retention candidate is not an older registered checkpoint: {path}")
        expected = set(metadata["files"]) | {"COMPLETE.json"}
        if {item.name for item in path.iterdir()} != expected:
            raise ValueError(f"Unexpected files in registered checkpoint; nothing removed: {path}")
        if any(item.is_symlink() or not item.is_file() for item in path.iterdir()):
            raise ValueError(f"Unexpected non-regular checkpoint item: {path}")
        candidates.append((path, metadata))

    actions = []
    for path, metadata in candidates:
        milestone = metadata["step"] % every == 0
        if milestone:
            _publish_json(path / "WEIGHTS_ONLY.json", {
                "schema": WEIGHTS_SCHEMA, "source_schema": SCHEMA,
                "step": metadata["step"], "world_size": world_size,
                "training_contract": contract, "resumable": False,
                "files": {"pytorch_model.pt": metadata["files"]["pytorch_model.pt"]},
                "original_complete_sha256": file_digest(path / "COMPLETE.json"),
                "retention": "milestone_weights_only",
            })
        # Invalidate the full-state marker first. A partial cleanup must never
        # be advertised as a resumable checkpoint.
        (path / "COMPLETE.json").unlink()
        _sync_directory(path)
        for name in metadata["files"]:
            if not (milestone and name == "pytorch_model.pt"):
                (path / name).unlink()
        if milestone:
            _sync_directory(path)
        else:
            path.rmdir()
        _sync_directory(path.parent)
        actions.append({"path": str(path), "step": metadata["step"],
                        "action": "keep_weights_only" if milestone else "delete"})
    return actions
