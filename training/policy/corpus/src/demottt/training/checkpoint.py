"""Atomic weights-only checkpoints with process-local retention ownership."""

import os
import tempfile
from pathlib import Path

import torch


def save_weights_atomic(state_dict, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {destination}")
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(state_dict, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def retain_owned_checkpoints(paths, keep_last):
    """Only paths registered after this trainer's successful saves are eligible."""
    if keep_last < 0:
        raise ValueError("checkpoint_keep_last must be nonnegative")
    while keep_last and len(paths) > keep_last:
        paths[0].unlink()
        paths.pop(0)
