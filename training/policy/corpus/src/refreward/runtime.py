"""Portable output-root boundary; no project-internal host or relay is required."""

import os
from pathlib import Path


def artifact_root():
    value = os.environ.get("REFREWARD_ARTIFACT_ROOT")
    if not value or not Path(value).is_absolute():
        raise RuntimeError("set REFREWARD_ARTIFACT_ROOT to an absolute, writable artifact directory")
    return Path(value).resolve()


def assignment(*, require_staged=True):
    return {"external_mac_relay_authorized": False, "destination_staged": True,
            "remote_root": str(artifact_root())}


def remote_only(path):
    """Legacy name retained for reproducibility; public builds permit any configured host."""
    path = Path(path).resolve()
    if not path.is_relative_to(artifact_root()):
        raise ValueError("outputs must remain below REFREWARD_ARTIFACT_ROOT")
    return path


def device_setup(device):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    if device == "cuda":
        if not os.environ.get("CUDA_VISIBLE_DEVICES") or not torch.cuda.is_available():
            raise RuntimeError("explicitly choose CUDA_VISIBLE_DEVICES before GPU work")
        torch.cuda.set_per_process_memory_fraction(float(
            os.environ.get("REFREWARD_CUDA_MEMORY_FRACTION", ".8")))
        torch.cuda.reset_peak_memory_stats()
    return torch.device(device)
