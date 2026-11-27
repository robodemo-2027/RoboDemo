"""Per-rank allocator evidence without collecting or synchronizing other ranks."""

import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

import torch


def cuda_memory_snapshot(device=None):
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    stats = torch.cuda.memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "cuda_available": True,
        "allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
        "device_free_gib": free / 2**30,
        "device_total_gib": total / 2**30,
        "allocator_retries": stats.get("num_alloc_retries", 0),
        "allocator_ooms": stats.get("num_ooms", 0),
        "inactive_split_gib": stats.get("inactive_split_bytes.all.current", 0) / 2**30,
    }


def record_cuda_memory(output_dir, *, rank, step, phase, device=None):
    snapshot = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "rank": int(rank),
        "step": int(step),
        "phase": phase,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        **cuda_memory_snapshot(device),
    }
    path = Path(output_dir) / f"cuda_memory_rank{rank}.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(snapshot) + "\n")
    return snapshot
