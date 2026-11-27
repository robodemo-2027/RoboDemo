"""CPU-only regression coverage for OOM evidence and durable weight saves."""

import json
from unittest.mock import patch

import pytest
import torch

from demottt.training.checkpoint import retain_owned_checkpoints, save_weights_atomic
from demottt.training.diagnostics import cuda_memory_snapshot, record_cuda_memory


def test_checkpoint_roundtrip_and_existing_file_protection(tmp_path):
    path = tmp_path / "weights.pt"
    state = {"weight": torch.tensor([1.0, 2.0])}
    save_weights_atomic(state, path)
    assert torch.equal(torch.load(path, weights_only=True)["weight"], state["weight"])
    with pytest.raises(FileExistsError):
        save_weights_atomic({"weight": torch.zeros(2)}, path)
    assert torch.equal(torch.load(path, weights_only=True)["weight"], state["weight"])


def test_failed_save_does_not_publish_or_leave_partial_checkpoint(tmp_path):
    path = tmp_path / "weights.pt"
    with patch("demottt.training.checkpoint.torch.save", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            save_weights_atomic({"weight": torch.ones(1)}, path)
    assert list(tmp_path.iterdir()) == []


def test_retention_only_deletes_registered_checkpoints(tmp_path):
    unrelated = tmp_path / "steps_1_pytorch_model.pt"
    unrelated.write_text("preexisting")
    paths = [tmp_path / f"steps_{step}_pytorch_model.pt" for step in (200, 400, 600, 800)]
    for path in paths:
        path.write_text("owned")
    retain_owned_checkpoints(paths, 3)
    assert len(paths) == 3
    assert not (tmp_path / "steps_200_pytorch_model.pt").exists()
    assert unrelated.read_text() == "preexisting"
    retain_owned_checkpoints(paths, 0)
    assert len(paths) == 3
    with pytest.raises(ValueError):
        retain_owned_checkpoints(paths, -1)


def test_cpu_diagnostics_do_not_initialize_cuda(tmp_path):
    with patch("torch.cuda.is_available", return_value=False), patch("torch.cuda.memory_stats") as stats:
        result = record_cuda_memory(tmp_path, rank=2, step=697, phase="oom")
    stats.assert_not_called()
    saved = json.loads((tmp_path / "cuda_memory_rank2.jsonl").read_text())
    assert result == saved
    assert saved["rank"] == 2 and saved["step"] == 697
    assert saved["cuda_available"] is False and saved["phase"] == "oom"


def test_memory_snapshot_includes_driver_headroom_and_allocator_retries():
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.memory_stats", return_value={"num_alloc_retries": 7, "num_ooms": 1}),
        patch("torch.cuda.mem_get_info", return_value=(3 * 2**30, 95 * 2**30)),
        patch("torch.cuda.memory_allocated", return_value=80 * 2**30),
        patch("torch.cuda.memory_reserved", return_value=84 * 2**30),
        patch("torch.cuda.max_memory_allocated", return_value=82 * 2**30),
        patch("torch.cuda.max_memory_reserved", return_value=85 * 2**30),
    ):
        result = cuda_memory_snapshot(2)
    assert result["device_free_gib"] == 3
    assert result["reserved_gib"] == 84 and result["peak_reserved_gib"] == 85
    assert result["allocator_retries"] == 7 and result["allocator_ooms"] == 1
