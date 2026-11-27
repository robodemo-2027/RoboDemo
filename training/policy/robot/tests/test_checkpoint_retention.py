"""Tiny synthetic CPU saves; no production checkpoints or GPU operations."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from demottt.config import load_config, validate_config
from demottt.training.checkpoint_retention import retain_training_checkpoints
from demottt.training.state_checkpoint import load_training_state, save_training_state, validate_checkpoint
from test_state_checkpoint import assert_equal, make_trainer, step


CONTRACT = {"fixture": "retention-only"}


def trainer_at(root, every=10000):
    trainer = make_trainer(root)
    trainer.config = SimpleNamespace(trainer={"checkpoint_keep_last": 1, "checkpoint_keep_every": every})
    return trainer


def save_at(trainer, reported_step):
    # Step labels exercise production intervals using tiny synthetic CPU saves.
    step(trainer)
    trainer.completed_steps = reported_step
    trainer.batches_in_epoch = 1
    return save_training_state(trainer, contract=CONTRACT)


def files(root):
    return {path.name: sorted(item.name for item in path.iterdir())
            for path in Path(root).glob("steps_*")}


@pytest.mark.parametrize("interval,every", [(2000, 10000), (5000, 10000), (5000, 50000)])
def test_only_latest_full_and_milestone_weights_remain(tmp_path, interval, every):
    trainer = trainer_at(tmp_path, every)
    for number in range(interval, 110001, interval):
        latest = save_at(trainer, number)
        expected = {f"steps_{n}" for n in range(every, number, every)} | {f"steps_{number}"}
        assert set(files(tmp_path)) == expected
        assert [p.parent for p in tmp_path.glob("steps_*/optimizer.pt")] == [latest]
        assert [p.parent for p in tmp_path.glob("steps_*/rank_0000.pt")] == [latest]
        for milestone in expected - {latest.name}:
            assert files(tmp_path)[milestone] == ["WEIGHTS_ONLY.json", "pytorch_model.pt"]
        validate_checkpoint(latest, contract=CONTRACT, world_size=1)


@pytest.mark.parametrize("source_step,next_step", [(85000, 86000), (90000, 92000)])
def test_existing_5k_source_rolls_into_new_2k_saves(tmp_path, source_step, next_step):
    source = save_at(trainer_at(tmp_path / "original"), source_step)
    resumed = trainer_at(tmp_path / "resumed")
    load_training_state(resumed, source, contract=CONTRACT)
    latest = save_at(resumed, next_step)
    validate_checkpoint(latest, contract=CONTRACT, world_size=1)
    if source_step % 10000:
        assert not source.exists()
    else:
        assert sorted(item.name for item in source.iterdir()) == ["WEIGHTS_ONLY.json", "pytorch_model.pt"]
    newest = save_at(resumed, next_step + 2000)
    assert not latest.exists()
    assert [p.parent for p in (tmp_path / "resumed").glob("steps_*/optimizer.pt")] == [newest]


@pytest.mark.parametrize("every", [10000, 50000])
def test_latest_milestone_keeps_adam_until_a_newer_save(tmp_path, every):
    trainer = trainer_at(tmp_path, every)
    milestone = save_at(trainer, every)
    assert (milestone / "optimizer.pt").exists()
    weights = torch.load(milestone / "pytorch_model.pt", weights_only=True)
    save_at(trainer, every + 5000)
    assert not (milestone / "optimizer.pt").exists()
    assert_equal(weights, torch.load(milestone / "pytorch_model.pt", weights_only=True))
    marker = json.loads((milestone / "WEIGHTS_ONLY.json").read_text())
    assert marker["step"] == every and marker["resumable"] is False


def test_failed_new_save_never_prunes_previous_complete_state(tmp_path, monkeypatch):
    trainer = trainer_at(tmp_path)
    old = save_at(trainer, 45000)
    import demottt.training.state_checkpoint as module
    original = module.save_weights_atomic

    def fail_optimizer(value, path):
        if path.name == "optimizer.pt":
            raise OSError("synthetic checkpoint write failure")
        return original(value, path)

    monkeypatch.setattr(module, "save_weights_atomic", fail_optimizer)
    with pytest.raises(RuntimeError, match="synthetic checkpoint write failure"):
        save_at(trainer, 50000)
    validate_checkpoint(old, contract=CONTRACT, world_size=1)
    assert not (tmp_path / "steps_50000").exists()


def test_latest_corruption_blocks_all_deletion(tmp_path):
    trainer = make_trainer(tmp_path)
    old = save_at(trainer, 45000)
    latest = save_at(trainer, 50000)
    (latest / "optimizer.pt").write_bytes(b"synthetic corruption")
    with pytest.raises(ValueError, match="checksum"):
        retain_training_checkpoints([old, latest], latest, every=50000,
                                    contract=CONTRACT, world_size=1)
    validate_checkpoint(old, contract=CONTRACT, world_size=1)


def test_does_not_scan_unregistered_runs_or_checkpoints(tmp_path):
    unrelated = save_at(make_trainer(tmp_path / "unrelated"), 5000)
    trainer = trainer_at(tmp_path / "owned")
    save_at(trainer, 5000)
    save_at(trainer, 10000)
    validate_checkpoint(unrelated, contract=CONTRACT, world_size=1)
    assert set(files(tmp_path / "owned")) == {"steps_10000"}


def test_unexpected_file_blocks_retention_without_deleting_it(tmp_path):
    trainer = trainer_at(tmp_path)
    old = save_at(trainer, 45000)
    (old / "operator-note.txt").write_text("independent synthetic file\n")
    with pytest.raises(RuntimeError, match="Unexpected files"):
        save_at(trainer, 50000)
    assert (old / "operator-note.txt").read_text() == "independent synthetic file\n"
    validate_checkpoint(old, contract=CONTRACT, world_size=1)
    validate_checkpoint(tmp_path / "steps_50000", contract=CONTRACT, world_size=1)


def test_explicit_resume_source_is_pruned_only_after_new_save(tmp_path):
    original = trainer_at(tmp_path / "original")
    source = save_at(original, 45000)
    resumed = trainer_at(tmp_path / "resumed")
    load_training_state(resumed, source, contract=CONTRACT)
    validate_checkpoint(source, contract=CONTRACT, world_size=1)
    latest = save_at(resumed, 50000)
    assert not source.exists()
    validate_checkpoint(latest, contract=CONTRACT, world_size=1)


@pytest.mark.parametrize("every", [10000, 50000])
def test_milestone_resume_source_becomes_weights_only(tmp_path, every):
    original = trainer_at(tmp_path / "original", every)
    source = save_at(original, every)
    resumed = trainer_at(tmp_path / "resumed", every)
    load_training_state(resumed, source, contract=CONTRACT)
    save_at(resumed, every + 5000)
    assert files(source.parent) == {f"steps_{every}": ["WEIGHTS_ONLY.json", "pytorch_model.pt"]}
    with pytest.raises(ValueError, match="Milestone weights"):
        validate_checkpoint(source, contract=CONTRACT, world_size=1)


def test_symlink_candidate_is_never_deleted(tmp_path):
    trainer = make_trainer(tmp_path / "owned")
    old = save_at(trainer, 45000)
    latest = save_at(trainer, 50000)
    alias = tmp_path / "steps_45000"
    alias.symlink_to(old, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        retain_training_checkpoints([alias, latest], latest, every=50000,
                                    contract=CONTRACT, world_size=1)
    validate_checkpoint(old, contract=CONTRACT, world_size=1)


def test_cleanup_error_does_not_destroy_new_full_state(tmp_path, monkeypatch):
    trainer = trainer_at(tmp_path)
    old = save_at(trainer, 50000)
    original = Path.unlink

    def fail_unlink(path, *args, **kwargs):
        if path == old / "optimizer.pt":
            raise OSError("synthetic deletion failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_unlink)
    with pytest.raises(RuntimeError, match="synthetic deletion failure"):
        save_at(trainer, 55000)
    validate_checkpoint(tmp_path / "steps_55000", contract=CONTRACT, world_size=1)
    with pytest.raises(ValueError, match="Milestone weights"):
        validate_checkpoint(old, contract=CONTRACT, world_size=1)


def test_finalizing_without_updates_reuses_loaded_checkpoint(tmp_path):
    original = trainer_at(tmp_path / "original")
    source = save_at(original, 50000)
    resumed = trainer_at(tmp_path / "resumed")
    load_training_state(resumed, source, contract=CONTRACT)
    assert resumed._last_full_checkpoint_step == 50000
    assert resumed._last_full_checkpoint_path == source
    resumed.full_state_checkpoints = True
    resumed.config = SimpleNamespace(
        trainer=SimpleNamespace(skip_final_checkpoint=False), output_dir=tmp_path / "resumed",
    )
    resumed._save_checkpoint = Mock(side_effect=AssertionError("Duplicate save"))
    resumed.writer = SimpleNamespace(close=Mock())
    resumed.maintenance = SimpleNamespace(run=lambda _label, action: action(), close=Mock())
    source_file = Path(__file__).resolve().parents[1] / "src/demottt/training/trainer.py"
    tree = ast.parse(source_file.read_text())
    trainer_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VLATrainer")
    method = next(node for node in trainer_class.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_finalize_training")
    namespace = {"Path": Path, "json": json, "logger": SimpleNamespace(info=Mock())}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source_file), "exec"), namespace)
    namespace["_finalize_training"](resumed)
    result = json.loads((tmp_path / "resumed/final_checkpoint.json").read_text())
    assert result["checkpoint"] == str(source)
    assert not list((tmp_path / "resumed").glob("steps_*"))
    assert not (tmp_path / "resumed/final_model").exists()
    validate_checkpoint(source, contract=CONTRACT, world_size=1)


@pytest.mark.parametrize("last,every", [(2, 50000), (1, 0), (1, 51000), (0, 50000)])
def test_invalid_full_state_retention_rejected(last, every, monkeypatch):
    from demottt.data.imitationgame import SAMPLER_HASH
    monkeypatch.setenv("DEMOTTT_SAMPLER_HASH", SAMPLER_HASH)
    base = Path(__file__).resolve().parents[3]
    config = load_config(base / "configs/c15-wo.yaml")
    config.trainer.checkpoint_keep_last = last
    config.trainer.checkpoint_keep_every = every
    with pytest.raises(ValueError, match="retention"):
        validate_config(config)
