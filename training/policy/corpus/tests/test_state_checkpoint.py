"""Synthetic CPU checkpoint tests. No models, robots or provider calls."""

import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from demottt.memory.ttt import FastWeights
from demottt.training.state_checkpoint import (
    capture_rng, capture_tbptt, load_training_state, restore_rng, restore_tbptt,
    save_training_state, validate_checkpoint,
)


class SyntheticLayer:
    def __init__(self):
        self._training_execution_states = {"episode": FastWeights(*(torch.ones(1) for _ in range(4)))}
        self._training_execution_ages = {"episode": 3}
        self._training_execution_next_chunks = {"episode": 4}
        self.last_execution_age = torch.tensor(3)

    def reset_training_execution_state(self):
        self._training_execution_states.clear()
        self._training_execution_ages.clear()
        self._training_execution_next_chunks.clear()


class SyntheticModel(nn.Linear):
    def __init__(self):
        super().__init__(3, 2)
        self.motion_ttt = SimpleNamespace(_context=None, layers=[SyntheticLayer()])


def make_trainer(path):
    torch.manual_seed(7)
    model = SyntheticModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: 1 - n / 100)
    Path(path).mkdir(parents=True, exist_ok=True)
    accelerator = SimpleNamespace(
        device=torch.device("cpu"), process_index=0, num_processes=1, scaler=None,
        unwrap_model=lambda m: m, get_state_dict=lambda m: m.state_dict(),
    )
    return SimpleNamespace(
        model=model, optimizer=optimizer, lr_scheduler=scheduler, accelerator=accelerator,
        maintenance=SimpleNamespace(group=None), checkpoint_dir=path, completed_steps=0,
        vla_epoch_count=0, batches_in_epoch=0, vla_train_dataloader=list(range(20)),
    )


def step(trainer):
    loss = trainer.model(torch.randn(4, 3)).square().mean()
    loss.backward()
    trainer.optimizer.step()
    trainer.lr_scheduler.step()
    trainer.optimizer.zero_grad()
    trainer.completed_steps += 1
    trainer.batches_in_epoch += 1
    return loss.detach()


def assert_equal(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b)
    else:
        assert left == right


def test_model_adam_scheduler_rng_resume_matches_uninterrupted(tmp_path):
    trainer = make_trainer(tmp_path / "continuous")
    for _ in range(3):
        step(trainer)
    checkpoint = save_training_state(trainer, contract={"synthetic": True})
    saved_adam = copy.deepcopy(trainer.optimizer.state_dict())
    expected_loss = step(trainer)
    expected_model = copy.deepcopy(trainer.model.state_dict())
    expected_adam = copy.deepcopy(trainer.optimizer.state_dict())
    expected_scheduler = copy.deepcopy(trainer.lr_scheduler.state_dict())
    restored = make_trainer(tmp_path / "restored")
    load_training_state(restored, checkpoint, contract={"synthetic": True})
    assert restored.completed_steps == restored.batches_in_epoch == 3
    assert_equal(saved_adam, restored.optimizer.state_dict())
    restore_rng(restored.pending_resume_rng, torch.device("cpu"))
    assert torch.equal(expected_loss, step(restored))
    assert_equal(expected_model, restored.model.state_dict())
    assert_equal(expected_adam, restored.optimizer.state_dict())
    assert_equal(expected_scheduler, restored.lr_scheduler.state_dict())


def test_rng_roundtrip_includes_python_numpy_and_torch():
    state = capture_rng(torch.device("cpu"))
    expected = (random.random(), np.random.random(), torch.rand(2))
    restore_rng(state, torch.device("cpu"))
    assert expected[:2] == (random.random(), np.random.random())
    assert torch.equal(expected[2], torch.rand(2))


def test_tbptt_restored_per_episode_without_graph():
    model = SyntheticModel()
    state = capture_tbptt(model)
    model.motion_ttt.layers[0].reset_training_execution_state()
    restore_tbptt(model, state, torch.device("cpu"))
    layer = model.motion_ttt.layers[0]
    assert layer._training_execution_next_chunks == {"episode": 4}
    assert layer._training_execution_ages == {"episode": 3}
    assert all(not t.requires_grad for t in layer._training_execution_states["episode"])


def test_tbptt_checkpoint_refuses_live_context():
    model = SyntheticModel()
    model.motion_ttt._context = object()
    with pytest.raises(RuntimeError, match="boundary"):
        capture_tbptt(model)


@pytest.mark.parametrize("field", ["pytorch_model.pt", "optimizer.pt", "scheduler.pt", "rank_0000.pt"])
def test_incomplete_checkpoint_rejected(tmp_path, field):
    trainer = make_trainer(tmp_path)
    step(trainer)
    checkpoint = save_training_state(trainer, contract={})
    (checkpoint / field).unlink()
    with pytest.raises((ValueError, OSError)):
        validate_checkpoint(checkpoint, contract={}, world_size=1)


def test_corrupt_checkpoint_rejected(tmp_path):
    trainer = make_trainer(tmp_path)
    step(trainer)
    checkpoint = save_training_state(trainer, contract={})
    path = checkpoint / "optimizer.pt"
    with path.open("r+b") as handle:
        handle.write(b"INVALID")
    with pytest.raises(ValueError, match="checksum"):
        validate_checkpoint(checkpoint, contract={}, world_size=1)


@pytest.mark.parametrize("contract,world", [({"other": True}, 1), ({}, 2)])
def test_changed_contract_or_world_rejected(tmp_path, contract, world):
    trainer = make_trainer(tmp_path)
    step(trainer)
    checkpoint = save_training_state(trainer, contract={})
    with pytest.raises(ValueError, match="contract/world"):
        validate_checkpoint(checkpoint, contract=contract, world_size=world)


def test_empty_adam_does_not_publish_complete_checkpoint(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.completed_steps = 1
    with pytest.raises(RuntimeError, match="empty Adam"):
        save_training_state(trainer, contract={})
    assert not (tmp_path / "steps_1").exists()
    assert not list(tmp_path.rglob("COMPLETE.json"))


def test_all_checkpoints_retained_and_existing_protected(tmp_path):
    trainer = make_trainer(tmp_path)
    for _ in range(5):
        step(trainer)
        save_training_state(trainer, contract={})
    assert len(list(tmp_path.glob("steps_*"))) == 5
    with pytest.raises(RuntimeError, match="already exists"):
        save_training_state(trainer, contract={})


def test_optimizer_parameter_order_checked(tmp_path):
    trainer = make_trainer(tmp_path / "original")
    step(trainer)
    checkpoint = save_training_state(trainer, contract={})
    restored = make_trainer(tmp_path / "restored")
    restored.optimizer = torch.optim.AdamW(list(reversed(list(restored.model.parameters()))), lr=0.01)
    with pytest.raises(RuntimeError, match="parameter order"):
        load_training_state(restored, checkpoint, contract={})


def test_atomic_commit_has_complete_file_inventory(tmp_path):
    trainer = make_trainer(tmp_path)
    step(trainer)
    checkpoint = save_training_state(trainer, contract={})
    metadata = json.loads((checkpoint / "COMPLETE.json").read_text())
    assert metadata["resume_kind"] == "model_adam_scheduler_rng_data_cursor_tbptt"
    assert set(metadata["files"]) == {"pytorch_model.pt", "optimizer.pt", "scheduler.pt", "rank_0000.pt"}
    assert not list(tmp_path.glob("*.partial"))


def test_immediate_restore_tensor_verification(tmp_path):
    trainer = make_trainer(tmp_path / "original")
    step(trainer)
    checkpoint = save_training_state(trainer, contract={})
    restored = make_trainer(tmp_path / "restored")
    load_training_state(restored, checkpoint, contract={}, verify_tensors=True)
    receipt = json.loads((tmp_path / "restore-verification-rank0000.json").read_text())
    assert receipt["all_saved_tensors_equal"]
    assert receipt["tensor_counts"]["pytorch_model.pt"] == 2
    assert receipt["tensor_counts"]["optimizer.pt"] == 6
