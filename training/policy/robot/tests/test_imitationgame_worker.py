"""Worker packing must not invent cameras or change action/state contracts."""

import numpy as np
import pytest
import torch
from torch import nn

from demottt.data.imitationgame_worker import ImitationGameWorkerCollator
from demottt.models.imitationgame import ImitationGamePolicy


def bare_policy():
    policy = ImitationGamePolicy.__new__(ImitationGamePolicy)
    nn.Module.__init__(policy)
    policy.action_length = 30
    policy.source_width = 60
    policy.source_indices = policy.slot_indices = list(range(60))
    policy.state_source_indices = policy.state_slot_indices = list(range(60))
    policy.use_source_state = True
    return policy


def examples():
    output = []
    for task in ("Stir the soup", "Pick the apple and put it in the basket"):
        steps = []
        for time in range(8):
            mask = np.zeros((30, 60), np.int32)
            mask[:30 - time, :16] = 1
            steps.append({
                "image": [np.full((32, 48, 3), time, np.uint8)], "lang": task,
                "action": np.arange(30 * 60, dtype=np.float32).reshape(30, 60) / 1000,
                "action_mask": mask, "state": np.zeros((1, 60), np.float32),
            })
        output.append({"trajectory": steps, "demonstration": [{"image": [steps[0]["image"][0]]}] * 48})
    return output


def test_worker_payloads_match_policy_and_preserve_timestep_major_order():
    batch = examples()
    flat = [example["trajectory"][t] for t in range(8) for example in batch]
    expected = bare_policy()._build_samples(flat, training=True)
    recorded = []

    class Recorder:
        last_selected_indices = []

        def __call__(self, samples, training):
            assert training
            recorded.extend(samples)
            self.last_selected_indices = list(range(len(samples)))
            return {"action": torch.stack([sample["action"] for sample in samples])}

    worker = ImitationGameWorkerCollator("unused", 32768, 1, prepare_auxiliary=False)
    worker._packed_collator = Recorder()
    result = worker(batch)
    assert result["motion_ttt_worker_ego"].main_selected_indices == list(range(16))
    for actual, target in zip(recorded, expected, strict=True):
        for key in target:
            if torch.is_tensor(target[key]):
                assert torch.equal(actual[key], target[key]), key
            elif key != "messages":
                assert actual[key] == target[key], key
        for actual_message, target_message in zip(actual["messages"], target["messages"], strict=True):
            assert actual_message["role"] == target_message["role"]
            for actual_block, target_block in zip(actual_message["content"], target_message["content"], strict=True):
                if actual_block["type"] == "image":
                    np.testing.assert_array_equal(actual_block["image"], target_block["image"])
                else:
                    assert actual_block == target_block


def test_worker_rejects_fabricated_wrist_views():
    step = examples()[0]["trajectory"][0]
    step["image"] = step["image"] * 3
    with pytest.raises(ValueError, match="one actual camera"):
        ImitationGameWorkerCollator._main_messages(step, 30)
