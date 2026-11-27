import pytest
import torch

from demottt.data.transitions import endpoint_steps, executed_action


def step(index):
    return {"state": torch.full((60,), index), "action": torch.full((30, 60), index + 10), "frame_index": index}


def test_endpoint_alignment_never_uses_current_target_action():
    original = [step(0), step(1), step(2)]
    writers = endpoint_steps(original, None)
    assert writers[0]["motion_ttt_writer_valid"] is False
    assert torch.equal(writers[1]["state"], original[1]["state"])
    assert writers[1]["action"][0, 0] == 10
    assert writers[2]["action"][0, 0] == 11
    assert original[1]["action"][0, 0] == 11


def test_continuation_uses_preceding_window_action_at_current_endpoint():
    writers = endpoint_steps([step(8), step(9)], step(7))
    assert writers[0]["frame_index"] == 8
    assert writers[0]["action"][0, 0] == 17
    assert writers[1]["action"][0, 0] == 18


@pytest.mark.parametrize("bad", [torch.empty(0, 60), torch.zeros(59), torch.full((60,), float("nan"))])
def test_invalid_executed_feedback_is_rejected(bad):
    with pytest.raises(ValueError):
        executed_action(bad)


def test_stride_selects_last_executed_action_not_the_whole_prediction():
    actions = torch.arange(180).reshape(3, 60)
    assert torch.equal(executed_action(actions, stride=2), actions[1].float())
