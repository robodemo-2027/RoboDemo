"""A tiny synthetic CPU test, never an experiment or policy-quality measurement."""

import torch

from demottt.memory.dual import DualMemoryCore
from demottt.memory.ttt import TTTMLP


def run_smoke():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    memory = TTTMLP(hidden_size=16, num_heads=2, expansion=2, scan_backend="loop")
    core = DualMemoryCore(memory, gate_init=0.1)
    query = torch.randn(1, 4, 16)
    initial = memory.initial(1, "cpu")
    empty_response = memory.read(initial, query, role="execution", mode="dynamic_delta", baseline=initial)
    assert torch.count_nonzero(empty_response).item() == 0
    reference = torch.randn(1, 4, 3, 16, requires_grad=True)
    state, valid = core.full_reference_scan(reference)
    reference_copy = tuple(t.detach().clone() for t in state)
    residual = core.read_full_reference(state, query, reference_valid=valid)
    writer = torch.randn(1, 2, 16, requires_grad=True)
    execution = memory.update(initial, writer, role="execution")
    reference_conditioned = query + torch.tanh(core.retrieval_gate)[None, None] * residual
    output = reference_conditioned + torch.tanh(core.execution_gate)[None, None] * memory.read(
        execution, reference_conditioned, role="execution", mode="dynamic_delta", baseline=initial
    )
    output.square().mean().backward()
    assert reference.grad is not None and torch.isfinite(reference.grad).all()
    assert writer.grad is not None and torch.isfinite(writer.grad).all()
    assert all(torch.equal(a, b) for a, b in zip(state, reference_copy, strict=True))
    return {
        "kind": "synthetic_cpu_contract_test",
        "device": "cpu",
        "reference_states": 1,
        "phase_router": False,
        "reset_dynamic_delta_exactly_zero": True,
        "reference_unchanged_after_execution_write": True,
        "both_writer_gradients_finite": True,
        "policy_quality_measured": False,
    }
