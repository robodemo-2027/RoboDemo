import torch

from test_dit import DemoTTTDiT, _DiT, _context, _forward, _tbptt_context


def _endpoint_context(retrieval, writers, chunk):
    ctx = _tbptt_context(retrieval, writers, expected_age=chunk * 3, reset=chunk == 0, terminal=False)
    ctx.execution_alignment = "endpoint"
    ctx.execution_boundary_writers = writers[:, 0]
    ctx.execution_boundary_token_mask = torch.full((2, 3), chunk > 0, dtype=torch.bool)
    ctx.execution_boundary_time_mask = torch.full((2,), chunk > 0, dtype=torch.bool)
    ctx.execution_transition_writers = writers[:, 1:]
    return ctx


def test_endpoint_windows_match_one_causal_reference_scan():
    torch.manual_seed(888)
    config = dict(hidden_size=16, num_heads=2, expansion=2, gate_init=0.2, update_clip_ratio=None)
    model = DemoTTTDiT(_DiT(16), config)
    reference = DemoTTTDiT(_DiT(16), config)
    reference.load_state_dict(model.state_dict())
    retrieval = torch.randn(2, 4, 3, 16)
    first = torch.randn(2, 3, 3, 16, requires_grad=True)
    second = torch.randn(2, 3, 3, 16, requires_grad=True)
    _forward(model, _endpoint_context(retrieval, first, 0), torch.randn(12, 5, 16))
    layer = model.layers[0]
    assert set(layer._training_execution_ages.values()) == {2}
    assert all(t.grad_fn is None for state in layer._training_execution_states.values() for t in state)
    hidden = torch.randn(12, 5, 16)
    actual = _forward(model, _endpoint_context(retrieval, second, 1), hidden)
    assert set(layer._training_execution_ages.values()) == {5}
    ctx = _context(retrieval, second[:, 1:])
    ctx.execution_prefix_writers = torch.cat([first[:, 1:].detach(), second[:, :1]], dim=1)
    ctx.execution_prefix_token_mask = torch.ones(2, 3, 3, dtype=torch.bool)
    ctx.execution_prefix_time_mask = torch.ones(2, 3, dtype=torch.bool)
    expected = _forward(reference, ctx, hidden)
    assert torch.allclose(actual, expected, atol=3e-5, rtol=3e-5)
    actual.square().mean().backward()
    assert first.grad is None
    assert second.grad is not None and torch.isfinite(second.grad).all()
