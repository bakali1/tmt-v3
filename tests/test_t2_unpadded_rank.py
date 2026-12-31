"""Stage rank dispatch contracts for resident mixed-rank blocks."""

import pytest

torch = pytest.importorskip("torch")

from test_mixed_rank_dispatch import _build_mixed, _randomize_adapters  # noqa: E402
from tmt3.moe.experts import _MixedRankBlockExperts  # noqa: E402


def _block(rank=16):
    block = _MixedRankBlockExperts(
        32, 64, 4, (32, rank, rank, rank), (64, 16, 24, 32), ("qkv_q",)
    )
    generator = torch.Generator().manual_seed(12)
    with torch.no_grad():
        for name, param in block.named_parameters():
            if "_B" in name:
                param.normal_(std=0.05, generator=generator)
    return block


@pytest.mark.parametrize("rank", [16, 12])
def test_stage_width_and_parity(rank, monkeypatch):
    block = _block(rank)
    x = torch.randn(4, 17, 32, generator=torch.Generator().manual_seed(9), requires_grad=True)
    weights = torch.tensor([[0.3], [0.5], [0.75], [1.0]], requires_grad=True)
    idx = torch.tensor([[3], [1], [2], [1]])
    widths = []
    einsum = torch.einsum

    def record(eq, left, right):
        widths.append(right.shape[2] if eq.startswith("bti") else right.shape[3])
        return einsum(eq, left, right)

    monkeypatch.setattr(torch, "einsum", record)

    def run():
        widths.clear()
        out = block.delta_for_target(x, "qkv_q", idx, weights)
        grads = torch.autograd.grad(out.square().sum(), (x, weights, *block.parameters()))
        return out, grads

    ref, ref_grads = run()
    assert widths == ([32, 32] if rank == 16 else [32, 32, 12, 12])
    block.set_active_experts([1, 2, 3])
    out, grads = run()
    assert widths == [rank, rank]
    forward = (out - ref).abs().max().item()
    backward = max((a - b).abs().max().item() for a, b in zip(grads, ref_grads))
    print(f"rank={rank} max_abs_diff forward={forward} grad={backward}")
    assert forward <= 1e-6 and backward <= 1e-6


def test_mixed_stage_and_stale_hint():
    block = _block()
    args = (torch.ones(2, 3, 32), "qkv_q", torch.tensor([[0], [2]]), torch.ones(2, 1))
    expected = block.delta_for_target(*args)
    block.set_active_experts([2])
    with pytest.raises(IndexError):
        block.delta_for_target(*args)
    for stage in ([0, 2], None):
        block.set_active_experts(stage)
        assert block._active_rank_hint is None
        assert torch.equal(expected, block.delta_for_target(*args))


def test_fullgraph_rank_specializations_and_no_sync(monkeypatch):
    block = _block()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def forbidden(*args, **kwargs):
        pytest.fail("host read during dispatch")

    compiled = torch.compile(block.delta_for_target, backend=backend, fullgraph=True)
    x, weights = torch.ones(2, 3, 32), torch.ones(2, 1)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    for stage, count in [([1, 2], 1), ([3], 1), ([0], 2), ([2], 2), ([0], 2)]:
        idx = torch.tensor([[stage[0]], [stage[-1]]])
        block.set_active_experts(stage)
        for _ in range(3):
            args = (x, "qkv_q", idx, weights)
            assert torch.equal(compiled(*args), block.delta_for_target(*args))
            assert len(graphs) == count
    print(f"Dynamo graphs={len(graphs)} steady-state recompiles=0")


def test_stage_frozen_and_routing():
    model, stack = _build_mixed((32, 16, 16, 16))
    _randomize_adapters(model)
    stack.set_label_policy(2)
    ids = torch.arange(64).reshape(2, 32)
    frozen = {0, 1, 3}
    before = {i: stack.export_expert_state(i) for i in frozen}
    with torch.no_grad():
        expected = model(ids)
        routes = stack._top_idx.clone()
    for block in stack.blocks:
        block.set_active_experts([1, 2])
    optimizer = torch.optim.AdamW(stack.blocks.parameters(), lr=0.001)
    logits = model(ids)
    assert torch.equal(routes, stack._top_idx)
    torch.testing.assert_close(logits, expected, atol=1e-6, rtol=0)
    logits.square().mean().backward()
    assert stack.zero_locked_grads(frozen) > 0
    stack.protect_unselected(optimizer, selected={2}, locked=frozen)
    optimizer.step()
    stack.restore_unselected(optimizer)
    for i in frozen:
        for name, value in stack.export_expert_state(i).items():
            assert torch.equal(value, before[i][name])
