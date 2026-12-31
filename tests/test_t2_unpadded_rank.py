"""Stage rank dispatch contracts for resident mixed-rank blocks."""

import pytest

torch = pytest.importorskip("torch")

from test_mixed_rank_dispatch import _build_mixed, _randomize_adapters, _tiny_cfg  # noqa: E402
from tmt3.train import pretrain  # noqa: E402
from tmt3.moe.experts import ExpertConfig, attach_adapter_moe, _MixedRankBlockExperts  # noqa: E402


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
    stack.set_labels([2, 2])
    ids = torch.arange(64).reshape(2, 32)
    frozen = {0, 1, 3}
    before = {i: stack.export_expert_state(i) for i in frozen}
    with torch.no_grad():
        expected = model(ids)
        routes = stack._top_idx.clone()
    stack.set_label_policy(2)
    assert all(block._active_rank_hint == 16 for block in stack.blocks)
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


@pytest.mark.parametrize("expert", [True, False])
def test_bool_is_not_an_expert(expert):
    with pytest.raises(ValueError):
        _block().set_active_experts([expert])


def _proto_stack(ranks=(32, 16, 16, 16)):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = attach_adapter_moe(model, ExpertConfig(
        n_experts=len(ranks), max_experts=len(ranks), rank=16, alpha=32.0,
        expert_ranks=ranks, expert_alphas=tuple(2.0 * r for r in ranks),
        routing="proto", top_k=1, split_layer=1, proto_layer=1,
        sim_threshold=0.2, lock_at_stage_end=True, reserve_replay_slot=1,
        replay_sources=("fw_replay", "synth"),
    ))
    _randomize_adapters(model)
    return model, stack


@pytest.mark.parametrize("ranks", [(32, 16, 16, 16), (32,) + (12,) * 7])
def test_proto_training_and_eval_widths(monkeypatch, ranks):
    model, stack = _proto_stack(ranks)
    ids = torch.arange(64).reshape(2, 32)
    keys = torch.eye(32)
    widths = []
    einsum = torch.einsum

    def record(eq, *args, **kwargs):
        if eq == "bti,bkri->bktr":
            widths.append(args[1].shape[2])
        return einsum(eq, *args, **kwargs)

    monkeypatch.setattr(torch, "einsum", record)
    fallback = {32} if ranks[1] == 16 else {32, 12}

    def run(slot, expected, stage, update=True):
        idx = stack.proto_assign(keys[[slot, 1]], stage=stage, update=update,
                                 source=["task", "fw_replay"])
        stack.set_labels(torch.zeros(2, dtype=torch.long))
        assert idx.flatten().tolist() == [slot, 1]
        widths.clear()
        logits = model(ids)
        assert set(widths) == expected
        assert torch.equal(stack._top_idx, idx)
        if update and slot:
            stack.set_labels(None)
            reference = model(ids)
            assert torch.equal(stack._top_idx, idx)
            torch.testing.assert_close(logits, reference, atol=1e-6, rtol=0)

    run(0, fallback, "T1")
    stack.end_proto_stage("T1")
    assert stack.router.proto_locked[0]
    for slot, stage in [(2, "T2"), (3, "T3")]:
        run(slot, {ranks[1]}, stage)
        run(0, fallback, stage)  # Locked does not exclude a nearest winner.
        stack.end_proto_stage(stage)
    model.eval()
    run(3, fallback, "eval", update=False)
    assert stack.blocks[0]._active_rank_hint is None


def test_proto_compiled_route_reuse_and_override():
    _, stack = _proto_stack()
    keys = torch.eye(32)
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def forward(x):
        stack._route(x[:, 0])
        return stack.blocks[0].delta_for_target(
            x, "qkv_q", stack._top_idx, stack._top_weights
        )

    compiled = torch.compile(forward, backend=backend, fullgraph=True)
    x = keys[:2, None, :]
    for slot, count in [(0, 1), (2, 2), (3, 2), (2, 2), (0, 2), (3, 2)]:
        idx = stack.proto_assign(keys[[slot, 1]], source=["task", "synth"])
        stack.set_labels([0, 0])
        assert idx.flatten().tolist() == [slot, 1]
        for _ in range(2):
            assert torch.equal(compiled(x), forward(x))
            assert len(graphs) == count
    print(f"Proto Dynamo graphs={len(graphs)} steady-state recompiles=0")
    # The evaluator can install a different tensor with identical geometry.
    stack.router._proto_idx = torch.tensor([[0], [1]])
    actual = compiled(x)
    assert stack.blocks[0]._active_rank_hint is None
    assert torch.equal(actual, forward(x))


def test_dispatch_invalidation():
    model, stack = _proto_stack()
    keys = torch.eye(32)
    for reset in (
        lambda: stack.prepare_batch(2), lambda: stack.set_labels(None),
        lambda: stack.set_label_policy(2), lambda: stack.set_routing_mode("proto"),
        lambda: stack.restore_active_mask_(stack.active_mask.clone()),
        lambda: stack.restore_proto_state_({}), lambda: stack.deactivate_expert(3),
        lambda: stack.activate_expert(3), lambda: model(torch.arange(32)[None]),
    ):
        stack.proto_assign(keys[:2], source=["synth", "synth"])
        assert stack.blocks[0]._active_rank_hint == 16
        reset()
        assert stack.blocks[0]._active_rank_hint is None
    _, stack = _build_mixed((32, 16, 16, 16))
    stack.set_label_policy(3)
    assert stack.blocks[0]._active_rank_hint == 16
    stack.set_label_policy(-1)
    assert stack.blocks[0]._active_rank_hint is None


def test_pinned_top_two_still_gathers_other_ranks():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = attach_adapter_moe(model, ExpertConfig(
        n_experts=4, rank=16, expert_ranks=(32, 16, 16, 16),
        routing="oracle", top_k=2, split_layer=1,
    ))
    stack.set_label_policy(2)
    model(torch.arange(64).reshape(2, 32))
    assert stack.blocks[0]._active_rank_hint is None
    assert stack._top_idx.tolist() == [[0, 2], [0, 2]]


def test_stale_cuda_lookup_is_in_bounds():
    block = _block()
    block.set_active_experts([2])
    # Check the CUDA tables even on CPU-only workers.
    mapped = block._lookup_r16[torch.tensor([0, 2])]
    scales = block._stage_scales_r16[mapped]
    assert torch.isnan(scales[0]) and scales[1] == 1.5
    assert mapped.tolist() == [-1, 1]
    if torch.cuda.is_available():
        block.cuda()
        result = block.delta_for_target(
            torch.ones(2, 3, 32, device="cuda"), "qkv_q",
            torch.tensor([[0], [2]], device="cuda"), torch.ones(2, 1, device="cuda"),
        )
        assert torch.isnan(result[0]).all() and torch.isfinite(result[1]).all()
