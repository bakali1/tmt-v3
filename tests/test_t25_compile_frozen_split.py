"""Dynamo capture, split precision and prototype decision checks."""

import inspect

import pytest

from test_t2_split_trunk import ROOT, _case, runner, torch


@pytest.mark.parametrize("mixed", [False, True])
def test_lower_fullgraph(mixed):
    from torch._dynamo.testing import CompileCounter

    model, stack, ids = _case(mixed)
    counter = CompileCounter()
    lower = torch.compile(
        runner._LowerTrunk(model, 6, seq_len=32), backend=counter, fullgraph=True,
    )
    base = [(p, p.detach().clone()) for p in model.parameters() if not p.requires_grad]
    upper = runner._UpperLoss(model, 6)
    for step in range(3):
        x = ids.roll(step, 1)
        y = x.roll(-1, 1)
        stack.set_step(step)
        with torch.autocast("cpu", dtype=torch.float16):
            keys, hidden = stack.frozen_split(model, x, 6, lower_trunk=lower)
        eager_keys, eager_hidden = stack.frozen_split(model, x, 6)
        assert hidden.dtype == keys.dtype == torch.float32 and not hidden.requires_grad
        assert torch.equal(hidden, eager_hidden)
        assert torch.equal(keys, eager_keys)
        assert torch.equal(keys, stack.extract_keys(model, x, layer=6))
        stack.proto_assign(eager_keys)
        assert torch.equal(stack.proto_assign(keys, update=False),
                           stack.proto_assign(eager_keys, update=False))
        params = list(stack.blocks.parameters())
        reference = torch.autograd.grad(runner._token_loss(model(x), y), params)
        for residual in (eager_hidden, hidden):
            grads = torch.autograd.grad(upper(residual, y), params)
            assert max((a - b).abs().max().item() for a, b in zip(grads, reference)) == 0.0
    assert counter.frame_count == 1
    upper(hidden, y).backward()
    torch.optim.AdamW(params).step()
    assert all(p.grad is None and torch.equal(p, old) for p, old in base)
    print(f"mixed={mixed} graphs=1 breaks=0 recompiles=0 grad_diff=0 frozen_delta=0 flips=0")

    prefix = model.blocks[5].block.qkv
    weight = next(prefix.parameters())
    weight.requires_grad_(True)
    assert stack.frozen_split(model, ids, 6, lower_trunk=lower) is None
    weight.requires_grad_(False)
    with prefix.register_forward_hook(lambda *_: None):
        assert stack.frozen_split(model, ids, 6, lower_trunk=lower) is None
    prefix.half()
    assert stack.frozen_split(model, ids, 6, lower_trunk=lower) is None


def test_probe_boundary_and_defaults():
    model, stack, ids = _case()
    assert runner.build_parser().parse_args(["--mode", "cl_eval"]).lower_trunk_fp16 is False
    assert inspect.signature(stack.frozen_split).parameters["lower_trunk_fp16"].default is False
    with pytest.raises(ValueError, match="compiled"):
        stack.frozen_split(model, ids, 6, lower_trunk_fp16=True)
    with pytest.raises(ValueError, match="--compile"):
        runner.main(["--mode", "cl_eval", "--lower-trunk-fp16"])
    axis = torch.zeros_like(stack.extract_keys(model, ids, layer=6)[0])
    axis[0] = 1
    stack.seed_proto_centroid(0, axis)

    def key(sim):
        return (sim * axis + (1 - sim**2)**0.5 * axis.roll(1))[None]

    for sim, flips in [(0.19999, 1), (0.20, 0), (0.20001, 0)]:
        report = runner.probe_lower_trunk_fp16_routing_parity(
            stack.router, key(sim), key(0.20001),
        )
        assert report["threshold_flips"] == report["routing_flips"] == flips
        assert report["fp32_margins"][0] == pytest.approx(sim - 0.20, abs=1e-7)
    assert stack.router.proto_filled.sum().item() == 1


def test_phase4a_probe():
    paths = sorted((ROOT / "data/phase4a").glob("*.txt"))
    if not paths:
        pytest.skip("Phase 4a data unavailable")
    model, stack, ids = _case()
    lower = torch.compile(runner._LowerTrunk(model, 6, seq_len=32), backend="eager", fullgraph=True)
    stack.seed_proto_centroid(0, stack.extract_keys(model, ids, layer=6)[0])
    for path in paths:
        flips = crossings = 0
        for raw in runner.ce_ruler._split_slices(path.read_bytes(), 16, 127):
            x = torch.tensor(list(raw)).reshape(4, 32)
            exact = stack.extract_keys(model, x, layer=6)
            amp, _ = stack.frozen_split(model, x, 6, lower_trunk=lower, lower_trunk_fp16=True)
            assert amp.dtype == torch.float32
            assert torch.equal(exact, stack.extract_keys(model, x, layer=6))
            report = runner.probe_lower_trunk_fp16_routing_parity(stack.router, exact, amp)
            assert len(report["fp16_margins"]) == len(x)
            flips += report["routing_flips"]
            crossings += report["threshold_flips"]
        print(path.name, "slices=16", f"routing_flips={flips} threshold_flips={crossings}")
