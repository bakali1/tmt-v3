"""Frozen Phase 3.5 prefix reuse and routing parity."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import run_phase35_upcycle as runner
from tmt3.cl import train
from tmt3.moe import experts
from tmt3.train import pretrain

torch = pytest.importorskip("torch")


def _case(mixed=False):
    torch.manual_seed(42)
    cfg = train.build_pretrain_config(
        substrate=dict(train.TINY_SUBSTRATE, n_layers=12), seq_len=32,
        batch_size=4, seed=42, out_dir="runs/test-t2",
    )
    model = pretrain.ArmModel(cfg)
    stack = experts.attach_adapter_moe(model, experts.ExpertConfig(
        n_experts=4 if mixed else 8, rank=12,
        expert_ranks=(32, 16, 16, 16) if mixed else None,
        split_layer=6, proto_layer=6, routing="proto", sim_threshold=0.20,
    ))
    # Exercise gradients through both factors, including normally zero B.
    with torch.no_grad():
        for p in stack.blocks.parameters():
            p.normal_(std=0.015)
    return model, stack, torch.randint(256, (4, 32))


@pytest.mark.parametrize("mixed", [False, True])
def test_single_pass_gradients_and_frozen_slots(mixed):
    model, stack, ids = _case(mixed)
    targets = ids.roll(-1, 1).numpy()
    keys = stack.extract_keys(model, ids, layer=6)
    stack.proto_assign(keys)
    reference = runner._forward_loss(model, ids.numpy(), targets, ids.device, False)
    reference.backward()
    grads = {name: p.grad.clone() for name, p in stack.blocks.named_parameters()}
    assert {int(name.split(".")[0]) for name in grads} == set(range(6))
    model.zero_grad(set_to_none=True)

    with patch.object(model.blocks[0], "forward", wraps=model.blocks[0].forward) as lower:
        pooled, hidden = stack.frozen_split(model, ids, 6)
        assert torch.equal(keys, pooled)
        assert not hidden.requires_grad and hidden.grad_fn is None
        selected = set(stack.proto_assign(pooled, update=False).flatten().tolist())
        loss = runner._forward_loss(
            runner._UpperLoss(model, 6), ids.numpy(), targets, ids.device, False,
            x_tensor=ids, split_hidden=hidden,
        )
        loss.backward()
        assert lower.call_count == 1
    assert torch.equal(loss, reference)
    diff = max((p.grad - grads[name]).abs().max().item()
               for name, p in stack.blocks.named_parameters())
    print(f"mixed={mixed} max_grad_diff={diff}")
    assert diff <= 1e-5
    base = [(p, p.detach().clone()) for p in model.parameters() if not p.requires_grad]
    locked = {min(selected)} if len(selected) > 1 else {max(set(range(stack.n_experts)) - selected)}
    snapshots = runner._snapshot_frozen_slots(stack, locked)
    params = list(stack.blocks.parameters())
    stepped, _ = runner._apply_freeze_step_guard(
        stack, torch.optim.AdamW(params), params, selected_union=selected,
        frozen_slots=locked, grad_clip=1.0,
    )
    assert stepped
    assert all(p.grad is None and torch.equal(p, before) for p, before in base)
    check = runner._verify_frozen_slots_unchanged(stack, snapshots)
    assert check["all_bit_equal"] and check["max_abs_diff"] == 0.0


@pytest.mark.parametrize("real", [False, True])
def test_fp32_boundary_under_amp(real):
    model, stack, ids = _case()
    if real:
        path = ROOT / "data/phase4a/t1.txt"
        if not path.exists():
            pytest.skip("Phase 4a data unavailable")
        with path.open("rb") as stream:
            ids = torch.tensor(list(stream.read(128))).reshape(4, 32)
    ref = stack.extract_keys(model, ids, layer=6)
    with torch.autocast("cpu", dtype=torch.float16):
        keys, hidden = stack.frozen_split(model, ids, 6)
    assert keys.dtype == hidden.dtype == torch.float32
    assert torch.equal(ref, keys)
    unit = torch.nn.functional.normalize(ref[0], dim=0)
    v = unit.roll(1)
    orth = torch.nn.functional.normalize(v - (v @ unit) * unit, dim=0)
    slots = []
    for sim in (0.19999, 0.20, 0.20001):
        centroid = sim * unit + (1 - sim**2)**0.5 * orth
        decisions = []
        for batch in (ref, keys):
            _, other, _ = _case()
            other.seed_proto_centroid(0, centroid)
            decisions.append(other.proto_assign(batch))
        assert torch.equal(*decisions)
        slots.append(decisions[0][0].item())
    assert slots[0] == 1 and slots[-1] == 0
    print(f"phase4a={real} routing_flips=0")


def test_guards_rechecked():
    model, stack, ids = _case()
    assert stack.frozen_split(object(), ids, 6) is None
    assert stack.frozen_split(model, ids, 5) is None
    for root in (model.frontend.embedding, model.blocks[5], model.norms[0],
                 model.mlps[4], model.mlp_norms[3], model.blocks[2].block.qkv):
        p = next(root.parameters())
        p.requires_grad_(True)
        assert stack.frozen_split(model, ids, 6) is None
        p.requires_grad_(False)
        handle = root.register_forward_hook(lambda *_: None)
        assert stack.frozen_split(model, ids, 6) is None
        handle.remove()
    assert stack.frozen_split(model, ids, 6) is not None


@pytest.mark.skipif(not hasattr(torch, "compile"), reason="requires Dynamo")
@pytest.mark.parametrize("mixed", [False, True])
def test_upper_fullgraph(mixed):
    from torch._dynamo.testing import CompileCounter

    model, stack, ids = _case(mixed)
    counter = CompileCounter()
    upper = torch.compile(
        runner._UpperLoss(model, 6, seq_len=ids.size(1)), backend=counter, fullgraph=True
    )
    for step in range(3):
        stack.set_step(step)
        keys, hidden = stack.frozen_split(model, ids.roll(step, 0), 6)
        assigned = stack.proto_assign(keys)
        upper(hidden, ids).backward()
        assert torch.equal(stack.last_router_output().top_idx, assigned)
        model.zero_grad(set_to_none=True)
    assert counter.frame_count == 1
