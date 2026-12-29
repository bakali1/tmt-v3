"""Parity and contract tests for mixed-rank Adapter-MoE dispatch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from tmt3.cl import lora as lora_mod  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.moe import serving as moe_serving  # noqa: E402
from tmt3.train import pretrain  # noqa: E402


def _tiny_cfg(seed: int = 0, n_layers: int = 2):
    sub = dict(cl_train.TINY_SUBSTRATE)
    sub.update(
        {
            "d_model": 32,
            "d_ff": 64,
            "n_layers": n_layers,
            "window": 8,
            "chunk": 8,
            "n_heads": 4,
            "seq_len": 32,
        }
    )
    return cl_train.build_pretrain_config(
        substrate=sub,
        seq_len=32,
        batch_size=2,
        seed=seed,
        out_dir="/tmp/tmt_test_mixed_rank_dispatch",
        precision="fp32",
    )


def _build_mixed(ranks, *, seed: int = 0, n_layers: int = 2, split_layer: int = 1):
    torch.manual_seed(seed)
    model = pretrain.ArmModel(_tiny_cfg(seed=seed, n_layers=n_layers))
    base_scale = 32.0 / 16.0
    alphas = tuple(base_scale * float(rank) for rank in ranks)
    cfg = moe_experts.ExpertConfig(
        n_experts=len(ranks),
        max_experts=len(ranks),
        rank=16,
        alpha=32.0,
        expert_ranks=tuple(ranks),
        expert_alphas=alphas,
        routing="oracle",
        top_k=1,
        split_layer=split_layer,
        seed=seed,
    )
    stack = moe_experts.attach_adapter_moe(model, cfg)
    model.train()
    return model, stack


def _randomize_adapters(model, *, seed: int = 1234) -> None:
    """Make adapter weights non-zero so parity exercises the real delta."""

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.startswith("moe.") and "_B" in name:
                param.copy_(
                    torch.randn(param.shape, generator=generator) * 0.05
                )


def _copy_parameters(source, target) -> None:
    source_params = dict(source.named_parameters())
    target_params = dict(target.named_parameters())
    assert sorted(source_params) == sorted(target_params)
    with torch.no_grad():
        for name, param in target_params.items():
            param.copy_(source_params[name])


def _capture_full_step(model, route: int, *, seed: int = 7):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (2, 32), generator=generator)
    targets = torch.randint(0, 256, (2, 32), generator=generator)
    model.moe.set_label_policy(int(route))
    model.zero_grad(set_to_none=True)
    logits = model(ids)
    loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
    loss.backward()
    grads = {
        name: (None if param.grad is None else param.grad.detach().clone())
        for name, param in model.named_parameters()
    }
    return loss.detach().clone(), logits.detach().clone(), grads


@pytest.mark.parametrize(
    "ranks,expect_packed",
    [
        ((32, 16, 16, 16), True),
        ((16, 64, 64, 64), True),
        ((2, 4, 2, 4), False),
        ((8, 8, 16, 16), False),
    ],
)
def test_mixed_rank_packed_dispatch_bit_exact_full_forward_backward(
    ranks, expect_packed
):
    model_opt, stack_opt = _build_mixed(ranks, seed=5)
    _randomize_adapters(model_opt, seed=555)
    model_ref, stack_ref = _build_mixed(ranks, seed=5)
    _copy_parameters(model_opt, model_ref)
    for block in stack_ref.blocks:
        block.delta_for_target = block._delta_for_target_grouped

    for block in stack_opt.blocks:
        if hasattr(block, "_packed_dispatch"):
            assert block._packed_dispatch is expect_packed
    state_keys = list(model_opt.state_dict().keys())
    assert not any("_packed" in key or "_zero_" in key for key in state_keys)

    for route in range(len(ranks)):
        loss_opt, logits_opt, grads_opt = _capture_full_step(
            model_opt, route, seed=100 + route
        )
        loss_ref, logits_ref, grads_ref = _capture_full_step(
            model_ref, route, seed=100 + route
        )
        assert torch.equal(loss_opt, loss_ref), (ranks, route, "loss")
        assert torch.equal(logits_opt, logits_ref), (ranks, route, "logits")
        assert sorted(grads_opt) == sorted(grads_ref)
        for name in grads_opt:
            grad_opt = grads_opt[name]
            grad_ref = grads_ref[name]
            assert (grad_opt is None) == (grad_ref is None), (ranks, route, name)
            if grad_opt is not None:
                assert torch.equal(grad_opt, grad_ref), (ranks, route, name)
        if expect_packed:
            # Experts outside this rank group still receive non-None zero grads
            # (matching the per-group masked baseline).
            for block in stack_opt.blocks:
                for group in block._groups:
                    if route in group["experts"]:
                        continue
                    for name, param in group["params"].items():
                        assert param.grad is not None, (route, name)
                        assert float(param.grad.abs().max()) == 0.0, (route, name)


@pytest.mark.parametrize(
    "ranks", [(32, 16, 16, 16), (16, 64, 64, 64), (2, 4, 2, 4)]
)
@pytest.mark.parametrize("top_k", [1, 2])
def test_mixed_rank_block_delta_and_grads_bit_exact(ranks, top_k):
    base_scale = 32.0 / 16.0
    alphas = tuple(base_scale * float(rank) for rank in ranks)
    block_opt = moe_experts._MixedRankBlockExperts(
        32, 64, 4, ranks, alphas, lora_mod.LORA_TARGETS, seed=11
    )
    block_ref = moe_experts._MixedRankBlockExperts(
        32, 64, 4, ranks, alphas, lora_mod.LORA_TARGETS, seed=11
    )
    generator = torch.Generator().manual_seed(321)
    with torch.no_grad():
        for (name, param), (_, ref_param) in zip(
            block_opt.named_parameters(), block_ref.named_parameters()
        ):
            if "_B" in name:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
            ref_param.copy_(param)

    if top_k == 1:
        top_idx = torch.tensor([[0], [1], [2], [3]])
        top_weights = torch.tensor([[1.0], [0.5], [0.7], [0.9]])
    else:
        top_idx = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0]])
        top_weights = torch.tensor(
            [[0.7, 0.3], [0.4, 0.6], [0.8, 0.2], [0.1, 0.9]]
        )

    for target in lora_mod.LORA_TARGETS:
        in_dim = 64 if target == "down" else 32
        generator = torch.Generator().manual_seed(1000 + len(target))
        x = torch.randn(4, 17, in_dim, generator=generator, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()
        block_opt.zero_grad(set_to_none=True)
        block_ref.zero_grad(set_to_none=True)
        out_opt = block_opt.delta_for_target(x, target, top_idx, top_weights)
        out_ref = block_ref._delta_for_target_grouped(
            x_ref, target, top_idx, top_weights
        )
        assert torch.equal(out_opt, out_ref), (ranks, top_k, target)
        out_opt.square().sum().backward()
        out_ref.square().sum().backward()
        assert x.grad is not None and x_ref.grad is not None
        assert torch.equal(x.grad, x_ref.grad), (ranks, top_k, target, "x")
        for name, param in block_opt.named_parameters():
            ref_param = dict(block_ref.named_parameters())[name]
            assert (param.grad is None) == (ref_param.grad is None), (
                ranks,
                top_k,
                target,
                name,
            )
            if param.grad is not None:
                assert torch.equal(param.grad, ref_param.grad), (
                    ranks,
                    top_k,
                    target,
                    name,
                )


def test_mixed_rank_frozen_slots_immutable_with_packed_dispatch():
    model, stack = _build_mixed((32, 16, 16, 16), seed=3)
    _randomize_adapters(model, seed=99)
    frozen = {0, 1, 3}
    unlocked = 2
    snapshots = {expert: stack.export_expert_state(expert) for expert in frozen}
    unlocked_before = stack.export_expert_state(unlocked)
    pointers = {
        name: int(param.data_ptr())
        for name, param in model.named_parameters()
    }
    trainable = [
        param
        for name, param in model.named_parameters()
        if name.startswith("moe.") and param.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable, lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01
    )
    generator = torch.Generator().manual_seed(321)
    ids = torch.randint(0, 256, (2, 32), generator=generator)
    targets = torch.randint(0, 256, (2, 32), generator=generator)
    for _ in range(2):
        stack.set_label_policy(unlocked)
        model.zero_grad(set_to_none=True)
        logits = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
        loss.backward()
        assert stack.zero_locked_grads(frozen) > 0
        stack.protect_unselected(
            optimizer, selected={unlocked}, locked=frozen
        )
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        stack.restore_unselected(optimizer)

    for expert in frozen:
        after = stack.export_expert_state(expert)
        assert sorted(snapshots[expert]) == sorted(after)
        for key in snapshots[expert]:
            assert torch.equal(snapshots[expert][key], after[key]), (
                expert,
                key,
            )
    unlocked_after = stack.export_expert_state(unlocked)
    assert any(
        not torch.equal(unlocked_before[key], unlocked_after[key])
        for key in unlocked_before
    )
    assert pointers == {
        name: int(param.data_ptr())
        for name, param in model.named_parameters()
    }


@pytest.mark.parametrize("ranks", [(32, 16, 16, 16), (2, 4, 2, 4)])
def test_mixed_rank_parameter_contract_and_serving(ranks):
    model, stack = _build_mixed(ranks, seed=9, split_layer=0)
    _randomize_adapters(model, seed=77)
    keys = list(model.state_dict().keys())
    assert not any("_packed" in key or "_zero_" in key for key in keys)
    pointers = {
        name: int(param.data_ptr())
        for name, param in model.named_parameters()
    }
    exported = stack.export_expert_state(2)
    perturbed = {
        key: value.detach().clone() + 0.01 for key, value in exported.items()
    }
    stack.hotswap_expert_(2, perturbed)
    assert pointers == {
        name: int(param.data_ptr())
        for name, param in model.named_parameters()
    }
    for key, value in stack.export_expert_state(2).items():
        assert torch.equal(value, perturbed[key])

    model.eval()
    generator = torch.Generator().manual_seed(17)
    ids = torch.randint(0, 256, (2, 32), generator=generator)
    for expert in range(len(ranks)):
        stack.set_label_policy(expert)
        with torch.no_grad():
            hooked = model(ids)
        served = moe_serving.merge_adapter_for_serving(model, expert)
        with torch.no_grad():
            merged = served(ids)
        assert torch.allclose(hooked, merged, atol=1e-4, rtol=1e-4), (
            ranks,
            expert,
        )
