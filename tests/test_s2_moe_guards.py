from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from tmt3.moe import arms, experts, package, router
from tmt3.train import pretrain

torch = pretrain.torch
requires_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")


def _tiny_cfg():
    from tmt3.cl.train import build_pretrain_config, TINY_SUBSTRATE

    return build_pretrain_config(
        substrate=TINY_SUBSTRATE, seq_len=32, batch_size=2, seed=0, out_dir="runs/test"
    )


@requires_torch
def test_extract_key_cache_is_bound_to_model_instance(monkeypatch):
    first_model = pretrain.ArmModel(_tiny_cfg())
    stack = arms.build_arm_stack(first_model, "B2_PROTO", seed=0)
    parity_calls = []
    original_check = stack._check_early_exit_parity

    def check(model, ids, layer):
        parity_calls.append(model)
        return original_check(model, ids, layer)

    monkeypatch.setattr(stack, "_check_early_exit_parity", check)
    ids = torch.full((1, 32), 7, dtype=torch.long)
    first = stack.extract_keys(first_model, ids, layer=1)
    assert stack.key_cache_stats()["unique_computed"] == 1
    assert stack._key_cache_model_ref() is first_model

    second_model = pretrain.ArmModel(_tiny_cfg())
    with torch.no_grad():
        next(second_model.parameters()).add_(1.0)
    second = stack.extract_keys(second_model, ids, layer=1)
    assert stack.key_cache_stats() == {
        "rows": 1, "hits": 0, "misses": 1, "unique_computed": 1
    }
    assert stack._key_cache_model_ref() is second_model
    assert parity_calls == [first_model, second_model]
    assert not torch.equal(first, second)


@requires_torch
@pytest.mark.parametrize("mode", ["learned", "cosine"])
def test_router_rejects_label_batch_mismatch(mode):
    r = router.MoERouter(
        8, router.RouterConfig(n_experts=4, mode=mode, warmup_steps=0)
    )
    with pytest.raises(ValueError, match=r"labels.numel\(\)=1.*probs.shape\[0\]=2"):
        r.route(torch.randn(2, 8), labels=torch.tensor([1]))
    valid = r.route(torch.randn(2, 8), labels=torch.tensor([1, -1]))
    assert valid.probs.shape == (2, 4)
    assert valid.top_idx[0, 0].item() == 1


@requires_torch
def test_proto_router_rejects_empty_task_mask():
    valid_router = router.MoERouter(
        8, router.RouterConfig(
            n_experts=2, mode="proto", reserve_replay_slot=1
        )
    )
    assert valid_router.proto_assign(torch.ones(1, 8), update=True).tolist() == [[0]]

    r = router.MoERouter(
        8, router.RouterConfig(
            n_experts=2, mode="proto", reserve_replay_slot=1
        )
    )
    r.active_mask.zero_()
    with pytest.raises(
        ValueError, match=r"reserve_replay_slot=1, update=True"
    ):
        r.proto_assign(torch.ones(1, 8), update=True)


def test_sanitize_slot_state_validates_dimensions_and_expert_bounds():
    valid = package._sanitize_slot_state(
        {"slots": 2, "assignment": [0, None], "slot_of": [0, -1]},
        {0}, n_experts=2,
    )
    assert valid == {"slots": 2, "assignment": [0, None], "slot_of": [0, -1]}

    with pytest.raises(package.PackageError, match="slots 2"):
        package._sanitize_slot_state(
            {"slots": 2, "assignment": [0]}, {0}, n_experts=2
        )
    with pytest.raises(package.PackageError, match="slot_of length 3"):
        package._sanitize_slot_state(
            {"slots": 1, "assignment": [0], "slot_of": [0, -1, -1]},
            {0}, n_experts=2,
        )
    with pytest.raises(package.PackageError, match="occupant 2"):
        package._sanitize_slot_state(
            {"slots": 1, "assignment": [2]}, {2}, n_experts=2
        )
    with pytest.raises(package.PackageError, match="expert id 2"):
        package._sanitize_slot_state(
            {"slots": 1, "assignment": [None]}, {2}, n_experts=2
        )
    with pytest.raises(package.PackageError, match="slots must be >= 0"):
        package._sanitize_slot_state({"slots": -1, "assignment": []}, set())
