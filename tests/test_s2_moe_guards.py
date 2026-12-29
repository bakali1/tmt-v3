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
def test_early_exit_parity_checks_multiple_rows(monkeypatch):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = arms.build_arm_stack(model, "B2_PROTO", seed=0)
    seen_shapes = []
    original_early = stack._early_exit_keys

    def diverging_early(m, ids, layer):
        seen_shapes.append(tuple(ids.shape))
        out = original_early(m, ids, layer)
        if out.shape[0] > 1:
            out = out.clone()
            out[1].add_(10.0)
        return out

    monkeypatch.setattr(stack, "_early_exit_keys", diverging_early)
    ids = torch.stack(
        [
            torch.full((32,), 7, dtype=torch.long),
            torch.full((32,), 9, dtype=torch.long),
        ],
        dim=0,
    )
    with pytest.raises(RuntimeError, match="early-exit|parity"):
        stack.extract_keys(model, ids, layer=1)
    assert seen_shapes and seen_shapes[0][0] == 2


@requires_torch
def test_early_exit_parity_reruns_when_seq_len_changes(monkeypatch):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = arms.build_arm_stack(model, "B2_PROTO", seed=0)
    parity_calls = []
    original_check = stack._check_early_exit_parity

    def check(m, ids, layer):
        parity_calls.append(tuple(int(d) for d in ids.shape))
        return original_check(m, ids, layer)

    monkeypatch.setattr(stack, "_check_early_exit_parity", check)
    ids_16 = torch.full((1, 16), 7, dtype=torch.long)
    ids_32 = torch.full((1, 32), 7, dtype=torch.long)
    stack.extract_keys(model, ids_16, layer=1)
    stack.extract_keys(model, ids_32, layer=1)
    assert len(stack._early_exit_parity) == 2
    assert parity_calls == [(1, 16), (1, 32)]


@requires_torch
@pytest.mark.parametrize("rslot", [None, 0, 1])
@pytest.mark.parametrize("update", [False, True])
def test_proto_router_rejects_empty_task_mask(rslot, update):
    valid_router = router.MoERouter(
        8, router.RouterConfig(
            n_experts=2, mode="proto", reserve_replay_slot=1
        )
    )
    assert valid_router.proto_assign(torch.ones(1, 8), update=True).tolist() == [[0]]

    r = router.MoERouter(
        8, router.RouterConfig(
            n_experts=2, mode="proto", reserve_replay_slot=rslot
        )
    )
    r.active_mask.zero_()
    with pytest.raises(
        ValueError, match=rf"reserve_replay_slot={rslot}, update={update}"
    ):
        r.proto_assign(torch.ones(1, 8), update=update)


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
    with pytest.raises(package.PackageError, match="slot_of length 2"):
        package._sanitize_slot_state(
            {"slots": 1, "assignment": [0], "slot_of": [0, -1]},
            {0}, n_experts=4,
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


@requires_torch
def test_apply_adapter_package_does_not_mutate_host_on_invalid_slot_state(tmp_path):
    from dataclasses import replace

    model = pretrain.ArmModel(_tiny_cfg())
    stack = arms.build_arm_stack(model, "B2_PROTO", seed=0, slot_count=2)
    pkg_path = tmp_path / "pkg.npz"
    package.save_adapter_package(
        pkg_path,
        stack=stack,
        base_checkpoint={"tag": "base", "sha256": "0" * 64},
        lora_config={"rank": 16, "alpha": 32.0},
    )
    pkg = package.load_adapter_package(pkg_path)
    # Snapshot host state before applying malformed slot_state
    before_host = {
        k: {n: v.detach().clone() for n, v in st.items()}
        for k, st in stack.slots.host.items()
    }
    before_assignment = list(stack.slots.assignment)
    before_slot_of = list(stack.slots.slot_of)
    bad_pkg = replace(
        pkg,
        slot_state={
            "slots": stack.slots.slots,
            "assignment": list(stack.slots.assignment),
            "slot_of": [0],  # undersized!
        },
    )
    flushed = []
    orig_flush = stack.slots.flush
    stack.slots.flush = lambda: (flushed.append(True), orig_flush())[1]
    with pytest.raises(package.PackageError, match="slot_of length 1"):
        package.apply_adapter_package(stack, bad_pkg)
    assert flushed == [], "slots.flush() must not run before slot_state validation"
    assert list(stack.slots.assignment) == before_assignment
    assert list(stack.slots.slot_of) == before_slot_of
    for k, st in before_host.items():
        for n, v in st.items():
            assert torch.equal(stack.slots.host[k][n], v)
