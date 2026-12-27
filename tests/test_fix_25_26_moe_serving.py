"""Regression tests for Issues #25 and #26 (MoE packaging and proto serving)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import arms as moe_arms  # noqa: E402
from tmt3.moe import package as moe_package  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


def _tiny_cfg(seed: int = 0):
    return cl_train.build_pretrain_config(
        substrate=cl_train.TINY_SUBSTRATE,
        seq_len=32,
        batch_size=4,
        seed=seed,
        out_dir="runs/test",
    )


def _save_and_load_b2_package(
    tmp_path: Path,
    *,
    name: str = "pkg.npz",
    base_sha: str = "a" * 64,
    lora_config: dict | None = None,
    extra_state: dict | None = None,
) -> moe_package.AdapterPackage:
    model = pretrain.ArmModel(_tiny_cfg(seed=0))
    stack = moe_arms.build_arm_stack(model, "B2", seed=0)
    path = tmp_path / name
    moe_package.save_adapter_package(
        path,
        stack=stack,
        base_checkpoint={"tag": "base", "sha256": base_sha},
        lora_config=lora_config if lora_config is not None else {"rank": 16},
        tag="phase4b-b2-s0",
        arm="B2",
        seed=0,
        extra_state=extra_state,
    )
    return moe_package.load_adapter_package(path)


# ---------------------------------------------------------------------------
# Issue #25: slot_state guard + compatibility checks in apply_adapter_package
# ---------------------------------------------------------------------------
@requires_torch
def test_issue25_rejects_package_without_slot_state_on_slot_mode_stack(tmp_path):
    loaded = _save_and_load_b2_package(tmp_path)
    assert loaded.slot_state is None

    slot_model = pretrain.ArmModel(_tiny_cfg(seed=1))
    slot_stack = moe_arms.build_arm_stack(slot_model, "B2", seed=0, slot_count=2)
    with pytest.raises(ValueError, match="slot_state"):
        moe_package.apply_adapter_package(slot_stack, loaded)


@requires_torch
def test_issue25_rejects_base_checkpoint_sha_mismatch(tmp_path):
    loaded = _save_and_load_b2_package(tmp_path, base_sha="a" * 64)
    fresh = moe_arms.build_arm_stack(pretrain.ArmModel(_tiny_cfg(seed=1)), "B2", seed=0)
    fresh.base_checkpoint_sha256 = "b" * 64
    with pytest.raises(ValueError, match="base_checkpoint"):
        moe_package.apply_adapter_package(fresh, loaded)


@requires_torch
def test_issue25_rejects_lora_config_mismatch(tmp_path):
    loaded = _save_and_load_b2_package(
        tmp_path, lora_config={"rank": 32, "alpha": 32.0}
    )
    fresh = moe_arms.build_arm_stack(pretrain.ArmModel(_tiny_cfg(seed=1)), "B2", seed=0)
    with pytest.raises(ValueError, match="lora_config"):
        moe_package.apply_adapter_package(fresh, loaded)


@requires_torch
def test_issue25_rejects_split_layer_mismatch(tmp_path):
    loaded = _save_and_load_b2_package(
        tmp_path,
        lora_config={"rank": 16, "split_layer": 2},
        extra_state={"split_layer": 2},
    )
    fresh = moe_arms.build_arm_stack(pretrain.ArmModel(_tiny_cfg(seed=1)), "B2", seed=0)
    assert fresh.split_layer == 0
    with pytest.raises(ValueError, match="split_layer"):
        moe_package.apply_adapter_package(fresh, loaded)


@requires_torch
def test_issue25_rejects_core_version_hash_mismatch(tmp_path):
    loaded = _save_and_load_b2_package(
        tmp_path, extra_state={"core_version_hash": "c" * 64}
    )
    fresh = moe_arms.build_arm_stack(pretrain.ArmModel(_tiny_cfg(seed=1)), "B2", seed=0)
    fresh.core_version_hash = "d" * 64
    with pytest.raises(ValueError, match="core_version_hash"):
        moe_package.apply_adapter_package(fresh, loaded)


@requires_torch
def test_issue25_allows_missing_optional_metadata_on_either_side(tmp_path):
    # Only rank is recorded; stack has no base_checkpoint_sha256 or core_version_hash.
    loaded = _save_and_load_b2_package(tmp_path, lora_config={"rank": 16})
    fresh = moe_arms.build_arm_stack(pretrain.ArmModel(_tiny_cfg(seed=1)), "B2", seed=0)
    moe_package.apply_adapter_package(fresh, loaded)


# ---------------------------------------------------------------------------
# Issue #26: restore_proto_state_ zeroes omitted proto_mean in place
# ---------------------------------------------------------------------------
@requires_torch
def test_issue26_restore_proto_state_zeroes_omitted_proto_mean():
    model = pretrain.ArmModel(_tiny_cfg(seed=0))
    stack = moe_arms.build_arm_stack(model, "B2_PROTO_V2", seed=0)
    assert hasattr(stack.router, "proto_mean")

    with torch.no_grad():
        stack.router.proto_mean.fill_(3.5)
    mean_ptr = int(stack.router.proto_mean.data_ptr())
    assert float(stack.router.proto_mean.abs().max().item()) > 0.0

    proto_state = {
        "proto_centroids": stack.router.proto_centroids.detach().clone(),
        "proto_counts": stack.router.proto_counts.detach().clone(),
        "proto_filled": stack.router.proto_filled.detach().clone(),
        "proto_locked": stack.router.proto_locked.detach().clone(),
        "proto_probation": stack.router.proto_probation.detach().clone(),
    }
    restored = stack.restore_proto_state_(proto_state)
    assert restored == [
        "proto_centroids",
        "proto_counts",
        "proto_filled",
        "proto_locked",
        "proto_probation",
    ]
    assert int(stack.router.proto_mean.data_ptr()) == mean_ptr
    assert float(stack.router.proto_mean.abs().max().item()) == 0.0
