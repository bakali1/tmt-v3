import numpy as np
import pytest

from tmt3.moe.package import (
    PackageCorruptionError,
    PackageError,
    RESUMABLE_MANIFEST_SCHEMA,
    build_resumable_manifest,
    export_expert_adamw_moments,
    k8_package_contract,
    k8_pilot_dry_run_preflight,
    validate_resumable_manifest,
    verify_adamw_moment_parity,
)


_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def test_k8_package_contract_is_opt_in_and_weights_only():
    contract = k8_package_contract(n_experts=8, reserved_replay_slot=7)
    assert contract == {
        "max_experts": 8,
        "n_experts": 8,
        "reserved_replay_slot": 7,
        "stable_expert_uids": True,
        "slot_growth": "dynamic_with_reserved_replay",
        "optimizer_state": "per_expert_adamw_live_only",
        "resumable": False,
        "dying_uid_policy": "stable_until_retired",
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_experts": 4, "reserved_replay_slot": 3},
        {"n_experts": 9, "reserved_replay_slot": 3},
        {"n_experts": 8, "reserved_replay_slot": None},
        {"n_experts": 8, "reserved_replay_slot": 7, "resumable": True},
    ],
)
def test_k8_contract_rejects_out_of_contract_configs(kwargs):
    with pytest.raises(PackageError):
        k8_package_contract(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_experts": 8.0, "reserved_replay_slot": 7},
        {"n_experts": 8.5, "reserved_replay_slot": 7},
        {"n_experts": True, "reserved_replay_slot": 7},
        {"n_experts": 8, "reserved_replay_slot": 7.0},
        {"n_experts": 8, "reserved_replay_slot": 7.5},
        {"n_experts": 8, "reserved_replay_slot": False},
    ],
)
def test_k8_contract_rejects_non_integer_counts(kwargs):
    with pytest.raises(PackageError, match="integer"):
        k8_package_contract(**kwargs)


def test_resumable_manifest_roundtrip():
    uids = {i: f"uid-{i}" for i in range(8)}
    weights = {i: _SHA_A for i in range(8)}
    m = build_resumable_manifest(
        n_experts=8,
        reserved_replay_slot=7,
        expert_uids=uids,
        weights_sha256=weights,
        router_sha256=_SHA_B,
        step=10,
        stream_pos=1234,
        optimizer_state_sha256=_SHA_C,
        core_version_hash=_SHA_A,
    )
    assert m["schema"] == RESUMABLE_MANIFEST_SCHEMA
    assert m["resumable"] is True
    assert validate_resumable_manifest(m) == m

    non_resumable = build_resumable_manifest(
        n_experts=8,
        reserved_replay_slot=7,
        expert_uids=uids,
        weights_sha256=weights,
        router_sha256=_SHA_B,
        step=0,
        stream_pos=0,
        optimizer_state_sha256=None,
    )
    assert non_resumable["resumable"] is False


@pytest.mark.parametrize(
    "patch",
    [
        {"n_experts": True},
        {"n_experts": 8.0},
        {"reserved_replay_slot": None},
        {"reserved_replay_slot": 8},
        {"reserved_replay_slot": False},
        {"expert_uids": {i: "dup" for i in range(8)}},
        {"expert_uids": {i: f"u{i}" for i in range(7)}},
        {"router_sha256": "not-hex"},
        {"core_version_hash": "short"},
        {"optimizer_state_sha256": None, "resumable": True},
        {"step": -1},
        {"stream_pos": True},
    ],
)
def test_resumable_manifest_rejects_invalid(patch):
    base = {
        "schema": RESUMABLE_MANIFEST_SCHEMA,
        "n_experts": 8,
        "reserved_replay_slot": 7,
        "expert_uids": {i: f"uid-{i}" for i in range(8)},
        "weights_sha256": {i: _SHA_A for i in range(8)},
        "router_sha256": _SHA_B,
        "step": 1,
        "stream_pos": 2,
        "optimizer_state_sha256": _SHA_C,
        "core_version_hash": _SHA_A,
        "resumable": True,
    }
    base.update(patch)
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)


def test_adamw_moment_export_and_parity():
    moments = {
        ("uid-0", "blocks.6.qkv_q_A"): {
            "exp_avg": np.array([[1.0, 2.0]], dtype=np.float32),
            "exp_avg_sq": np.array([[0.5, 0.25]], dtype=np.float32),
            "step": np.array(5, dtype=np.int64),
        }
    }
    exported, digest = export_expert_adamw_moments(moments)
    assert len(digest) == 64
    assert verify_adamw_moment_parity(exported, exported) is True

    # Stale UID rejected
    stale_uid = {("uid-999", "blocks.6.qkv_q_A"): exported[("uid-0", "blocks.6.qkv_q_A")]}
    with pytest.raises(PackageError, match="key mismatch"):
        verify_adamw_moment_parity(exported, stale_uid)

    # Dtype mismatch rejected
    bad_dtype = {
        ("uid-0", "blocks.6.qkv_q_A"): {
            **exported[("uid-0", "blocks.6.qkv_q_A")],
            "exp_avg": exported[("uid-0", "blocks.6.qkv_q_A")]["exp_avg"].astype(np.float64),
        }
    }
    with pytest.raises(PackageCorruptionError, match="dtype mismatch"):
        verify_adamw_moment_parity(exported, bad_dtype)

    # Shape mismatch rejected
    bad_shape = {
        ("uid-0", "blocks.6.qkv_q_A"): {
            **exported[("uid-0", "blocks.6.qkv_q_A")],
            "exp_avg": np.array([1.0, 2.0], dtype=np.float32),
        }
    }
    with pytest.raises(PackageCorruptionError, match="shape mismatch"):
        verify_adamw_moment_parity(exported, bad_shape)

    # Value mismatch rejected at bit-exact default
    bad_val = {
        ("uid-0", "blocks.6.qkv_q_A"): {
            **exported[("uid-0", "blocks.6.qkv_q_A")],
            "exp_avg": np.array([[1.0, 2.0 + 1e-6]], dtype=np.float32),
        }
    }
    with pytest.raises(PackageCorruptionError, match="value mismatch"):
        verify_adamw_moment_parity(exported, bad_val)


def test_k8_pilot_dry_run_preflight():
    r12 = k8_pilot_dry_run_preflight(n_experts=8, ranks=12, reserved_replay_slot=7)
    assert r12["ok"] is True
    assert r12["total_adapter_params"] == 6_266_880
    assert abs(r12["core_share"] - (6_266_880 / 49_362_560)) < 1e-12
    assert r12["task_slots"] == 7
    assert all(r12["checks"].values())

    r16 = k8_pilot_dry_run_preflight(n_experts=8, ranks=16, reserved_replay_slot=7)
    assert r16["ok"] is False
    assert r16["total_adapter_params"] == 8_355_840
    assert r16["checks"]["budget"] is False

    het = k8_pilot_dry_run_preflight(
        n_experts=8, ranks=[32, 16, 16, 16, 16, 16, 16, 16], reserved_replay_slot=7
    )
    assert het["ok"] is False
    assert het["total_adapter_params"] == 9_400_320
    assert het["checks"]["budget"] is False


def test_adamw_moment_parity_nan_handling():
    base = {
        ("uid-0", "blocks.6.qkv_q_A"): {
            "exp_avg": np.array([[np.nan, 2.0]], dtype=np.float32),
            "exp_avg_sq": np.array([[0.1, np.inf]], dtype=np.float32),
            "step": np.array(1, dtype=np.int64),
        }
    }
    exported, _ = export_expert_adamw_moments(base)
    assert verify_adamw_moment_parity(exported, exported) is True
    assert verify_adamw_moment_parity(exported, exported, atol=1e-6, rtol=1e-6) is True

    moved_nan = {
        ("uid-0", "blocks.6.qkv_q_A"): {
            **exported[("uid-0", "blocks.6.qkv_q_A")],
            "exp_avg": np.array([[2.0, np.nan]], dtype=np.float32),
        }
    }
    with pytest.raises(PackageCorruptionError, match="value mismatch"):
        verify_adamw_moment_parity(exported, moved_nan)
