import json
import os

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
    load_resumable_manifest,
    save_resumable_manifest,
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


def _valid_manifest(**overrides):
    kwargs = dict(
        n_experts=8,
        reserved_replay_slot=7,
        expert_uids={i: f"uid-{i}" for i in range(8)},
        weights_sha256={i: _SHA_A for i in range(8)},
        router_sha256=_SHA_B,
        step=10,
        stream_pos=1234,
        optimizer_state_sha256=_SHA_C,
        core_version_hash=_SHA_A,
    )
    kwargs.update(overrides)
    return build_resumable_manifest(**kwargs)


def _base_manifest_dict():
    return {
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


def test_resumable_manifest_json_roundtrip_and_canonical_slots():
    m = _valid_manifest()
    rt = json.loads(json.dumps(m))
    assert validate_resumable_manifest(rt) == m
    assert validate_resumable_manifest(json.loads(json.dumps(rt))) == m
    assert all(isinstance(k, int) for k in m["expert_uids"])
    assert all(isinstance(k, int) for k in m["weights_sha256"])
    assert sorted(m["expert_uids"]) == list(range(8))
    assert sorted(m["weights_sha256"]) == list(range(8))


@pytest.mark.parametrize(
    "slot_key",
    ["01", "-1", "+0", " 0", "0 ", "00", "1.0", True, False, 0.0, 1.5, None],
)
def test_resumable_manifest_rejects_noncanonical_slot_keys(slot_key):
    base = _base_manifest_dict()
    uids = {i: f"uid-{i}" for i in range(8)}
    uids.pop(0)
    uids[slot_key] = "uid-0"
    base["expert_uids"] = uids
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)


def test_resumable_manifest_rejects_duplicate_normalized_slots_and_weights():
    base = _base_manifest_dict()
    uids = {i: f"uid-{i}" for i in range(8)}
    uids["0"] = "uid-extra"
    base["expert_uids"] = uids
    with pytest.raises(PackageError, match="duplicate"):
        validate_resumable_manifest(base)

    base = _base_manifest_dict()
    weights = {i: _SHA_A for i in range(8)}
    weights["0"] = _SHA_B
    base["weights_sha256"] = weights
    with pytest.raises(PackageError, match="duplicate"):
        validate_resumable_manifest(base)


@pytest.mark.parametrize(
    "bad_key",
    ["../x", "/abs", "a\\b", "a//b", "a/\x00b", "./x", "a/../b", "a/", "", "a\nb"],
)
def test_resumable_manifest_rejects_unsafe_weight_keys(bad_key):
    base = _base_manifest_dict()
    weights = {i: _SHA_A for i in range(8)}
    weights.pop(0)
    weights[bad_key] = _SHA_A
    base["weights_sha256"] = weights
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)


def test_resumable_manifest_weight_coverage_and_safe_paths():
    base = _base_manifest_dict()
    base["weights_sha256"] = {}
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)

    base = _base_manifest_dict()
    base["weights_sha256"] = {0: _SHA_A}
    with pytest.raises(PackageError, match="cover"):
        validate_resumable_manifest(base)

    base = _base_manifest_dict()
    bad_digest = {i: _SHA_A for i in range(8)}
    bad_digest[0] = "not-hex"
    base["weights_sha256"] = bad_digest
    with pytest.raises(PackageError, match="64-hex"):
        validate_resumable_manifest(base)

    base = _base_manifest_dict()
    base["weights_sha256"] = {str(i): _SHA_A for i in range(8)}
    normalized = validate_resumable_manifest(base)
    assert normalized["weights_sha256"] == {i: _SHA_A for i in range(8)}


@pytest.mark.parametrize(
    "weights",
    [
        {"0": _SHA_A, "2": _SHA_A},
        {"0": _SHA_A, "01": _SHA_A},
        {"0": _SHA_A, "1": _SHA_A, "2": _SHA_A},
        {"experts/0/a": _SHA_A, "experts/0/b": _SHA_A},
    ],
)
def test_resumable_manifest_weights_require_exact_slot_coverage(weights):
    base = _base_manifest_dict()
    base["n_experts"] = 2
    base["reserved_replay_slot"] = 1
    base["expert_uids"] = {0: "uid-0", 1: "uid-1"}
    base["weights_sha256"] = weights
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)


def test_resumable_manifest_weights_reject_duplicate_and_missing_slots():
    base = _base_manifest_dict()
    base["n_experts"] = 2
    base["reserved_replay_slot"] = 1
    base["expert_uids"] = {0: "uid-0", 1: "uid-1"}
    base["weights_sha256"] = {0: _SHA_A, "0": _SHA_B}
    with pytest.raises(PackageError, match="duplicate"):
        validate_resumable_manifest(base)

    base = _base_manifest_dict()
    base["n_experts"] = 2
    base["reserved_replay_slot"] = 1
    base["expert_uids"] = {0: "uid-0", 1: "uid-1"}
    base["weights_sha256"] = {0: _SHA_A}
    with pytest.raises(PackageError, match="cover"):
        validate_resumable_manifest(base)


def test_resumable_manifest_large_n_experts_missing_slots_is_fast():
    base = _base_manifest_dict()
    base["n_experts"] = 10**8
    base["reserved_replay_slot"] = 0
    base["expert_uids"] = {0: "uid-0"}
    base["weights_sha256"] = {0: _SHA_A}
    with pytest.raises(PackageError, match="missing slots"):
        validate_resumable_manifest(base)


def test_resumable_manifest_oversized_slot_key_raises_package_error():
    base = _base_manifest_dict()
    base["n_experts"] = 2
    base["reserved_replay_slot"] = 1
    base["expert_uids"] = {0: "uid-0", "1" * 5000: "uid-1"}
    base["weights_sha256"] = {0: _SHA_A, 1: _SHA_A}
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)


def test_resumable_manifest_rejects_lone_surrogates():
    base = _base_manifest_dict()
    base["expert_uids"][0] = "\ud800"
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)

    base = _base_manifest_dict()
    weights = {i: _SHA_A for i in range(8)}
    weights.pop(0)
    weights["experts/\ud800/weights"] = _SHA_A
    base["weights_sha256"] = weights
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)


def test_resumable_manifest_rejects_unknown_top_level_fields():
    base = _base_manifest_dict()
    base["extra_field"] = 123
    with pytest.raises(PackageError, match="unknown"):
        validate_resumable_manifest(base)


@pytest.mark.parametrize(
    "bad_uid",
    ["", "   ", "a\x00b", "a\nb", "a\x7fb", "../x", "a/b", "a\\b", ".", " uid"],
)
def test_resumable_manifest_rejects_unsafe_expert_uids(bad_uid):
    base = _base_manifest_dict()
    base["expert_uids"][0] = bad_uid
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)


def test_resumable_manifest_rejects_empty_expert_uids_and_missing_slots():
    base = _base_manifest_dict()
    base["expert_uids"] = {}
    with pytest.raises(PackageError):
        validate_resumable_manifest(base)
    base = _base_manifest_dict()
    base["expert_uids"].pop(3)
    with pytest.raises(PackageError, match="missing slots"):
        validate_resumable_manifest(base)


def test_save_load_resumable_manifest_atomic_roundtrip(tmp_path):
    path = tmp_path / "manifest.json"
    m = _valid_manifest()
    saved = save_resumable_manifest(path, m)
    assert saved == m
    assert load_resumable_manifest(path) == m
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert validate_resumable_manifest(json.loads(text)) == m
    assert json.loads(text)["expert_uids"]["0"] == "uid-0"


def test_load_resumable_manifest_rejects_duplicate_keys_and_corrupt_json(tmp_path):
    good = _valid_manifest()
    raw = json.dumps(good, sort_keys=True)
    dup = raw.replace('"step": 10', '"step": 10, "step": 11')
    assert dup != raw
    path = tmp_path / "dup.json"
    path.write_text(dup, encoding="utf-8")
    with pytest.raises(PackageError, match="duplicate JSON key"):
        load_resumable_manifest(path)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(PackageError):
        load_resumable_manifest(corrupt)

    nan_path = tmp_path / "nan.json"
    nan_path.write_text(
        raw.replace('"step": 10', '"step": NaN'), encoding="utf-8"
    )
    with pytest.raises(PackageError):
        load_resumable_manifest(nan_path)


def test_save_resumable_manifest_interrupted_write_preserves_original(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    original = _valid_manifest()
    save_resumable_manifest(path, original)
    before = path.read_bytes()

    replacement = _valid_manifest(step=99)
    real_replace = os.replace

    def boom(src, dst):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        save_resumable_manifest(path, replacement)
    monkeypatch.setattr(os, "replace", real_replace)

    assert path.read_bytes() == before
    assert load_resumable_manifest(path) == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json"]


def test_adamw_scalar_step_preserves_zero_d_shape():
    original = {
        ("uid-0", "blocks.6.qkv_q_A"): {
            "exp_avg": np.array([[1.0, 2.0]], dtype=np.float32),
            "exp_avg_sq": np.array([[0.5, 0.25]], dtype=np.float32),
            "step": np.array(1),
        }
    }
    exported, digest = export_expert_adamw_moments(original)
    step = exported[("uid-0", "blocks.6.qkv_q_A")]["step"]
    assert step.shape == ()
    assert step.dtype == original[("uid-0", "blocks.6.qkv_q_A")]["step"].dtype
    assert verify_adamw_moment_parity(original, exported) is True
    assert verify_adamw_moment_parity(exported, exported) is True
    assert len(digest) == 64


def _digest_of(moments):
    return export_expert_adamw_moments(moments)[1]


def _simple_moment(uid="uid-0", param="p", step=1, exp_avg=None, dtype=np.float32, extra=None):
    if exp_avg is None:
        exp_avg = np.zeros((1, 4), dtype=dtype)
    entry = {
        "exp_avg": exp_avg,
        "exp_avg_sq": np.zeros_like(exp_avg),
        "step": np.array(step, dtype=np.int64),
    }
    if extra is not None:
        entry.update(extra)
    return {(uid, param): entry}


def test_adamw_digest_is_collision_resistant_and_content_complete():
    d_int = _digest_of(_simple_moment(uid=1))
    d_str = _digest_of(_simple_moment(uid="1"))
    assert d_int != d_str

    d_step1 = _digest_of(_simple_moment(step=1))
    d_step42 = _digest_of(_simple_moment(step=42))
    assert d_step1 != d_step42

    base_arr = np.arange(4, dtype=np.float32).reshape(1, 4)
    d_1x4 = _digest_of(_simple_moment(exp_avg=base_arr.copy()))
    d_2x2 = _digest_of(_simple_moment(exp_avg=base_arr.reshape(2, 2).copy()))
    assert d_1x4 != d_2x2

    float_bytes = np.array([[1.0, 2.0]], dtype=np.float32)
    int_view = np.frombuffer(float_bytes.tobytes(), dtype=np.int32).reshape(1, 2)
    d_float = _digest_of(_simple_moment(exp_avg=float_bytes.copy()))
    d_int_reinterpret = _digest_of(_simple_moment(exp_avg=int_view.copy()))
    assert d_float != d_int_reinterpret

    nan_arr = np.array([[np.nan, np.inf]], dtype=np.float32)
    d_nan = _digest_of(_simple_moment(exp_avg=nan_arr.copy()))
    assert d_nan != d_float
    d_with_max = _digest_of(
        _simple_moment(
            exp_avg=nan_arr.copy(),
            extra={"max_exp_avg_sq": np.array([[0.25]], dtype=np.float32)},
        )
    )
    assert d_with_max != d_nan


@pytest.mark.parametrize(
    "key",
    [
        (1,),
        (1, "p", 3),
        (True, "p"),
        (False, "p"),
        ("uid", ""),
        ("uid", "   "),
        ("uid", None),
        ("", "p"),
        (None, "p"),
    ],
)
def test_adamw_rejects_malformed_keys_as_package_error(key):
    entry = {
        "exp_avg": np.zeros((1,), dtype=np.float32),
        "exp_avg_sq": np.zeros((1,), dtype=np.float32),
        "step": np.array(1, dtype=np.int64),
    }
    with pytest.raises(PackageError):
        export_expert_adamw_moments({key: entry})
    with pytest.raises(PackageError):
        verify_adamw_moment_parity({key: entry}, {key: entry})


def test_adamw_rejects_empty_mappings_and_bad_entries():
    with pytest.raises(PackageError):
        export_expert_adamw_moments({})
    with pytest.raises(PackageError):
        verify_adamw_moment_parity({}, {})
    with pytest.raises(PackageError):
        verify_adamw_moment_parity({(1, "p"): {}}, {(1, "p"): {}})

    missing = {(1, "p"): {"exp_avg": np.zeros(1, dtype=np.float32)}}
    with pytest.raises(PackageError, match="missing"):
        export_expert_adamw_moments(missing)
    with pytest.raises(PackageError, match="missing"):
        verify_adamw_moment_parity(missing, missing)

    extra = {
        (1, "p"): {
            "exp_avg": np.zeros(1, dtype=np.float32),
            "exp_avg_sq": np.zeros(1, dtype=np.float32),
            "step": np.array(1, dtype=np.int64),
            "bogus": np.zeros(1, dtype=np.float32),
        }
    }
    with pytest.raises(PackageError, match="unknown fields"):
        export_expert_adamw_moments(extra)
    with pytest.raises(PackageError, match="unknown fields"):
        verify_adamw_moment_parity(extra, extra)


def test_k8_pilot_dry_run_preflight_exact_rational_boundary():
    result = k8_pilot_dry_run_preflight(
        n_experts=8,
        ranks=29,
        targets=["o"],
        d_model=1,
        n_layers=1,
        split_layer=0,
        core_params=1600,
        budget_fraction=0.29,
    )
    assert result["total_adapter_params"] == 464
    assert result["max_allowed_params"] == 464
    assert result["checks"]["budget"] is True
    assert result["ok"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"targets": []},
        {"targets": "o"},
        {"targets": ["not_a_target"]},
        {"n_layers": 0},
        {"n_layers": -1},
        {"split_layer": -1},
        {"split_layer": 12},
        {"split_layer": 13},
        {"d_model": 0},
        {"d_ff": 0},
        {"core_params": 0},
        {"budget_fraction": True},
        {"budget_fraction": False},
        {"budget_fraction": 0.0},
        {"budget_fraction": -0.1},
        {"budget_fraction": 1.0000001},
        {"budget_fraction": float("nan")},
        {"budget_fraction": float("inf")},
        {"budget_fraction": float("-inf")},
        {"n_layers": True},
        {"split_layer": False},
        {"d_model": True},
    ],
)
def test_k8_pilot_dry_run_preflight_rejects_invalid_inputs(kwargs):
    with pytest.raises(PackageError):
        k8_pilot_dry_run_preflight(**kwargs)
