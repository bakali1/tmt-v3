import pytest

from tmt3.moe.package import PackageError, k8_package_contract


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
