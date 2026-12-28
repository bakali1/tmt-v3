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
