"""Gates for the versioned life-log and expert-package formats (Phase 0 W2).

Covers: JSON round-trips, unknown-version rejection, missing-field rejection,
and the T0-laundering invariant (unverified model text can never serialize as
retrievable memory).
"""

import json

import pytest

from tmt3.formats import expert_package, lifelog


def _slot(**overrides):
    values = dict(
        slot_id=7,
        episode_id="ep-0001",
        chunk_idx=0,
        key_vector=[0.25] * 384,
        payload_raw_text="the quick brown fox",
        provenance={"source": "chat", "stream_hash": "stream-abc", "step": 12},
        trust_tier="T1",
        role="user",
        created_at_step=12,
        encoder_version_hash="enc-sha256-abc",
    )
    values.update(overrides)
    return lifelog.SlotRecord(**values)


def _event(**overrides):
    values = dict(step=3, kind="wake", payload={"n_slots": 2})
    values.update(overrides)
    return lifelog.LifeLogRecord(**values)


def _card(**overrides):
    values = dict(
        acquire=0.90,
        retain_core=0.91,
        retain_store=0.88,
        retain_experts=0.93,
        no_regression=True,
        speed_deltas={"train_tok_s": 1.5, "p99_ms": -2.0},
    )
    values.update(overrides)
    return expert_package.ValidationCard(**values)


def _package(**overrides):
    values = dict(
        expert_id="expert-0001",
        adapter_weights_path="runs/experts/expert-0001/adapter.npz",
        router_centroid=[0.5] * 384,
        encoder_version_hash="enc-sha256-abc",
        core_version_hash="core-v1-abc",
        stream_hash="stream-abc",
        tiers_used=["T2"],
        validation_card=_card(),
        parent_id=None,
    )
    values.update(overrides)
    return expert_package.ExpertPackage(**values)


# -- JSON round trips -------------------------------------------------------


def test_slot_record_json_round_trip():
    record = _slot(
        hit_count=4,
        last_used_step=19,
        validated_utility=0.42,
        status="active",
    )
    text = record.to_json()
    assert "\n" not in text  # one JSONL line
    restored = lifelog.SlotRecord.from_json(text)
    assert restored == record
    assert restored.is_retrievable is True
    assert json.loads(text)["format_version"] == lifelog.FORMAT_VERSION


def test_life_log_record_json_round_trip():
    record = _event(kind="promote", payload={"expert_id": "expert-0001", "ok": True})
    restored = lifelog.LifeLogRecord.from_json(record.to_json())
    assert restored == record
    assert restored.payload == {"expert_id": "expert-0001", "ok": True}


def test_expert_package_json_round_trip():
    package = _package(parent_id="expert-0000")
    text = package.to_json()
    assert "\n" not in text
    restored = expert_package.ExpertPackage.from_json(text)
    assert restored == package
    assert restored.validation_card == package.validation_card
    assert json.loads(text)["validation_card"]["no_regression"] is True


# -- versioning -------------------------------------------------------------


def test_unknown_format_version_rejected():
    slot_data = _slot().to_dict()
    slot_data["format_version"] = 999
    with pytest.raises(lifelog.FormatVersionError):
        lifelog.SlotRecord.from_dict(slot_data)

    event_data = _event().to_dict()
    event_data["format_version"] = 999
    with pytest.raises(lifelog.FormatVersionError):
        lifelog.LifeLogRecord.from_dict(event_data)

    package_data = _package().to_dict()
    package_data["format_version"] = 999
    with pytest.raises(expert_package.FormatVersionError):
        expert_package.ExpertPackage.from_dict(package_data)

    with pytest.raises(lifelog.FormatVersionError):
        _slot(format_version=999).to_json()
    with pytest.raises(expert_package.FormatVersionError):
        _package(format_version=999).to_json()


def test_missing_format_version_rejected():
    data = _slot().to_dict()
    del data["format_version"]
    with pytest.raises(lifelog.MissingFieldError):
        lifelog.SlotRecord.from_dict(data)


# -- required fields --------------------------------------------------------


def test_missing_required_field_rejected():
    slot_data = _slot().to_dict()
    del slot_data["key_vector"]
    with pytest.raises(lifelog.MissingFieldError, match="key_vector"):
        lifelog.SlotRecord.from_dict(slot_data)

    event_data = _event().to_dict()
    del event_data["kind"]
    with pytest.raises(lifelog.MissingFieldError, match="kind"):
        lifelog.LifeLogRecord.from_dict(event_data)

    package_data = _package().to_dict()
    del package_data["adapter_weights_path"]
    with pytest.raises(expert_package.MissingFieldError, match="adapter_weights_path"):
        expert_package.ExpertPackage.from_dict(package_data)


def test_unknown_field_rejected():
    data = _slot().to_dict()
    data["trustTier"] = "T1"  # typo'd duplicate of trust_tier
    with pytest.raises(lifelog.UnknownFieldError, match="trustTier"):
        lifelog.SlotRecord.from_dict(data)


# -- T0 laundering invariant ------------------------------------------------


def test_t0_assistant_unverified_cannot_serialize_as_retrievable():
    unverified = _slot(trust_tier="T0", role="assistant_unverified", status="active")
    assert unverified.is_retrievable is False
    with pytest.raises(lifelog.RetrievabilityViolation):
        unverified.to_json()

    log_only = _slot(trust_tier="T0", role="assistant_unverified", status="quarantined")
    restored = lifelog.SlotRecord.from_json(log_only.to_json())
    assert restored.is_retrievable is False

    # Unverified model text cannot be laundered into the retrievable T1 tier.
    with pytest.raises(lifelog.RetrievabilityViolation):
        _slot(trust_tier="T1", role="assistant_unverified").to_json()

    # User/external T1 is retrievable; a verifier-promoted T2 model item is too.
    assert _slot(trust_tier="T1", role="user").is_retrievable is True
    assert _slot(trust_tier="T2", role="assistant_unverified").is_retrievable is True


def test_retrievability_invariant_enforced_on_read():
    smuggled = _slot(trust_tier="T0", role="assistant_unverified", status="quarantined")
    data = smuggled.to_dict()
    data["status"] = "active"  # what a buggy writer would emit
    with pytest.raises(lifelog.RetrievabilityViolation):
        lifelog.SlotRecord.from_dict(data)


# -- field validation -------------------------------------------------------


@pytest.mark.parametrize("bad_vector", [[0.0] * 383, [0.0] * 385, []])
def test_key_vector_must_be_384(bad_vector):
    with pytest.raises(lifelog.SlotValidationError, match="384"):
        _slot(key_vector=bad_vector).to_json()


def test_key_vector_values_must_be_finite():
    with pytest.raises(lifelog.SlotValidationError, match="finite"):
        _slot(key_vector=[float("nan")] * 384).to_json()


def test_payload_token_cap():
    at_cap = " ".join(["aa"] * lifelog.MAX_PAYLOAD_TOKENS)
    over_cap = " ".join(["aa"] * (lifelog.MAX_PAYLOAD_TOKENS + 1))
    assert lifelog.count_core_tokens(at_cap) == lifelog.MAX_PAYLOAD_TOKENS
    _slot(payload_raw_text=at_cap).to_json()
    with pytest.raises(lifelog.SlotValidationError, match="slot cap is 64"):
        _slot(payload_raw_text=over_cap).to_json()


def test_token_count_uses_injected_tokenizer():
    exact = lambda text: [0, 1, 2, 3]  # noqa: E731 - stand-in for BPE-8k encode
    assert lifelog.count_core_tokens("anything", tokenizer=exact) == 4

    class Encoder:
        def encode(self, text):
            return [0] * 65

    assert lifelog.count_core_tokens("x", tokenizer=Encoder()) == 65


def test_trust_tier_and_role_validated():
    with pytest.raises(lifelog.SlotValidationError, match="trust_tier"):
        _slot(trust_tier="T9").to_json()
    with pytest.raises(lifelog.SlotValidationError, match="role"):
        _slot(role="system").to_json()


def test_provenance_required():
    with pytest.raises(lifelog.SlotValidationError, match="provenance"):
        _slot(provenance={"source": "chat", "step": 1}).to_json()
    with pytest.raises(lifelog.SlotValidationError, match="provenance"):
        _slot(provenance="chat").to_json()


def test_expert_router_centroid_and_tiers():
    with pytest.raises(expert_package.PackageValidationError, match="384"):
        _package(router_centroid=[0.0] * 383).to_json()
    with pytest.raises(expert_package.PackageValidationError, match="tiers_used"):
        _package(tiers_used=["T9"]).to_json()
    with pytest.raises(expert_package.PackageValidationError, match="tiers_used"):
        _package(tiers_used=[]).to_json()


def test_expert_package_hash_fields_required():
    with pytest.raises(expert_package.PackageValidationError, match="core_version_hash"):
        _package(core_version_hash="").to_json()
