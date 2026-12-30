"""Regression tests for Round-5 validation fixes (P1 SleepConfig NaN + 3 P2s)."""

from __future__ import annotations

import math

import pytest

from tmt3.formats import lifelog
from tmt3.moe.sleep import EpisodeRecord, SleepConfig
from tmt3.store.slot_store import SlotStore, SurpriseBuffer


def _valid_sha() -> str:
    return "a" * 64


def _make_episode(**overrides) -> EpisodeRecord:
    base = dict(
        slot_id=0,
        stage="T1",
        step=1,
        expert_id=0,
        source="fw",
        loss_bpb=1.0,
        surprise_bpb=0.5,
        trust_tier="T2",
        payload_sha256=_valid_sha(),
        status="active",
    )
    base.update(overrides)
    return EpisodeRecord(**base)


def _make_slot_record(slot_id: int = 0, **overrides) -> lifelog.SlotRecord:
    base = dict(
        slot_id=slot_id,
        episode_id="ep-1",
        chunk_idx=0,
        key_vector=[1.0] + [0.0] * (lifelog.KEY_DIM - 1),
        payload_raw_text="hello",
        provenance={"source": "fw", "stream_hash": "abc", "step": 0},
        trust_tier="T2",
        role="user",
        created_at_step=0,
        encoder_version_hash="enc-v1",
    )
    base.update(overrides)
    return lifelog.SlotRecord(**base)


# ---------------------------------------------------------------------------
# P1: SleepConfig rejects non-finite / bool thresholds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_tol", [math.nan, math.inf, -math.inf, -0.01, True, False])
def test_sleep_config_rejects_invalid_regression_tol_bpb(bad_tol):
    with pytest.raises(ValueError, match="regression_tol_bpb"):
        SleepConfig(regression_tol_bpb=bad_tol)


@pytest.mark.parametrize("bad_delta", [math.nan, math.inf, -math.inf, 0.0, -0.01, True, False])
def test_sleep_config_rejects_invalid_promote_delta_bpb(bad_delta):
    with pytest.raises(ValueError, match="promote_delta_bpb"):
        SleepConfig(promote_delta_bpb=bad_delta)


def test_sleep_config_accepts_valid_thresholds():
    cfg = SleepConfig(promote_delta_bpb=0.05, regression_tol_bpb=0.0)
    assert cfg.promote_delta_bpb == 0.05
    assert cfg.regression_tol_bpb == 0.0


# ---------------------------------------------------------------------------
# P2: SurpriseBuffer does not count store-quarantined slots against capacity
# ---------------------------------------------------------------------------
def test_surprise_buffer_quarantined_slot_does_not_evict_live_item():
    store = SlotStore()
    store.append(_make_slot_record(slot_id=0))
    store.append(_make_slot_record(slot_id=1))
    store.append(_make_slot_record(slot_id=2))

    buf = SurpriseBuffer(capacity=2, store=store)
    buf.add(0, 10.0)
    buf.add(1, 5.0)
    assert len(buf) == 2

    # Quarantine slot 0 directly in the store (not via buf.mark_quarantined).
    store.quarantine([0])
    assert len(buf) == 1

    # Adding slot 2 with lower score than the stale quarantined slot 0 must
    # keep both live items (1 and 2) instead of evicting 1 due to slot 0.
    buf.add(2, 1.0)
    assert buf.items() == [(1, 5.0), (2, 1.0)]
    assert len(buf) == 2


# ---------------------------------------------------------------------------
# P2: lifelog format_version rejects bool and float
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_ver", [True, False, 1.0, 1.5, "1"])
def test_slot_record_validate_rejects_non_int_format_version(bad_ver):
    rec = _make_slot_record(format_version=bad_ver)
    with pytest.raises(lifelog.FormatVersionError):
        rec.validate()


@pytest.mark.parametrize("bad_ver", [True, False, 1.0, 1.5, "1"])
def test_slot_record_from_dict_rejects_non_int_format_version(bad_ver):
    data = _make_slot_record().to_dict()
    data["format_version"] = bad_ver
    with pytest.raises(lifelog.FormatVersionError):
        lifelog.SlotRecord.from_dict(data)


@pytest.mark.parametrize("bad_ver", [True, False, 1.0, 1.5, "1"])
def test_lifelog_record_validate_rejects_non_int_format_version(bad_ver):
    rec = lifelog.LifeLogRecord(step=0, kind="wake", format_version=bad_ver)
    with pytest.raises(lifelog.FormatVersionError):
        rec.validate()


@pytest.mark.parametrize("bad_ver", [True, False, 1.0, 1.5, "1"])
def test_lifelog_record_from_dict_rejects_non_int_format_version(bad_ver):
    data = lifelog.LifeLogRecord(step=0, kind="wake").to_dict()
    data["format_version"] = bad_ver
    with pytest.raises(lifelog.FormatVersionError):
        lifelog.LifeLogRecord.from_dict(data)


# ---------------------------------------------------------------------------
# P2: EpisodeRecord validates payload_sha256 hex and finite loss/surprise
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_sha", ["z" * 64, "g" * 64, "a" * 63, "a" * 65, "", " " * 64])
def test_episode_record_rejects_non_hex_sha256(bad_sha):
    with pytest.raises(ValueError, match="payload_sha256"):
        _make_episode(payload_sha256=bad_sha).validate()


@pytest.mark.parametrize("field_name", ["loss_bpb", "surprise_bpb"])
@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, True, False])
def test_episode_record_rejects_non_finite_or_bool_metrics(field_name, bad_val):
    with pytest.raises(ValueError, match=field_name):
        _make_episode(**{field_name: bad_val}).validate()


def test_episode_record_accepts_valid_hex_and_finite_metrics():
    rec = _make_episode(payload_sha256="0123456789abcdef" * 4, loss_bpb=0.0, surprise_bpb=2.5)
    rec.validate()
    assert rec.to_dict()["loss_bpb"] == 0.0
