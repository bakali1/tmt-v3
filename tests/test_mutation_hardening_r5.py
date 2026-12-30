"""Focused contracts for Round 5 AST mutation survivors.

CPU-only, fast, deterministic: no real torch model is constructed here; the
decode helper contracts use lightweight tensor/module stubs.
"""
from __future__ import annotations

import builtins
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from tmt3.core import decode
from tmt3.formats import lifelog
from tmt3.moe import sleep as moe_sleep
from tmt3.store import slot_store as slot_store_mod
from tmt3.store.slot_store import SlotStore, StoreError


def _fake_torch_import(monkeypatch):
    """Make the first ``import torch`` fail, then later imports succeed."""
    calls = {"count": 0}
    real_import = builtins.__import__
    sentinel = types.ModuleType("torch")
    sentinel.VALUE = 123

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            if calls["count"] == 0:
                calls["count"] += 1
                raise ModuleNotFoundError("torch unavailable", name="torch")
            return sentinel
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return sentinel


# ---------------------------------------------------------------------------
# core/decode.py
# ---------------------------------------------------------------------------
def test_decode_load_torch_site_fallback_contract(tmp_path, monkeypatch):
    sentinel = _fake_torch_import(monkeypatch)
    site = tmp_path / "torch-site"
    site.mkdir()

    monkeypatch.delenv("TMT_TORCH_SITE", raising=False)
    assert decode._load_torch() is None

    monkeypatch.setenv("TMT_TORCH_SITE", str(site))
    assert decode._load_torch() is sentinel


def test_decode_require_torch_rejects_missing_torch(monkeypatch):
    monkeypatch.setattr(decode, "torch", None)
    with pytest.raises(RuntimeError, match="stateful decode needs torch"):
        decode._require_torch()


def test_decode_inference_mode_wraps_only_when_torch_present(monkeypatch):
    def fn(x):
        return x + 1

    monkeypatch.setattr(decode, "torch", None)
    assert decode._inference_mode(fn) is fn

    class _InferenceMode:
        def __call__(self, wrapped):
            def inner(*args, **kwargs):
                return ("inference", wrapped(*args, **kwargs))

            return inner

    class _FakeTorch:
        @staticmethod
        def inference_mode():
            return _InferenceMode()

    monkeypatch.setattr(decode, "torch", _FakeTorch())
    wrapped = decode._inference_mode(fn)
    assert wrapped is not fn
    assert wrapped(2) == ("inference", 3)


def test_decode_check_model_requires_all_arm_parts():
    complete = SimpleNamespace(
        frontend=object(),
        blocks=[],
        norms=[],
        mlp_norms=[],
        mlps=[],
        final_norm=object(),
    )
    decode._check_model(complete)

    for attr in ("frontend", "blocks", "norms", "mlp_norms", "mlps", "final_norm"):
        incomplete = SimpleNamespace(**vars(complete))
        delattr(incomplete, attr)
        with pytest.raises(TypeError, match=attr):
            decode._check_model(incomplete)


def test_decode_check_ids_shapes_and_types(monkeypatch):
    class _FakeTensor:
        def __init__(self, shape):
            self.shape = tuple(shape)

        def dim(self):
            return len(self.shape)

    class _FakeTorch:
        Tensor = _FakeTensor

    monkeypatch.setattr(decode, "torch", _FakeTorch())

    # Valid [B, T] tensors, including the T == 1 boundary.
    decode._check_ids(_FakeTensor((2, 1)))
    decode._check_ids(_FakeTensor((1, 4)))

    with pytest.raises(TypeError, match="torch.Tensor"):
        decode._check_ids([[1, 2]])
    with pytest.raises(ValueError, match=r"\[B, T\]"):
        decode._check_ids(_FakeTensor((3,)))
    with pytest.raises(ValueError, match="at least one token"):
        decode._check_ids(_FakeTensor((1, 0)))


# ---------------------------------------------------------------------------
# store/slot_store.py
# ---------------------------------------------------------------------------
def test_slot_store_unit_vector_shape_finite_and_norm_validation():
    vec = slot_store_mod._as_unit_vector([3.0, 4.0], 2, "v")
    assert np.allclose(vec, [0.6, 0.8])

    # Exactly one of ndim/shape[0] is wrong: the `or` must still reject.
    with pytest.raises(StoreError):
        slot_store_mod._as_unit_vector([[0.0, 0.0], [0.0, 0.0]], 2, "v")
    with pytest.raises(StoreError):
        slot_store_mod._as_unit_vector([1.0], 2, "v")
    with pytest.raises(StoreError):
        slot_store_mod._as_unit_vector([1.0, float("nan")], 2, "v")
    with pytest.raises(StoreError):
        slot_store_mod._as_unit_vector([0.0, 0.0], 2, "v")


def _slot_record(**overrides):
    values = dict(
        slot_id=1,
        episode_id="ep-1",
        chunk_idx=0,
        key_vector=[1.0] * 384,
        payload_raw_text="text",
        provenance={"source": "unit", "stream_hash": "h", "step": 0},
        trust_tier="T1",
        role="user",
        created_at_step=0,
        encoder_version_hash="enc-v1",
    )
    values.update(overrides)
    return lifelog.SlotRecord(**values)


def test_slot_store_retrievability_role_split_predicates():
    is_ret = slot_store_mod._is_retrievable
    assert is_ret(_slot_record(status="active", trust_tier="T1", role="user")) is True
    assert is_ret(_slot_record(status="archived", trust_tier="T1", role="user")) is False
    assert is_ret(_slot_record(status="active", trust_tier="T0", role="user")) is False
    assert is_ret(
        _slot_record(status="active", trust_tier="T1", role="assistant_unverified")
    ) is False
    assert is_ret(
        _slot_record(status="active", trust_tier="T2", role="assistant_unverified")
    ) is True


def test_slot_store_query_matches_valid_key_after_unit_validation():
    store = SlotStore()
    key = [0.0] * 384
    key[0], key[1] = 3.0, 4.0
    store.append(
        _slot_record(
            key_vector=key,
            status="active",
            trust_tier="T1",
            role="user",
        )
    )
    hits = store.query(key, k=1)
    assert [hit.slot_id for hit in hits] == [1]
    assert hits[0].score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# formats/lifelog.py
# ---------------------------------------------------------------------------
def test_count_core_tokens_word_punctuation_and_underscore_edges():
    assert lifelog.count_core_tokens("abcdefgh") == 2
    assert lifelog.count_core_tokens("!") == 1
    # Long underscore runs are word pieces (ceil(bytes/4)), not punctuation.
    assert lifelog.count_core_tokens("_" * 10) == 3


def test_lifelog_check_int_type_and_boundaries():
    lifelog._check_int("x", 5, minimum=0)
    lifelog._check_int("x", 0, minimum=0)
    lifelog._check_int("x", -3)

    for bad in (True, False, 1.5, "1", None):
        with pytest.raises(lifelog.SlotValidationError):
            lifelog._check_int("x", bad)
    with pytest.raises(lifelog.SlotValidationError):
        lifelog._check_int("x", -1, minimum=0)


def test_lifelog_check_float_type_finite_and_bool_rejection():
    for good in (0, 1, 1.5, -2.25):
        lifelog._check_float("x", good)

    for bad in (True, False, "1", None):
        with pytest.raises(lifelog.SlotValidationError):
            lifelog._check_float("x", bad)
    for nonfinite in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(lifelog.SlotValidationError):
            lifelog._check_float("x", nonfinite)


# ---------------------------------------------------------------------------
# moe/sleep.py
# ---------------------------------------------------------------------------
def _episode(**overrides):
    values = dict(
        slot_id=0,
        stage="T1",
        step=0,
        expert_id=1,
        source="task",
        loss_bpb=1.0,
        surprise_bpb=0.5,
        trust_tier="T2",
        payload_sha256="a" * 64,
        status="active",
    )
    values.update(overrides)
    return moe_sleep.EpisodeRecord(**values)


def test_sleep_episode_record_validation_boundaries():
    _episode(slot_id=0).validate()
    _episode(slot_id=1, stage="T2", trust_tier="T0", status="quarantined").validate()

    for bad_slot in (-1, True, False, 1.5, "0"):
        with pytest.raises(ValueError):
            _episode(slot_id=bad_slot).validate()
    with pytest.raises(ValueError):
        _episode(stage="").validate()
    with pytest.raises(ValueError):
        _episode(trust_tier="T9").validate()
    with pytest.raises(ValueError):
        _episode(status="archived").validate()
    for bad_digest in ("", "a" * 63, "a" * 65):
        with pytest.raises(ValueError):
            _episode(payload_sha256=bad_digest).validate()


def test_sleep_episodic_store_max_slots_validation():
    assert len(moe_sleep.EpisodicSlotStore(max_slots=0)) == 0
    assert len(moe_sleep.EpisodicSlotStore()) == 0

    for bad in (-1, True, False, 1.5, "10"):
        with pytest.raises(ValueError):
            moe_sleep.EpisodicSlotStore(max_slots=bad)


def test_sleep_trust_tier_counts():
    records = [_episode(slot_id=0, trust_tier="T2"), _episode(slot_id=1, trust_tier="T2")]
    assert moe_sleep._trust_tier_counts(records) == {"T2": 2}
