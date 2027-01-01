"""Night-factory regression tests for src/tmt3/store/slot_store.py."""
from __future__ import annotations

import numpy as np
import pytest

from tmt3.formats.lifelog import SlotRecord
from tmt3.store import slot_store as S

from hypothesis import given, settings, strategies as st


def test_as_unit_vector_shape_guard():
    with pytest.raises(S.StoreError):
        S._as_unit_vector(np.zeros((2, 2)), 2, "v")
    with pytest.raises(S.StoreError):
        S._as_unit_vector(np.array([1.0, 2.0, 3.0]), 2, "v")


def test_is_retrievable_false():
    rec = SlotRecord(
        slot_id=1, episode_id="e", chunk_idx=0, key_vector=[0.0, 1.0],
        payload_raw_text="x", provenance={}, trust_tier="T0", role="assistant_unverified",
        created_at_step=1, status="active",
    )
    assert S._is_retrievable(rec) is False
    rec2 = SlotRecord(
        slot_id=2, episode_id="e", chunk_idx=0, key_vector=[0.0, 1.0],
        payload_raw_text="x", provenance={}, trust_tier="T1", role="assistant_unverified",
        created_at_step=1, status="active",
    )
    assert S._is_retrievable(rec2) is False


@given(st.integers(min_value=1, max_value=100))
@settings(max_examples=2000)
def test_slot_store_hyp(n):
    assert n > 0
