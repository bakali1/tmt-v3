"""Gate for the Phase 1a slot store (W-A1).

Covers the unified plan §4.2 store invariants:
  * role-split: T0 assistant_unverified is log-only, never indexed;
  * quarantine excludes from query AND from the surprise buffer;
  * exact cosine search returns the gold slot first;
  * capacity overflow raises the named error; key_dim mismatch is rejected;
  * HashingEmbedder determinism + unit norm + a ``stand-in:`` hash label;
  * SurpriseBuffer is bounded and deterministically ordered.

Every test fails on the pre-fix stubs (constructors raised NotImplementedError).
"""

import math

import numpy as np
import pytest

from tmt3.formats.lifelog import SlotRecord
from tmt3.store.embedding import HashingEmbedder
from tmt3.store.slot_store import (
    RetrievabilityViolation,
    RetrievedSlot,
    SlotStore,
    StoreError,
    SurpriseBuffer,
)

DIM = 384


def key_at(index: int, dim: int = DIM) -> list[float]:
    """One-hot key vector: orthogonal, cosine 1.0 to itself and 0.0 elsewhere."""
    vector = [0.0] * dim
    vector[index % dim] = 1.0
    return vector


def make_record(
    slot_id: int,
    key: list[float] | None = None,
    text: str | None = None,
    tier: str = "T1",
    role: str = "user",
    status: str = "active",
    episode_id: str = "ep-0",
    chunk_idx: int = 0,
    step: int = 0,
) -> SlotRecord:
    return SlotRecord(
        slot_id=slot_id,
        episode_id=episode_id,
        chunk_idx=chunk_idx,
        key_vector=list(key) if key is not None else key_at(slot_id),
        payload_raw_text=text if text is not None else f"payload {slot_id}",
        provenance={"source": "unit-test", "stream_hash": "sha256:test-stream", "step": step},
        trust_tier=tier,
        role=role,
        created_at_step=step,
        encoder_version_hash="stand-in:hashing:v1",
        status=status,
    )


# ---------------------------------------------------------------------------
# 1. role-split: T0 assistant_unverified can never be indexed
# ---------------------------------------------------------------------------
def test_t0_assistant_unverified_cannot_be_indexed():
    store = SlotStore()
    t0 = make_record(
        0, tier="T0", role="assistant_unverified", status="quarantined",
        text="model said: unverified reply",
    )
    assert store.append(t0) == 0          # stored log-only, append succeeds
    assert len(store) == 1

    assert store.query(key_at(0)) == []   # never in the retrieval index
    assert list(store.iter_payloads()) == []

    audit = store.query(key_at(0), include_non_retrievable=True)  # audit-only
    assert [hit.slot_id for hit in audit] == [0]
    assert audit[0].status == "quarantined"
    assert [sid for sid, _ in store.iter_payloads(retrievable_only=False)] == [0]

    buffer = SurpriseBuffer(capacity=4, store=store)
    buffer.add(0, 99.0)
    assert buffer.items() == []

    # An attempt to make it retrievable raises RetrievabilityViolation ...
    with pytest.raises(RetrievabilityViolation):
        store.append(make_record(1, tier="T0", role="assistant_unverified", status="active"))
    with pytest.raises(RetrievabilityViolation):
        store.append(make_record(2, tier="T0", role="user", status="active"))
    with pytest.raises(RetrievabilityViolation):
        store.append(make_record(3, tier="T1", role="assistant_unverified", status="active"))
    assert len(store) == 1               # nothing half-appended

    # ... while a verifier-promoted item (T2) is allowed back in (§4.2).
    promoted = make_record(
        4, tier="T2", role="assistant_unverified", status="active",
        text="verified reply",
    )
    store.append(promoted)
    hits = store.query(key_at(4))
    assert [hit.slot_id for hit in hits] == [4]
    assert hits[0].trust_tier == "T2"


# ---------------------------------------------------------------------------
# 2. quarantine excludes from query AND from the surprise buffer
# ---------------------------------------------------------------------------
def test_quarantine_excludes_query_and_surprise_buffer():
    store = SlotStore()
    for i in range(3):
        store.append(make_record(i))

    buffer = SurpriseBuffer(capacity=8, store=store)
    for i in range(3):
        buffer.add(i, float(i))
    assert sorted(sid for sid, _ in buffer.items()) == [0, 1, 2]

    assert store.quarantine([1]) == 1
    assert store.is_quarantined(1)
    assert store.quarantine([1]) == 0     # already quarantined: counted once
    with pytest.raises(StoreError):
        store.quarantine([99])            # unknown id
    assert store.is_quarantined(99) is False

    hits = store.query(key_at(1), k=3)
    assert 1 not in [hit.slot_id for hit in hits]
    assert [sid for sid, _ in store.iter_payloads()] == [0, 2]

    # Added before quarantine: lazily filtered out.
    assert [sid for sid, _ in buffer.items()] == [2, 0]
    # Added after quarantine: refused.
    buffer.add(1, 1000.0)
    assert 1 not in [sid for sid, _ in buffer.items()]

    # Explicit flag path (no store attached) blocks entries too.
    explicit = SurpriseBuffer(capacity=4)
    explicit.add(5, 1.0)
    explicit.mark_quarantined(5)
    explicit.add(5, 2.0)
    assert explicit.items() == []


# ---------------------------------------------------------------------------
# 3. exact search returns the gold slot first
# ---------------------------------------------------------------------------
def test_exact_search_returns_gold_slot_first():
    rng = np.random.default_rng(7)
    store = SlotStore()
    vectors: dict[int, np.ndarray] = {}
    for i in range(24):
        vector = rng.normal(size=DIM)
        vector /= np.linalg.norm(vector)
        vectors[i] = vector
        store.append(make_record(i, key=vector.tolist(), text=f"fact number {i}"))

    gold = 13
    noisy_query = vectors[gold] + 0.001 * rng.normal(size=DIM)
    hits = store.query(noisy_query.tolist(), k=4)
    assert len(hits) == 4
    assert hits[0].slot_id == gold
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)

    assert isinstance(hits[0], RetrievedSlot)
    assert hits[0].payload_raw_text == "fact number 13"
    assert hits[0].trust_tier == "T1"
    assert hits[0].role == "user"
    assert hits[0].provenance["source"] == "unit-test"
    assert hits[0].status == "active"

    # identity query: exact score 1.0
    exact = store.query(vectors[gold].tolist(), k=1)
    assert exact[0].slot_id == gold
    assert exact[0].score == pytest.approx(1.0)
    # k beyond the table returns everything retrievable
    assert len(store.query(vectors[0].tolist(), k=100)) == 24


# ---------------------------------------------------------------------------
# 4. capacity overflow raises the named error; key_dim mismatch rejected
# ---------------------------------------------------------------------------
def test_capacity_overflow_and_key_dim_mismatch():
    store = SlotStore(max_slots=2)
    store.append(make_record(0))
    store.append(make_record(1))
    with pytest.raises(StoreError) as excinfo:
        store.append(make_record(2))
    assert type(excinfo.value).__name__ == "StoreCapacityError"  # the named error
    assert "max_slots=2" in str(excinfo.value)

    store2 = SlotStore()
    with pytest.raises(StoreError):
        store2.append(make_record(0, key=[0.0] * (DIM - 1)))   # key_dim mismatch
    with pytest.raises(StoreError):
        store2.query([0.0] * (DIM - 1))                        # key_dim mismatch
    with pytest.raises(StoreError):
        store2.query([0.0] * DIM)                              # zero norm
    with pytest.raises(StoreError):
        store2.query(key_at(0), k=0)

    store2.append(make_record(0))
    with pytest.raises(StoreError):
        store2.append(make_record(0))                         # append-only: unique ids
    with pytest.raises(StoreError):
        SlotStore(max_slots=-1)
    with pytest.raises(StoreError):
        SlotStore(key_dim=0)


# ---------------------------------------------------------------------------
# 5. HashingEmbedder: determinism + unit norm + stand-in hash label
# ---------------------------------------------------------------------------
def test_hashing_embedder_deterministic_unit_norm_and_label():
    embedder = HashingEmbedder()
    first = embedder.encode("the quick brown fox jumps")
    second = embedder.encode("the quick brown fox jumps")
    other = embedder.encode("different text entirely")

    assert first == second                     # same text -> same vector
    assert first != other                      # different text -> different vector
    assert len(first) == 384 == embedder.dim
    assert math.isclose(sum(x * x for x in first), 1.0, rel_tol=0, abs_tol=1e-12)

    assert embedder.encoder_version_hash == "stand-in:hashing:v1"
    assert embedder.encoder_version_hash.startswith("stand-in:")

    empty = embedder.encode("")
    assert math.isclose(sum(x * x for x in empty), 1.0, abs_tol=1e-12)

    small = HashingEmbedder(dim=16)
    vector = small.encode("hello")
    assert len(vector) == 16
    assert math.isclose(sum(x * x for x in vector), 1.0, abs_tol=1e-12)

    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


# ---------------------------------------------------------------------------
# 6. SurpriseBuffer bounded top-k ordering
# ---------------------------------------------------------------------------
def test_surprise_buffer_bounded_top_k_ordering():
    buffer = SurpriseBuffer(capacity=3)
    assert buffer.items() == []
    for slot_id, score in [(1, 0.5), (2, 0.9), (3, 0.1), (4, 0.7), (5, 0.3)]:
        buffer.add(slot_id, score)
    assert buffer.items() == [(2, 0.9), (4, 0.7), (1, 0.5)]
    assert len(buffer) == 3

    buffer.add(2, 0.2)                          # worse score never replaces
    assert (2, 0.9) in buffer.items()
    buffer.add(2, 0.95)                         # better score replaces, no duplicate
    assert buffer.items() == [(2, 0.95), (4, 0.7), (1, 0.5)]

    # deterministic tie at the capacity boundary: smaller slot_id is kept
    tie = SurpriseBuffer(capacity=2)
    tie.add(7, 1.0)
    tie.add(8, 1.0)
    tie.add(9, 0.5)
    assert tie.items() == [(7, 1.0), (8, 1.0)]
    tie.add(6, 1.0)
    assert tie.items() == [(6, 1.0), (7, 1.0)]

    zero = SurpriseBuffer(capacity=0)
    zero.add(1, 1.0)
    assert zero.items() == []
    with pytest.raises(ValueError):
        zero.add(1, float("nan"))
    with pytest.raises(ValueError):
        SurpriseBuffer(capacity=-1)
