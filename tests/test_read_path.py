"""Gate for the prepend-RAG read path (unified plan §4.1, §8 Phase 1a).

Required by the Phase-1a gate:
  * no_store packs an empty prefix; dense/bm25/hybrid each return labelled results;
  * the prepend budget is enforced: a slot longer than slot_tokens is truncated
    to exactly the cap, and with a huge k the retrieved prefix stays <= 256
    tokens of the 512-token window;
  * hybrid RRF fuses both rankings (an item ranked high by both outranks an
    item ranked high by one);
  * an unknown arm raises a named error;
  * provenance: PackedContext.slots equals the retrieved slot ids in order.

The store is a deterministic fake exposing the frozen interfaces
(``query`` + ``iter_payloads``), so this gate does not depend on the
SlotStore implementation.
"""

import numpy as np
import pytest

from tmt3.eval.retrieval import RRF_K
from tmt3.formats.lifelog import count_core_tokens
from tmt3.store.read_path import (
    MAX_CONTEXT_TOKENS,
    MAX_RETRIEVED_TOKENS,
    MAX_SLOT_TOKENS,
    READ_ARMS,
    PackedContext,
    ReadPathError,
    UnknownReadArm,
    pack_context,
)
from tmt3.store.slot_store import RetrievedSlot


# ---------------------------------------------------------------------------
# fake store: the frozen interface only
# ---------------------------------------------------------------------------
class FakeStore:
    """Deterministic stand-in: cosine dense ranking + payload iteration."""

    def __init__(self, slots):
        # slots: iterable of (slot_id, text, vector)
        self._slots = [(int(sid), str(text), np.asarray(vec, dtype=float))
                       for sid, text, vec in slots]
        self.calls = []

    def query(self, key_vector, k=4, include_non_retrievable=False):
        self.calls.append(("query", k))
        q = np.asarray(key_vector, dtype=float)
        qn = float(np.linalg.norm(q))
        scored = []
        for sid, text, vec in self._slots:
            denom = qn * float(np.linalg.norm(vec))
            score = float(q @ vec / denom) if denom else 0.0
            scored.append((sid, text, score))
        scored.sort(key=lambda t: (-t[2], t[0]))
        return [RetrievedSlot(slot_id=sid, payload_raw_text=text, score=score,
                              trust_tier="T1", role="user")
                for sid, text, score in scored[:k]]

    def iter_payloads(self, retrievable_only=True):
        self.calls.append(("iter_payloads", retrievable_only))
        for sid, text, _ in self._slots:
            yield sid, text

    def __len__(self):
        return len(self._slots)


class HostileStore:
    """Any access is a failure: no_store must never touch the store."""

    def query(self, *args, **kwargs):
        raise AssertionError("no_store must not call query()")

    def iter_payloads(self, *args, **kwargs):
        raise AssertionError("no_store must not call iter_payloads()")


class QueryOnlyStore:
    """A store without the lexical iterator (bm25 cannot run)."""

    def query(self, key_vector, k=4, include_non_retrievable=False):
        return []


def fusion_fixture():
    """4 slots, 3-d vectors, query 'alpha' at [1, 0, 0].

    dense order: 1, 2, 3, 4   (1 is exact, 2 is near, 3 and 4 are orthogonal)
    bm25 order:  1, 3, 4, 2   (1 has 'alpha' in the shortest doc, 3 next,
                              then 4; 2 has no lexical overlap)
    """
    store = FakeStore([
        (1, "alpha", [1, 0, 0]),
        (2, "beta", [1, 0.1, 0]),
        (3, "alpha gamma", [0, 1, 0]),
        (4, "alpha beta beta beta", [0, 0, 1]),
    ])
    return store, "alpha", [1.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# arms and labelling
# ---------------------------------------------------------------------------
def test_no_store_packs_empty_prefix():
    packed = pack_context(HostileStore(), "what is the capital", [1.0, 0.0],
                          arm="no_store", k=8)
    assert isinstance(packed, PackedContext)
    assert packed.arm == "no_store"
    assert packed.slots == []
    assert packed.n_tokens == 0
    assert packed.text == "what is the capital"
    assert packed.ranks == {}


def test_arms_are_labelled():
    store, query, qvec = fusion_fixture()
    expected_rank_arms = {
        "no_store": set(),
        "dense": {"dense"},
        "bm25": {"bm25"},
        "hybrid_rrf": {"dense", "bm25", "hybrid_rrf"},
    }
    for arm in READ_ARMS:
        packed = pack_context(store, query, qvec, arm=arm, k=2)
        assert packed.arm == arm
        assert set(packed.ranks) == expected_rank_arms[arm]
        if arm == "no_store":
            assert packed.slots == [] and packed.n_tokens == 0
        else:
            assert packed.slots, f"{arm} retrieved nothing from a non-empty store"
            assert packed.n_tokens > 0
            assert packed.text.endswith(query)
        for rank_map in packed.ranks.values():
            assert sorted(rank_map.values()) == list(range(1, len(rank_map) + 1))


def test_dense_arm_follows_store_query_order():
    store, query, qvec = fusion_fixture()
    packed = pack_context(store, query, qvec, arm="dense", k=3)
    assert packed.slots == [1, 2, 3]
    assert packed.ranks["dense"] == {1: 1, 2: 2, 3: 3}


def test_bm25_arm_ranks_lexically():
    store, query, qvec = fusion_fixture()
    packed = pack_context(store, query, qvec, arm="bm25", k=3)
    assert packed.slots == [1, 3, 4]
    assert packed.ranks["bm25"] == {1: 1, 3: 2, 4: 3}


def test_hybrid_rrf_fuses_both_rankings():
    store, query, qvec = fusion_fixture()
    packed = pack_context(store, query, qvec, arm="hybrid_rrf", k=3)
    ranks = packed.ranks
    # both component rankings are recorded, truncated at k
    assert ranks["dense"] == {1: 1, 2: 2, 3: 3}
    assert ranks["bm25"] == {1: 1, 3: 2, 4: 3}

    def rrf(slot_id):
        return sum(1.0 / (RRF_K + r) for r in
                   (ranks["dense"].get(slot_id), ranks["bm25"].get(slot_id))
                   if r is not None)

    # ranked high by BOTH outranks ranked high by ONE
    assert rrf(1) > rrf(2) and rrf(1) > rrf(4)
    # 3 is mid-ranked by both -> beats one-sided 2 and 4; 2/4 tie broken by id
    expected = sorted({sid for sid in (1, 2, 3, 4) if rrf(sid) > 0},
                      key=lambda sid: (-rrf(sid), sid))[:3]
    assert expected == [1, 3, 2]
    assert packed.slots == expected


def test_unknown_arm_raises_named_error():
    store, query, qvec = fusion_fixture()
    with pytest.raises(UnknownReadArm) as err:
        pack_context(store, query, qvec, arm="telepathy")
    assert isinstance(err.value, ValueError)
    assert "telepathy" in str(err.value)


def test_bm25_needs_the_lexical_iterator():
    with pytest.raises(ReadPathError):
        pack_context(QueryOnlyStore(), "alpha", [1.0], arm="bm25")


def test_iter_payloads_may_yield_slot_objects():
    class ObjectStore(FakeStore):
        def iter_payloads(self, retrievable_only=True):
            for sid, text, _ in self._slots:
                yield RetrievedSlot(slot_id=sid, payload_raw_text=text, score=0.0,
                                    trust_tier="T1", role="user")

    store, query, qvec = fusion_fixture()
    obj = ObjectStore([(sid, text, vec) for sid, text, vec in store._slots])
    assert (pack_context(obj, query, qvec, arm="bm25", k=3).slots
            == pack_context(store, query, qvec, arm="bm25", k=3).slots)


# ---------------------------------------------------------------------------
# prepend budget
# ---------------------------------------------------------------------------
def test_slot_longer_than_cap_is_truncated_to_exactly_the_cap():
    long_text = " ".join(f"w{i}" for i in range(200))
    store = FakeStore([(7, long_text, [1.0, 0.0])])
    packed = pack_context(store, "", [1.0, 0.0], arm="dense", k=1, slot_tokens=8)
    assert packed.slots == [7]
    assert packed.n_tokens == 8
    assert count_core_tokens(packed.text) == 8


def test_slot_cap_is_hard_at_max_slot_tokens():
    long_text = " ".join(f"w{i}" for i in range(200))
    store = FakeStore([(7, long_text, [1.0, 0.0])])
    packed = pack_context(store, "", [1.0, 0.0], arm="dense", k=1, slot_tokens=1000)
    assert packed.n_tokens == MAX_SLOT_TOKENS


@pytest.mark.parametrize("arm", ["dense", "bm25", "hybrid_rrf"])
def test_huge_k_stays_inside_the_retrieval_budget(arm):
    words = [f"word{i}" for i in range(64)]
    slots = [(sid, " ".join(f"{w}{sid}" for w in words), [1.0, float(sid)])
             for sid in range(100)]
    store = FakeStore(slots)
    packed = pack_context(store, "word0", [1.0, 0.0], arm=arm, k=1000)
    assert len(packed.slots) == 4  # 256 budget / 64-token slots
    assert packed.n_tokens <= MAX_RETRIEVED_TOKENS
    assert packed.n_tokens == 256
    assert count_core_tokens(packed.text) <= MAX_CONTEXT_TOKENS


@pytest.mark.parametrize("arm", ["dense", "bm25", "hybrid_rrf"])
def test_window_bounds_prefix_plus_query(arm):
    words = [f"word{i}" for i in range(64)]
    slots = [(sid, " ".join(f"{w}{sid}" for w in words), [1.0, float(sid)])
             for sid in range(20)]
    store = FakeStore(slots)
    query = " ".join(f"q{i}" for i in range(10))
    packed = pack_context(store, query, [1.0, 0.0], arm=arm, k=50, window=100)
    assert packed.n_tokens <= 100 - 10
    assert count_core_tokens(packed.text) <= 100
    assert packed.text.endswith(query)


def test_query_longer_than_window_leaves_no_room_for_slots():
    store = FakeStore([(1, "alpha beta", [1.0])])
    query = " ".join(f"q{i}" for i in range(20))
    packed = pack_context(store, query, [1.0], arm="dense", k=4, window=5)
    assert packed.slots == []
    assert packed.n_tokens == 0
    assert count_core_tokens(packed.text) <= 5


def test_many_slots_fill_the_budget_exactly():
    slots = [(sid, " ".join(f"w{sid}_{i}" for i in range(64)), [1.0, float(sid)])
             for sid in range(10)]
    store = FakeStore(slots)
    packed = pack_context(store, "", [1.0, 0.0], arm="dense", k=10)
    assert packed.n_tokens == MAX_RETRIEVED_TOKENS
    assert count_core_tokens(packed.text) == MAX_RETRIEVED_TOKENS


# ---------------------------------------------------------------------------
# provenance passthrough
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arm", READ_ARMS)
def test_provenance_slots_are_retrieved_ids_in_order(arm):
    store = FakeStore([
        (1, "fact one", [1.0, 0.0, 0.0]),
        (2, "fact two", [0.9, 0.1, 0.0]),
        (3, "fact three", [0.0, 1.0, 0.0]),
        (4, "fact four", [0.0, 0.0, 1.0]),
    ])
    packed = pack_context(store, "fact one", [1.0, 0.0, 0.0], arm=arm, k=4)
    assert packed.slots == list(dict.fromkeys(packed.slots))  # no duplicates
    known = {sid for sid, _, _ in store._slots}
    assert set(packed.slots) <= known
    # packed order is exactly the recorded ranking order
    rank_arm = "hybrid_rrf" if arm == "hybrid_rrf" else arm
    if arm == "no_store":
        assert packed.ranks == {}
    else:
        by_rank = sorted(packed.ranks[rank_arm], key=packed.ranks[rank_arm].get)
        assert packed.slots == [sid for sid in by_rank if sid in packed.slots]
        # every packed slot's payload text is actually in the context
        texts = {sid: text for sid, text, _ in store._slots}
        for sid in packed.slots:
            assert texts[sid] in packed.text
