"""Gate for the retrieval-recall ruler (unified plan §7.1 ruler 5).

Required by the Phase-0 exit gate:
  * recall@k on a synthetic index is exact for the dense arm;
  * per-arm results are labelled (dense / bm25 / hybrid_rrf);
  * the BM25 and hybrid arms run and return plausible numbers.
"""

import numpy as np
import pytest

from tmt3.eval.retrieval import (
    ARMS,
    Query,
    RetrievalResult,
    Slot,
    SlotIndex,
    recall_at_k,
)


def make_index(n=8, dim=8):
    vecs = np.eye(n, dim)
    texts = [f"alpha{i} beta{i} gamma{i}" for i in range(n)]
    return SlotIndex([Slot(f"s{i}", vecs[i], texts[i]) for i in range(n)])


def gold_queries(idx):
    vecs = idx.matrix()
    return [Query(vecs[i], idx.texts[i], f"s{i}") for i in range(len(idx.slots))]


# ---------------------------------------------------------------------------
# dense arm is exact on a clean synthetic index
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 4, 8])
def test_dense_exact(k):
    idx = make_index()
    r = recall_at_k(idx, gold_queries(idx), k)
    assert r.per_arm["dense"][k] == 1.0


def test_dense_partial_recall_is_exact():
    idx = make_index()
    # query closest to s1 but gold is s0: miss at k=1, hit at k=4
    q = Query(np.eye(8)[0] + 1.5 * np.eye(8)[1], "alpha0 beta0 gamma0", "s0")
    r1 = recall_at_k(idx, [q], 1)
    r4 = recall_at_k(idx, [q], 4)
    assert r1.per_arm["dense"][1] == 0.0
    assert r4.per_arm["dense"][4] == 1.0


# ---------------------------------------------------------------------------
# per-arm labelling and plausible BM25 / hybrid numbers
# ---------------------------------------------------------------------------
def test_per_arm_results_are_labelled():
    idx = make_index()
    r = recall_at_k(idx, gold_queries(idx), 4)
    assert isinstance(r, RetrievalResult)
    assert tuple(r.per_arm) == ARMS
    assert set(ARMS) == {"dense", "bm25", "hybrid_rrf"}
    assert r.k == 4 and r.n_queries == len(idx.slots)
    for arm in ARMS:
        assert 4 in r.per_arm[arm]
        assert 0.0 <= r.per_arm[arm][4] <= 1.0


def test_bm25_and_hybrid_run_and_are_plausible():
    idx = make_index()
    qs = gold_queries(idx)  # each query text is exactly its gold slot's text
    for k in (1, 4, 8):
        r = recall_at_k(idx, qs, k)
        # unique per-slot tokens: the lexical arm must find the gold slot
        assert r.per_arm["bm25"][k] == 1.0
        # fusion of two perfect rankings is still perfect
        assert r.per_arm["hybrid_rrf"][k] == 1.0
        for arm in ARMS:
            assert np.isfinite(r.per_arm[arm][k])


def test_recall_is_monotone_in_k():
    rng = np.random.default_rng(0)
    n, dim = 16, 12
    vecs = rng.normal(size=(n, dim))
    slots = [Slot(f"s{i}", vecs[i], f"doc {i} shared token") for i in range(n)]
    idx = SlotIndex(slots)
    qs = []
    for _ in range(20):
        qv = rng.normal(size=dim)
        gold = f"s{int(rng.integers(0, n))}"
        qs.append(Query(qv, "shared token", gold))
    values = {}
    for k in (1, 4, 8):
        r = recall_at_k(idx, qs, k)
        for arm in ARMS:
            values[(arm, k)] = r.per_arm[arm][k]
            assert 0.0 <= values[(arm, k)] <= 1.0
    for arm in ARMS:
        assert values[(arm, 1)] <= values[(arm, 4)] <= values[(arm, 8)]


def test_empty_texts_do_not_crash_the_lexical_arm():
    idx = SlotIndex([Slot(f"s{i}", np.eye(4)[i], "") for i in range(4)])
    qs = [Query(np.eye(4)[i], "", f"s{i}") for i in range(4)]
    r = recall_at_k(idx, qs, 4)
    for arm in ARMS:
        assert np.isfinite(r.per_arm[arm][4])


# ---------------------------------------------------------------------------
# broken fixtures are refused
# ---------------------------------------------------------------------------
def test_broken_fixtures_refused():
    idx = make_index()
    qs = gold_queries(idx)
    with pytest.raises(ValueError):
        recall_at_k(idx, qs, 0)
    with pytest.raises(ValueError):
        recall_at_k(idx, qs, 9)
    with pytest.raises(ValueError):
        recall_at_k(idx, [], 1)
    with pytest.raises(ValueError):
        recall_at_k(idx, [Query(np.eye(8)[0], "x", "not-a-slot")], 1)
    with pytest.raises(ValueError):
        recall_at_k(idx, [Query(np.ones(3), "x", "s0")], 1)
    with pytest.raises(ValueError):
        SlotIndex([Slot("s", np.eye(4)[0]), Slot("s", np.eye(4)[1])])
    with pytest.raises(ValueError):
        SlotIndex([])
    with pytest.raises(ValueError):
        recall_at_k(SlotIndex([Slot("s", np.zeros(4), "x")]),
                    [Query(np.eye(4)[0], "x", "s")], 1)


def test_plain_slot_list_and_single_query_accepted():
    idx = make_index(4, dim=4)
    r = recall_at_k(idx.slots, Query(np.eye(4)[2], "alpha2 beta2 gamma2", "s2"),
                    1)
    assert r.per_arm["dense"][1] == 1.0
    assert r.n_queries == 1
