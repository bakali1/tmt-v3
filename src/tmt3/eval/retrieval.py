"""Retrieval-recall ruler: recall@k of the gold slot, per retrieval arm.

recall@k (k in {1,4,8}) of the gold slot on probe queries, per arm (dense
cosine / BM25 / hybrid RRF), reported separately from end-to-end accuracy so a
retrieval failure is never misread as a mechanism failure (unified plan §7.1
ruler 5).

The ruler is deliberately independent of the model: it scores the STORE read
path on its own, against gold slot ids.  An end-to-end number (does the model
answer?) is a different measurement and must be reported as such -- a low
end-to-end score with recall@k at 1.0 is a mechanism failure; a low
end-to-end score with recall@k low is a retrieval failure first.

Inputs
------
``index``    a :class:`SlotIndex` (or a sequence of :class:`Slot`): slot id,
             key vector (the frozen embedder's 384-d space in production; any
             fixed dimension here) and the raw payload text.
``queries``  a :class:`Query` or a sequence of them: query vector, query
             text and the ``gold_slot_id`` that retrieval must find.

Arms
----
``dense``       cosine similarity between the query vector and the slot key
                vectors.
``bm25``        Okapi BM25 over the tokenized payload/query text
                (``k1=1.5``, ``b=0.75``): the lexical arm that must catch exact
                ids, codes and rare tokens a semantic embedder misses.
``hybrid_rrf``  reciprocal-rank fusion of the two rankings
                (``1/(60+rank_dense) + 1/(60+rank_bm25)``).

Every arm ranks ALL slots for every query; a query's gold slot is a hit when
it is in the top-k.  Ties break by slot order (stable sort), so results are
deterministic.  ``per_arm[arm][k]`` is the fraction of queries with a hit.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

#: the standard arms, always reported (labelled by these names)
ARMS = ("dense", "bm25", "hybrid_rrf")
#: the standard k values of the ruler (k is a parameter, these are the report set)
STANDARD_KS = (1, 4, 8)
#: RRF damping constant (the standard 60)
RRF_K = 60
#: BM25 parameters
BM25_K1 = 1.5
BM25_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Slot:
    """One retrievable slot: id, key vector, raw payload text."""

    slot_id: str
    key_vector: np.ndarray
    text: str = ""


@dataclass(frozen=True)
class Query:
    """One probe: query vector, query text, and the slot that must be found."""

    query_vector: np.ndarray
    text: str = ""
    gold_slot_id: str = ""


@dataclass
class SlotIndex:
    """A fixed set of slots (the store's retrieval index for one ruler run)."""

    slots: list[Slot]

    def __post_init__(self) -> None:
        if not self.slots:
            raise ValueError("SlotIndex needs at least one slot")
        ids = [s.slot_id for s in self.slots]
        if len(set(ids)) != len(ids):
            raise ValueError("slot_id values must be unique")
        shapes = {np.asarray(s.key_vector).shape for s in self.slots}
        if len(shapes) != 1:
            raise ValueError(
                f"slot key vectors must share one shape; got {sorted(shapes)}")
        shape = next(iter(shapes))
        if len(shape) != 1:
            raise ValueError(f"slot key vectors must be 1-D; got {shape}")

    @property
    def ids(self) -> list[str]:
        return [s.slot_id for s in self.slots]

    @property
    def texts(self) -> list[str]:
        return [s.text for s in self.slots]

    def matrix(self) -> np.ndarray:
        """(n_slots, dim) float64 key-vector matrix."""
        return np.stack([np.asarray(s.key_vector, dtype=np.float64).ravel()
                         for s in self.slots])


@dataclass
class RetrievalResult:
    """Per-arm recall: ``per_arm[arm][k]`` (k is the requested cutoff)."""

    #: arm name -> {k: recall@k}
    per_arm: dict[str, dict[int, float]] = field(default_factory=dict)
    n_queries: int = 0
    k: int = 0
    arms: tuple[str, ...] = ()


def _as_index(index: Any) -> SlotIndex:
    if isinstance(index, SlotIndex):
        return index
    if isinstance(index, (Sequence, np.ndarray)) or hasattr(index, "__iter__"):
        slots = list(index)
        if slots and all(isinstance(s, Slot) for s in slots):
            return SlotIndex(slots)
    raise TypeError("index must be a SlotIndex or a sequence of Slot")


def _as_queries(queries: Any) -> list[Query]:
    if isinstance(queries, Query):
        queries = [queries]
    out = list(queries)
    if not out:
        raise ValueError("no queries: there is nothing to measure")
    for i, q in enumerate(out):
        if not isinstance(q, Query):
            raise TypeError(f"query {i} is not a Query; got {type(q).__name__}")
        if not q.gold_slot_id:
            raise ValueError(f"query {i} has no gold_slot_id")
    return out


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------
class _BM25:
    """Okapi BM25 over tokenized documents."""

    def __init__(self, docs: list[list[str]], k1: float = BM25_K1,
                 b: float = BM25_B) -> None:
        self.docs = docs
        self.k1, self.b = float(k1), float(b)
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / self.n if self.n else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0
        self.tfs = [Counter(d) for d in docs]
        self.df: Counter[str] = Counter()
        for tf in self.tfs:
            self.df.update(tf.keys())

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        for term in query_tokens:
            df = self.df.get(term, 0)
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if not f:
                    continue
                dl = len(self.docs[i])
                out[i] += idf * f * (self.k1 + 1.0) / (
                    f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
        return out


def _normalize_rows(mat: np.ndarray, what: str) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1)
    bad = np.flatnonzero(norms == 0)
    if len(bad):
        raise ValueError(f"{what} {int(bad[0])} has zero norm: cosine is undefined")
    return mat / norms[:, None]


def _rank_positions(scores: np.ndarray) -> np.ndarray:
    """1-based rank of every slot under descending score (ties: slot order)."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
    return ranks


# ---------------------------------------------------------------------------
# the ruler
# ---------------------------------------------------------------------------
def recall_at_k(index: Any, queries: Any, k: int) -> RetrievalResult:
    """recall@k of the gold slot for the dense, BM25 and hybrid-RRF arms.

    ``index``: :class:`SlotIndex` or a sequence of :class:`Slot`.
    ``queries``: :class:`Query` or a sequence of them.
    ``k``: the cutoff (the ruler's standard set is {1, 4, 8}).

    Raises on a broken fixture (empty index/queries, duplicate slot ids,
    zero-norm vectors, a gold slot that is not in the index): a recall over a
    broken fixture is not a number.
    """
    idx = _as_index(index)
    qs = _as_queries(queries)
    k = int(k)
    n = len(idx.slots)
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}] for {n} slots; got {k}")

    gold_pos = {s.slot_id: i for i, s in enumerate(idx.slots)}
    mat = _normalize_rows(idx.matrix(), "slot key vector")
    dim = mat.shape[1]
    bm25 = _BM25([_tokenize(t) for t in idx.texts])

    hits: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for qi, q in enumerate(qs):
        if q.gold_slot_id not in gold_pos:
            raise ValueError(
                f"query {qi}: gold slot {q.gold_slot_id!r} is not in the index")
        gold = gold_pos[q.gold_slot_id]
        qv = np.asarray(q.query_vector, dtype=np.float64).ravel()
        if qv.shape != (dim,):
            raise ValueError(
                f"query {qi}: vector shape {qv.shape} != index dimension {dim}")
        qn = _normalize_rows(qv[None, :], f"query {qi} vector")[0]
        dense = mat @ qn
        lexical = bm25.scores(_tokenize(q.text))
        fused = (1.0 / (RRF_K + _rank_positions(dense))
                 + 1.0 / (RRF_K + _rank_positions(lexical)))
        for arm, scores in (("dense", dense), ("bm25", lexical),
                            ("hybrid_rrf", fused)):
            top = np.argsort(-scores, kind="stable")[:k]
            hits[arm].append(1.0 if gold in top else 0.0)

    per_arm = {arm: {k: float(np.mean(v))} for arm, v in hits.items()}
    return RetrievalResult(per_arm=per_arm, n_queries=len(qs), k=k, arms=ARMS)
