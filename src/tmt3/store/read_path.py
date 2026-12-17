"""Prepend-RAG read path: pack retrieved slots into the context window.

Arms (unified plan §4.1, §8 Phase 1a): ``dense`` | ``bm25`` | ``hybrid_rrf`` |
``no_store``.

Budget (unified plan §4.1/§11): each slot's text is capped at ``slot_tokens``
(≤64), the retrieved prefix is capped at 256 tokens and never takes more than
``window - query tokens``, so the packed context (prefix + query) never exceeds
the window. ``PackedContext.slots`` carries the retrieved slot ids in packed
order (provenance passthrough); ``n_tokens`` counts the prepended prefix only.

Scoring is shared with the retrieval-recall ruler (:mod:`tmt3.eval.retrieval`):
the same tokenizer, the same Okapi BM25 (k1=1.5, b=0.75) and the same RRF
damping constant (60), so a recall@k measured by the ruler predicts what the
read path retrieves. The ruler's helpers are imported from it unchanged; the
ruler file is owned by the Phase-0 instruments, not by this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from tmt3.eval.retrieval import BM25_B, BM25_K1, RRF_K, _BM25, _tokenize
from tmt3.formats.lifelog import count_core_tokens

READ_ARMS = ("dense", "bm25", "hybrid_rrf", "no_store")

MAX_SLOT_TOKENS = 64
MAX_CONTEXT_TOKENS = 512
MAX_RETRIEVED_TOKENS = 256

#: separator between prepended slot payloads (and between the prefix and the query)
_SLOT_SEPARATOR = "\n"


class ReadPathError(ValueError):
    """Base error for read-path misuse."""


class UnknownReadArm(ReadPathError):
    """An arm name that is not in :data:`READ_ARMS`."""


@dataclass
class PackedContext:
    text: str
    slots: list[int] = field(default_factory=list)
    n_tokens: int = 0
    arm: str = "dense"
    #: arm -> {slot_id: 1-based rank}; ``hybrid_rrf`` records its component
    #: rankings ("dense", "bm25") plus the fused one.
    ranks: dict[str, dict[int, int]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# token accounting
# ---------------------------------------------------------------------------
def _truncate_to_token_cap(text: str, cap: int) -> str:
    """Longest prefix of ``text`` with at most ``cap`` core tokens.

    Uses the same conservative proxy as slot validation
    (:func:`tmt3.formats.lifelog.count_core_tokens`). Token count is monotone
    non-decreasing as a prefix grows, so a binary search finds the exact cap:
    when ``text`` holds more than ``cap`` tokens the result holds exactly
    ``cap`` (one more character would overshoot).
    """
    if cap <= 0:
        return ""
    if count_core_tokens(text) <= cap:
        return text
    lo, hi = 0, len(text)
    while lo < hi:  # largest end with count(text[:end]) <= cap; count(hi) > cap
        mid = (lo + hi + 1) // 2
        if count_core_tokens(text[:mid]) <= cap:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


# ---------------------------------------------------------------------------
# store access
# ---------------------------------------------------------------------------
def _payload_items(store: Any) -> list[tuple[int, str]]:
    """Retrievable ``(slot_id, payload text)`` pairs from the store.

    ``SlotStore.iter_payloads(retrievable_only=True)`` is the interface; it may
    yield ``(slot_id, text)`` pairs or slot objects carrying ``slot_id`` and
    ``payload_raw_text`` (SlotRecord / RetrievedSlot). Anything else is a
    broken interface, not a guess.
    """
    iter_payloads = getattr(store, "iter_payloads", None)
    if iter_payloads is None:
        raise ReadPathError(
            "store does not expose iter_payloads(retrievable_only=...): the "
            "bm25 and hybrid_rrf arms need the lexical index"
        )
    items: list[tuple[int, str]] = []
    for item in iter_payloads(retrievable_only=True):
        if isinstance(item, (tuple, list)) and len(item) == 2:
            slot_id, text = item
        elif hasattr(item, "slot_id") and hasattr(item, "payload_raw_text"):
            slot_id, text = item.slot_id, item.payload_raw_text
        else:
            raise ReadPathError(
                "iter_payloads must yield (slot_id, text) pairs or objects with "
                f"slot_id/payload_raw_text; got {type(item).__name__}"
            )
        items.append((int(slot_id), str(text)))
    return items


def _dedupe(ranked: Iterator[tuple[int, str]]) -> list[tuple[int, str]]:
    seen: set[int] = set()
    out: list[tuple[int, str]] = []
    for slot_id, text in ranked:
        if slot_id in seen:
            continue
        seen.add(slot_id)
        out.append((slot_id, text))
    return out


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------
def _dense_ranking(store: Any, query_vector: list[float], k: int) -> list[tuple[int, str]]:
    """Dense ranking: the store's own ``query`` order, top-k."""
    if k <= 0:
        return []
    hits = store.query(query_vector, k=k)
    return _dedupe((int(r.slot_id), str(r.payload_raw_text)) for r in hits)


def _lexical_ranking(items: list[tuple[int, str]], query_text: str) -> list[tuple[int, str]]:
    """BM25 ranking of every retrievable payload against the query text.

    Ties break by descending score then ascending slot id: deterministic
    whatever order the store iterates in.
    """
    scorer = _BM25([_tokenize(text) for _, text in items])
    scores = scorer.scores(_tokenize(query_text))
    order = sorted(range(len(items)), key=lambda i: (-float(scores[i]), items[i][0]))
    return [items[i] for i in order]


def _rank_map(ranked: list[tuple[int, str]]) -> dict[int, int]:
    return {slot_id: rank for rank, (slot_id, _) in enumerate(ranked, start=1)}


def _rrf_ranking(
    rankings: dict[str, list[tuple[int, str]]],
) -> list[tuple[int, str]]:
    """Reciprocal-rank fusion: ``sum(1 / (RRF_K + rank))`` over the arms."""
    texts: dict[int, str] = {}
    fused: dict[int, float] = {}
    for ranked in rankings.values():
        for rank, (slot_id, text) in enumerate(ranked, start=1):
            texts.setdefault(slot_id, text)
            fused[slot_id] = fused.get(slot_id, 0.0) + 1.0 / (RRF_K + rank)
    order = sorted(fused, key=lambda slot_id: (-fused[slot_id], slot_id))
    return [(slot_id, texts[slot_id]) for slot_id in order]


# ---------------------------------------------------------------------------
# the read path
# ---------------------------------------------------------------------------
def pack_context(
    store: Any,
    query_text: str,
    query_vector: list[float],
    arm: str = "dense",
    k: int = 4,
    slot_tokens: int = MAX_SLOT_TOKENS,
    window: int = MAX_CONTEXT_TOKENS,
) -> PackedContext:
    """Retrieve top-k slots for the query and pack them as a prepended prefix.

    ``arm``: one of :data:`READ_ARMS`. ``no_store`` never touches the store.
    ``slot_tokens`` is clamped to the hard §4.1 cap (:data:`MAX_SLOT_TOKENS`).
    The whole packed context (prefix + query) never exceeds ``window`` tokens
    and the prefix never exceeds :data:`MAX_RETRIEVED_TOKENS`.
    """
    if arm not in READ_ARMS:
        raise UnknownReadArm(f"unknown read arm {arm!r}; known arms: {READ_ARMS}")
    k = int(k)
    if k < 0:
        raise ReadPathError(f"k must be >= 0, got {k}")
    window = int(window)
    if window < 1:
        raise ReadPathError(f"window must be >= 1, got {window}")
    slot_tokens = int(slot_tokens)
    if slot_tokens < 1:
        raise ReadPathError(f"slot_tokens must be >= 1, got {slot_tokens}")
    cap = min(slot_tokens, MAX_SLOT_TOKENS)  # the §4.1 slot cap is hard

    query = str(query_text)
    query_tokens = count_core_tokens(query)
    if query_tokens > window:  # the query alone must fit the window
        query = _truncate_to_token_cap(query, window)
        query_tokens = count_core_tokens(query)
    budget = min(MAX_RETRIEVED_TOKENS, window - query_tokens)

    ranks: dict[str, dict[int, int]] = {}
    if arm == "no_store":
        ranked: list[tuple[int, str]] = []
    elif arm == "dense":
        ranked = _dense_ranking(store, query_vector, k)[:k]
        ranks["dense"] = _rank_map(ranked)
    elif arm == "bm25":
        ranked = _lexical_ranking(_payload_items(store), query)[:k]
        ranks["bm25"] = _rank_map(ranked)
    else:  # hybrid_rrf
        components = {
            "dense": _dense_ranking(store, query_vector, k)[:k],
            "bm25": _lexical_ranking(_payload_items(store), query)[:k],
        }
        ranked = _rrf_ranking(components)[:k]
        for name, component in components.items():
            ranks[name] = _rank_map(component)
        ranks["hybrid_rrf"] = _rank_map(ranked)

    pieces: list[str] = []
    slots: list[int] = []
    used = 0
    for slot_id, text in ranked:
        remaining = budget - used
        if remaining <= 0:
            break
        piece = _truncate_to_token_cap(str(text), min(cap, remaining))
        if not piece:
            continue
        pieces.append(piece)
        slots.append(slot_id)
        used += count_core_tokens(piece)

    prefix = _SLOT_SEPARATOR.join(pieces)
    if prefix and query:
        text = f"{prefix}{_SLOT_SEPARATOR}{query}"
    else:
        text = prefix or query
    return PackedContext(text=text, slots=slots, n_tokens=used, arm=arm, ranks=ranks)
