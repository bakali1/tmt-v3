"""Prepend-RAG read path: pack retrieved slots into the context window.

Frozen interface for Phase 1a. W-A2 fills it in.
Arms (unified plan §4.1, §8 Phase 1a): dense | bm25 | hybrid_rrf | no_store.
"""

from __future__ import annotations

from dataclasses import dataclass, field

READ_ARMS = ("dense", "bm25", "hybrid_rrf", "no_store")

MAX_SLOT_TOKENS = 64
MAX_CONTEXT_TOKENS = 512
MAX_RETRIEVED_TOKENS = 256


@dataclass
class PackedContext:
    text: str
    slots: list[int] = field(default_factory=list)
    n_tokens: int = 0
    arm: str = "dense"


def pack_context(
    store,
    query_text: str,
    query_vector: list[float],
    arm: str = "dense",
    k: int = 4,
    slot_tokens: int = MAX_SLOT_TOKENS,
    window: int = MAX_CONTEXT_TOKENS,
) -> PackedContext:
    raise NotImplementedError
