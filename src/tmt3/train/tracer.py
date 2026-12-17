"""Tiny-core tracer: wake stream -> store -> one sleep cycle -> recall after lags.

Frozen interface for Phase 1a (unified plan §8 Phase 1). W-A4 fills it in.
torch is an optional runner dependency (offline copy via TMT_TORCH_SITE).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TraceResult:
    arm: str
    k: int
    slot_tokens: int
    retrieval_recall: dict[int, float] = field(default_factory=dict)  # k -> recall@k
    end_to_end_recall: float = 0.0
    no_store_recall: float = 0.0
    raw_lexical_recall: float = 0.0
    n_params: int = 0
    notes: dict = field(default_factory=dict)


def run_trace(
    stream,
    arm: str = "dense",
    k: int = 4,
    slot_tokens: int = 64,
    seed: int = 0,
    embedder=None,
) -> TraceResult:
    raise NotImplementedError
