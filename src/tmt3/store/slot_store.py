"""Append-only episodic slot store with role-split writes and probe quarantine.

Frozen interface for Phase 1a (unified plan §4.2, §6.2). W-A1 fills it in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from tmt3.formats.lifelog import SlotRecord


class StoreError(ValueError):
    """Base error for store misuse."""


class RetrievabilityViolation(StoreError):
    """A T0 assistant_unverified item tried to enter the retrieval index."""


@dataclass
class RetrievedSlot:
    slot_id: int
    payload_raw_text: str
    score: float
    trust_tier: str
    role: str
    provenance: dict[str, Any] = field(default_factory=dict)


class SlotStore:
    """Append-only slot table + index. Exact search up to ``max_slots``."""

    def __init__(self, max_slots: int = 200_000, key_dim: int = 384) -> None:
        raise NotImplementedError

    def append(self, record: SlotRecord) -> int:
        """Validate role-split, append, index if retrievable. Returns slot_id."""
        raise NotImplementedError

    def query(
        self,
        key_vector: list[float],
        k: int = 4,
        include_non_retrievable: bool = False,
    ) -> list[RetrievedSlot]:
        raise NotImplementedError

    def quarantine(self, slot_ids: Iterable[int]) -> int:
        """Exclude slots from retrieval and from the surprise buffer, forever."""
        raise NotImplementedError

    def is_quarantined(self, slot_id: int) -> bool:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class SurpriseBuffer:
    """Ranked backlog of surprising items; quarantined slots never enter."""

    def __init__(self, capacity: int = 10_000) -> None:
        raise NotImplementedError

    def add(self, slot_id: int, score: float) -> None:
        raise NotImplementedError

    def items(self) -> list[tuple[int, float]]:
        raise NotImplementedError
