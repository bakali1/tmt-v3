"""Append-only episodic slot store with role-split writes and probe quarantine.

Phase 1a implementation of the frozen interface (unified plan §4.2, §6.2).

The store is an append-only table of :class:`~tmt3.formats.lifelog.SlotRecord`
rows plus an exact-search index over the L2-normalized key vectors of the
*retrievable* rows (numpy cosine, brute force up to ``max_slots``; ANN only
beyond that, which is a later phase). Retrievability is decided at append time
and can only ever be removed afterwards (quarantine), never granted:

* ``trust_tier == "T0"`` slots are log-only and are never indexed, whatever
  their role or status - an attempt to append one with a retrievable status
  raises :class:`RetrievabilityViolation`.
* ``role == "assistant_unverified"`` text may never be written as ``T1``; it is
  ``T0`` log-only until a recorded verifier promotes the item to ``T2``.
* ``quarantine()`` excludes slots from retrieval and from the surprise buffer
  permanently.

Additive extensions beyond the frozen interface (all optional, documented):

* :class:`StoreCapacityError` - named :class:`StoreError` raised when the
  append-only table reaches ``max_slots`` (eviction is a later phase).
* ``SlotStore.high_water_mark`` - the largest appended ``slot_id`` (the plan's
  snapshot manifests pin ``store_hwm``, §6.2 step 6).
* ``SlotStore.get_record(slot_id)`` - read one stored record (raises
  :class:`StoreError` for an unknown id).
* ``SlotStore.iter_payloads(retrievable_only=True)`` - iterator of
  ``(slot_id, payload_raw_text)`` for the lexical read-path arm (W-A2).
* ``RetrievedSlot.status`` - the stored slot status, filled for audit queries.
* ``SurpriseBuffer(capacity, store=None)``, ``SurpriseBuffer.attach_store`` and
  ``SurpriseBuffer.mark_quarantined`` - quarantine enforcement in the buffer.

Audit mode (``query(..., include_non_retrievable=True)`` and
``iter_payloads(retrievable_only=False)``) returns *everything* stored,
including quarantined rows, because it is offline inspection, not retrieval;
the default mode is the read path and honours both retrievability and
quarantine.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import numpy as np

from tmt3.formats.lifelog import RETRIEVABLE_STATUSES, SlotRecord
from tmt3.formats.lifelog import RetrievabilityViolation as _FormatRetrievabilityViolation

_RETRIEVABLE_STATUSES = frozenset(RETRIEVABLE_STATUSES)


class StoreError(ValueError):
    """Base error for store misuse."""


class StoreCapacityError(StoreError):
    """The append-only table reached ``max_slots`` (eviction is a later phase)."""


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
    #: additive: the stored slot status (filled by audit queries too)
    status: str = "active"


def _as_unit_vector(vector: Any, dim: int, what: str) -> np.ndarray:
    """Validate a vector and L2-normalize it; ``StoreError`` if unusable."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != dim:
        raise StoreError(
            f"{what} must be a 1-D vector of {dim} dimensions, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise StoreError(f"{what} must be finite")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        raise StoreError(f"{what} has zero norm: cosine is undefined")
    return arr / norm


def _is_retrievable(record: SlotRecord) -> bool:
    """Whether a stored record belongs in the retrieval index (role-split applied).

    A ``T0`` slot is never retrievable; ``assistant_unverified`` text only
    becomes retrievable once a recorded verifier has promoted it to ``T2``/``T3``.
    """
    if record.status not in _RETRIEVABLE_STATUSES:
        return False
    if record.trust_tier == "T0":
        return False
    if record.role == "assistant_unverified" and record.trust_tier not in ("T2", "T3"):
        return False
    return True


def _cosine_or_zero(vector: Any, query_unit: np.ndarray) -> float:
    """Cosine for audit mode; a zero/non-finite key scores 0.0 instead of raising."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.shape != query_unit.shape:
        return 0.0
    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not math.isfinite(norm):
        return 0.0
    return float(arr @ query_unit / norm)


class SlotStore:
    """Append-only slot table + index. Exact search up to ``max_slots``."""

    def __init__(self, max_slots: int = 200_000, key_dim: int = 384) -> None:
        if isinstance(max_slots, bool) or not isinstance(max_slots, int) or max_slots < 0:
            raise StoreError(f"max_slots must be an int >= 0, got {max_slots!r}")
        if isinstance(key_dim, bool) or not isinstance(key_dim, int) or key_dim < 1:
            raise StoreError(f"key_dim must be an int >= 1, got {key_dim!r}")
        self.max_slots = int(max_slots)
        self.key_dim = int(key_dim)
        self._records: list[SlotRecord] = []
        self._by_id: dict[int, int] = {}
        # retrieval index: slot ids aligned with L2-normalized rows
        self._index_slots: list[int] = []
        self._index_rows: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self._quarantined: set[int] = set()
        self._hwm = -1

    # ------------------------------------------------------------------ writes
    def append(self, record: SlotRecord) -> int:
        """Validate role-split, append, index if retrievable. Returns slot_id."""
        if not isinstance(record, SlotRecord):
            raise StoreError(f"append expects a SlotRecord, got {type(record).__name__}")
        if len(self._records) >= self.max_slots:
            raise StoreCapacityError(
                f"slot store is full: max_slots={self.max_slots} "
                "(eviction is a later phase)"
            )
        if record.slot_id in self._by_id:
            raise StoreError(
                f"slot_id {record.slot_id} was already appended; the table is append-only"
            )
        key = record.key_vector
        if not isinstance(key, (list, tuple)) or len(key) != self.key_dim:
            got = len(key) if isinstance(key, (list, tuple)) else type(key).__name__
            raise StoreError(
                f"key_vector must have key_dim={self.key_dim} dimensions, got {got}"
            )
        # Role-split invariant, checked before SlotRecord.validate so that the
        # store's own error type is the one callers see.
        if record.trust_tier == "T0" and record.status in _RETRIEVABLE_STATUSES:
            raise RetrievabilityViolation(
                f"T0 slot {record.slot_id} is log-only and cannot be indexed; "
                f"status {record.status!r} would make it retrievable"
            )
        if record.role == "assistant_unverified" and record.trust_tier == "T1":
            raise RetrievabilityViolation(
                f"slot {record.slot_id}: unverified model text cannot be written as T1; "
                "keep it T0/log-only until a recorded verifier promotes it to T2"
            )
        if (
            record.role == "assistant_unverified"
            and record.status in _RETRIEVABLE_STATUSES
            and record.trust_tier not in ("T2", "T3")
        ):
            raise RetrievabilityViolation(
                f"slot {record.slot_id}: assistant_unverified text is only retrievable "
                f"after verification (T2/T3), got {record.trust_tier!r}"
            )
        try:
            record.validate()
        except _FormatRetrievabilityViolation as exc:
            raise RetrievabilityViolation(str(exc)) from exc

        retrievable = _is_retrievable(record)
        # Normalize before mutating so a bad key never half-appends.
        row = _as_unit_vector(key, self.key_dim, "key_vector") if retrievable else None

        self._records.append(record)
        self._by_id[record.slot_id] = len(self._records) - 1
        self._hwm = max(self._hwm, record.slot_id)
        if row is not None:
            self._index_slots.append(record.slot_id)
            self._index_rows.append(row)
            self._matrix = None
        return record.slot_id

    def quarantine(self, slot_ids: Iterable[int]) -> int:
        """Exclude slots from retrieval and from the surprise buffer, forever.

        Returns the number of slots newly quarantined (already-quarantined ids
        are counted once in total and are not re-counted). Raises
        :class:`StoreError` for an unknown id, before marking anything.
        """
        ids = list(slot_ids)
        for slot_id in ids:
            if slot_id not in self._by_id:
                raise StoreError(f"cannot quarantine unknown slot_id {slot_id!r}")
        newly = 0
        for slot_id in ids:
            if self.is_quarantined(slot_id):
                continue
            self._quarantined.add(slot_id)
            newly += 1
        if newly:
            keep = [i for i, sid in enumerate(self._index_slots) if sid not in self._quarantined]
            self._index_slots = [self._index_slots[i] for i in keep]
            self._index_rows = [self._index_rows[i] for i in keep]
            self._matrix = None
        return newly

    # ------------------------------------------------------------------ reads
    def is_quarantined(self, slot_id: int) -> bool:
        if slot_id in self._quarantined:
            return True
        pos = self._by_id.get(slot_id)
        if pos is None:
            return False
        return self._records[pos].status == "quarantined"

    def query(
        self,
        key_vector: list[float],
        k: int = 4,
        include_non_retrievable: bool = False,
    ) -> list[RetrievedSlot]:
        """Top-k by cosine over the retrievable index (audit mode: everything).

        The default read path never returns T0/`assistant_unverified`/inactive
        slots nor quarantined ones. ``include_non_retrievable=True`` is
        audit-only: it ranks every stored slot, quarantined rows included, and
        scores a zero-norm key as 0.0 instead of raising.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise StoreError(f"k must be an int >= 1, got {k!r}")
        query_unit = _as_unit_vector(key_vector, self.key_dim, "query key_vector")

        if include_non_retrievable:
            scored = [
                (_cosine_or_zero(record.key_vector, query_unit), record)
                for record in self._records
            ]
            scored.sort(key=lambda pair: (-pair[0], pair[1].slot_id))
            return [self._to_retrieved(record, score) for score, record in scored[:k]]

        if not self._index_slots:
            return []
        scores = self._index_matrix() @ query_unit
        order = sorted(
            range(len(self._index_slots)),
            key=lambda i: (-float(scores[i]), self._index_slots[i]),
        )[:k]
        out = []
        for i in order:
            slot_id = self._index_slots[i]
            record = self._records[self._by_id[slot_id]]
            out.append(self._to_retrieved(record, float(scores[i])))
        return out

    def iter_payloads(self, retrievable_only: bool = True) -> Iterator[tuple[int, str]]:
        """Yield ``(slot_id, payload_raw_text)`` for the lexical read-path arm.

        Default: retrievable, non-quarantined slots only. ``retrievable_only=
        False`` is audit mode and yields every stored slot.
        """
        for record in self._records:
            if retrievable_only and (
                not _is_retrievable(record) or self.is_quarantined(record.slot_id)
            ):
                continue
            yield record.slot_id, record.payload_raw_text

    def get_record(self, slot_id: int) -> SlotRecord:
        """One stored record by id (additive)."""
        pos = self._by_id.get(slot_id)
        if pos is None:
            raise StoreError(f"unknown slot_id {slot_id!r}")
        return self._records[pos]

    @property
    def high_water_mark(self) -> int:
        """Largest appended slot_id, or -1 for an empty store (additive)."""
        return self._hwm

    def __len__(self) -> int:
        return len(self._records)

    # --------------------------------------------------------------- internal
    def _index_matrix(self) -> np.ndarray:
        if self._matrix is None:
            if self._index_rows:
                self._matrix = np.vstack(self._index_rows)
            else:
                self._matrix = np.empty((0, self.key_dim), dtype=np.float64)
        return self._matrix

    @staticmethod
    def _to_retrieved(record: SlotRecord, score: float) -> RetrievedSlot:
        return RetrievedSlot(
            slot_id=record.slot_id,
            payload_raw_text=record.payload_raw_text,
            score=float(score),
            trust_tier=record.trust_tier,
            role=record.role,
            provenance=dict(record.provenance),
            status=record.status,
        )


class SurpriseBuffer:
    """Ranked backlog of surprising items; quarantined slots never enter.

    Bounded: keeps the ``capacity`` highest scores. One entry per ``slot_id``
    (re-adding keeps the maximum score). ``items()`` is deterministic: score
    descending, then ``slot_id`` ascending. Ties at the capacity boundary keep
    the smaller ``slot_id``.
    """

    def __init__(self, capacity: int = 10_000, store: SlotStore | None = None) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
            raise ValueError(f"capacity must be an int >= 0, got {capacity!r}")
        if store is not None and not isinstance(store, SlotStore):
            raise TypeError(f"store must be a SlotStore, got {type(store).__name__}")
        self.capacity = int(capacity)
        self._store = store
        self._scores: dict[int, float] = {}
        self._heap: list[tuple[float, int]] = []  # (score, -slot_id): min = worst
        self._blocked: set[int] = set()

    def attach_store(self, store: SlotStore) -> None:
        """Attach the slot store whose quarantine blocks entries (additive)."""
        if not isinstance(store, SlotStore):
            raise TypeError(f"store must be a SlotStore, got {type(store).__name__}")
        self._store = store

    def mark_quarantined(self, slot_id: int) -> None:
        """Block one slot id explicitly and drop any existing entry (additive)."""
        self._blocked.add(int(slot_id))
        self._scores.pop(int(slot_id), None)

    def add(self, slot_id: int, score: float) -> None:
        """Offer a surprise score; ignored if the slot is quarantined."""
        sid = int(slot_id)
        value = float(score)
        if not math.isfinite(value):
            raise ValueError(f"surprise score must be finite, got {score!r}")
        if self._is_blocked(sid):
            return
        old = self._scores.get(sid)
        if old is not None and value <= old:
            return
        self._scores[sid] = value
        heapq.heappush(self._heap, (value, -sid))
        self._prune_blocked()
        self._evict()

    def items(self) -> list[tuple[int, float]]:
        """All buffered (slot_id, score) pairs, best first; deterministic."""
        self._prune_blocked()
        return sorted(self._scores.items(), key=lambda pair: (-pair[1], pair[0]))

    def __len__(self) -> int:
        self._prune_blocked()
        return len(self._scores)

    # --------------------------------------------------------------- internal
    def _prune_blocked(self) -> None:
        if self._store is not None or self._blocked:
            for sid in [sid for sid in self._scores if self._is_blocked(sid)]:
                del self._scores[sid]

    def _is_blocked(self, slot_id: int) -> bool:
        if slot_id in self._blocked:
            return True
        return self._store is not None and self._store.is_quarantined(slot_id)

    def _evict(self) -> None:
        while len(self._scores) > self.capacity:
            value, neg_id = heapq.heappop(self._heap)
            sid = -neg_id
            if self._scores.get(sid) == value:
                del self._scores[sid]
