"""Embedder protocol + a deterministic stand-in for plumbing tests.

The real embedder is locked in D2 (all-MiniLM-L6-v2, ``encoder_version_hash``
from ``tools/check_embedder.py``). Until that lock exists, 1a plumbing runs
with :class:`HashingEmbedder`, which is clearly NOT MiniLM and must never be
recorded as a locked encoder.
"""

from __future__ import annotations

from typing import Protocol


class EmbedderProtocol(Protocol):
    """What the store needs from an embedder: a stable address space."""

    encoder_version_hash: str

    def encode(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic byte-hash embedder for plumbing only - NOT MiniLM.

    ``encoder_version_hash`` is prefixed ``stand-in:`` on purpose so a result
    computed with it can never be mistaken for a D2-locked measurement.
    """

    encoder_version_hash = "stand-in:hashing:v1"

    def __init__(self, dim: int = 384) -> None:
        raise NotImplementedError

    def encode(self, text: str) -> list[float]:
        raise NotImplementedError
