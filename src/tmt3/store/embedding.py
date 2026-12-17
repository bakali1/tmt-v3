"""Embedder protocol + a deterministic stand-in for plumbing tests.

The real embedder is locked in D2 (all-MiniLM-L6-v2, ``encoder_version_hash``
from ``tools/check_embedder.py``). Until that lock exists, 1a plumbing runs
with :class:`HashingEmbedder`, which is clearly NOT MiniLM and must never be
recorded as a locked encoder.

:class:`HashingEmbedder` is a plumbing stand-in, not a semantic embedder: it
hashes the text's byte n-grams (plus a whole-text marker) into signed
dimensions with SHA-256 and L2-normalizes the result. Same text -> same
vector, different text -> different vector (up to hash collisions), unit
norm always. It carries no notion of meaning - texts that share n-grams are
somewhat similar, unrelated texts are effectively random - so any retrieval
number computed with it is a plumbing check, never a D2 measurement.
"""

from __future__ import annotations

import hashlib
import math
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
    #: byte n-gram width (the text is hashed as overlapping byte windows)
    NGRAM = 3

    def __init__(self, dim: int = 384) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        self.dim = int(dim)

    def encode(self, text: str) -> list[float]:
        """L2-normalized deterministic vector for ``text`` (unit norm)."""
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        data = text.encode("utf-8")
        n = self.NGRAM
        if len(data) <= n:
            grams = [data]
        else:
            grams = [data[i : i + n] for i in range(len(data) - n + 1)]
        # Whole-text marker so texts with the same n-gram multiset (e.g. a
        # shuffled window) still separate.
        grams.append(b"\x00" + data)

        vector = [0.0] * self.dim
        for gram in grams:
            digest = hashlib.sha256(gram).digest()
            index = int.from_bytes(digest[:8], "big") % self.dim
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:  # astronomically unlikely; keep the unit-norm contract
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]
