"""Checkpoint hub: content-verified push/pull (frozen interface; filled in Wave 1).

Ported-and-trimmed from the fork's checkpoint_hub.py.
Every checkpoint carries optimizer state + RNG + stream position; promotion
manifests can pin store_hwm, tombstone_log_hash, archive_manifest_hash
(unified plan §6.2 step 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Manifest:
    """Content-addressed checkpoint manifest."""

    tag: str
    sha256: str
    size_bytes: int
    store_hwm: int | None = None
    tombstone_log_hash: str | None = None
    archive_manifest_hash: str | None = None


def push(path: str | Path) -> Manifest:
    raise NotImplementedError


def pull(manifest: Manifest) -> Path:
    raise NotImplementedError


def verify(path: str | Path, manifest: Manifest) -> bool:
    raise NotImplementedError
