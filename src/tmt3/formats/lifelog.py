"""Life-log formats: episodic slot records + wake/sleep event log (frozen
interface; filled in Wave 1).

SlotRecord fields exactly as specified in unified plan §4.2:
{slot_id, episode_id, chunk_idx, key_vector(384d), payload_raw_text(<=64 core
tokens), provenance{source, stream_hash, step}, trust_tier,
role(user|external|assistant_unverified), created_at_step, hit_count,
last_used_step, validated_utility, encoder_version_hash, status}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TRUST_TIERS = ("T0", "T1", "T2", "T3")
ROLES = ("user", "external", "assistant_unverified")

FORMAT_VERSION = 1


@dataclass
class SlotRecord:
    slot_id: int
    episode_id: str
    chunk_idx: int
    key_vector: list[float]  # 384-d frozen-embedder key
    payload_raw_text: str  # <= 64 core tokens
    provenance: dict[str, Any]  # {source, stream_hash, step}
    trust_tier: str
    role: str
    created_at_step: int
    hit_count: int = 0
    last_used_step: int | None = None
    validated_utility: float = 0.0
    encoder_version_hash: str = ""
    status: str = "active"
    format_version: int = FORMAT_VERSION


@dataclass
class LifeLogRecord:
    """One wake/sleep lifecycle event (append-only)."""

    step: int
    kind: str  # "wake" | "sleep" | "promote" | "rollback" | "evict" | ...
    payload: dict[str, Any] = field(default_factory=dict)
    format_version: int = FORMAT_VERSION
