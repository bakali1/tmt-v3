"""Expert package format (frozen interface; filled in Wave 1).

Package fields per unified plan §6.4: {adapter_weights, router_centroid,
encoder_version_hash, core_version_hash, stream_hash, tiers_used,
validation_card{ACQUIRE/RETAINx3/NO-REGRESSION/speed deltas}, parent_id}.
"""

from __future__ import annotations

from dataclasses import dataclass, field

FORMAT_VERSION = 1


@dataclass
class ValidationCard:
    acquire: float
    retain_core: float
    retain_store: float
    retain_experts: float
    no_regression: bool
    speed_deltas: dict[str, float] = field(default_factory=dict)


@dataclass
class ExpertPackage:
    expert_id: str
    adapter_weights_path: str
    router_centroid: list[float]  # frozen-embedder space
    encoder_version_hash: str
    core_version_hash: str
    stream_hash: str
    tiers_used: list[str]
    validation_card: ValidationCard
    parent_id: str | None = None
    format_version: int = FORMAT_VERSION
