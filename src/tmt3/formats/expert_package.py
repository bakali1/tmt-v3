"""Expert package format (unified plan §6.4).

Package fields: {adapter_weights, router_centroid, encoder_version_hash,
core_version_hash, stream_hash, tiers_used, validation_card
{ACQUIRE/RETAINx3/NO-REGRESSION/speed deltas}, parent_id} plus
``format_version``.

Records are immutable, versioned JSON objects: ``to_json()`` / ``from_json()``
and ``to_dict()`` / ``from_dict()`` reject unknown versions with
``FormatVersionError`` and missing/unknown fields with ``MissingFieldError`` /
``UnknownFieldError``. ``adapter_weights_path`` names the adapter blob on disk;
weights themselves are never inlined in JSON.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from typing import Any

from .lifelog import TRUST_TIERS

__all__ = [
    "FORMAT_VERSION",
    "SUPPORTED_FORMAT_VERSIONS",
    "KEY_DIM",
    "ExpertPackageError",
    "FormatVersionError",
    "MissingFieldError",
    "UnknownFieldError",
    "PackageValidationError",
    "ValidationCardError",
    "ValidationCard",
    "ExpertPackage",
]

FORMAT_VERSION = 1
SUPPORTED_FORMAT_VERSIONS = (FORMAT_VERSION,)

#: Router centroids live in the frozen embedder's space (unified plan §4.3).
KEY_DIM = 384


class ExpertPackageError(ValueError):
    """Base class for every expert-package serialization/validation error."""


class FormatVersionError(ExpertPackageError):
    """Record carries a ``format_version`` this reader does not know."""


class MissingFieldError(ExpertPackageError):
    """Record is missing a required field."""


class UnknownFieldError(ExpertPackageError):
    """Record carries a field that is not part of this format version."""


class PackageValidationError(ExpertPackageError):
    """An ExpertPackage/ValidationCard field failed validation."""


class ValidationCardError(PackageValidationError):
    """A ValidationCard field failed validation."""


def _check_float(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PackageValidationError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise PackageValidationError(f"{name} must be finite, got {value!r}")


def _check_str(name: str, value: Any, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise PackageValidationError(f"{name} must be a str, got {type(value).__name__}")
    if not allow_empty and not value:
        raise PackageValidationError(f"{name} must be non-empty")


def _check_vector(name: str, value: Any) -> None:
    if not isinstance(value, (list, tuple)):
        raise PackageValidationError(f"{name} must be a list/tuple of floats")
    if len(value) != KEY_DIM:
        raise PackageValidationError(f"{name} must have {KEY_DIM} dimensions, got {len(value)}")
    for i, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise PackageValidationError(
                f"{name}[{i}] must be a number, got {type(item).__name__}"
            )
        if not math.isfinite(item):
            raise PackageValidationError(f"{name}[{i}] must be finite, got {item!r}")


def _check_mapping(name: str, data: Any) -> None:
    if not isinstance(data, dict):
        raise ExpertPackageError(
            f"{name} must be decoded from a JSON object, got {type(data).__name__}"
        )


def _check_version(name: str, data: dict[str, Any], supported: tuple[int, ...]) -> None:
    if "format_version" not in data:
        raise MissingFieldError(f"{name} missing required field: format_version")
    version = data["format_version"]
    if isinstance(version, bool) or version not in supported:
        raise FormatVersionError(
            f"{name} format_version {version!r} is not supported; known versions: {supported}"
        )


def _check_wire_fields(name: str, data: dict[str, Any], known: set[str]) -> None:
    missing = sorted(known - data.keys())
    if missing:
        raise MissingFieldError(f"{name} missing required field(s): {', '.join(missing)}")
    unknown = sorted(data.keys() - known)
    if unknown:
        raise UnknownFieldError(f"{name} has unknown field(s): {', '.join(unknown)}")


@dataclass
class ValidationCard:
    """Ruler verdicts recorded before an expert may be promoted (unified plan §6.4)."""

    acquire: float
    retain_core: float
    retain_store: float
    retain_experts: float
    no_regression: bool
    speed_deltas: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        _check_float("acquire", self.acquire)
        _check_float("retain_core", self.retain_core)
        _check_float("retain_store", self.retain_store)
        _check_float("retain_experts", self.retain_experts)
        if not isinstance(self.no_regression, bool):
            raise ValidationCardError(
                f"no_regression must be a bool, got {type(self.no_regression).__name__}"
            )
        if not isinstance(self.speed_deltas, dict):
            raise ValidationCardError(
                f"speed_deltas must be a dict, got {type(self.speed_deltas).__name__}"
            )
        for key, value in self.speed_deltas.items():
            _check_str("speed_deltas key", key)
            _check_float(f"speed_deltas[{key!r}]", value)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "acquire": self.acquire,
            "retain_core": self.retain_core,
            "retain_store": self.retain_store,
            "retain_experts": self.retain_experts,
            "no_regression": self.no_regression,
            "speed_deltas": dict(self.speed_deltas),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ValidationCard":
        _check_mapping("ValidationCard", data)
        _check_wire_fields("ValidationCard", data, {f.name for f in fields(cls)})
        card = cls(**data)
        card.validate()
        return card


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

    def validate(self) -> None:
        if self.format_version not in SUPPORTED_FORMAT_VERSIONS:
            raise FormatVersionError(
                f"ExpertPackage format_version {self.format_version!r} is not supported; "
                f"known versions: {SUPPORTED_FORMAT_VERSIONS}"
            )
        _check_str("expert_id", self.expert_id)
        _check_str("adapter_weights_path", self.adapter_weights_path)
        _check_vector("router_centroid", self.router_centroid)
        _check_str("encoder_version_hash", self.encoder_version_hash)
        _check_str("core_version_hash", self.core_version_hash)
        _check_str("stream_hash", self.stream_hash)
        if not isinstance(self.tiers_used, list) or not self.tiers_used:
            raise PackageValidationError("tiers_used must be a non-empty list of trust tiers")
        if len(set(self.tiers_used)) != len(self.tiers_used):
            raise PackageValidationError(f"tiers_used has duplicates: {self.tiers_used!r}")
        for tier in self.tiers_used:
            if tier not in TRUST_TIERS:
                raise PackageValidationError(f"tiers_used entry {tier!r} not in {TRUST_TIERS}")
        if not isinstance(self.validation_card, ValidationCard):
            raise PackageValidationError(
                "validation_card must be a ValidationCard, got "
                f"{type(self.validation_card).__name__}"
            )
        self.validation_card.validate()
        if self.parent_id is not None:
            _check_str("parent_id", self.parent_id)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "format_version": self.format_version,
            "expert_id": self.expert_id,
            "adapter_weights_path": self.adapter_weights_path,
            "router_centroid": [float(x) for x in self.router_centroid],
            "encoder_version_hash": self.encoder_version_hash,
            "core_version_hash": self.core_version_hash,
            "stream_hash": self.stream_hash,
            "tiers_used": list(self.tiers_used),
            "validation_card": self.validation_card.to_dict(),
            "parent_id": self.parent_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExpertPackage":
        _check_mapping("ExpertPackage", data)
        _check_version("ExpertPackage", data, SUPPORTED_FORMAT_VERSIONS)
        _check_wire_fields("ExpertPackage", data, {f.name for f in fields(cls)})
        card = data["validation_card"]
        if isinstance(card, dict):
            card = ValidationCard.from_dict(card)
        package = cls(**{**data, "validation_card": card})
        package.validate()
        return package

    def to_json(self) -> str:
        """Serialize to one compact JSON line (JSONL-safe, no embedded newlines)."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "ExpertPackage":
        if not isinstance(text, str):
            raise ExpertPackageError(
                f"ExpertPackage JSON must be a str, got {type(text).__name__}"
            )
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ExpertPackageError(f"ExpertPackage is not valid JSON: {exc}") from exc
        return cls.from_dict(data)
