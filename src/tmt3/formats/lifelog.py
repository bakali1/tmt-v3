"""Life-log formats: episodic slot records + wake/sleep event log.

Versioned, append-only records from unified plan §4.2 and §6.2. The on-disk
form is JSONL - one JSON object per line - produced by ``to_json()`` and read
back with ``from_json()``. Every record carries ``format_version``; readers
reject any version they do not know with ``FormatVersionError``.

SlotRecord fields are exactly the §4.2 record:
{slot_id, episode_id, chunk_idx, key_vector(384d), payload_raw_text(<=64 core
tokens), provenance{source, stream_hash, step}, trust_tier,
role(user|external|assistant_unverified), created_at_step, hit_count,
last_used_step, validated_utility, encoder_version_hash, status}.

Retrievability invariant (the T0-laundering guard): only ``active`` slots are
retrievable, a ``T0`` slot may never be ``active``, and unverified model text
(``role=assistant_unverified``) may never be written as ``T1``. A chat episode
therefore cannot write its own unverified output as retrievable memory - it is
log-only until a recorded verifier promotes the item to ``T2``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, fields
from typing import Any

__all__ = [
    "FORMAT_VERSION",
    "SUPPORTED_FORMAT_VERSIONS",
    "TRUST_TIERS",
    "ROLES",
    "KEY_DIM",
    "MAX_PAYLOAD_TOKENS",
    "STATUSES",
    "RETRIEVABLE_STATUSES",
    "PROVENANCE_KEYS",
    "LifeLogFormatError",
    "FormatVersionError",
    "MissingFieldError",
    "UnknownFieldError",
    "SlotValidationError",
    "RetrievabilityViolation",
    "count_core_tokens",
    "SlotRecord",
    "LifeLogRecord",
]

TRUST_TIERS = ("T0", "T1", "T2", "T3")
ROLES = ("user", "external", "assistant_unverified")

FORMAT_VERSION = 1
SUPPORTED_FORMAT_VERSIONS = (FORMAT_VERSION,)

#: Frozen embedder key dimension (unified plan §4.3).
KEY_DIM = 384
#: Core-token cap per slot payload (unified plan §4.2).
MAX_PAYLOAD_TOKENS = 64

#: Slot ``status`` values. Only ``active`` slots are in the retrieval index;
#: ``archived``/``tombstoned`` slots stay on disk (never silently dropped) and
#: ``quarantined`` is the log-only state for T0 records.
STATUSES = ("active", "quarantined", "archived", "tombstoned")
RETRIEVABLE_STATUSES = ("active",)

#: Required provenance keys (unified plan §4.2).
PROVENANCE_KEYS = ("source", "stream_hash", "step")


class LifeLogFormatError(ValueError):
    """Base class for every life-log serialization/validation error."""


class FormatVersionError(LifeLogFormatError):
    """Record carries a ``format_version`` this reader does not know."""


class MissingFieldError(LifeLogFormatError):
    """Record is missing a required field."""


class UnknownFieldError(LifeLogFormatError):
    """Record carries a field that is not part of this format version."""


class SlotValidationError(LifeLogFormatError):
    """A SlotRecord/LifeLogRecord field failed validation."""


class RetrievabilityViolation(SlotValidationError):
    """A slot would enter the retrieval index while untrusted/unverified."""


_TOKEN_PIECE_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def count_core_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Count core tokens in a slot payload.

    Phase 0 has no BPE-8k tokenizer in the repo yet, so without ``tokenizer``
    this is a deterministic conservative proxy: each word piece is charged
    ``ceil(utf8_bytes / 4)`` tokens (at least 1) and each punctuation mark is
    charged one token. It is a guard, not the exact core count. Pass the real
    tokenizer (any object with ``encode(text) -> list`` or a callable) once it
    exists and the exact count is used instead.
    """
    if tokenizer is not None:
        encode = getattr(tokenizer, "encode", tokenizer)
        return len(encode(text))
    total = 0
    for piece in _TOKEN_PIECE_RE.findall(text):
        if piece[0].isalnum() or piece[0] == "_":
            total += max(1, (len(piece.encode("utf-8")) + 3) // 4)
        else:
            total += 1
    return total


def _check_int(name: str, value: Any, *, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlotValidationError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise SlotValidationError(f"{name} must be >= {minimum}, got {value}")


def _check_float(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlotValidationError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise SlotValidationError(f"{name} must be finite, got {value!r}")


def _check_str(name: str, value: Any, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        raise SlotValidationError(f"{name} must be a str, got {type(value).__name__}")
    if not allow_empty and not value:
        raise SlotValidationError(f"{name} must be non-empty")


def _check_vector(name: str, value: Any) -> None:
    if not isinstance(value, (list, tuple)):
        raise SlotValidationError(f"{name} must be a list/tuple of floats")
    if len(value) != KEY_DIM:
        raise SlotValidationError(f"{name} must have {KEY_DIM} dimensions, got {len(value)}")
    for i, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SlotValidationError(f"{name}[{i}] must be a number, got {type(item).__name__}")
        if not math.isfinite(item):
            raise SlotValidationError(f"{name}[{i}] must be finite, got {item!r}")


def _check_provenance(value: Any) -> None:
    if not isinstance(value, dict):
        raise SlotValidationError("provenance must be a dict")
    missing = [key for key in PROVENANCE_KEYS if key not in value]
    if missing:
        raise SlotValidationError(f"provenance missing required key(s): {', '.join(missing)}")
    _check_str("provenance.source", value["source"])
    _check_str("provenance.stream_hash", value["stream_hash"])
    _check_int("provenance.step", value["step"], minimum=0)


def _check_mapping(name: str, data: Any) -> None:
    if not isinstance(data, dict):
        raise LifeLogFormatError(
            f"{name} must be decoded from a JSON object, got {type(data).__name__}"
        )


def _check_version(name: str, data: dict[str, Any], supported: tuple[int, ...]) -> None:
    if "format_version" not in data:
        raise MissingFieldError(f"{name} missing required field: format_version")
    version = data["format_version"]
    if type(version) is not int or version not in supported:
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

    @property
    def is_retrievable(self) -> bool:
        """Whether this slot may enter the retrieval index (T0 is always log-only)."""
        return self.trust_tier != "T0" and self.status in RETRIEVABLE_STATUSES

    def validate(self) -> None:
        if type(self.format_version) is not int or self.format_version not in SUPPORTED_FORMAT_VERSIONS:
            raise FormatVersionError(
                f"SlotRecord format_version {self.format_version!r} is not supported; "
                f"known versions: {SUPPORTED_FORMAT_VERSIONS}"
            )
        _check_int("slot_id", self.slot_id, minimum=0)
        _check_str("episode_id", self.episode_id)
        _check_int("chunk_idx", self.chunk_idx, minimum=0)
        _check_vector("key_vector", self.key_vector)
        _check_str("payload_raw_text", self.payload_raw_text, allow_empty=True)
        n_tokens = count_core_tokens(self.payload_raw_text)
        if n_tokens > MAX_PAYLOAD_TOKENS:
            raise SlotValidationError(
                f"payload_raw_text has {n_tokens} core tokens; the slot cap is "
                f"{MAX_PAYLOAD_TOKENS} (split the text into more slots linked by "
                "episode_id/chunk_idx)"
            )
        _check_provenance(self.provenance)
        if self.trust_tier not in TRUST_TIERS:
            raise SlotValidationError(f"trust_tier {self.trust_tier!r} not in {TRUST_TIERS}")
        if self.role not in ROLES:
            raise SlotValidationError(f"role {self.role!r} not in {ROLES}")
        _check_int("created_at_step", self.created_at_step, minimum=0)
        _check_int("hit_count", self.hit_count, minimum=0)
        if self.last_used_step is not None:
            _check_int("last_used_step", self.last_used_step, minimum=0)
        _check_float("validated_utility", self.validated_utility)
        _check_str("encoder_version_hash", self.encoder_version_hash)
        if self.status not in STATUSES:
            raise SlotValidationError(f"status {self.status!r} not in {STATUSES}")
        if self.trust_tier == "T0" and self.status in RETRIEVABLE_STATUSES:
            raise RetrievabilityViolation(
                "T0 (unverified model) slots are log-only and cannot be retrievable; "
                f"status {self.status!r} would index them - use 'quarantined'"
            )
        if self.role == "assistant_unverified" and self.trust_tier == "T1":
            raise RetrievabilityViolation(
                "unverified model text cannot be written as T1; keep it T0/log-only "
                "until a recorded verifier promotes the item to T2"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "format_version": self.format_version,
            "slot_id": self.slot_id,
            "episode_id": self.episode_id,
            "chunk_idx": self.chunk_idx,
            "key_vector": [float(x) for x in self.key_vector],
            "payload_raw_text": self.payload_raw_text,
            "provenance": dict(self.provenance),
            "trust_tier": self.trust_tier,
            "role": self.role,
            "created_at_step": self.created_at_step,
            "hit_count": self.hit_count,
            "last_used_step": self.last_used_step,
            "validated_utility": self.validated_utility,
            "encoder_version_hash": self.encoder_version_hash,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SlotRecord":
        _check_mapping("SlotRecord", data)
        _check_version("SlotRecord", data, SUPPORTED_FORMAT_VERSIONS)
        _check_wire_fields("SlotRecord", data, {f.name for f in fields(cls)})
        record = cls(**data)
        record.validate()
        return record

    def to_json(self) -> str:
        """Serialize to one compact JSON line (JSONL-safe, no embedded newlines)."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "SlotRecord":
        if not isinstance(text, str):
            raise LifeLogFormatError(f"SlotRecord JSON must be a str, got {type(text).__name__}")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LifeLogFormatError(f"SlotRecord is not valid JSON: {exc}") from exc
        return cls.from_dict(data)


@dataclass
class LifeLogRecord:
    """One wake/sleep lifecycle event (append-only)."""

    step: int
    kind: str  # "wake" | "sleep" | "promote" | "rollback" | "evict" | ...
    payload: dict[str, Any] = field(default_factory=dict)
    format_version: int = FORMAT_VERSION

    def validate(self) -> None:
        if type(self.format_version) is not int or self.format_version not in SUPPORTED_FORMAT_VERSIONS:
            raise FormatVersionError(
                f"LifeLogRecord format_version {self.format_version!r} is not supported; "
                f"known versions: {SUPPORTED_FORMAT_VERSIONS}"
            )
        _check_int("step", self.step, minimum=0)
        _check_str("kind", self.kind)
        if not isinstance(self.payload, dict):
            raise SlotValidationError(
                f"payload must be a dict, got {type(self.payload).__name__}"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "format_version": self.format_version,
            "step": self.step,
            "kind": self.kind,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LifeLogRecord":
        _check_mapping("LifeLogRecord", data)
        _check_version("LifeLogRecord", data, SUPPORTED_FORMAT_VERSIONS)
        _check_wire_fields("LifeLogRecord", data, {f.name for f in fields(cls)})
        record = cls(**data)
        record.validate()
        return record

    def to_json(self) -> str:
        """Serialize to one compact JSON line (JSONL-safe, no embedded newlines)."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "LifeLogRecord":
        if not isinstance(text, str):
            raise LifeLogFormatError(
                f"LifeLogRecord JSON must be a str, got {type(text).__name__}"
            )
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LifeLogFormatError(f"LifeLogRecord is not valid JSON: {exc}") from exc
        return cls.from_dict(data)
