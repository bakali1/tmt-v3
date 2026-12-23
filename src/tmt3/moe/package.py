"""Portable adapter packages for the Phase 4b Adapter-MoE.

A package is a ``checkpoint_hub`` npz carrying:

* adapter weights - ``moe.expert{e}.blocks.{l}.{target}_{A,B}`` for every
  active expert plus ``moe.router.proj.{weight,bias}``;
* metadata - ``parent_expert``, ``spawn_trigger``, ``trust_tier``,
  ``task_history``, ``status``, ``created_stage`` and a per-expert
  ``weights_sha256`` (the sha256 of the canonical JSON of the per-tensor
  digests).

A package is NOT a training-resume checkpoint: it stores a documented
placeholder optimizer entry instead of AdamW moments (``resumable: false``).
Loading re-hashes every expert tensor and refuses a package whose bytes do not
match its recorded ``weights_sha256`` - a portable package is verified, never
trusted by name.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from tmt3 import checkpoint_hub as hub
from tmt3.config import hash_payload
from tmt3.formats.lifelog import TRUST_TIERS
from tmt3.moe.experts import ExpertStack

PACKAGE_SCHEMA = "tmt3.phase4b.adapter-package.v1"
PACKAGE_PHASE = "phase4b"
PACKAGE_KIND = "adapter"
#: Optimizer placeholder key: packages are not resumable training checkpoints.
PLACEHOLDER_OPT = "package/not-for-resume"


class PackageError(ValueError):
    """Base error for adapter-package misuse."""


class PackageCorruptionError(PackageError):
    """A package tensor does not match its recorded sha256."""


def tensor_sha256(array: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(array))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def weights_sha256(state: Mapping[str, Any]) -> str:
    """Digest of a named adapter tensor set (order-independent)."""
    entries = {
        str(name): tensor_sha256(value) for name, value in sorted(state.items())
    }
    return hash_payload(entries)


@dataclass(frozen=True)
class ExpertPackageMeta:
    """Metadata that travels with one expert's weights."""

    expert_id: int
    parent_expert: int | None
    spawn_trigger: str | None
    trust_tier: str
    task_history: tuple[str, ...]
    weights_sha256: str
    status: str = "active"
    created_stage: str | None = None
    created_step: int | None = None

    def __post_init__(self) -> None:
        if int(self.expert_id) < 0:
            raise PackageError("expert_id must be >= 0")
        if self.trust_tier not in TRUST_TIERS:
            raise PackageError(f"trust_tier {self.trust_tier!r} not in {TRUST_TIERS}")
        if len(str(self.weights_sha256)) != 64:
            raise PackageError("weights_sha256 must be a 64-hex digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "expert_id": int(self.expert_id),
            "parent_expert": None if self.parent_expert is None else int(self.parent_expert),
            "spawn_trigger": self.spawn_trigger,
            "trust_tier": self.trust_tier,
            "task_history": list(self.task_history),
            "weights_sha256": self.weights_sha256,
            "status": self.status,
            "created_stage": self.created_stage,
            "created_step": self.created_step,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExpertPackageMeta":
        return cls(
            expert_id=int(data["expert_id"]),
            parent_expert=(
                None if data.get("parent_expert") is None else int(data["parent_expert"])
            ),
            spawn_trigger=data.get("spawn_trigger"),
            trust_tier=str(data["trust_tier"]),
            task_history=tuple(str(v) for v in data.get("task_history") or ()),
            weights_sha256=str(data["weights_sha256"]),
            status=str(data.get("status", "active")),
            created_stage=data.get("created_stage"),
            created_step=(
                None if data.get("created_step") is None else int(data["created_step"])
            ),
        )


@dataclass
class AdapterPackage:
    """Loaded, hash-verified adapter package."""

    experts: dict[int, dict[str, np.ndarray]]
    router: dict[str, np.ndarray]
    metadata: dict[int, ExpertPackageMeta]
    base_checkpoint: dict[str, Any]
    lora_config: dict[str, Any]
    tag: str | None
    source_path: str | None = None
    proto: dict[str, Any] = field(default_factory=dict)

    def expert_ids(self) -> list[int]:
        return sorted(self.experts)


def _expert_prefix(expert: int) -> str:
    return f"moe.expert{int(expert)}."


def collect_package_state(stack: ExpertStack) -> tuple[dict[str, np.ndarray], dict[int, ExpertPackageMeta]]:
    """Weights + metadata of every active expert (plus the router)."""
    params: dict[str, np.ndarray] = {}
    metadata: dict[int, ExpertPackageMeta] = {}
    for expert in range(stack.n_experts):
        meta = stack.expert_metadata(expert)
        if float(stack.active_mask[expert].item()) == 0.0 and meta.get("status") in (
            "inactive",
            "quarantined",
            "rolled_back",
        ):
            continue
        state = {
            name: tensor.detach().cpu().numpy().copy()
            for name, tensor in stack.export_expert_state(expert).items()
        }
        digest = weights_sha256(state)
        for name, array in state.items():
            params[f"{_expert_prefix(expert)}{name}"] = array
        metadata[expert] = ExpertPackageMeta(
            expert_id=expert,
            parent_expert=(
                None if meta.get("parent_expert") is None else int(meta["parent_expert"])
            ),
            spawn_trigger=meta.get("spawn_trigger"),
            trust_tier=str(meta.get("trust_tier", "T0")),
            task_history=tuple(str(v) for v in meta.get("task_history") or ()),
            weights_sha256=digest,
            status=str(meta.get("status", "active")),
            created_stage=meta.get("created_stage"),
            created_step=meta.get("created_step"),
        )
    for name, tensor in stack.router.named_parameters():
        params[f"moe.router.{name}"] = tensor.detach().cpu().numpy().copy()
    if getattr(stack.router, "is_proto", False):
        for name in (
            "proto_centroids",
            "proto_counts",
            "proto_filled",
            "proto_locked",
            "proto_probation",
        ):
            buffer = getattr(stack.router, name)
            params[f"moe.router.{name}"] = buffer.detach().cpu().numpy().copy()
    return params, metadata


def save_adapter_package(
    path: str | Any,
    *,
    stack: ExpertStack,
    base_checkpoint: Mapping[str, Any],
    lora_config: Mapping[str, Any],
    tag: str | None = None,
    arm: str | None = None,
    seed: int | None = None,
    step: int = 0,
    stream_pos: int = 0,
    extra_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one hash-verified adapter package and return its summary."""
    params, metadata = collect_package_state(stack)
    if not params:
        raise PackageError("adapter package carries no tensors")
    if not base_checkpoint or not base_checkpoint.get("sha256"):
        raise PackageError("adapter package needs base_checkpoint.sha256")
    if not lora_config or "rank" not in lora_config:
        raise PackageError("adapter package needs the LoRA geometry")
    proto_summary = (
        stack.proto_report()
        if getattr(stack.router, "is_proto", False)
        else None
    )
    extra: dict[str, Any] = dict(extra_state or {})
    extra.update(
        {
            "phase": PACKAGE_PHASE,
            "checkpoint_kind": PACKAGE_KIND,
            "package_schema": PACKAGE_SCHEMA,
            "resumable": False,
            "base_checkpoint": dict(base_checkpoint),
            "lora": dict(lora_config),
            "experts": [metadata[e].to_dict() for e in sorted(metadata)],
            "expert_ids": sorted(metadata),
            "router_keys": sorted(
                [f"moe.router.{n}" for n, _ in stack.router.named_parameters()]
                + (
                    [
                        f"moe.router.{name}"
                        for name in (
                            "proto_centroids", "proto_counts", "proto_filled",
                            "proto_locked", "proto_probation",
                        )
                    ]
                    if proto_summary is not None else []
                )
            ),
            "proto": proto_summary,
            "tag": tag,
            "arm": arm,
            "seed": None if seed is None else int(seed),
        }
    )
    hub.save_checkpoint(
        path,
        params=params,
        optimizer={
            f"{PLACEHOLDER_OPT}::m": np.zeros(1, dtype=np.float32),
            f"{PLACEHOLDER_OPT}::v": np.zeros(1, dtype=np.float32),
        },
        rng=np.random.default_rng(0),
        stream_pos=int(stream_pos),
        step=int(step),
        extra_state=extra,
    )
    digest = hub.sha256_file(path)
    return {
        "path": str(path),
        "sha256": digest,
        "experts": sorted(metadata),
        "tensors": len(params),
        "schema": PACKAGE_SCHEMA,
        "tag": tag,
        "proto": proto_summary,
    }


def load_adapter_package(path: str | Any) -> AdapterPackage:
    """Load a package and verify every expert's recorded sha256."""
    payload = hub.load_checkpoint(path)
    extra = payload.extra_state or {}
    if extra.get("phase") != PACKAGE_PHASE:
        raise PackageError(f"{path}: not a Phase 4b package")
    if extra.get("package_schema") != PACKAGE_SCHEMA:
        raise PackageError(
            f"{path}: unsupported package schema {extra.get('package_schema')!r}"
        )
    metadata = {
        int(entry["expert_id"]): ExpertPackageMeta.from_dict(entry)
        for entry in extra.get("experts") or []
    }
    if not metadata:
        raise PackageError(f"{path}: package records no experts")
    experts: dict[int, dict[str, np.ndarray]] = {}
    for expert, meta in sorted(metadata.items()):
        prefix = _expert_prefix(expert)
        state = {
            key[len(prefix):]: value
            for key, value in payload.params.items()
            if key.startswith(prefix)
        }
        if not state:
            raise PackageError(f"{path}: no tensors for expert {expert}")
        digest = weights_sha256(state)
        if digest != meta.weights_sha256:
            raise PackageCorruptionError(
                f"{path}: expert {expert} weights hash {digest[:12]} != recorded "
                f"{meta.weights_sha256[:12]}"
            )
        experts[expert] = state
    router = {
        key[len("moe."):]: value
        for key, value in payload.params.items()
        if key.startswith("moe.router.")
    }
    if not router:
        raise PackageError(f"{path}: package carries no router tensors")
    return AdapterPackage(
        experts=experts,
        router=router,
        metadata=metadata,
        base_checkpoint=dict(extra.get("base_checkpoint") or {}),
        lora_config=dict(extra.get("lora") or {}),
        tag=extra.get("tag"),
        source_path=str(path),
        proto=dict(extra.get("proto") or {}),
    )


def apply_adapter_package(stack: ExpertStack, package: AdapterPackage) -> None:
    """Hot-swap a loaded package into a live stack (experts + router)."""
    for expert, state in sorted(package.experts.items()):
        stack.hotswap_expert_(expert, state)
        stack.activate_expert(expert)
    stack.hotswap_router_(package.router)
    if package.proto and getattr(stack.router, "is_proto", False):
        stack.router.proto_claim_log = [
            dict(claim) for claim in (package.proto.get("claims") or [])
        ]
        stack.router._proto_streak = 0
        stack.router._proto_pending.clear()
        stack.router._proto_recent.clear()
    for expert, meta in package.metadata.items():
        stack.set_expert_metadata(
            expert,
            parent_expert=meta.parent_expert,
            spawn_trigger=meta.spawn_trigger,
            trust_tier=meta.trust_tier,
            task_history=list(meta.task_history),
            status=meta.status,
            created_stage=meta.created_stage,
            created_step=meta.created_step,
        )


__all__ = [
    "AdapterPackage",
    "ExpertPackageMeta",
    "PACKAGE_KIND",
    "PACKAGE_PHASE",
    "PACKAGE_SCHEMA",
    "PackageCorruptionError",
    "PackageError",
    "apply_adapter_package",
    "collect_package_state",
    "load_adapter_package",
    "save_adapter_package",
    "tensor_sha256",
    "weights_sha256",
]
