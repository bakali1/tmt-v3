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
import operator
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from tmt3 import checkpoint_hub as hub
from tmt3.config import hash_payload
from tmt3.formats.lifelog import TRUST_TIERS
from tmt3.moe.experts import ExpertStack

PACKAGE_SCHEMA = "tmt3.phase4b.adapter-package.v2"
PACKAGE_SCHEMA_V1 = "tmt3.phase4b.adapter-package.v1"
PACKAGE_SCHEMAS = (PACKAGE_SCHEMA, PACKAGE_SCHEMA_V1)
PACKAGE_PHASE = "phase4b"
PACKAGE_KIND = "adapter"
#: Optimizer placeholder key: packages are not resumable training checkpoints.
PLACEHOLDER_OPT = "package/not-for-resume"
#: Router buffers persisted with the adapter (integrity-covered).
PROTO_BUFFER_NAMES = (
    "proto_centroids",
    "proto_counts",
    "proto_filled",
    "proto_locked",
    "proto_probation",
)
#: Optional proto buffers (saved only when populated / non-zero so legacy
#: Phase 4b packages remain byte-identical in key layout).
OPTIONAL_PROTO_BUFFER_NAMES = ("proto_mean",)


def k8_package_contract(
    *, n_experts: int, reserved_replay_slot: int | None, resumable: bool = False
) -> dict[str, Any]:
    """Return the opt-in K>4 package contract without changing package v2.

    This is a contract probe for the planned K8 path: K is bounded at eight,
    logical expert IDs remain stable across slot eviction/spawn, one physical
    slot is reserved for replay, and exported packages remain weights-only.
    AdamW state therefore stays with the live training process and packages
    explicitly cannot resume training.
    """
    def _integer(value: Any, name: str) -> int:
        if isinstance(value, (bool, np.bool_)):
            raise PackageError(f"{name} must be an integer, not bool")
        try:
            return operator.index(value)
        except TypeError as exc:
            raise PackageError(f"{name} must be an integer") from exc

    count = _integer(n_experts, "n_experts")
    if not 5 <= count <= 8:
        raise PackageError("K8 contract requires 5–8 logical experts")
    if reserved_replay_slot is None:
        raise PackageError("K8 contract requires a reserved replay slot")
    replay_slot = _integer(reserved_replay_slot, "reserved_replay_slot")
    if not 0 <= replay_slot < count:
        raise PackageError("reserved replay slot must address a logical expert")
    if resumable:
        raise PackageError("adapter packages do not carry AdamW state and cannot resume")
    return {
        "max_experts": 8,
        "n_experts": count,
        "reserved_replay_slot": replay_slot,
        "stable_expert_uids": True,
        "slot_growth": "dynamic_with_reserved_replay",
        "optimizer_state": "per_expert_adamw_live_only",
        "resumable": False,
        "dying_uid_policy": "stable_until_retired",
    }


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


def router_sha256(params: Mapping[str, Any]) -> str:
    """Integrity digest of every ``moe.router.*`` tensor in a package."""
    router = {
        str(name): value
        for name, value in params.items()
        if str(name).startswith("moe.router.")
    }
    if not router:
        raise PackageError("package carries no router tensors to digest")
    return weights_sha256(router)


def router_config_snapshot(router) -> dict[str, Any]:
    """The router config fields a package must match on reload."""
    return dict(router.config.__dict__)


def _proto_summary(stack) -> dict[str, Any]:
    """Proto report without the centroid float matrix (P2-7).

    Centroids already travel as the ``moe.router.proto_centroids`` tensor; the
    JSON summary keeps only scalars/masks/claims plus the router config.
    """
    report = stack.proto_report()
    summary = {
        key: value
        for key, value in report.items()
        if key not in ("centroids", "centroid_data_ptrs")
    }
    summary["centroids_in_router_tensor"] = True
    summary["router_config"] = router_config_snapshot(stack.router)
    return summary


def _sanitize_slot_state(
    slot_state: Mapping[str, Any] | None, expert_ids, *, n_experts: int | None = None
) -> dict[str, Any] | None:
    """Drop slot occupants whose expert weights are not in the package.

    ``collect_package_state`` omits inactive/quarantined/rolled-back experts;
    the slot mapping must not keep claiming their stale physical slots.
    """
    if slot_state is None:
        return None
    keep = {int(v) for v in expert_ids}
    raw_assignment = slot_state.get("assignment")
    slots = int(
        slot_state.get("slots")
        if slot_state.get("slots") is not None
        else len(raw_assignment or [])
    )
    if slots < 0:
        raise PackageError(f"slot_state.slots must be >= 0, got {slots}")
    if raw_assignment is not None and len(raw_assignment) != slots:
        raise PackageError(
            f"slot_state.assignment length {len(raw_assignment)} does not match slots {slots}"
        )
    raw_slot_of = slot_state.get("slot_of")
    if (
        raw_slot_of is not None
        and n_experts is not None
        and len(raw_slot_of) != int(n_experts)
    ):
        raise PackageError(
            f"slot_state.slot_of length {len(raw_slot_of)} does not match n_experts {int(n_experts)}"
        )
    if n_experts is not None:
        for occupant in raw_assignment or []:
            if occupant is not None and int(occupant) >= int(n_experts):
                raise PackageError(
                    f"slot_state occupant {int(occupant)} is outside n_experts {int(n_experts)}"
                )
        for expert in keep:
            if expert >= int(n_experts):
                raise PackageError(
                    f"expert id {expert} is outside n_experts {int(n_experts)}"
                )
    assignment: list[int | None] = []
    occupants = raw_assignment if raw_assignment is not None else [None] * slots
    for occupant in list(occupants):
        if occupant is None or int(occupant) not in keep:
            assignment.append(None)
        else:
            assignment.append(int(occupant))
    slot_of = [-1] * max(
        slots,
        len(slot_state.get("slot_of") or []),
        (max(keep) + 1) if keep else 0,
    )
    for slot, occupant in enumerate(assignment):
        if occupant is not None:
            slot_of[occupant] = slot
    return {"slots": slots, "assignment": assignment, "slot_of": slot_of}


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
    active_mask: list[float] | None = None
    slot_state: dict[str, Any] | None = None
    router_sha256: str | None = None
    router_config: dict[str, Any] | None = None
    split_layer: int | None = None
    core_version_hash: str | None = None

    def expert_ids(self) -> list[int]:
        return sorted(self.experts)


def _expert_prefix(expert: int) -> str:
    return f"moe.expert{int(expert)}."


def collect_package_state(stack: ExpertStack) -> tuple[dict[str, np.ndarray], dict[int, ExpertPackageMeta]]:
    """Weights + metadata of every active expert (plus the router)."""
    params: dict[str, np.ndarray] = {}
    metadata: dict[int, ExpertPackageMeta] = {}
    slots = getattr(stack, "slots", None)
    if slots is not None:
        # The resident tensors hold PHYSICAL slots; logical expert values live
        # in the host snapshots.  Flush first so the host copy is current.
        slots.flush()
    for expert in range(stack.n_experts):
        meta = stack.expert_metadata(expert)
        if float(stack.active_mask[expert].item()) == 0.0 and meta.get("status") in (
            "inactive",
            "quarantined",
            "rolled_back",
        ):
            continue
        if slots is not None:
            state = {
                name: tensor.detach().cpu().numpy().copy()
                for name, tensor in slots.host[expert].items()
            }
        else:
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
        for name in PROTO_BUFFER_NAMES:
            buffer = getattr(stack.router, name)
            params[f"moe.router.{name}"] = buffer.detach().cpu().numpy().copy()
        for name in OPTIONAL_PROTO_BUFFER_NAMES:
            buffer = getattr(stack.router, name, None)
            if buffer is not None and float(buffer.abs().max().item()) > 0.0:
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
        _proto_summary(stack)
        if getattr(stack.router, "is_proto", False)
        else None
    )
    slots = getattr(stack, "slots", None)
    slot_state = (
        _sanitize_slot_state(
            slots.snapshot_mapping(), metadata, n_experts=stack.n_experts
        )
        if slots is not None else None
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
            # Serving/reload contract: active set (omitted experts are
            # explicitly deactivated on apply) and the physical slot mapping.
            "active_mask": [
                float(v) for v in stack.active_mask.detach().cpu().tolist()
            ],
            "slot_state": slot_state,
            # Router policy snapshot (all modes, incl. learned/oracle), so a
            # package can never be applied to an incompatible router.
            "router_config": router_config_snapshot(stack.router),
            # Router tensors (proj and/or proto buffers) are integrity-covered:
            # a tampered centroid bank or projection cannot pass load/upload.
            "router_sha256": router_sha256(params),
            "router_keys": sorted(
                key for key in params if key.startswith("moe.router.")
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
    """Load a package and verify expert + router integrity digests."""
    payload = hub.load_checkpoint(path)
    extra = payload.extra_state or {}
    if extra.get("phase") != PACKAGE_PHASE:
        raise PackageError(f"{path}: not a Phase 4b package")
    schema = extra.get("package_schema")
    if schema not in PACKAGE_SCHEMAS:
        raise PackageError(f"{path}: unsupported package schema {schema!r}")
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
    recorded_router = extra.get("router_sha256")
    if recorded_router is None:
        if schema == PACKAGE_SCHEMA:
            raise PackageError(f"{path}: v2 package records no router integrity digest")
    else:
        digest = router_sha256(payload.params)
        if digest != str(recorded_router):
            raise PackageCorruptionError(
                f"{path}: router hash {digest[:12]} != recorded "
                f"{str(recorded_router)[:12]}"
            )
    return AdapterPackage(
        experts=experts,
        router=router,
        metadata=metadata,
        base_checkpoint=dict(extra.get("base_checkpoint") or {}),
        lora_config=dict(extra.get("lora") or {}),
        tag=extra.get("tag"),
        source_path=str(path),
        proto=dict(extra.get("proto") or {}),
        active_mask=(
            None if extra.get("active_mask") is None
            else [float(v) for v in extra["active_mask"]]
        ),
        slot_state=(
            None if extra.get("slot_state") is None
            else dict(extra["slot_state"])
        ),
        router_sha256=None if recorded_router is None else str(recorded_router),
        router_config=(
            None if extra.get("router_config") is None
            else dict(extra["router_config"])
        ),
        split_layer=(
            None if extra.get("split_layer") is None
            else int(extra["split_layer"])
        ),
        core_version_hash=(
            None if (extra.get("core_version_hash") or extra.get("core_hash")) is None
            else str(extra.get("core_version_hash") or extra.get("core_hash"))
        ),
    )


def _validate_router_config(stack: ExpertStack, package: AdapterPackage) -> None:
    # New packages carry a top-level snapshot for EVERY router mode; older v2
    # proto packages only have it nested in the proto summary.
    snapshot = package.router_config or (package.proto or {}).get("router_config")
    if not snapshot:
        return
    actual = router_config_snapshot(stack.router)

    def _norm(val: Any) -> Any:
        return list(val) if isinstance(val, tuple) else val

    mismatched = {
        key: {"package": value, "stack": actual.get(key)}
        for key, value in snapshot.items()
        if _norm(actual.get(key)) != _norm(value)
    }
    if mismatched:
        raise PackageError(
            "package router config is incompatible with the live router: "
            f"{mismatched}"
        )


def _validate_package_compatibility(
    stack: ExpertStack, package: AdapterPackage
) -> None:
    """Validate optional compatibility metadata when present on both sides."""
    def _norm(val: Any) -> Any:
        return list(val) if isinstance(val, tuple) else val

    # 1. base_checkpoint SHA
    pkg_base_sha = (package.base_checkpoint or {}).get("sha256")
    stack_base = getattr(stack, "base_checkpoint", None)
    stack_base_sha = (
        getattr(stack, "base_checkpoint_sha256", None)
        or getattr(stack, "base_sha256", None)
        or (stack_base.get("sha256") if isinstance(stack_base, Mapping) else None)
    )
    if pkg_base_sha and stack_base_sha and str(pkg_base_sha) != str(stack_base_sha):
        raise PackageError(
            f"package base_checkpoint sha256 {str(pkg_base_sha)[:12]} != "
            f"stack {str(stack_base_sha)[:12]}"
        )

    # 2. lora_config fields present on both package and stack.config
    cfg = getattr(stack, "config", None)
    pkg_lora = package.lora_config or {}
    if cfg is not None and pkg_lora:
        mismatched: dict[str, dict[str, Any]] = {}
        for key in (
            "rank",
            "alpha",
            "targets",
            "split_layer",
            "n_experts",
            "allocated_experts",
            "top_k",
            "routing",
            "expert_ranks",
            "expert_alphas",
        ):
            if key not in pkg_lora or not hasattr(cfg, key):
                continue
            pkg_val = pkg_lora[key]
            stack_val = getattr(cfg, key)
            if pkg_val is None or stack_val is None:
                continue
            if _norm(pkg_val) != _norm(stack_val):
                mismatched[key] = {"package": pkg_val, "stack": stack_val}
        if mismatched:
            raise PackageError(
                "package lora_config is incompatible with the live stack: "
                f"{mismatched}"
            )

    # 3. split_layer (top-level or in lora_config)
    pkg_split = (
        package.split_layer
        if package.split_layer is not None
        else pkg_lora.get("split_layer")
    )
    stack_split = getattr(stack, "split_layer", None)
    if pkg_split is not None and stack_split is not None:
        if int(pkg_split) != int(stack_split):
            raise PackageError(
                f"package split_layer {int(pkg_split)} != stack {int(stack_split)}"
            )

    # 4. core_version_hash
    pkg_core = package.core_version_hash
    stack_core = (
        getattr(stack, "core_version_hash", None)
        or getattr(stack, "core_hash", None)
    )
    if pkg_core and stack_core and str(pkg_core) != str(stack_core):
        raise PackageError(
            f"package core_version_hash {str(pkg_core)[:12]} != "
            f"stack {str(stack_core)[:12]}"
        )


def apply_adapter_package(stack: ExpertStack, package: AdapterPackage) -> None:
    """Hot-swap a loaded package into a live stack (experts + router)."""
    _validate_router_config(stack, package)
    _validate_package_compatibility(stack, package)
    slots = getattr(stack, "slots", None)
    if slots is not None and package.slot_state is None:
        raise PackageError(
            "cannot apply an adapter package without slot_state to a slot-mode stack"
        )
    if slots is not None and package.slot_state is not None:
        cleaned = _sanitize_slot_state(
            {
                "slots": package.slot_state.get("slots", slots.slots),
                "assignment": package.slot_state.get("assignment") or [],
                "slot_of": package.slot_state.get("slot_of") or [],
            },
            package.experts,
            n_experts=stack.n_experts,
        )
        slots.flush()
        state_tensors = {
            expert: {
                name: _as_torch(value)
                for name, value in state.items()
            }
            for expert, state in package.experts.items()
        }
        for expert, state in state_tensors.items():
            slots.host[int(expert)] = state
        assignment = cleaned["assignment"]
        for slot, occupant in enumerate(assignment):
            if occupant is not None:
                stack.hotswap_slot_(slot, state_tensors[int(occupant)])
        slots.restore_mapping_(assignment, cleaned["slot_of"])
    else:
        for expert, state in sorted(package.experts.items()):
            stack.hotswap_expert_(expert, state)
            stack.activate_expert(expert)
    stack.hotswap_router_(package.router)
    if package.active_mask is not None:
        stack.restore_active_mask_(
            package.active_mask, deactivate_missing=True, strict_device=False
        )
    else:
        # Older (v1) packages carry no active set: activate what they include.
        for expert in sorted(package.experts):
            stack.activate_expert(expert)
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


def _as_torch(value):
    torch = _torch_module()
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return torch.as_tensor(value)


def _torch_module():
    from tmt3.train import pretrain

    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("adapter packages need torch; set TMT_TORCH_SITE")
    return torch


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
