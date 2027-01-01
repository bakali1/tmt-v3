#!/usr/bin/env python
"""Phase 3.5 Core-v2 LoRA-Upcycling, Matched CPT Null Control & CL Eval Runner.

Modes
-----
``upcycle``   Core-v2 adapter-aware upcycling from frozen-clone Phase 3 anchor
              (`phase3-window-final-step061035`).  Uses split-trunk tap at
              ``--split-layer`` (6 or 8), single-pass pooled Cosine-Linear
              Router (``mode="cosine"``), always-on shared LoRA ``e_shared``,
              ``K_pre=4`` routed pretrain LoRA experts, adapter dropout
              (``p=0.20``), differential LR (base ``5e-5``, experts/router
              ``3e-4``), ADR-0011 param roles (``weight`` wd ``0.1``,
              ``router``/non-weight wd ``0.0``).  At completion, algebraically
              folds ``e_shared`` into base weights -> versioned ``Core-v2``
              (``core_version_hash``) and exports learned unit-norm prototypes
              ``w_0..w_3`` + experts ``e_0..e_3`` into a companion package.

``cpt``       ADR-0013 matched null control (``Core-v1-CPT``): exact same
              token budget, data order, seed, base LR ``5e-5``, NO LoRA
              experts, NO router.

``cl_eval``   Head-to-head Phase 4b continual learning eval (``T1 -> T2 -> T3``,
              600 steps/task, exact Phase 4a stream & 7 evals) on either
              ``Core-v2`` or ``Core-v1-CPT``:
                - ``B0``              oracle K=4 (0=shared, 1..3=T1..T3), r=16
                                      on upper layers ``split_layer..L-1``
                - ``B2_COSINE_PROTO`` locked pretrain slots 0..3 (``w_0..w_3``,
                                      ``e_0..e_3``, immutable) + free CL slots
                                      4..7 with ``block_claim_lockstage`` rule
                                      (``claim_block=4``, consecutive,
                                      ``running_mean``, ``lock_at_stage_end``)
                - ``B2_PROTO``        unlabeled K=4 (matched split_layer geometry)
                                      for strict apples-to-apples null control
                                      on ``Core-v1-CPT``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _entry in (REPO_ROOT / "src", TOOLS_DIR):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import calibrate_phase35_l6_router as p35_calib  # noqa: E402
import run_phase4_cl as phase4a  # noqa: E402
import run_phase4b_moe as phase4b  # noqa: E402
from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import multitask_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl.phase5_prep import Phase5Prereg  # noqa: E402
from tmt3.cl.prefix_routing import (  # noqa: E402
    SUPPORTED_ROUTE_PREFIX_LENS, resolve_route_prefix_len, slice_prefix_bytes, slice_prefix_ids,
)
from tmt3.cl.eval_dedup import StageCECacheAdapter, StageEvalCache  # noqa: E402
from tmt3.cl import rare_byte_loss  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.cl import upload as cl_upload  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.core import param_roles  # noqa: E402
from tmt3.eval import ce_ruler  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

PREREG_SCHEMA = "tmt3.phase35.upcycle.prereg.v1"
ARTIFACT_SCHEMA = "tmt3.phase35.upcycle.artifact.v1"
UPCYCLE_TOPICS = ("coding", "chess", "stories", "math", "fw_replay")
DEFAULT_UPCYCLE_FILES = tuple(f"{t}.txt" for t in UPCYCLE_TOPICS)
TASK_ORDER = ("T1", "T2", "T3")
EVAL_POINTS = ("T0", "after_T1", "after_T2", "after_T3")


def _parse_positive_int_opt(value: Any, flag: str) -> int:
    """Strictly parse an optional positive integer flag (rejects bool/float)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{flag} must be a positive int, got {value!r}")
    try:
        parsed = int(operator.index(value))
    except TypeError as exc:
        raise ValueError(f"{flag} must be a positive int, got {value!r}") from exc
    if parsed < 1:
        raise ValueError(f"{flag} must be a positive int, got {value!r}")
    return parsed


def _parse_task_order(spec: str | None, n_tasks: int | None = None) -> tuple[str, ...]:
    names = cl_data.task_names(3 if n_tasks is None else n_tasks)
    if spec is None or not str(spec).strip():
        return names
    parts = tuple(p.strip().upper() for p in str(spec).split(",") if p.strip())
    if len(parts) != len(names) or set(parts) != set(names):
        raise ValueError(
            f"--task-order must be a permutation of {','.join(names)}, got {spec!r}"
        )
    return parts


def _validate_v3_task_eval_bytes(corpus, n_slices: int, probe_paths=()) -> int:
    """Fail before model construction when a real task cannot support CE v3."""
    required = ce_ruler.min_disjoint_bytes(n_slices, cl_eval.DEFAULT_SLICE_BYTES)


    def check(domain, data):
        available = len(data)
        if available < required:
            raise ValueError(
                f"CE ruler v3 domain {domain} has {available:,} bytes; "
                f"needs at least {required:,} bytes for "
                f"{n_slices} disjoint {cl_eval.DEFAULT_SLICE_BYTES:,}-byte slices"
            )
    for task in getattr(corpus, "tasks", TASK_ORDER):
        check(f"{task}_eval", corpus.task_eval_bytes(task))
    check("fw_retain_eval", corpus.fw_retain_bytes)
    for name, path in probe_paths:
        if not path.exists():  # Same optional sets as evaluate_stage_moe.
            continue
        blobs = phase4a._load_probe_blobs(path, required)
        if not blobs:
            raise ValueError(f"CE ruler v3 found no probe domains in {path}")
        for domain, blob in blobs.items():
            check(f"{name}/{domain}", blob)
    return required


ADR0027_CAP = 0.15
CORE_V1_PARAMS = 49_362_560
LN2 = math.log(2.0)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(value: Any) -> Any:
    return phase4a._jsonable(value)


def _resolve_device(device: str):
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("torch is not importable; set TMT_TORCH_SITE")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(device)


# ---------------------------------------------------------------------------
# Deterministic multi-topic upcycling stream (identical for Core-v2 & CPT)
# ---------------------------------------------------------------------------
class UpcycleStream:
    """Bit-reproducible uniform mix across coding, chess, stories, math, fw_replay."""

    def __init__(
        self,
        data_dir: Path,
        *,
        seq_len: int,
        batch_size: int,
        grad_accum: int,
        steps: int,
        seed: int = 0,
        files: Sequence[str] = DEFAULT_UPCYCLE_FILES,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.seq_len = int(seq_len)
        self.window_len = self.seq_len + 1
        self.batch_size = int(batch_size)
        self.grad_accum = int(grad_accum)
        self.slots_per_step = self.batch_size * self.grad_accum
        self.steps = int(steps)
        self.seed = int(seed)
        self.files = tuple(files)
        self.names = tuple(Path(f).stem for f in self.files)
        self.blobs: list[np.ndarray] = []
        self.file_info: dict[str, dict[str, Any]] = {}
        for fname in self.files:
            path = self.data_dir / fname
            if not path.is_file():
                raise FileNotFoundError(f"missing upcycle corpus file: {path}")
            raw = path.read_bytes()
            if len(raw) < self.window_len:
                raise ValueError(
                    f"upcycle file {fname} too small ({len(raw)} B < {self.window_len})"
                )
            arr = np.frombuffer(raw, dtype=np.uint8)
            self.blobs.append(arr)
            self.file_info[fname] = {
                "bytes": int(len(raw)),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

        rng = np.random.default_rng(self.seed)
        total_slots = max(1, self.steps * self.slots_per_step)
        self.choices = rng.integers(0, len(self.blobs), size=total_slots, dtype=np.int64)
        self.starts = np.zeros(total_slots, dtype=np.int64)
        for src_idx, arr in enumerate(self.blobs):
            mask = self.choices == src_idx
            count = int(mask.sum())
            if count > 0:
                max_start = arr.size - self.window_len
                if max_start > 0:
                    self.starts[mask] = rng.integers(0, max_start + 1, size=count, dtype=np.int64)

    def identity(self) -> dict[str, Any]:
        return {
            "files": self.file_info,
            "stream_seed": self.seed,
            "seq_len": self.seq_len,
            "total_bytes": int(sum(v["bytes"] for v in self.file_info.values())),
        }

    def batch_for_step(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        step_idx = int(step)
        if not (0 <= step_idx < self.steps):
            raise IndexError(
                f"step {step} outside this stream's {self.steps} steps"
            )
        lo = step_idx * self.slots_per_step
        hi = lo + self.slots_per_step
        choices = self.choices[lo:hi]
        starts = self.starts[lo:hi]
        rows = np.empty((self.slots_per_step, self.window_len), dtype=np.uint8)
        for i in range(self.slots_per_step):
            arr = self.blobs[int(choices[i])]
            s = int(starts[i])
            rows[i] = arr[s : s + self.window_len]
        return rows[:, :-1], rows[:, 1:], choices


# ---------------------------------------------------------------------------
# Parameter & ADR-0027 accounting
# ---------------------------------------------------------------------------
def _per_expert_params(
    *, d_model: int, d_ff: int, upper_layers: int, rank: int
) -> int:
    per_layer = (
        4 * (int(d_model) * int(rank) + int(rank) * int(d_model))
        + 3 * (int(d_model) * int(rank) + int(rank) * int(d_ff))
    )
    return int(per_layer) * int(upper_layers)


def _parse_expert_ranks(spec: str | Sequence[int] | None) -> tuple[int, ...] | None:
    if spec is None:
        return None
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if not parts:
            return None
        ranks = tuple(int(p) for p in parts)
    else:
        ranks = tuple(int(p) for p in spec)
    if any(r < 1 for r in ranks):
        raise ValueError(f"--expert-ranks must contain positive ints, got {ranks}")
    return ranks


def check_adr0027_allocated_cap(
    allocated_params: int,
    core_params: int,
    *,
    allow_diag_over_cap: bool = False,
    label: str = "",
) -> dict[str, Any]:
    """Enforce the ADR-0027 <=15% cap on resident/allocated adapter parameters."""
    allocated = int(allocated_params)
    core = int(core_params)
    denom = float(core) if core > 0 else 1.0
    pct = round(100.0 * allocated / denom, 2)
    cap_bytes = ADR0027_CAP * core
    within = bool(allocated <= cap_bytes) if core > 0 else False
    if core > 0 and not within and not allow_diag_over_cap:
        tag = f" ({label})" if label else ""
        raise ValueError(
            f"ADR-0027 15% allocated-expert cap exceeded{tag}: "
            f"{allocated:,} / {core:,} = {pct:.2f}% (> {ADR0027_CAP * 100:.2f}%). "
            "Reduce resident experts/ranks or pass --allow-diag-over-cap for "
            "diagnostic ceilings."
        )
    return {
        "adr0027_cap": float(ADR0027_CAP),
        "allocated_within_adr0027_15pct": within,
        "adr0027_compliant": within,
        "allow_diag_over_cap": bool(allow_diag_over_cap),
        "allocated_pct_of_core": pct,
    }


def compute_param_accounting(
    *,
    d_model: int,
    d_ff: int,
    n_layers: int,
    split_layer: int,
    rank: int,
    k_pre: int = 4,
    k_cl_active: int = 3,
    k_total_slots: int = 8,
    use_shared_expert: bool = True,
    core_params: int = CORE_V1_PARAMS,
    expert_ranks: Sequence[int] | None = None,
) -> dict[str, Any]:
    upper_layers = int(n_layers) - int(split_layer)
    # 7 targets: qkv_q, qkv_k, qkv_v, o (d->d), gate, up (d->ff), down (ff->d)
    per_layer = (
        4 * (d_model * rank + rank * d_model)
        + 3 * (d_model * rank + rank * d_ff)
    )
    per_expert = per_layer * upper_layers
    e_shared = per_expert if use_shared_expert else 0
    routed_pre = k_pre * per_expert
    router_params = k_pre * d_model
    upcycle_trainable = e_shared + routed_pre + router_params

    # After folding e_shared into Core-v2 (or keeping it frozen inside Core-v2):
    resolved_ranks: tuple[int, ...] | None = None
    if expert_ranks is not None:
        resolved_ranks = _parse_expert_ranks(expert_ranks)
        if resolved_ranks is None or len(resolved_ranks) != int(k_total_slots):
            raise ValueError(
                f"expert_ranks length ({0 if resolved_ranks is None else len(resolved_ranks)}) "
                f"must equal k_total_slots ({k_total_slots})"
            )
        slot_params = [
            _per_expert_params(
                d_model=d_model, d_ff=d_ff, upper_layers=upper_layers, rank=r
            )
            for r in resolved_ranks
        ]
        cl_allocated_routed = sum(slot_params)
        n_active = min(int(k_pre + k_cl_active), len(slot_params))
        cl_active_routed = sum(slot_params[:n_active])
    else:
        cl_active_routed = (k_pre + k_cl_active) * per_expert
        cl_allocated_routed = k_total_slots * per_expert
    cl_unfolded_total = e_shared + cl_active_routed

    denom = float(core_params) if core_params > 0 else 1.0
    return {
        "core_params": int(core_params),
        "n_layers": int(n_layers),
        "split_layer": int(split_layer),
        "upper_layers": int(upper_layers),
        "rank": int(rank),
        "expert_ranks": list(resolved_ranks) if resolved_ranks is not None else None,
        "per_layer_per_expert": int(per_layer),
        "per_expert": int(per_expert),
        "e_shared_params": int(e_shared),
        "k_pre": int(k_pre),
        "routed_pretrain_params": int(routed_pre),
        "cosine_router_params": int(router_params),
        "upcycle_total_adapter_plus_router": int(upcycle_trainable),
        "upcycle_pct_of_core": round(100.0 * upcycle_trainable / denom, 2),
        "upcycle_within_15pct": bool(upcycle_trainable <= ADR0027_CAP * core_params),
        "cl_active_routed_experts": int(k_pre + k_cl_active),
        "cl_active_routed_params": int(cl_active_routed),
        "cl_active_routed_pct_of_core": round(100.0 * cl_active_routed / denom, 2),
        "cl_active_routed_within_15pct": bool(cl_active_routed <= ADR0027_CAP * core_params),
        "cl_allocated_slots": int(k_total_slots),
        "cl_allocated_routed_params": int(cl_allocated_routed),
        "cl_allocated_pct_of_core": round(100.0 * cl_allocated_routed / denom, 2),
        "cl_allocated_within_15pct": bool(cl_allocated_routed <= ADR0027_CAP * core_params),
        "adr0027_compliant": bool(cl_allocated_routed <= ADR0027_CAP * core_params),
        "cl_unfolded_with_shared_params": int(cl_unfolded_total),
        "cl_unfolded_with_shared_pct_of_core": round(100.0 * cl_unfolded_total / denom, 2),
        "note": (
            "ADR-0027 <=15% cap is enforced on resident/allocated adapter params "
            "(not active-only). e_shared is algebraically folded into Core-v2 "
            "weights at freeze time (W' = W + s*B@A)."
        ),
    }


def compute_joint_param_accounting(
    *,
    d_model: int,
    d_ff: int,
    n_layers: int,
    split_layer: int,
    rank: int,
    alpha: float,
    core_params: int = CORE_V1_PARAMS,
) -> dict[str, Any]:
    """Exact JOINT single-adapter accounting (zero router/trainable params)."""
    upper_layers = int(n_layers) - int(split_layer)
    per_layer = (
        4 * (d_model * rank + rank * d_model)
        + 3 * (d_model * rank + rank * d_ff)
    )
    per_expert = per_layer * upper_layers
    denom = float(core_params) if core_params > 0 else 1.0
    return {
        "core_params": int(core_params),
        "n_layers": int(n_layers),
        "split_layer": int(split_layer),
        "upper_layers": int(upper_layers),
        "rank": int(rank),
        "alpha": float(alpha),
        "scale": float(alpha) / float(rank),
        "per_layer_per_expert": int(per_layer),
        "per_expert": int(per_expert),
        "trainable_adapter_params": int(per_expert),
        "router_params": 0,
        "router_trainable_params": 0,
        "pct_of_core": round(100.0 * per_expert / denom, 2),
        "within_15pct": bool(per_expert <= ADR0027_CAP * core_params),
        "n_experts": 1,
        "max_experts": 1,
        "routing": "oracle",
        "use_shared_expert": False,
    }


# ---------------------------------------------------------------------------
# ADR-0011 optimizer builders (strict role-based wd=0.1 / wd=0.0)
# ---------------------------------------------------------------------------
def build_upcycle_optimizer(
    model,
    stack,
    *,
    base_lr: float = 5e-5,
    adapter_lr: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
):
    """Differential-LR AdamW obeying ADR-0011 (router & non-weight wd=0.0)."""
    torch = pretrain.torch
    # Base model roles (exclude moe.*)
    base_weight: list[Any] = []
    base_exempt: list[Any] = []
    base_by_role = param_roles.tag_parameters(
        [m for n, m in model.named_children() if n != "moe"]
    )
    for role, plist in base_by_role.items():
        for p in plist:
            if not p.requires_grad:
                continue
            if role == "weight":
                base_weight.append(p)
            else:
                base_exempt.append(p)

    # Experts (weight role) & router (router role -> wd=0.0)
    expert_params = [p for p in stack.expert_parameters() if p.requires_grad]
    shared_params = [p for p in stack.shared_expert_parameters() if p.requires_grad]
    router_params = [p for p in stack.router_parameters() if p.requires_grad]
    for p in router_params:
        p.param_role = "router"

    groups = []
    if base_weight:
        groups.append({"role": "base_weight", "params": base_weight, "lr": float(base_lr), "weight_decay": float(weight_decay)})
    if base_exempt:
        groups.append({"role": "base_exempt", "params": base_exempt, "lr": float(base_lr), "weight_decay": 0.0})
    adapter_all = expert_params + shared_params
    if adapter_all:
        groups.append({"role": "adapter_weight", "params": adapter_all, "lr": float(adapter_lr), "weight_decay": float(weight_decay)})
    if router_params:
        groups.append({"role": "router", "params": router_params, "lr": float(adapter_lr), "weight_decay": 0.0})

    # Verify zero duplicate params
    seen = set()
    for g in groups:
        for p in g["params"]:
            assert id(p) not in seen, "duplicate parameter in optimizer groups"
            seen.add(id(p))

    all_cuda = all(p.is_cuda for g in groups for p in g["params"])
    fused = False
    if all_cuda:
        try:
            opt = torch.optim.AdamW(groups, betas=betas, fused=True)
            fused = True
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(groups, betas=betas)
    else:
        opt = torch.optim.AdamW(groups, betas=betas)

    report = {
        "fused": fused,
        "reset_optimizer": True,
        "base_lr": float(base_lr),
        "adapter_lr": float(adapter_lr),
        "weight_decay_weight_role": float(weight_decay),
        "weight_decay_exempt_role": 0.0,
        "betas": list(betas),
        "groups": [
            {
                "role": g["role"],
                "n_tensors": len(g["params"]),
                "n_elements": int(sum(p.numel() for p in g["params"])),
                "lr": float(g["lr"]),
                "weight_decay": float(g["weight_decay"]),
            }
            for g in groups
        ],
    }
    return opt, report


def build_cpt_optimizer(
    model,
    *,
    lr: float = 5e-5,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
):
    """ADR-0011 full-model AdamW for the Core-v1-CPT matched null control."""
    torch = pretrain.torch
    by_role = param_roles.tag_parameters(model)
    groups = []
    for role, plist in by_role.items():
        active = [p for p in plist if p.requires_grad]
        if not active:
            continue
        groups.append(
            {
                "role": role,
                "params": active,
                "lr": float(lr),
                "weight_decay": float(weight_decay) if role == "weight" else 0.0,
            }
        )
    all_cuda = all(p.is_cuda for g in groups for p in g["params"])
    fused = False
    if all_cuda:
        try:
            opt = torch.optim.AdamW(groups, betas=betas, fused=True)
            fused = True
        except (TypeError, RuntimeError):
            opt = torch.optim.AdamW(groups, betas=betas)
    else:
        opt = torch.optim.AdamW(groups, betas=betas)
    report = {
        "fused": fused,
        "reset_optimizer": True,
        "base_lr": float(lr),
        "weight_decay_weight_role": float(weight_decay),
        "weight_decay_exempt_role": 0.0,
        "betas": list(betas),
        "groups": [
            {
                "role": g["role"],
                "n_tensors": len(g["params"]),
                "n_elements": int(sum(p.numel() for p in g["params"])),
                "lr": float(g["lr"]),
                "weight_decay": float(g["weight_decay"]),
            }
            for g in groups
        ],
    }
    return opt, report


# ---------------------------------------------------------------------------
# Checkpoint & companion pretrain-package I/O
# ---------------------------------------------------------------------------
def save_core_checkpoint(
    path: Path,
    model,
    *,
    tag: str,
    step: int,
    stream_pos: int,
    seed: int,
    extra_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Save a 49M-param ArmModel checkpoint loadable by ``cl_train.load_base_weights``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = {
        name: param.detach().cpu().numpy().copy()
        for name, param in model.named_parameters()
        if not name.startswith("moe.") and not name.startswith("lora.")
    }
    hub.save_checkpoint(
        path,
        params=params,
        optimizer={"_frozen_core_marker": np.array([1], dtype=np.uint8)},
        rng=np.random.default_rng(int(seed)),
        stream_pos=int(stream_pos),
        step=int(step),
        extra_state={
            "phase": "phase35",
            "tag": str(tag),
            **dict(extra_state),
        },
    )
    digest = _sha256_file(path)
    return {
        "path": str(path),
        "tag": str(tag),
        "sha256": digest,
        "size_bytes": int(path.stat().st_size),
        "param_tensors": len(params),
    }


def save_core_v2_package(
    path: Path,
    *,
    stack,
    core_version_hash: str,
    split_layer: int,
    base_checkpoint_sha256: str,
    core_checkpoint_sha256: str,
    fold_info: Mapping[str, Any],
    param_accounting: Mapping[str, Any],
    routing_summary: Mapping[str, Any],
    shared_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save learned unit-norm cosine prototypes w_0..w_3 + experts e_0..e_3."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    protos = stack.router.normalized_prototypes().cpu().numpy().astype(np.float32)
    arrays: dict[str, np.ndarray] = {"proto_centroids": protos}
    if hasattr(stack.router, "cosine_bias"):
        arrays["cosine_bias"] = stack.router.cosine_bias.detach().cpu().numpy().astype(np.float32)
    for k in range(int(protos.shape[0])):
        state = stack.export_expert_state(k)
        for name, tensor in state.items():
            arrays[f"expert.{k}.{name}"] = tensor.detach().cpu().numpy().astype(np.float32)
    if shared_state:
        for name, tensor in shared_state.items():
            arrays[f"shared.{name}"] = tensor.detach().cpu().numpy().astype(np.float32)
    meta = {
        "schema": "tmt3.core_v2.pretrain_package.v1",
        "core_version_hash": str(core_version_hash),
        "split_layer": int(split_layer),
        "k_pre": int(protos.shape[0]),
        "rank": int(stack.config.rank),
        "alpha": float(stack.config.alpha),
        "cosine_scale": float(stack.config.cosine_scale),
        "base_checkpoint_sha256": str(base_checkpoint_sha256),
        "core_checkpoint_sha256": str(core_checkpoint_sha256),
        "fold_info": dict(fold_info),
        "param_accounting": dict(param_accounting),
        "routing_summary": dict(routing_summary),
    }
    arrays["meta_json"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    np.savez(path, **arrays)
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "size_bytes": int(path.stat().st_size),
        "core_version_hash": str(core_version_hash),
        "k_pre": int(protos.shape[0]),
        "split_layer": int(split_layer),
    }


def load_core_v2_package(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["meta_json"].tobytes()).decode("utf-8"))
        arrays = {k: npz[k].copy() for k in npz.files if k != "meta_json"}
    return meta, arrays


# ---------------------------------------------------------------------------
# Compact adapter bundle (save/load + guarded Hugging Face upload)
# ---------------------------------------------------------------------------
ADAPTER_BUNDLE_FILES = ("adapter.npz", "config.json", "manifest.json")
_ADAPTER_BUNDLE_PROTO_BUFFERS = (
    "proto_centroids",
    "proto_counts",
    "proto_filled",
    "proto_locked",
)
HF_FORBIDDEN_REPO = "bakali1/tmt3-check-points"
HF_UPLOAD_PREFIX_ROOT = "adr0006_gap_to_joint/"
HF_UPLOAD_PREFIX_ROOTS = (
    "adr0006_gap_to_joint/",
    "phase5_o1_reserve_het/",
)


def _bundle_file_entry(path: Path) -> dict[str, Any]:
    return {
        "sha256": _sha256_file(path),
        "bytes": int(path.stat().st_size),
    }


def _verify_adapter_bundle(adapter_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Read and integrity-check the manifest/config before any restore/upload."""
    bundle_dir = Path(adapter_dir)
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing adapter bundle manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid adapter bundle manifest JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("adapter bundle manifest must be a JSON object")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("adapter bundle manifest is missing a 'files' mapping")
    paths = {
        "adapter.npz": bundle_dir / "adapter.npz",
        "config.json": bundle_dir / "config.json",
        "manifest.json": manifest_path,
    }
    for name in ("adapter.npz", "config.json"):
        entry = files.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"adapter bundle manifest does not record {name!r}")
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError(f"missing adapter bundle file: {path}")
        expected_sha = str(entry.get("sha256", ""))
        expected_bytes = entry.get("bytes")
        actual_bytes = int(path.stat().st_size)
        if expected_bytes is not None and actual_bytes != int(expected_bytes):
            raise ValueError(
                f"adapter bundle {name} size mismatch: manifest {expected_bytes} "
                f"!= file {actual_bytes}"
            )
        actual_sha = _sha256_file(path)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(
                f"adapter bundle {name} sha256 mismatch: manifest "
                f"{expected_sha[:16]}... != file {actual_sha[:16]}..."
            )
    try:
        config = json.loads(paths["config.json"].read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid adapter bundle config JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("adapter bundle config must be a JSON object")
    return manifest, config, {name: str(path) for name, path in paths.items()}


def _adapter_bundle_params(model, stack) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, param in model.named_parameters():
        if name.startswith("moe."):
            params[name] = param
    if not params and stack is not None:
        for name, param in stack.named_parameters():
            key = name if name.startswith("moe.") else f"moe.{name}"
            params[key] = param
    return params


def _adapter_bundle_router_buffers(stack) -> dict[str, Any]:
    router = getattr(stack, "router", None)
    if router is None:
        return {}
    out: dict[str, Any] = {}
    for bname in _ADAPTER_BUNDLE_PROTO_BUFFERS:
        if hasattr(router, bname):
            out[f"moe.router.{bname}"] = getattr(router, bname)
    mean = getattr(router, "proto_mean", None)
    if mean is not None and float(mean.abs().max().item()) > 0.0:
        out["moe.router.proto_mean"] = mean
    return out


def save_adapter_bundle(
    out_dir: str | Path,
    model,
    stack,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a compact, checksummed adapter bundle (params + proto buffers)."""
    bundle_dir = Path(out_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    params = _adapter_bundle_params(model, stack)
    buffers = _adapter_bundle_router_buffers(stack)
    arrays: dict[str, np.ndarray] = {}
    for name, param in params.items():
        arrays[name] = param.detach().cpu().numpy().copy()
    for name, buf in buffers.items():
        arrays[name] = buf.detach().cpu().numpy().copy()
    adapter_path = bundle_dir / "adapter.npz"
    np.savez(adapter_path, **arrays)

    cfg = getattr(stack, "config", None) if stack is not None else None
    router = getattr(stack, "router", None) if stack is not None else None
    router_cfg = getattr(router, "config", None) if router is not None else None
    config: dict[str, Any] = {
        "arm": meta.get("arm", meta.get("cl_arm", "JOINT" if getattr(cfg, "routing", None) == "oracle" else "B0")),
        "cl_arm": meta.get("cl_arm", meta.get("arm", "JOINT" if getattr(cfg, "routing", None) == "oracle" else "B0")),
        "order_free_joint": meta.get("order_free_joint", False),
        "rank": int(meta.get("rank", getattr(cfg, "rank", 0) or 0)),
        "alpha": float(meta.get("alpha", getattr(cfg, "alpha", 0.0) or 0.0)),
        "split_layer": int(
            meta.get(
                "split_layer",
                getattr(stack, "split_layer", getattr(cfg, "split_layer", 0)) if stack is not None else 0,
            )
        ),
        "n_experts": int(
            meta.get(
                "n_experts",
                getattr(cfg, "n_experts", getattr(stack, "n_experts", 0)) if stack is not None else 0,
            )
        ),
        "max_experts": int(
            meta.get(
                "max_experts",
                getattr(cfg, "max_experts", getattr(stack, "n_experts", 0)) if stack is not None else 0,
            )
        ),
        "routing": str(meta.get("routing", getattr(cfg, "routing", "oracle"))),
        "sim_threshold": float(meta.get("sim_threshold", getattr(cfg, "sim_threshold", 0.0) or 0.0)),
        "resolved_sim_threshold": float(
            meta.get(
                "resolved_sim_threshold",
                getattr(router_cfg, "sim_threshold", getattr(cfg, "sim_threshold", 0.0))
                if router_cfg is not None
                else 0.0,
            )
        ),
        "centered_l6_proto": meta.get("centered_l6_proto", False),
        "freeze_locked_slots": bool(meta.get("freeze_locked_slots", False)),
        "reserve_replay_slot": (
            None
            if meta.get("reserve_replay_slot", getattr(router_cfg, "reserve_replay_slot", None)) is None
            else int(meta.get("reserve_replay_slot", getattr(router_cfg, "reserve_replay_slot", 0)))
        ),
        "exclude_replay_slots_from_freeze": bool(meta.get("exclude_replay_slots_from_freeze", False)),
        "expert_ranks": (
            [int(r) for r in meta["expert_ranks"]]
            if meta.get("expert_ranks") is not None
            else (
                [int(r) for r in cfg.resolved_ranks]
                if cfg is not None and hasattr(cfg, "resolved_ranks")
                else None
            )
        ),
        "allow_diag_over_cap": bool(meta.get("allow_diag_over_cap", False)),
        "adr0027_compliant": (
            None
            if meta.get("adr0027_compliant") is None
            else bool(meta.get("adr0027_compliant"))
        ),
        "locked_pretrain_slots": [int(v) for v in (meta.get("locked_pretrain_slots") or [])],
        "frozen_slots_final": [int(v) for v in (meta.get("frozen_slots_final") or [])],
        "core_version_hash": str(
            meta.get(
                "core_version_hash",
                moe_experts.compute_core_version_hash(model) if model is not None else "",
            )
        ),
        "seed": int(meta.get("seed", getattr(cfg, "seed", 0) or 0)),
        "prereg_hash": meta.get("prereg_hash"),
        "git_sha": str(meta.get("git_sha", _git_sha())),
    }
    config_path = bundle_dir / "config.json"
    config_path.write_text(
        json.dumps(_jsonable(config), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    param_count = int(sum(int(param.numel()) for param in params.values()))
    manifest = {
        "files": {
            "adapter.npz": _bundle_file_entry(adapter_path),
            "config.json": _bundle_file_entry(config_path),
        },
        "param_count": param_count,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(_jsonable(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "dir": str(bundle_dir),
        "path": str(bundle_dir),
        "adapter_path": str(adapter_path),
        "config_path": str(config_path),
        "manifest_path": str(manifest_path),
        "files": _jsonable(manifest["files"]),
        "param_count": param_count,
        "config": _jsonable(config),
        "manifest": _jsonable(manifest),
    }


def _validate_adapter_bundle_config(
    config: Mapping[str, Any],
    model,
    stack,
    *,
    expected_config: Mapping[str, Any] | None = None,
) -> None:
    """Validate persisted bundle config fields against live stack/router state.

    Fields absent from older bundles are skipped so pre-existing bundles remain
    loadable. Callers requiring strict checks on run-identity fields such as
    ``core_version_hash``, ``arm``, ``prereg_hash``, or ``order_free_joint``
    may pass ``expected_config``.
    """
    cfg = getattr(stack, "config", None) if stack is not None else None
    router = getattr(stack, "router", None) if stack is not None else None
    router_cfg = getattr(router, "config", None) if router is not None else None

    def _check_eq(field: str, saved: Any, live: Any) -> None:
        if saved is None or live is None:
            return
        if isinstance(saved, float) or isinstance(live, float):
            if not math.isclose(float(saved), float(live), rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    f"adapter bundle config mismatch for {field}: "
                    f"bundle {saved!r} != target {live!r}"
                )
        elif saved != live:
            raise ValueError(
                f"adapter bundle config mismatch for {field}: "
                f"bundle {saved!r} != target {live!r}"
            )

    if cfg is not None:
        if config.get("rank") is not None:
            _check_eq("rank", int(config["rank"]), getattr(cfg, "rank", None))
        if config.get("alpha") is not None:
            _check_eq("alpha", float(config["alpha"]), getattr(cfg, "alpha", None))
        if config.get("n_experts") is not None:
            _check_eq(
                "n_experts",
                int(config["n_experts"]),
                getattr(cfg, "n_experts", getattr(stack, "n_experts", None)),
            )
        if config.get("max_experts") is not None:
            _check_eq(
                "max_experts",
                int(config["max_experts"]),
                getattr(cfg, "max_experts", None),
            )
        if config.get("routing") is not None:
            _check_eq("routing", str(config["routing"]), getattr(cfg, "routing", None))
        if config.get("expert_ranks") is not None:
            live_ranks = getattr(cfg, "resolved_ranks", None)
            if live_ranks is not None:
                _check_eq(
                    "expert_ranks",
                    [int(r) for r in config["expert_ranks"]],
                    [int(r) for r in live_ranks],
                )
    if stack is not None and config.get("split_layer") is not None:
        live_split = getattr(stack, "split_layer", getattr(cfg, "split_layer", None))
        _check_eq("split_layer", int(config["split_layer"]), live_split)
    if router_cfg is not None:
        live_sim = getattr(router_cfg, "sim_threshold", None)
        if live_sim is not None:
            if config.get("resolved_sim_threshold") is not None:
                _check_eq(
                    "resolved_sim_threshold",
                    float(config["resolved_sim_threshold"]),
                    float(live_sim),
                )
            elif config.get("sim_threshold") is not None:
                _check_eq(
                    "sim_threshold",
                    float(config["sim_threshold"]),
                    float(live_sim),
                )
        if "reserve_replay_slot" in config and hasattr(router_cfg, "reserve_replay_slot"):
            saved_slot = config["reserve_replay_slot"]
            live_slot = getattr(router_cfg, "reserve_replay_slot", None)
            if saved_slot != live_slot:
                raise ValueError(
                    "adapter bundle config mismatch for reserve_replay_slot: "
                    f"bundle {saved_slot!r} != target {live_slot!r}"
                )

    if expected_config:
        for key, expected_val in expected_config.items():
            if key not in config:
                raise ValueError(
                    f"adapter bundle config missing expected field {key!r}"
                )
            saved_val = config[key]
            if isinstance(expected_val, float) or isinstance(saved_val, float):
                if saved_val is None or expected_val is None or not math.isclose(
                    float(saved_val), float(expected_val), rel_tol=1e-6, abs_tol=1e-9
                ):
                    raise ValueError(
                        f"adapter bundle config mismatch for {key}: "
                        f"bundle {saved_val!r} != expected {expected_val!r}"
                    )
            elif saved_val != expected_val:
                raise ValueError(
                    f"adapter bundle config mismatch for {key}: "
                    f"bundle {saved_val!r} != expected {expected_val!r}"
                )


def load_adapter_bundle(
    adapter_dir: str | Path,
    model,
    stack,
    device=None,
    expected_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify and restore a saved adapter bundle in place (data_ptr stable)."""
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("adapter bundle loading needs torch; set TMT_TORCH_SITE")
    bundle_dir = Path(adapter_dir)
    manifest, config, paths = _verify_adapter_bundle(bundle_dir)
    _validate_adapter_bundle_config(
        config, model, stack, expected_config=expected_config
    )
    adapter_path = Path(paths["adapter.npz"])
    params = _adapter_bundle_params(model, stack)
    required_buffers: dict[str, Any] = {}
    optional_buffers: dict[str, Any] = {}
    router = getattr(stack, "router", None)
    if router is not None:
        for bname in _ADAPTER_BUNDLE_PROTO_BUFFERS:
            if hasattr(router, bname):
                required_buffers[f"moe.router.{bname}"] = getattr(router, bname)
        mean = getattr(router, "proto_mean", None)
        if mean is not None:
            optional_buffers["moe.router.proto_mean"] = mean
    expected = set(params) | set(required_buffers)
    allowed = expected | set(optional_buffers)
    try:
        with np.load(adapter_path, allow_pickle=False) as npz:
            keys = set(npz.files)
            missing = sorted(expected - keys)
            if missing:
                raise ValueError(
                    f"adapter bundle is missing arrays for: {', '.join(missing[:8])}"
                )
            extra = sorted(keys - allowed)
            if extra:
                raise ValueError(
                    f"adapter bundle has unexpected arrays: {', '.join(extra[:8])}"
                )
            arrays = {name: np.asarray(npz[name]) for name in npz.files}
    except (ValueError, FileNotFoundError, RuntimeError):
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"cannot read adapter bundle {adapter_path}: {exc}") from exc

    # Validate every array shape before mutating any target tensor so a
    # malformed bundle is rejected atomically (no partial restore).
    for name, param in params.items():
        arr = arrays[name]
        if tuple(arr.shape) != tuple(param.shape):
            raise ValueError(
                f"adapter bundle shape mismatch for {name}: "
                f"{tuple(arr.shape)} != {tuple(param.shape)}"
            )
    for name, buf in required_buffers.items():
        arr = arrays[name]
        if tuple(arr.shape) != tuple(buf.shape):
            raise ValueError(
                f"adapter bundle shape mismatch for {name}: "
                f"{tuple(arr.shape)} != {tuple(buf.shape)}"
            )
    for name, buf in optional_buffers.items():
        if name not in arrays:
            continue
        arr = arrays[name]
        if tuple(arr.shape) != tuple(buf.shape):
            raise ValueError(
                f"adapter bundle shape mismatch for {name}: "
                f"{tuple(arr.shape)} != {tuple(buf.shape)}"
            )

    try:
        with torch.no_grad():
            restored_params = 0
            restored_param_elements = 0
            for name, param in params.items():
                ptr_before = int(param.data_ptr())
                value = torch.from_numpy(arrays[name]).to(
                    device=param.device, dtype=param.dtype
                )
                param.copy_(value)
                if int(param.data_ptr()) != ptr_before:
                    raise RuntimeError(
                        f"adapter bundle restore changed data_ptr for {name}"
                    )
                restored_params += 1
                restored_param_elements += int(param.numel())
            restored_buffers: list[str] = []
            for name, buf in required_buffers.items():
                ptr_before = int(buf.data_ptr())
                value = torch.from_numpy(arrays[name]).to(
                    device=buf.device, dtype=buf.dtype
                )
                buf.copy_(value)
                if int(buf.data_ptr()) != ptr_before:
                    raise RuntimeError(
                        f"adapter bundle restore changed data_ptr for {name}"
                    )
                restored_buffers.append(name)
            for name, buf in optional_buffers.items():
                ptr_before = int(buf.data_ptr())
                if name not in arrays:
                    # An uncentered bundle carries no proto_mean: clear the
                    # target mean in place so the restored router is exactly
                    # the saved one (data_ptr unchanged).
                    buf.zero_()
                    if int(buf.data_ptr()) != ptr_before:
                        raise RuntimeError(
                            f"adapter bundle restore changed data_ptr for {name}"
                        )
                    continue
                value = torch.from_numpy(arrays[name]).to(
                    device=buf.device, dtype=buf.dtype
                )
                buf.copy_(value)
                if int(buf.data_ptr()) != ptr_before:
                    raise RuntimeError(
                        f"adapter bundle restore changed data_ptr for {name}"
                    )
                restored_buffers.append(name)
    except (ValueError, FileNotFoundError, RuntimeError):
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"cannot read adapter bundle {adapter_path}: {exc}") from exc
    return {
        "dir": str(bundle_dir),
        "path": str(bundle_dir),
        "adapter_dir": str(bundle_dir),
        "adapter_path": str(adapter_path),
        "config_path": paths["config.json"],
        "manifest_path": paths["manifest.json"],
        "config": config,
        "manifest": manifest,
        "param_count": int(sum(int(p.numel()) for p in params.values())),
        "restored_params": int(restored_params),
        "restored_param_elements": int(restored_param_elements),
        "restored_buffers": list(restored_buffers),
    }


def _validate_hf_upload_target(repo_id: Any, prefix: Any) -> tuple[str, str]:
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError("Hugging Face upload requires a non-empty repo_id")
    repo = repo_id.strip()
    if repo.lower() == HF_FORBIDDEN_REPO:
        raise ValueError(
            f"refusing to upload adapter bundle to forbidden repo {HF_FORBIDDEN_REPO!r}"
        )
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Hugging Face upload requires a non-empty prefix")
    if not any(prefix.startswith(root) for root in HF_UPLOAD_PREFIX_ROOTS):
        raise ValueError(
            f"Hugging Face upload prefix must start with one of {HF_UPLOAD_PREFIX_ROOTS!r}, "
            f"got {prefix!r}"
        )
    segments = prefix.replace("\\", "/").split("/")
    if any(segment == ".." for segment in segments):
        raise ValueError(f"Hugging Face upload prefix must not contain '..': {prefix!r}")
    return repo, prefix.rstrip("/")


def upload_adapter_bundle_to_hf(
    adapter_dir: str | Path,
    *,
    repo_id: str,
    prefix: str,
) -> dict[str, Any]:
    """Guarded upload of a verified adapter bundle to a Hugging Face repo."""
    repo, clean_prefix = _validate_hf_upload_target(repo_id, prefix)
    bundle_dir = Path(adapter_dir)
    manifest, config, paths = _verify_adapter_bundle(bundle_dir)
    from huggingface_hub import HfApi  # imported only after all guards pass

    api = HfApi()
    uploaded: list[dict[str, Any]] = []
    files = manifest.get("files", {})
    for name in ADAPTER_BUNDLE_FILES:
        path = bundle_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing adapter bundle file: {path}")
        if name == "manifest.json":
            size = int(path.stat().st_size)
            sha = _sha256_file(path)
        else:
            entry = files[name]
            size_value = entry.get("bytes")
            if size_value is None:
                size_value = path.stat().st_size
            size = int(size_value)
            sha_value = entry.get("sha256")
            if sha_value is None:
                sha_value = _sha256_file(path)
            sha = str(sha_value)
        remote = f"{clean_prefix}/{name}"
        result = api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=remote,
            repo_id=repo,
        )
        try:
            json.dumps(result)
            result_value: Any = _jsonable(result)
        except Exception:  # noqa: BLE001
            result_value = str(result)
        uploaded.append(
            {
                "name": name,
                "path": str(path),
                "path_in_repo": remote,
                "bytes": size,
                "sha256": sha,
                "result": result_value,
            }
        )
    return {
        "status": "UPLOADED",
        "repo_id": repo,
        "prefix": clean_prefix,
        "uploaded": uploaded,
        "files": uploaded,
        "num_files": len(uploaded),
        "total_bytes": int(sum(int(item["bytes"]) for item in uploaded)),
        "config": config,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Forward helper & scaler check
# ---------------------------------------------------------------------------
def _token_loss(logits, targets, token_weights=None):
    return rare_byte_loss.weighted_token_loss(logits, targets, token_weights=token_weights)


class _LowerTrunk(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """Compile only the frozen prefix, keeping eligibility checks outside Dynamo."""

    def __init__(self, model, split_layer, *, seq_len=None):
        super().__init__()
        self.model = model
        self.split_layer = split_layer
        if seq_len is not None:
            device = model.frontend.embedding.weight.device
            for holder in model.blocks[:split_layer]:
                if holder.kind == "window":
                    holder.block._rope_tables(seq_len, device=device)

    def forward(self, ids):
        from tmt3.core.pretrained import forward_lower_trunk

        return forward_lower_trunk(self.model, ids, self.split_layer)


def probe_lower_trunk_fp16_routing_parity(router, fp32_keys, fp16_keys, *, source=None):
    """Compare one fixture against the same initial bank without changing it.

    Margins use the initial task centroids. Decisions include sequential claims,
    replay, and EMA updates on independent copies of the training router.
    """
    import copy

    torch = pretrain.torch
    if fp32_keys.shape != fp16_keys.shape or fp32_keys.ndim != 2 or not len(fp32_keys):
        raise ValueError("expected matching nonempty [batch, width] keys")
    available = (router.proto_filled & router.active_mask).clone()
    replay = router.config.reserve_replay_slot
    if replay is not None:
        available[replay] = False
    bank = router.proto_centroids[available].detach().cpu()
    if not len(bank):
        raise ValueError("seed a task centroid before measuring routing margins")

    def measure(keys):
        unit = router._normalize(keys.detach()).cpu()
        scores = torch.stack([(bank @ row).max() for row in unit])
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite routing similarity")
        margins = scores.double() - router.config.sim_threshold
        slots = copy.deepcopy(router).proto_assign(keys.detach(), source=source)
        return margins, slots.flatten().cpu()

    ref, exact = measure(fp32_keys)
    amp, candidate = measure(fp16_keys)
    return {
        "fp32_margins": ref.tolist(), "fp16_margins": amp.tolist(),
        "threshold_flips": int(((ref < 0) != (amp < 0)).sum()),
        "routing_flips": int((exact != candidate).sum()),
    }


class _UpperLoss(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """Compile the upper layers, tied head and CE together, outside host routing."""

    def __init__(self, model, split_layer, *, seq_len=None, token_weights=None):
        super().__init__()
        self.model = model
        self.split_layer = split_layer
        if token_weights is not None:
            self.register_buffer("token_weights", token_weights, persistent=False)
        else:
            self.token_weights = None
        if seq_len is not None:
            # Populate lazy RoPE tables before tracing, without a warmup pass.
            # Otherwise Dynamo guards on the empty cache and retraces at step 2.
            device = model.frontend.embedding.weight.device
            for holder in model.blocks[split_layer:]:
                if holder.kind == "window":
                    holder.block._rope_tables(seq_len, device=device)

    def forward(self, hidden, targets):
        from tmt3.core.pretrained import forward_upper_trunk

        return _token_loss(
            forward_upper_trunk(self.model, hidden, self.split_layer),
            targets,
            token_weights=self.token_weights,
        )


def _forward_loss(
    forward_model, inputs: np.ndarray, targets: np.ndarray, device, use_amp: bool,
    *, x_tensor=None, split_hidden=None, token_weights=None,
):
    torch = pretrain.torch
    x = (
        x_tensor
        if x_tensor is not None
        else torch.from_numpy(np.asarray(inputs).astype(np.int64, copy=False)).to(device)
    )
    y = torch.from_numpy(np.asarray(targets).astype(np.int64, copy=False)).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(use_amp)):
        if split_hidden is not None:
            # Keep the FP32 residual. AMP casts eligible upper ops only, so
            # lower activations can differ from a full FP16-AMP training pass.
            return forward_model(split_hidden, y)
        return _token_loss(forward_model(x), y, token_weights=token_weights)


def _assert_fp32_params(optimizer) -> None:
    torch = pretrain.torch
    bad = [
        p for g in optimizer.param_groups for p in g["params"]
        if p.requires_grad and p.dtype != torch.float32
    ]
    if bad:
        raise RuntimeError(
            f"fp16-amp GradScaler requires FP32 trainable params; found {len(bad)} non-FP32"
        )


def _phase35_data_identity(data_dir: Path, files: Sequence[str] = DEFAULT_UPCYCLE_FILES) -> dict[str, dict[str, Any]]:
    """Deterministic file identity (bytes + sha256) for the 5 Phase 3.5 corpus files."""
    out: dict[str, dict[str, Any]] = {}
    root = Path(data_dir)
    for fname in files:
        path = root / fname
        p35_calib._assert_not_eval_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"missing Phase 3.5 corpus file: {path}")
        raw = path.read_bytes()
        out[fname] = {
            "bytes": int(len(raw)),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return out


def _cl_train_source_identity(cl_data_dir: Path) -> dict[str, Any]:
    p35_calib._assert_safe_cl_train_path(Path(cl_data_dir))
    corpus = p35_calib.load_phase4a_train_only(Path(cl_data_dir))
    raw = {
        "T1": corpus.tasks["T1"].train_bytes,
        "T2": corpus.tasks["T2"].train_bytes,
        "T3": corpus.tasks["T3"].train_bytes,
        "fw_replay": corpus.fw_replay_bytes,
    }
    return {
        "files": {
            name: {
                "bytes": int(len(blob)),
                "sha256": hashlib.sha256(blob).hexdigest(),
            }
            for name, blob in raw.items()
        }
    }


def _prereg_dict(args, *, mode: str, data_identity: dict[str, Any] | None = None) -> dict[str, Any]:
    substrate = cl_train.TINY_SUBSTRATE if args.tiny_model else cl_train.BASE_SUBSTRATE
    centered_l6 = bool(getattr(args, "centered_l6_proto", False))
    if args.tiny_model:
        base_sha = "tiny-fresh-init"
    elif args.base_checkpoint and Path(args.base_checkpoint).is_file():
        base_sha = _sha256_file(Path(args.base_checkpoint))
    elif args.base_checkpoint and str(args.base_checkpoint) not in cl_upload.BASE_ALIASES:
        base_sha = str(args.base_checkpoint)
    else:
        base_sha = cl_upload.BASE_SHA256
    payload: dict[str, Any] = {
        "schema": PREREG_SCHEMA,
        "mode": mode,
        "cl_arm": args.cl_arm if mode == "cl_eval" else None,
        "substrate": dict(substrate),
        "split_layer": int(args.split_layer),
        "k_pre": int(args.k_pre),
        "rank": int(args.rank),
        "alpha": float(args.alpha),
        "cosine_scale": float(args.cosine_scale),
        "aux_loss_free_balance": bool(args.aux_loss_free),
        "aux_alpha": float(args.aux_alpha),
        "bias_update_rate": float(args.bias_update_rate),
        "adapter_dropout": float(args.adapter_dropout),
        "base_lr": float(args.base_lr),
        "adapter_lr": float(args.adapter_lr),
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "steps": int(args.steps),
        "steps_per_task": int(args.steps_per_task),
        "sim_threshold": float(args.sim_threshold),
        "precision": str(args.precision),
        "compile": bool(args.compile),
        "seed": int(args.seed),
        "base_checkpoint_sha256": base_sha,
        "data_identity": data_identity or {},
    }
    if getattr(args, "route_prefix_len", None) is not None:
        payload["route_prefix_len"] = resolve_route_prefix_len(
            args.route_prefix_len, substrate["seq_len"],
        )
    if getattr(args, "lower_trunk_fp16", False):
        payload["lower_trunk_fp16"] = True
    rare_cfg = rare_byte_loss.RareByteConfig(
        upweight=bool(getattr(args, "rare_byte_upweight", False)),
        max_weight=float(getattr(args, "rare_byte_max_weight", rare_byte_loss.DEFAULT_MAX_WEIGHT)),
        rare_weight=getattr(args, "rare_byte_weight", None),
        anchor_lambda=float(getattr(args, "rare_byte_anchor_lambda", 0.0)),
    )
    if rare_cfg.enabled:
        payload["rare_byte"] = rare_cfg.to_prereg_dict()
    if centered_l6:
        proto_mean_source = str(getattr(args, "proto_mean_source", "phase35"))
        payload["centered_l6_proto"] = True
        payload["centroid_windows_per_file"] = int(args.centroid_windows_per_file)
        payload["centroid_seed"] = int(args.centroid_seed)
        if proto_mean_source != "phase35":
            payload["proto_mean_source"] = proto_mean_source
        if proto_mean_source == "cl_train":
            payload["cl_train_data_identity"] = _cl_train_source_identity(
                Path(args.cl_data_dir)
            )
        else:
            payload["phase35_data_identity"] = _phase35_data_identity(Path(args.data_dir))
    if bool(getattr(args, "freeze_locked_slots", False)):
        payload["freeze_locked_slots"] = True
        payload["freeze_locked_slots_policy"] = (
            "dominant_task_slot_excluding_replay"
            if (
                bool(getattr(args, "exclude_replay_slots_from_freeze", False))
                or bool(getattr(args, "reserve_replay_slot", False))
            )
            else "dominant_task_slot_at_stage_end"
        )
    if bool(getattr(args, "order_free_joint", False)):
        payload["order_free_joint"] = True
        payload["order_free_joint_perm_seed"] = int(args.seed) + 100003
    if str(mode).startswith("cl_eval"):
        n_experts_arg = getattr(args, "n_experts", None)
        if n_experts_arg is not None:
            parsed_n_experts = _parse_positive_int_opt(n_experts_arg, "--n-experts")
            if parsed_n_experts != 4:
                payload["n_experts"] = parsed_n_experts
        if int(getattr(args, "ce_ruler_version", 2)) != 2 or int(
            getattr(args, "ce_slices", cl_eval.DEFAULT_N_SLICES)
        ) != cl_eval.DEFAULT_N_SLICES:
            payload["ce_ruler_version"] = int(args.ce_ruler_version)
            payload["ce_slices"] = int(args.ce_slices)
        parsed_ranks = _parse_expert_ranks(getattr(args, "expert_ranks", None))
        if parsed_ranks is not None:
            payload["expert_ranks"] = list(parsed_ranks)
        if bool(getattr(args, "allow_diag_over_cap", False)):
            payload["allow_diag_over_cap"] = True
        if bool(getattr(args, "exclude_replay_slots_from_freeze", False)):
            payload["exclude_replay_slots_from_freeze"] = True
        if bool(getattr(args, "reserve_replay_slot", False)):
            payload["reserve_replay_slot"] = True
            if getattr(args, "replay_slot", None) is not None:
                payload["replay_slot"] = int(args.replay_slot)
        task_order = _parse_task_order(getattr(args, "task_order", None), getattr(args, "n_tasks", None))
        if len(task_order) > 3:
            payload["n_tasks"] = len(task_order)
            if args.cl_arm == "B2_PROTO" and payload.get("reserve_replay_slot"):
                payload.setdefault("replay_slot", 1)
                if payload["replay_slot"] == 1 and len(task_order) >= 5:
                    payload["task_slots"] = list(Phase5Prereg.task_slots[:len(task_order)])
        if task_order != TASK_ORDER:
            payload["task_order"] = list(task_order)
    return payload


def _build_base_model(
    args,
    device,
    *,
    verify_sha: bool = True,
    expected_sha256: str | None = None,
):
    substrate = cl_train.TINY_SUBSTRATE if args.tiny_model else cl_train.BASE_SUBSTRATE
    pretrain_cfg = cl_train.build_pretrain_config(
        substrate=substrate,
        seq_len=int(substrate["seq_len"]),
        batch_size=int(args.batch_size),
        precision=args.precision,
        seed=int(args.seed),
        out_dir=str(args.out_dir),
    )
    model = cl_train.build_model(pretrain_cfg, device=device)
    if args.tiny_model and not args.base_checkpoint:
        base_info = {
            "path": None,
            "base_sha256": "tiny-fresh-init",
            "step": 0,
            "stream_pos": 0,
            "source": "tiny_fresh_init",
        }
    else:
        base_ref = args.base_checkpoint
        if base_ref is None:
            if args.tiny_model:
                raise ValueError("--base-checkpoint is required unless --tiny-model is set")
            base_ref = cl_upload.BASE_TAG
        if Path(str(base_ref)).is_file():
            resolved_path = str(base_ref)
            if expected_sha256 is not None:
                expected = expected_sha256
            elif verify_sha and not args.tiny_model and args.mode in ("upcycle", "cpt"):
                expected = cl_upload.BASE_SHA256
            else:
                expected = None
            resolve_source = "local_path"
        else:
            pinned_ref = str(base_ref) in cl_upload.BASE_ALIASES
            expected_resolve = (
                expected_sha256
                if expected_sha256 is not None
                else (
                    cl_upload.BASE_SHA256
                    if (verify_sha or args.mode == "cl_eval") and pinned_ref and not args.tiny_model
                    else None
                )
            )
            resolved = cl_upload.resolve_base_checkpoint(
                str(base_ref),
                dest_dir=Path(args.out_dir) / "base",
                expected_sha256=expected_resolve,
            )
            resolved_path = str(resolved["path"])
            expected = expected_resolve
            resolve_source = str(resolved.get("source", "hub"))
        base_info = cl_train.load_base_weights(
            model,
            resolved_path,
            expected_sha256=expected,
            verify_sha=verify_sha if expected is not None else False,
        )
        base_info["resolve_source"] = resolve_source
        base_info["requested_ref"] = None if args.base_checkpoint is None else str(args.base_checkpoint)
    model.to(device)
    return model, substrate, base_info


def _record_proto_eval_routing(
    stack,
    model,
    corpus: cl_data.Phase4aCorpus,
    p4b_cfg: phase4b.Phase4bConfig,
    device,
    *,
    layer: int,
    seq_len: int,
    max_windows: int = 16,
    route_prefix_len: int | None = None,
) -> dict[str, Any]:
    """Read-only per-eval-set slot routing histograms (never updates proto bank)."""
    torch = pretrain.torch
    if not getattr(stack.router, "is_proto", False):
        return {}
    was_training = bool(model.training)
    prev_idx = stack.router._proto_idx
    prev_pinned = bool(getattr(stack.router, "_proto_idx_pinned", False))
    model.eval()
    hist: dict[str, Any] = {}

    sets: list[tuple[str, bytes]] = []
    for task in getattr(corpus, "tasks", TASK_ORDER):
        sets.append((f"{task}_eval", corpus.task_eval_bytes(task)))
    sets.append(("fw_retain_eval", corpus.fw_retain_bytes))
    for set_name, path in (
        ("probes_eval", p4b_cfg.eval_dir_path),
        ("probes_eval_shift", p4b_cfg.eval_shift_dir_path),
    ):
        if Path(path).exists():
            blobs = phase4a._load_probe_blobs(Path(path), p4b_cfg.max_eval_bytes)
            sets.append((set_name, b"".join(blobs.values())))
    synth_parts = [c.text.encode("utf-8") for c in corpus.synth_eval_cards.values()]
    if synth_parts:
        sets.append(("synth_fact_eval", b"\n".join(synth_parts) + b"\n"))

    try:
        with torch.no_grad():
            for name, raw_bytes in sets:
                raw = np.frombuffer(bytes(raw_bytes), dtype=np.uint8)
                if raw.size == 0:
                    continue
                if raw.size >= int(seq_len):
                    n = min(int(max_windows), max(1, raw.size // int(seq_len)))
                    chunk = raw[: n * int(seq_len)].reshape(n, int(seq_len))
                else:
                    chunk = raw[None, :]
                ids = torch.from_numpy(chunk.astype(np.int64, copy=False)).to(device)
                ids = slice_prefix_ids(ids, route_prefix_len)
                keys = stack.extract_keys(model, ids, layer=int(layer))
                idx = stack.proto_assign(keys, update=False).reshape(-1).tolist()
                counts = [0] * int(stack.n_experts)
                for e in idx:
                    counts[int(e)] += 1
                dom = int(np.argmax(counts))
                hist[name] = {
                    "counts": counts,
                    "dominant_slot": dom,
                    "purity": round(float(counts[dom]) / max(1, len(idx)), 4),
                    "n_windows": len(idx),
                }
    finally:
        stack.router._proto_idx = prev_idx
        if hasattr(stack.router, "_proto_idx_pinned"):
            stack.router._proto_idx_pinned = prev_pinned
        if was_training:
            model.train()
    return hist


def _router_n_experts(stack) -> int:
    for path in (
        (stack, "n_experts"),
        (getattr(stack, "router", None), "config.n_experts"),
        (getattr(stack, "router", None), "config"),
    ):
        obj, attr = path
        if obj is None:
            continue
        if attr == "config":
            n = getattr(obj, "n_experts", None)
            if n is not None:
                return int(n)
            continue
        value = getattr(obj, attr, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    buf = getattr(getattr(stack, "router", None), "proto_centroids", None)
    if buf is not None and getattr(buf, "ndim", 0) >= 1:
        return int(buf.shape[0])
    return 0


def _resolve_unpinned_expected_slot(expected_slot, expected_slots, domain, set_name):
    """Resolve one unit's expected slot from scalar/mapping/per-domain input."""
    if expected_slot is not None:
        try:
            return int(expected_slot)
        except (TypeError, ValueError):
            return None
    if expected_slots is None or isinstance(expected_slots, (list, tuple, np.ndarray)):
        return None
    if isinstance(expected_slots, Mapping):
        for key in (domain, set_name, "default"):
            if key is None:
                continue
            if key in expected_slots and expected_slots[key] is not None:
                try:
                    return int(expected_slots[key])
                except (TypeError, ValueError):
                    return None
        return None
    try:
        return int(expected_slots)
    except (TypeError, ValueError):
        return None


def _unpinned_routing_fields(
    slots: Sequence[int],
    expected: Sequence[int | None],
    n_experts: int,
) -> dict[str, Any]:
    n = max(0, int(n_experts))
    counts = [0] * n
    for slot in slots:
        try:
            value = int(slot)
        except (TypeError, ValueError):
            continue
        if 0 <= value < n:
            counts[value] += 1
    n_units = len(slots)
    dominant = (
        int(np.argmax(counts)) if counts and n_units > 0 else None
    )
    purity = (
        float(counts[dominant]) / float(n_units)
        if dominant is not None and n_units > 0
        else 0.0
    )
    pairs = [
        (slot, exp)
        for slot, exp in zip(slots, expected)
        if exp is not None
    ]
    if pairs:
        correct = sum(1 for slot, exp in pairs if int(slot) == int(exp))
        routing_accuracy: float | None = float(correct) / float(len(pairs))
        unique_expected = {int(exp) for _, exp in pairs}
        expected_slot: int | None = (
            next(iter(unique_expected)) if len(unique_expected) == 1 else None
        )
    else:
        routing_accuracy = None
        expected_slot = None
    return {
        "slot_counts": counts,
        "slot_confusion": {str(i): int(counts[i]) for i in range(n)},
        "dominant_slot": dominant,
        "purity": float(purity),
        "expected_slot": expected_slot,
        "routing_accuracy": routing_accuracy,
    }


def _unpinned_route_prefix(
    stack, model, prefix: bytes, *, device, layer=None, prefix_len: int | None = None,
) -> int:
    prefix = slice_prefix_bytes(prefix, prefix_len)
    torch = pretrain.torch
    raw = np.frombuffer(bytes(prefix), dtype=np.uint8)
    if raw.size == 0:
        raw = np.frombuffer(b"\x00", dtype=np.uint8)
    ids = torch.from_numpy(raw[None, :].astype(np.int64, copy=False)).to(device)
    with torch.no_grad():
        if layer is None:
            keys = stack.extract_keys(model, ids)
        else:
            keys = stack.extract_keys(model, ids, layer=int(layer))
        idx = stack.proto_assign(keys, update=False).reshape(-1)
    return int(idx[0].detach().cpu().item())


def _unpinned_empty_result(
    status: str, *, n_experts: int, reason: str | None = None
) -> dict[str, Any]:
    n = max(0, int(n_experts))
    out: dict[str, Any] = {
        "status": str(status),
        "mode": "unpinned_per_query",
        "bpb": None,
        "se_bpb": None,
        "nats_per_byte": None,
        "se": None,
        "n_units": 0,
        "n_bytes": 0,
        "slot_counts": [0] * n,
        "slot_confusion": {str(i): 0 for i in range(n)},
        "dominant_slot": None,
        "purity": 0.0,
        "expected_slot": None,
        "routing_accuracy": None,
        "per_query": [],
    }
    if reason is not None:
        out["reason"] = reason
    return out


def _evaluate_unpinned_per_query(*args, **kwargs) -> dict[str, Any]:
    """Read-only per-slice / per-synth-query CE with independent proto routing.

    Each CE slice (or synthetic query) is routed on its own causal prefix,
    ``slice[:prefix_len]`` (or ``prompt + " "`` for synth queries), by pinning
    ``stack.router._proto_idx`` to that single routed slot before scoring.
    Proto buffers are never updated (``update=False``); ``_proto_idx`` and
    ``model.training`` are always restored in ``finally``.
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("unpinned eval needs torch; set TMT_TORCH_SITE")

    def _take(names: Sequence[str], default: Any = None) -> Any:
        value = default
        found = False
        for name in names:
            if name in kwargs:
                item = kwargs.pop(name)
                if not found:
                    value = item
                    found = True
        return value

    adapter = _take(("adapter",))
    stage_eval_cache = _take(("stage_eval_cache",))
    stack = _take(("stack",))
    model = _take(("model",))
    positional = list(args)
    if positional and adapter is None and (
        hasattr(positional[0], "logprobs") or hasattr(positional[0], "score_span_ce")
    ):
        adapter = positional.pop(0)
    if positional and stack is None and (
        hasattr(positional[0], "proto_assign") or hasattr(positional[0], "router")
    ):
        stack = positional.pop(0)
    if positional and model is None:
        candidate = positional[0]
        if not isinstance(
            candidate, (bytes, bytearray, memoryview, Mapping, str, list, tuple)
        ):
            model = positional.pop(0)

    data = _take(
        (
            "data", "blob", "raw", "eval_bytes", "domain_bytes",
            "slices", "blobs", "domains", "domain_blobs", "inputs",
        )
    )
    train_data = _take(("train_data", "all_train_bytes"))
    cards = _take(("cards", "synth_cards", "synth_eval_cards"))
    queries = _take(("queries", "synth_queries", "synth_eval_queries"))
    set_name = _take(("set_name", "name", "eval_set", "label"))
    domain_hint = _take(("domain", "domain_name"))
    expected_slot = _take(("expected_slot",))
    expected_slots = _take(("expected_slots", "expected"))
    n_experts = _take(("n_experts",))
    if n_experts is None:
        n_experts = _router_n_experts(stack)
    layer = _take(("layer", "proto_layer"))
    device_arg = _take(("device",))
    max_eval_bytes = _take(
        ("max_eval_bytes",), default=cl_eval.DEFAULT_MAX_EVAL_BYTES
    )
    n_slices = _take(("n_slices",), default=cl_eval.DEFAULT_N_SLICES)
    slice_bytes = int(_take(("slice_bytes",), default=cl_eval.DEFAULT_SLICE_BYTES))
    ruler_version = _take(("ruler_version", "ce_ruler_version"), default=2)
    # The diagnostic helper historically accepts small v2 fixtures.
    if ruler_version == 2:
        n_slices = int(n_slices)
    else:
        ruler_version, n_slices = ce_ruler.validate_ruler_config(n_slices, ruler_version)
        if slice_bytes < ce_ruler.MIN_SLICE_BYTES:
            raise ValueError("CE ruler v3 requires at least 20,000 scored bytes per slice")
    slice_mode = ce_ruler._validate_slice_mode(
        _take(("slice_mode",), default=ce_ruler.DEFAULT_SLICE_MODE)
    )
    if ruler_version == ce_ruler.PHASE5_RULER_VERSION and slice_mode != ce_ruler.SLICE_MODE_DISJOINT:
        raise ValueError("CE ruler v3 requires disjoint slices")
    # Legacy synth queries route on the entire prompt even when seq_len is short.
    synth_prefix_len = kwargs.get("route_prefix_len")
    prefix_len_raw = _take(
        ("prefix_len", "route_prefix_len", "query_prefix_bytes",
         "max_prefix_bytes", "seq_len"),
        default=None,
    )
    prefix_len = 1024 if prefix_len_raw is None else int(prefix_len_raw)

    # Positional data/cards/queries/expected after the (adapter, stack, model) prefix.
    extra_expected = expected_slot
    for item in positional:
        if isinstance(item, (bytes, bytearray, memoryview, np.ndarray)):
            if data is None:
                data = bytes(item)
        elif isinstance(item, Mapping):
            if data is None and "cards" not in kwargs:
                # Heuristic: synth cards map ids -> SynthCard; eval blobs map
                # domains -> bytes.  Both are handled by the synth/ CE paths.
                values = list(item.values())
                if values and all(hasattr(v, "text") for v in values):
                    cards = item
                elif data is None:
                    data = item
            elif cards is None and "text" in str(item)[:200]:
                cards = item
        elif isinstance(item, (list, tuple)) and not isinstance(item, str):
            if queries is None and (
                not item or hasattr(item[0], "prompt") or hasattr(item[0], "gold")
            ):
                queries = item
            elif data is None:
                data = item
        elif isinstance(item, str):
            if set_name is None:
                set_name = item
        elif isinstance(item, (int, np.integer)):
            if extra_expected is None:
                extra_expected = int(item)
    if expected_slot is None:
        expected_slot = extra_expected

    if adapter is None or stack is None or model is None:
        raise ValueError(
            "_evaluate_unpinned_per_query requires adapter, stack and model"
        )
    if stage_eval_cache is not None and not isinstance(adapter, StageCECacheAdapter):
        adapter = StageCECacheAdapter(adapter, stage_eval_cache, stack, model)
    if device_arg is not None:
        device = (
            device_arg
            if isinstance(device_arg, torch.device)
            else torch.device(device_arg)
        )
    else:
        inferred = getattr(adapter, "device", None)
        if inferred is not None:
            device = (
                inferred
                if isinstance(inferred, torch.device)
                else torch.device(inferred)
            )
        else:
            buf = getattr(getattr(stack, "router", None), "proto_centroids", None)
            device = buf.device if buf is not None else torch.device("cpu")

    prev_idx = getattr(stack.router, "_proto_idx", None)
    prev_pinned = bool(getattr(stack.router, "_proto_idx_pinned", False))
    was_training = bool(getattr(model, "training", False))
    model.eval()
    records: list[dict[str, Any]] = []
    slots: list[int] = []
    expected_per_unit: list[int | None] = []
    skip_reason: str | None = None
    try:
        is_synth = queries is not None and data is None
        if is_synth:
            query_list = list(queries)
            card_map = cards if isinstance(cards, Mapping) else {}
            for query in query_list:
                def _q(field: str, default: Any = None) -> Any:
                    if isinstance(query, Mapping):
                        return query.get(field, default)
                    return getattr(query, field, default)

                prompt_raw = _q("prompt", "")
                gold_raw = _q("gold", "")
                prompt_bytes = (
                    bytes(prompt_raw)
                    if isinstance(prompt_raw, (bytes, bytearray, memoryview))
                    else str(prompt_raw).encode("utf-8")
                )
                gold_bytes = (
                    bytes(gold_raw)
                    if isinstance(gold_raw, (bytes, bytearray, memoryview))
                    else str(gold_raw).encode("utf-8")
                )
                fid = _q("fid", "")
                domain = str(_q("domain", "") or "")
                if not domain and fid in card_map:
                    domain = str(getattr(card_map[fid], "domain", "") or "")
                context = prompt_bytes + b" "
                slot = _unpinned_route_prefix(
                    stack, model, context, device=device, layer=layer, prefix_len=synth_prefix_len
                )
                stack.router._proto_idx = torch.tensor(
                    [[int(slot)]], dtype=torch.long, device=device
                )
                if hasattr(stack.router, "clear_proto_pin"):
                    stack.router.clear_proto_pin()
                if hasattr(adapter, "score_span_ce"):
                    try:
                        nll = float(
                            adapter.score_span_ce(
                                context,
                                gold_bytes,
                                query=prompt_raw
                                if isinstance(prompt_raw, str)
                                else prompt_bytes.decode("utf-8", "replace"),
                            )
                        )
                    except TypeError:
                        nll = float(adapter.score_span_ce(context, gold_bytes))
                else:
                    combined = context + gold_bytes
                    lp = ce_ruler._logprobs(adapter, combined)
                    start = len(context)
                    targets = np.frombuffer(gold_bytes, dtype=np.uint8)
                    vals = lp[
                        np.arange(start, len(combined)),
                        targets,
                    ]
                    if (~np.isfinite(vals)).any():
                        raise ValueError(
                            "non-finite synth log-probability while scoring"
                        )
                    nll = float(-vals.mean()) if vals.size else float("nan")
                if not math.isfinite(nll):
                    raise ValueError("non-finite synthetic-query CE")
                exp = _resolve_unpinned_expected_slot(
                    expected_slot, expected_slots, domain, set_name
                )
                slots.append(int(slot))
                expected_per_unit.append(exp)
                records.append(
                    {
                        "qid": _q("qid", ""),
                        "fid": fid,
                        "kind": str(_q("kind", "") or ""),
                        "domain": domain,
                        "slot": int(slot),
                        "expected_slot": exp,
                        "n_bytes": int(len(gold_bytes)),
                        "nats_per_byte": float(nll),
                        "bpb": float(cl_eval.bpb_from_nats(nll)),
                    }
                )
            values = [float(r["nats_per_byte"]) for r in records]
            if values:
                nats, se = cl_eval._mean_se(values)
            else:
                nats, se = float("nan"), float("nan")
            bpb = float(cl_eval.bpb_from_nats(nats)) if math.isfinite(nats) else float("nan")
            se_bpb = float(cl_eval.bpb_from_nats(se)) if math.isfinite(se) else float("nan")
            n_bytes = int(sum(int(r["n_bytes"]) for r in records))
            status = "MEASURED" if records else "SKIPPED"
        else:
            if data is None:
                raise ValueError(
                    "_evaluate_unpinned_per_query needs eval data or synth queries"
                )
            if isinstance(data, Mapping):
                raw_domains: list[tuple[str, Any]] = [
                    (str(k), v) for k, v in data.items()
                ]
            elif isinstance(data, (bytes, bytearray, memoryview, np.ndarray)):
                raw_domains = [
                    (str(domain_hint or set_name or "eval"), bytes(data))
                ]
            elif isinstance(data, Sequence) and not isinstance(data, str):
                if data and hasattr(data[0], "domain") and hasattr(data[0], "data"):
                    grouped: dict[str, list[Any]] = {}
                    for item in data:
                        grouped.setdefault(str(item.domain), []).append(item)
                    raw_domains = list(grouped.items())
                else:
                    raw_domains = [
                        (str(domain_hint or set_name or "eval"), list(data))
                    ]
            else:
                raise TypeError(f"unsupported unpinned eval data: {type(data).__name__}")

            per_domain_ces: dict[str, list[float]] = {}
            per_domain_records: dict[str, list[dict[str, Any]]] = {}
            n_bytes_total = 0
            if ruler_version == ce_ruler.PHASE5_RULER_VERSION:
                # Use the primary ruler's exact spans and guard the whole set
                # before routing any window, including across probe files.
                guarded = []
                prepared = []
                for domain, value in raw_domains:
                    if isinstance(value, (bytes, bytearray, memoryview, np.ndarray)):
                        bounded = cl_eval.bounded_blob(bytes(value), max_eval_bytes)
                        windows = ce_ruler._expand_slices(
                            {domain: bounded}, n_slices, slice_bytes, slice_mode=slice_mode
                        )
                    else:
                        windows = [
                            item if isinstance(item, ce_ruler.CESlice)
                            else ce_ruler.CESlice(domain, bytes(getattr(item, "data", item)))
                            for item in value
                        ]
                    guarded.extend(windows)
                    prepared.append((domain, windows))
                ce_ruler._validate_slices(guarded, ruler_version=ruler_version, n_slices=n_slices)
                ce_ruler._overlap_guard(guarded, train_data, slice_mode=slice_mode)
                raw_domains = prepared

            for domain, value in raw_domains:
                if isinstance(value, (bytes, bytearray, memoryview, np.ndarray)):
                    bounded = cl_eval.bounded_blob(bytes(value), max_eval_bytes)
                    slice_list = ce_ruler._split_slices(
                        bounded, n_slices, slice_bytes, slice_mode=slice_mode
                    )
                elif isinstance(value, Sequence) and not isinstance(value, str):
                    slice_list = []
                    for item in value:
                        if hasattr(item, "data"):
                            slice_list.append(bytes(item.data))
                        else:
                            slice_list.append(bytes(item))
                else:
                    raise TypeError(
                        f"unsupported unpinned data for domain {domain!r}: "
                        f"{type(value).__name__}"
                    )
                if ruler_version == ce_ruler.PHASE5_RULER_VERSION:
                    if len(slice_list) != n_slices:
                        raise ValueError(
                            f"CE ruler v3 domain {domain!r} has {len(slice_list)} "
                            f"explicit slices; requires exactly {n_slices}"
                        )
                    for slice_index, slice_data in enumerate(slice_list):
                        if len(slice_data) < slice_bytes + 1:
                            raise ValueError(
                                f"CE ruler v3 domain {domain!r} slice {slice_index} "
                                f"has {len(slice_data)} bytes; needs at least "
                                f"{slice_bytes + 1} for {slice_bytes} scored bytes"
                            )
                exp_domain = _resolve_unpinned_expected_slot(
                    expected_slot, expected_slots, domain, set_name
                )
                for slice_data in slice_list:
                    route_prefix = slice_prefix_bytes(slice_data, prefix_len)
                    slot = _unpinned_route_prefix(
                        stack, model, route_prefix, device=device, layer=layer
                    )
                    stack.router._proto_idx = torch.tensor(
                        [[int(slot)]], dtype=torch.long, device=device
                    )
                    if hasattr(stack.router, "clear_proto_pin"):
                        stack.router.clear_proto_pin()
                    nll = (
                        stage_eval_cache.get_slice_ce(
                            stack, model, adapter, slice_data
                        )
                        if stage_eval_cache is not None
                        else None
                    )
                    if nll is None:
                        nll = float(ce_ruler._slice_ce(adapter, domain, slice_data))
                        if not math.isfinite(nll):
                            raise ValueError("non-finite unpinned slice CE")
                        if stage_eval_cache is not None:
                            stage_eval_cache.store_slice_ce(
                                stack, model, adapter, slice_data, nll
                            )
                    if not math.isfinite(nll):
                        raise ValueError("non-finite unpinned slice CE")
                    n_scored = max(0, len(slice_data) - 1)
                    per_domain_ces.setdefault(domain, []).append(nll)
                    per_domain_records.setdefault(domain, []).append(
                        {
                            "domain": domain,
                            "slot": int(slot),
                            "expected_slot": exp_domain,
                            "n_bytes": int(n_scored),
                            "nats_per_byte": float(nll),
                            "bpb": float(cl_eval.bpb_from_nats(nll)),
                        }
                    )
                    slots.append(int(slot))
                    expected_per_unit.append(exp_domain)
                    n_bytes_total += n_scored
            domain_means: list[float] = []
            domain_ses: list[float] = []
            for domain, ces in per_domain_ces.items():
                mean_d, se_d = cl_eval._mean_se(ces)
                domain_means.append(float(mean_d))
                domain_ses.append(float(se_d))
                records.extend(per_domain_records.get(domain, []))
            if domain_means:
                nats = float(np.mean(domain_means))
                # Every slice is scored exactly once; the SE propagates each
                # domain's slice-mean SE and divides by the domain count.
                se = float(
                    math.sqrt(sum(v * v for v in domain_ses))
                    / max(1, len(domain_means))
                )
            else:
                nats, se = float("nan"), float("nan")
            bpb = float(cl_eval.bpb_from_nats(nats)) if math.isfinite(nats) else float("nan")
            se_bpb = float(cl_eval.bpb_from_nats(se)) if math.isfinite(se) else float("nan")
            n_bytes = int(n_bytes_total)
            required_per_domain = (
                n_slices
                if ruler_version == ce_ruler.PHASE5_RULER_VERSION
                else 2
            )
            if len(per_domain_ces) > 0 and all(
                len(ces) >= required_per_domain for ces in per_domain_ces.values()
            ):
                status = "MEASURED"
            else:
                status = "SKIPPED"
                skip_reason = "insufficient_slices" if records else "insufficient_bytes"

        if isinstance(expected_slots, (list, tuple, np.ndarray)) and not isinstance(
            expected_slots, (str, bytes, bytearray)
        ):
            seq_expected = list(expected_slots)
            if len(seq_expected) == len(records):
                for idx, value in enumerate(seq_expected):
                    if value is not None:
                        try:
                            expected_per_unit[idx] = int(value)
                            records[idx]["expected_slot"] = int(value)
                        except (TypeError, ValueError):
                            pass
            elif len(seq_expected) == 1 and seq_expected[0] is not None:
                try:
                    value = int(seq_expected[0])
                    expected_per_unit = [value] * len(records)
                    for record in records:
                        record["expected_slot"] = value
                except (TypeError, ValueError):
                    pass
    finally:
        stack.router._proto_idx = prev_idx
        if hasattr(stack.router, "_proto_idx_pinned"):
            stack.router._proto_idx_pinned = prev_pinned
        if was_training:
            model.train()
        else:
            model.eval()

    routing = _unpinned_routing_fields(slots, expected_per_unit, int(n_experts))
    out = {
        "status": status,
        "mode": "unpinned_per_query",
        "ce_ruler_version": int(ruler_version),
        "n_slices_per_domain": int(n_slices),
        "bpb": float(bpb),
        "se_bpb": float(se_bpb),
        "nats_per_byte": float(nats),
        "se": float(se),
        "n_units": int(len(records)),
        "n_bytes": int(n_bytes),
        **routing,
        "per_query": records,
    }
    if skip_reason is not None:
        out["reason"] = skip_reason
    return out


def _majority_slot_for_blob(
    stack,
    model,
    data: bytes,
    *,
    device,
    layer: int | None = None,
    seq_len: int | None = None,
    max_windows: int = 8,
    route_prefix_len: int | None = None,
) -> int | None:
    """Read-only whole-blob proto majority slot (restores index/training)."""
    if not data or not getattr(stack.router, "is_proto", False):
        return None
    filled = getattr(stack.router, "proto_filled", None)
    if filled is not None:
        active = getattr(stack.router, "active_mask", None)
        filled_active = (filled & active) if active is not None else filled
        if not bool(filled_active.any().item()):
            return None
    torch = pretrain.torch
    seq = int(seq_len if seq_len is not None else 1024)
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if raw.size >= seq:
        n = min(int(max_windows), max(1, raw.size // seq))
        chunk = raw[: n * seq].reshape(n, seq)
    else:
        chunk = raw[None, :]
    ids = torch.from_numpy(chunk.astype(np.int64, copy=False)).to(device)
    ids = slice_prefix_ids(ids, route_prefix_len)
    prev_idx = getattr(stack.router, "_proto_idx", None)
    prev_pinned = bool(getattr(stack.router, "_proto_idx_pinned", False))
    was_training = bool(getattr(model, "training", False))
    try:
        with torch.no_grad():
            if layer is None:
                keys = stack.extract_keys(model, ids)
            else:
                keys = stack.extract_keys(model, ids, layer=int(layer))
            idx = stack.proto_assign(keys, update=False).reshape(-1).tolist()
        counts = [0] * max(1, _router_n_experts(stack))
        for value in idx:
            counts[int(value)] += 1
        return int(np.argmax(counts))
    finally:
        stack.router._proto_idx = prev_idx
        if hasattr(stack.router, "_proto_idx_pinned"):
            stack.router._proto_idx_pinned = prev_pinned
        if was_training:
            model.train()
        else:
            model.eval()


def _record_unpinned_eval_point(
    adapter,
    stack,
    model,
    corpus,
    p4b_cfg,
    device,
    *,
    stage_label: str,
    expected_task_slots: Mapping[str, int | None],
    expected_fw_slot: int | None,
    layer: int,
    seq_len: int,
    route_prefix_len: int | None = None,
    n_experts: int,
    n_slices: int = cl_eval.DEFAULT_N_SLICES,
    ruler_version: int = 2,
    all_train_bytes: bytes | None = None,
    stage_eval_cache=None,
) -> dict[str, Any]:
    """Evaluate all eval sets with per-slice/query unpinned routing."""
    expected_task_slots = dict(expected_task_slots or {})
    max_eval_bytes = int(p4b_cfg.max_eval_bytes)
    out: dict[str, Any] = {}

    def _call(set_name: str, **kwargs) -> dict[str, Any]:
        try:
            return _evaluate_unpinned_per_query(
                adapter,
                stack,
                model,
                set_name=set_name,
                device=device,
                layer=layer,
                prefix_len=resolve_route_prefix_len(route_prefix_len, seq_len),
                route_prefix_len=route_prefix_len,
                n_experts=n_experts,
                max_eval_bytes=max_eval_bytes,
                n_slices=n_slices,
                ruler_version=ruler_version,
                train_data=all_train_bytes,
                stage_eval_cache=stage_eval_cache,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            return _unpinned_empty_result(
                "FAILED",
                n_experts=n_experts,
                reason=f"{type(exc).__name__}: {exc}",
            )

    for task in getattr(corpus, "tasks", TASK_ORDER):
        out[f"{task}_eval"] = _call(
            f"{task}_eval",
            data={task: corpus.task_eval_bytes(task)},
            expected_slot=expected_task_slots.get(task),
        )

    fw_expected = expected_fw_slot
    if fw_expected is None:
        fw_expected = _majority_slot_for_blob(
            stack,
            model,
            corpus.fw_retain_bytes,
            device=device,
            layer=layer,
            seq_len=seq_len,
            route_prefix_len=route_prefix_len,
        )
    out["fw_retain_eval"] = _call(
        "fw_retain_eval",
        data={"fw_retain_eval": corpus.fw_retain_bytes},
        expected_slot=fw_expected,
    )

    for set_name, path in (
        ("probes_eval", p4b_cfg.eval_dir_path),
        ("probes_eval_shift", p4b_cfg.eval_shift_dir_path),
    ):
        path = Path(path)
        if not path.exists():
            out[set_name] = _unpinned_empty_result(
                "SKIPPED",
                n_experts=n_experts,
                reason=f"probe path does not exist: {path}",
            )
            continue
        blobs = phase4a._load_probe_blobs(path, max_eval_bytes)
        out[set_name] = _call(set_name, data=blobs, expected_slot=None)

    out["synth_fact_eval"] = _call(
        "synth_fact_eval",
        cards=corpus.synth_eval_cards,
        queries=corpus.synth_eval_queries,
        expected_slot=None,
    )
    return out


def _expected_fw_slot_for_point(
    primary_point: Mapping[str, Any] | None,
    stage_report: Mapping[str, Any] | None,
) -> int | None:
    """Resolve the expected fw_retain slot without mutating router state.

    Prefer the primary file-majority slot recorded by ``evaluate_stage_moe``
    (``fw_retain_eval.routed_expert``), then the stage's dominant
    ``fw_replay`` training slot; ``_record_unpinned_eval_point`` falls back to
    a read-only whole-blob proto majority when both are unavailable.
    """
    if isinstance(primary_point, Mapping):
        fw = primary_point.get("fw_retain_eval")
        if isinstance(fw, Mapping):
            routed = fw.get("routed_expert")
            if routed is not None:
                try:
                    return int(routed)
                except (TypeError, ValueError):
                    pass
    if isinstance(stage_report, Mapping):
        router = stage_report.get("router")
        if isinstance(router, Mapping):
            source_routing = router.get("source_routing")
            if isinstance(source_routing, Mapping):
                counts = source_routing.get("fw_replay")
                if counts:
                    try:
                        fw_counts = [int(v) for v in counts]
                    except (TypeError, ValueError):
                        fw_counts = []
                    if fw_counts and max(fw_counts) > 0:
                        return int(np.argmax(fw_counts))
    return None


def _unpinned_bpb(eval_points: Mapping[str, Any], stage: str, set_name: str):
    point = eval_points.get(stage)
    if not isinstance(point, Mapping):
        return None
    unpinned = point.get("unpinned_per_query")
    if not isinstance(unpinned, Mapping):
        return None
    entry = unpinned.get(set_name)
    if not isinstance(entry, Mapping):
        return None
    if entry.get("status", "MEASURED") != "MEASURED":
        return None
    value = entry.get("bpb")
    if value is None:
        value = entry.get("nats_per_byte")
        if value is None:
            return None
        try:
            value = cl_eval.bpb_from_nats(float(value))
        except (TypeError, ValueError):
            return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _routing_summary_for_point(
    eval_points: Mapping[str, Any], label: str, tasks=TASK_ORDER
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    point = eval_points.get(label)
    unpinned = (
        point.get("unpinned_per_query")
        if isinstance(point, Mapping)
        else None
    )
    for set_name in (
        *(f"{task}_eval" for task in tasks),
        "fw_retain_eval",
        "probes_eval",
        "probes_eval_shift",
        "synth_fact_eval",
    ):
        entry = (
            unpinned.get(set_name)
            if isinstance(unpinned, Mapping)
            else None
        )
        if isinstance(entry, Mapping):
            out[set_name] = {
                "routing_accuracy": entry.get("routing_accuracy"),
                "dominant_slot": entry.get("dominant_slot"),
                "purity": entry.get("purity"),
                "slot_confusion": _jsonable(entry.get("slot_confusion")),
            }
        else:
            out[set_name] = {
                "routing_accuracy": None,
                "dominant_slot": None,
                "purity": None,
                "slot_confusion": None,
            }
    return out


def _add_unpinned_derived(
    derived: dict[str, Any],
    eval_points: Mapping[str, Any],
    *,
    task_order: tuple[str, ...] = TASK_ORDER,
) -> dict[str, Any]:
    """Attach majority-vs-unpinned BWT/pinning deltas and final routing summary."""
    order = tuple(task_order)
    final_label = f"after_{order[-1]}"
    per_task_bwt_unpinned: dict[str, float | None] = {}
    for task in order:
        after_task = _unpinned_bpb(eval_points, f"after_{task}", f"{task}_eval")
        after_final = _unpinned_bpb(eval_points, final_label, f"{task}_eval")
        per_task_bwt_unpinned[task] = (
            None
            if after_task is None or after_final is None
            else float(after_final - after_task)
        )
    vals = [v for v in per_task_bwt_unpinned.values() if v is not None]
    bwt_unpinned = float(np.mean(vals)) if vals else None
    bwt_majority = derived.get("BWT")
    delta_pinning = (
        None
        if bwt_unpinned is None or bwt_majority is None
        else float(bwt_unpinned - float(bwt_majority))
    )
    majority_retain = derived.get("RETAIN") or {}
    per_task_delta_pinning: dict[str, float | None] = {}
    for task in order:
        u = per_task_bwt_unpinned.get(task)
        m = majority_retain.get(task) if isinstance(majority_retain, Mapping) else None
        per_task_delta_pinning[task] = (
            None if u is None or m is None else float(u - float(m))
        )
    routing_after_t3 = _routing_summary_for_point(eval_points, "after_T3", order)
    unpinned_block: dict[str, Any] = {
        "BWT_majority": bwt_majority,
        "BWT_unpinned": bwt_unpinned,
        "delta_pinning": delta_pinning,
        "per_task_BWT_unpinned": per_task_bwt_unpinned,
        "per_task_delta_pinning": per_task_delta_pinning,
        "routing_summary_after_T3": routing_after_t3,
    }
    if order != TASK_ORDER:
        unpinned_block["final_stage_label"] = final_label
        unpinned_block["routing_summary_final"] = _routing_summary_for_point(
            eval_points, final_label, order
        )
    derived["unpinned_per_query"] = unpinned_block
    return derived


def _replay_protected_slots(
    source_routing: Mapping[str, Sequence[int]],
    *,
    replay_sources: Sequence[str] = ("fw_replay", "synth"),
    replay_dominance_share: float = 0.25,
) -> set[int]:
    """Identify slots carrying dominant replay/synth traffic (defense-in-depth)."""
    protected: set[int] = set()
    share_floor = float(replay_dominance_share)
    for src in replay_sources:
        counts = [int(v) for v in (source_routing.get(src) or ())]
        total = sum(counts)
        if total <= 0:
            continue
        argmax = int(np.argmax(counts))
        protected.add(argmax)
        for idx, count in enumerate(counts):
            if count > 0 and (count / float(total)) >= share_floor:
                protected.add(idx)
    return protected


def _resolve_stage_dominant_task_slot(
    source_routing: Mapping[str, Sequence[int]],
    *,
    excluded_slots: Sequence[int] = (),
    exclude_replay_slots: bool = False,
    replay_sources: Sequence[str] = ("fw_replay", "synth"),
    replay_dominance_share: float = 0.25,
) -> int | None:
    """Return the slot that received the most ``task`` docs in a stage.

    When ``exclude_replay_slots`` is True (or ``excluded_slots`` is supplied),
    protected replay/generalist slots cannot be selected for task freezing.
    """
    task_counts = [int(v) for v in (source_routing.get("task") or ())]
    if not task_counts or max(task_counts) <= 0:
        return None
    blocked = {int(s) for s in excluded_slots}
    if exclude_replay_slots:
        blocked |= _replay_protected_slots(
            source_routing,
            replay_sources=replay_sources,
            replay_dominance_share=replay_dominance_share,
        )
    candidates = [
        (task_counts[i], -i, i)
        for i in range(len(task_counts))
        if i not in blocked and task_counts[i] > 0
    ]
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return int(candidates[0][2])


def _snapshot_frozen_slots(stack, frozen_slots: set[int]) -> dict[int, dict[str, Any]]:
    """Snapshot CPU copies of all tensors for every slot in ``frozen_slots``."""
    return {
        int(slot): {
            name: tensor.detach().cpu().clone()
            for name, tensor in stack.export_expert_state(int(slot)).items()
        }
        for slot in sorted(frozen_slots)
    }


def _verify_frozen_slots_unchanged(
    stack, snapshots: Mapping[int, Mapping[str, Any]]
) -> dict[str, Any]:
    """Compare current frozen-slot tensors against stage-end snapshots."""
    torch = pretrain.torch
    per_slot: dict[str, dict[str, Any]] = {}
    max_diff = 0.0
    all_equal = True
    for slot in sorted(snapshots):
        snap = snapshots[slot]
        cur = stack.export_expert_state(int(slot))
        slot_max = 0.0
        slot_equal = True
        for name, ref in snap.items():
            cur_cpu = cur[name].detach().cpu()
            if not bool(torch.equal(cur_cpu, ref)):
                slot_equal = False
                diff = float((cur_cpu.float() - ref.float()).abs().max().item())
                if diff > slot_max:
                    slot_max = diff
        if slot_max > max_diff:
            max_diff = slot_max
        if not slot_equal:
            all_equal = False
        per_slot[str(slot)] = {
            "bit_equal": slot_equal,
            "max_abs_diff": float(slot_max),
        }
    return {
        "checked_slots": [int(s) for s in sorted(snapshots)],
        "all_bit_equal": all_equal,
        "max_abs_diff": float(max_diff),
        "per_slot": per_slot,
    }


def _apply_freeze_step_guard(
    stack,
    optimizer,
    all_params: Sequence[Any],
    *,
    selected_union: set[int],
    frozen_slots: set[int],
    grad_clip: float,
    scaler=None,
) -> tuple[bool, int]:
    """Execute one optimizer step with bit-exact protection for ``frozen_slots``.

    Returns ``(stepped, zeroed_grad_rows)``.  When every routed expert in the
    step is frozen (all-locked batch), skips ``unscale_`` / ``clip`` / ``step``
    cleanly so no NaN, div-by-zero, weight decay, momentum update, or
    ``GradScaler`` state transition occurs.
    """
    torch = pretrain.torch
    active_unlocked = set(int(v) for v in selected_union) - set(int(v) for v in frozen_slots)
    if frozen_slots and not active_unlocked:
        optimizer.zero_grad(set_to_none=True)
        return False, 0

    if scaler is not None:
        scaler.unscale_(optimizer)
    if not phase4a._grads_finite(all_params):
        return False, -1  # sentinel: caller handles non-finite overflow

    zeroed = stack.zero_locked_grads(frozen_slots) if frozen_slots else 0
    stack.protect_unselected(
        optimizer, selected=selected_union, locked=frozen_slots or None
    )
    try:
        torch.nn.utils.clip_grad_norm_(all_params, float(grad_clip))
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
    finally:
        stack.restore_unselected(optimizer)
    return True, zeroed


# ---------------------------------------------------------------------------
# Mode 1 & 2: upcycle (Core-v2) / cpt (Core-v1-CPT null control)
# ---------------------------------------------------------------------------
def run_upcycle_or_cpt(args) -> dict[str, Any]:
    if getattr(args, "order_free_joint", False):
        raise ValueError(
            "--order-free-joint requires --mode cl_eval --cl-arm JOINT"
        )
    torch = pretrain.torch
    if str(getattr(args, "proto_mean_source", "phase35")) == "cl_train":
        raise ValueError("--proto-mean-source cl_train requires --mode cl_eval --centered-l6-proto")
    if bool(getattr(args, "centered_l6_proto", False)):
        raise ValueError("--centered-l6-proto requires --mode cl_eval --cl-arm B2_PROTO")
    if bool(getattr(args, "freeze_locked_slots", False)):
        raise ValueError("--freeze-locked-slots requires --mode cl_eval with a proto router arm")
    if getattr(args, "n_experts", None) is not None:
        raise ValueError("--n-experts requires --mode cl_eval --cl-arm B2_PROTO")
    if getattr(args, "expert_ranks", None) is not None:
        raise ValueError("--expert-ranks requires --mode cl_eval")
    if bool(getattr(args, "allow_diag_over_cap", False)):
        raise ValueError("--allow-diag-over-cap requires --mode cl_eval")
    if bool(getattr(args, "reserve_replay_slot", False)) or getattr(args, "replay_slot", None) is not None:
        raise ValueError("--reserve-replay-slot/--replay-slot require --mode cl_eval")
    if bool(getattr(args, "exclude_replay_slots_from_freeze", False)):
        raise ValueError("--exclude-replay-slots-from-freeze requires --mode cl_eval")
    t_start = time.perf_counter()
    device = _resolve_device(args.device)
    is_upcycle = args.mode == "upcycle"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    planned_steps = int(args.max_steps) if args.max_steps is not None else int(args.steps)
    substrate = cl_train.TINY_SUBSTRATE if args.tiny_model else cl_train.BASE_SUBSTRATE
    seq_len = int(substrate["seq_len"])

    stream = UpcycleStream(
        Path(args.data_dir),
        seq_len=seq_len,
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        steps=planned_steps,
        seed=int(args.seed),
        files=args.upcycle_files or DEFAULT_UPCYCLE_FILES,
    )
    prereg = _prereg_dict(args, mode=args.mode, data_identity=stream.identity())
    prereg_hash = hash_payload(prereg)
    if args.print_prereg_hash or args.dry_run:
        return {
            "mode": args.mode,
            "prereg_hash": prereg_hash,
            "prereg": prereg,
            "data_identity": stream.identity(),
            "param_accounting": (
                compute_param_accounting(
                    d_model=int(substrate["d_model"]),
                    d_ff=int(substrate["d_ff"]),
                    n_layers=int(substrate["n_layers"]),
                    split_layer=int(args.split_layer),
                    rank=int(args.rank),
                    k_pre=int(args.k_pre),
                    use_shared_expert=True,
                    core_params=CORE_V1_PARAMS if not args.tiny_model else 0,
                )
                if is_upcycle
                else None
            ),
        }

    model, substrate, base_info = _build_base_model(args, device, verify_sha=True)
    stack = None
    param_acct = None
    if is_upcycle:
        cfg = moe_experts.ExpertConfig(
            n_experts=int(args.k_pre),
            max_experts=int(args.k_pre),
            rank=int(args.rank),
            alpha=float(args.alpha),
            top_k=1,
            routing="cosine",
            warmup_steps=0,
            aux_alpha=0.0 if args.aux_loss_free else float(args.aux_alpha),
            capacity_factor=None,
            seed=int(args.seed),
            split_layer=int(args.split_layer),
            use_shared_expert=True,
            shared_rank=int(args.rank),
            shared_alpha=float(args.alpha),
            adapter_dropout=float(args.adapter_dropout),
            cosine_scale=float(args.cosine_scale),
            aux_loss_free_balance=bool(args.aux_loss_free),
            bias_update_rate=float(args.bias_update_rate),
            balance_bias_clip=float(args.balance_bias_clip),
        )
        stack = moe_experts.attach_adapter_moe(model, cfg)
        # Re-enable slow LR on the base trunk (attach_adapter_moe freezes base).
        for name, param in model.named_parameters():
            if not name.startswith("moe."):
                param.requires_grad_(True)
        model.to(device)
        optimizer, opt_report = build_upcycle_optimizer(
            model,
            stack,
            base_lr=float(args.base_lr),
            adapter_lr=float(args.adapter_lr),
            weight_decay=float(args.weight_decay),
        )
        core_count = int(
            sum(p.numel() for n, p in model.named_parameters() if not n.startswith("moe."))
        )
        param_acct = compute_param_accounting(
            d_model=int(substrate["d_model"]),
            d_ff=int(substrate["d_ff"]),
            n_layers=int(substrate["n_layers"]),
            split_layer=int(args.split_layer),
            rank=int(args.rank),
            k_pre=int(args.k_pre),
            use_shared_expert=True,
            core_params=core_count,
        )
    else:
        for param in model.parameters():
            param.requires_grad_(True)
        optimizer, opt_report = build_cpt_optimizer(
            model, lr=float(args.base_lr), weight_decay=float(args.weight_decay)
        )

    use_amp = bool(args.precision == "fp16-amp" and device.type == "cuda")
    scaler = phase4a.torch_amp_grad_scaler() if use_amp else None
    if scaler is not None:
        _assert_fp32_params(optimizer)
    scale_start = float(scaler.get_scale()) if scaler is not None else None
    all_params = [p for g in optimizer.param_groups for p in g["params"]]

    forward_model = torch.compile(model, mode="default") if args.compile else model
    cuda_active = bool(device.type == "cuda" and torch.cuda.is_available())
    if cuda_active:
        torch.cuda.reset_peak_memory_stats()

    rng_drop = np.random.default_rng(int(args.seed) + 424242)
    model.train()
    losses: list[float] = []
    aux_losses: list[float] = []
    source_counts = {name: 0 for name in stream.names}
    routing_counts = [0] * int(args.k_pre) if is_upcycle else []
    source_routing = (
        {name: [0] * int(args.k_pre) for name in stream.names} if is_upcycle else {}
    )
    dropout_microbatches = 0
    total_microbatches = 0
    skipped_steps = 0
    overflow_skips = 0
    tokens_trained = 0
    t_train = time.perf_counter()

    for step in range(planned_steps):
        inputs, targets, choices = stream.batch_for_step(step)
        if stack is not None:
            stack.set_step(step)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_aux = 0.0
        step_counts = [0] * int(args.k_pre) if is_upcycle else []
        selected_union: set[int] = set()
        finite = True
        unscaled = False

        try:
            for micro in range(int(args.grad_accum)):
                lo = micro * int(args.batch_size)
                hi = lo + int(args.batch_size)
                dropped = False
                if stack is not None:
                    if float(args.adapter_dropout) > 0.0 and rng_drop.random() < float(args.adapter_dropout):
                        stack.set_routed_keep(0.0)
                        dropped = True
                        dropout_microbatches += 1
                    else:
                        stack.set_routed_keep(1.0)
                total_microbatches += 1

                loss = _forward_loss(
                    forward_model, inputs[lo:hi], targets[lo:hi], device, use_amp
                )
                aux = stack.pop_aux_loss() if stack is not None else None
                if not bool(torch.isfinite(loss).item()):
                    finite = False
                    break
                total_loss = loss if aux is None else (loss + aux.to(loss.dtype))
                if scaler is not None:
                    scaler.scale(total_loss).backward()
                else:
                    total_loss.backward()
                step_loss += float(loss.detach().cpu().item())
                if aux is not None:
                    step_aux += float(aux.detach().cpu().item())

                for c in choices[lo:hi]:
                    source_counts[stream.names[int(c)]] += 1
                if stack is not None:
                    routing = stack.last_router_output()
                    if routing is not None:
                        top = routing.top_idx[:, 0].detach().cpu().tolist()
                        for idx_in_micro, e in enumerate(top):
                            ei = int(e)
                            if 0 <= ei < int(args.k_pre):
                                step_counts[ei] += 1
                                routing_counts[ei] += 1
                                src_name = stream.names[int(choices[lo + idx_in_micro])]
                                source_routing[src_name][ei] += 1
                            if not dropped:
                                selected_union.add(ei)
        finally:
            if stack is not None:
                stack.set_routed_keep(1.0)

        if finite and scaler is not None:
            scaler.unscale_(optimizer)
            unscaled = True
        if finite and not phase4a._grads_finite(all_params):
            finite = False
        if not finite:
            skipped_steps += 1
            if scaler is not None:
                overflow_skips += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and unscaled:
                scaler.update()
            continue

        if stack is not None:
            stack.protect_unselected(optimizer, selected=selected_union)
        try:
            torch.nn.utils.clip_grad_norm_(all_params, float(args.grad_clip))
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        finally:
            if stack is not None:
                stack.restore_unselected(optimizer)
        if stack is not None:
            stack.router.update_balance_bias(step_counts)

        losses.append(step_loss / float(args.grad_accum))
        aux_losses.append(step_aux / float(args.grad_accum))
        tokens_trained += int(args.batch_size) * int(args.grad_accum) * seq_len

        if (step + 1) % max(1, int(args.log_every)) == 0 or step == 0 or step == planned_steps - 1:
            elapsed = max(1e-6, time.perf_counter() - t_train)
            msg = (
                f"[{args.mode}] step {step+1}/{planned_steps} "
                f"loss={losses[-1]:.4f} bpb={losses[-1]/LN2:.4f} "
                f"tok/s={tokens_trained/elapsed:.1f}"
            )
            if stack is not None:
                msg += f" route={routing_counts}"
            print(msg, flush=True)

    train_elapsed = time.perf_counter() - t_train
    peak_vram = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        if cuda_active else 0.0
    )
    dynamo = phase4b._dynamo_counter_snapshot()

    saved_core = None
    saved_pkg = None
    fold_info = None
    core_hash = None
    proto_topic_cos: dict[str, Any] | None = None
    if is_upcycle and stack is not None:
        # Measure empirical cosine alignment between each pretrain topic's
        # L_split hidden states and the learned unit-norm prototypes w_0..w_{K-1}.
        try:
            proto_topic_cos = {}
            w_norm = stack.router.normalized_prototypes().detach()
            model.eval()
            for t_idx, t_name in enumerate(stream.names):
                arr = stream.blobs[t_idx]
                n_w = min(16, max(1, arr.size // seq_len))
                if arr.size < seq_len:
                    continue
                chunk = arr[: n_w * seq_len].reshape(n_w, seq_len)
                ids = torch.from_numpy(chunk.astype(np.int64)).to(device)
                keys = stack.extract_keys(
                    model, ids, layer=int(args.split_layer),
                    prefix_len=getattr(args, "route_prefix_len", None),
                )
                keys = torch.nn.functional.normalize(keys, dim=-1)
                sims = (keys @ w_norm.T).cpu().numpy()
                max_s = sims.max(axis=1)
                arg_s = sims.argmax(axis=1)
                proto_topic_cos[t_name] = {
                    "mean_cos_per_w": [float(v) for v in sims.mean(axis=0)],
                    "p10_max_cos": float(np.percentile(max_s, 10)),
                    "p50_max_cos": float(np.percentile(max_s, 50)),
                    "p90_max_cos": float(np.percentile(max_s, 90)),
                    "route_counts": [int((arg_s == k).sum()) for k in range(int(args.k_pre))],
                }
        except Exception as exc:  # noqa: BLE001
            proto_topic_cos = {"error": f"{type(exc).__name__}: {exc}"}
        model.train()

    routing_summary = {
        "assignment_counts": routing_counts,
        "assignment_fraction": [
            c / max(1, sum(routing_counts)) for c in routing_counts
        ] if routing_counts else [],
        "router_entropy": phase4b._assignment_entropy(routing_counts) if routing_counts else 0.0,
        "source_routing": source_routing,
        "adapter_dropout_fraction": (
            float(dropout_microbatches) / max(1, total_microbatches)
        ),
        "cosine_bias_final": (
            [float(v) for v in stack.router.cosine_bias.detach().cpu().tolist()]
            if (stack is not None and hasattr(stack.router, "cosine_bias"))
            else None
        ),
        "proto_topic_cosine": proto_topic_cos,
    }

    if not args.no_save:
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if is_upcycle:
            shared_state = stack.export_shared_state()
            fold_info = stack.fold_shared_into_base_(model)
            core_hash = fold_info["core_version_hash"]
            core_path = ckpt_dir / "core_v2.npz"
            saved_core = save_core_checkpoint(
                core_path,
                model,
                tag="core-v2-upcycle",
                step=planned_steps,
                stream_pos=tokens_trained,
                seed=int(args.seed),
                extra_state={
                    "core_version_hash": core_hash,
                    "split_layer": int(args.split_layer),
                    "base_checkpoint_sha256": base_info.get("base_sha256"),
                    "prereg_hash": prereg_hash,
                    "fold_info": fold_info,
                },
            )
            pkg_path = ckpt_dir / "core_v2_pretrain_package.npz"
            saved_pkg = save_core_v2_package(
                pkg_path,
                stack=stack,
                core_version_hash=core_hash,
                split_layer=int(args.split_layer),
                base_checkpoint_sha256=str(base_info.get("base_sha256")),
                core_checkpoint_sha256=saved_core["sha256"],
                fold_info=fold_info,
                param_accounting=param_acct or {},
                routing_summary=routing_summary,
                shared_state=shared_state,
            )
        else:
            core_hash = moe_experts.compute_core_version_hash(model)
            core_path = ckpt_dir / "core_v1_cpt.npz"
            saved_core = save_core_checkpoint(
                core_path,
                model,
                tag="core-v1-cpt-null",
                step=planned_steps,
                stream_pos=tokens_trained,
                seed=int(args.seed),
                extra_state={
                    "core_version_hash": core_hash,
                    "base_checkpoint_sha256": base_info.get("base_sha256"),
                    "prereg_hash": prereg_hash,
                },
            )

    artifact = {
        "schema": ARTIFACT_SCHEMA,
        "status": "COMPLETED",
        "mode": args.mode,
        "prereg_hash": prereg_hash,
        "prereg": prereg,
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_checkpoint": base_info,
        "core_version_hash": core_hash,
        "fold_info": fold_info,
        "param_accounting": param_acct,
        "optimizer": opt_report,
        "data": stream.identity(),
        "source_counts": source_counts,
        "training": {
            "steps_planned": planned_steps,
            "steps_completed": planned_steps - skipped_steps,
            "skipped_steps": skipped_steps,
            "tokens_trained": tokens_trained,
            "tok_per_s": float(tokens_trained) / max(1e-6, train_elapsed),
            "elapsed_s": float(train_elapsed),
            "peak_vram_mib": peak_vram,
            "loss_start": float(losses[0]) if losses else None,
            "loss_end": float(losses[-1]) if losses else None,
            "loss_mean_last10": float(np.mean(losses[-10:])) if losses else None,
            "bpb_end": float(losses[-1] / LN2) if losses else None,
            "aux_loss_mean": float(np.mean(aux_losses)) if aux_losses else 0.0,
            "scaler": {
                "enabled": scaler is not None,
                "overflow_skips": overflow_skips,
                "scale_start": scale_start,
                "scale_end": float(scaler.get_scale()) if scaler is not None else None,
            },
            "graph_breaks": int(dynamo["graph_breaks"]),
            "recompiles": int(dynamo["recompiles"]),
            "dynamo_counters": dynamo,
        },
        "routing": routing_summary,
        "checkpoints": {
            "core": saved_core,
            "pretrain_package": saved_pkg,
        },
        "platform": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "elapsed_seconds": float(time.perf_counter() - t_start),
    }

    out_path = Path(args.out) if args.out else (out_dir / f"{args.mode}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_jsonable(artifact), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return artifact


# ---------------------------------------------------------------------------
# Mode 3: cl_eval (Phase 4b head-to-head CL eval on Core-v2 or Core-v1-CPT)
# ---------------------------------------------------------------------------
def run_cl_eval(args) -> dict[str, Any]:
    torch = pretrain.torch
    t_start = time.perf_counter()
    cl_arm = str(args.cl_arm).upper()
    if cl_arm not in ("B0", "B2_COSINE_PROTO", "B2_PROTO", "JOINT"):
        raise ValueError(
            f"unsupported --cl-arm {cl_arm!r}; choose B0, B2_COSINE_PROTO, B2_PROTO, JOINT"
        )
    n_experts_arg = getattr(args, "n_experts", None)
    parsed_n_experts_arg: int | None = None
    if n_experts_arg is not None:
        parsed_n_experts_arg = _parse_positive_int_opt(n_experts_arg, "--n-experts")
        if cl_arm != "B2_PROTO":
            raise ValueError(
                f"--n-experts is only supported with --cl-arm B2_PROTO, got {cl_arm}"
            )
    is_joint = cl_arm == "JOINT"
    order_free_joint = bool(getattr(args, "order_free_joint", False))
    if order_free_joint and not is_joint:
        raise ValueError("--order-free-joint requires --cl-arm JOINT")
    centered_l6 = bool(getattr(args, "centered_l6_proto", False))
    proto_mean_source = str(getattr(args, "proto_mean_source", "phase35"))
    freeze_locked_slots = bool(getattr(args, "freeze_locked_slots", False))
    exclude_replay_slots_from_freeze = bool(
        getattr(args, "exclude_replay_slots_from_freeze", False)
    )
    reserve_replay_slot_flag = bool(getattr(args, "reserve_replay_slot", False))
    replay_slot_arg = getattr(args, "replay_slot", None)
    if proto_mean_source == "cl_train" and not centered_l6:
        raise ValueError("--proto-mean-source cl_train requires --centered-l6-proto")
    if centered_l6 and cl_arm != "B2_PROTO":
        raise ValueError("--centered-l6-proto requires --cl-arm B2_PROTO")
    if is_joint and freeze_locked_slots:
        raise ValueError("--freeze-locked-slots is not compatible with --cl-arm JOINT")
    if order_free_joint and freeze_locked_slots:
        raise ValueError("--freeze-locked-slots is not compatible with --order-free-joint")
    if freeze_locked_slots and cl_arm not in ("B2_PROTO", "B2_COSINE_PROTO"):
        raise ValueError("--freeze-locked-slots requires --cl-arm B2_PROTO or B2_COSINE_PROTO")
    if reserve_replay_slot_flag and cl_arm not in ("B2_PROTO", "B2_COSINE_PROTO"):
        raise ValueError("--reserve-replay-slot requires --cl-arm B2_PROTO or B2_COSINE_PROTO")
    if cl_arm == "B2_PROTO":
        b2_n_experts = 4 if parsed_n_experts_arg is None else parsed_n_experts_arg
        if reserve_replay_slot_flag:
            if b2_n_experts < 2:
                raise ValueError(
                    f"--reserve-replay-slot requires --n-experts >= 2 for B2_PROTO, "
                    f"got {b2_n_experts}"
                )
            check_replay_slot = 1 if replay_slot_arg is None else int(replay_slot_arg)
            if not (0 <= check_replay_slot < b2_n_experts):
                raise ValueError(
                    f"--replay-slot {check_replay_slot} out of range for n_experts={b2_n_experts}"
                )
        early_ranks = _parse_expert_ranks(getattr(args, "expert_ranks", None))
        if early_ranks is not None and len(early_ranks) != b2_n_experts:
            raise ValueError(
                f"--expert-ranks has {len(early_ranks)} entries, "
                f"expected {b2_n_experts} for --cl-arm {cl_arm}"
            )
    task_order = _parse_task_order(getattr(args, "task_order", None), getattr(args, "n_tasks", None))
    n_tasks = len(task_order)
    canonical = cl_data.task_names(n_tasks)
    if cl_arm == "B2_PROTO" and n_tasks > len(cl_data.TASK_NAMES) and b2_n_experts < n_tasks + int(reserve_replay_slot_flag):
        raise ValueError("insufficient n_experts for tasks and reserved replay capacity")
    if task_order != canonical and cl_arm == "B0":
        raise ValueError("B0 oracle replay labels require canonical --task-order")
    if task_order != canonical and order_free_joint:
        raise ValueError("--task-order cannot be combined with --order-free-joint")

    # Adapter bundle save / guarded HF upload CLI validation (before dry-run/model load).
    save_adapter = bool(getattr(args, "save_adapter", False))
    save_adapter_dir_arg = getattr(args, "save_adapter_dir", None)
    hf_repo = getattr(args, "hf_upload_repo", None)
    hf_prefix = getattr(args, "hf_upload_prefix", None)
    hf_requested = hf_repo is not None or hf_prefix is not None
    if hf_requested:
        if not save_adapter:
            raise ValueError("--hf-upload-repo/--hf-upload-prefix require --save-adapter")
        if not hf_repo or not hf_prefix:
            raise ValueError(
                "Hugging Face upload requires both --hf-upload-repo and --hf-upload-prefix"
            )
        _validate_hf_upload_target(hf_repo, hf_prefix)

    corpus = cl_data.load_corpus(Path(args.cl_data_dir), n_tasks=n_tasks, verify_disjoint=True)
    ruler_version, ce_slices = ce_ruler.validate_ruler_config(
        getattr(args, "ce_slices", cl_eval.DEFAULT_N_SLICES),
        getattr(args, "ce_ruler_version", 2),
    )
    if ruler_version == 2 and ce_slices != cl_eval.DEFAULT_N_SLICES:
        raise ValueError("nondefault --ce-slices requires --ce-ruler-version 3")
    if ruler_version == ce_ruler.PHASE5_RULER_VERSION:
        probe_paths = (
            ("probes_eval", Path(args.eval_dir or phase4b.DEFAULT_EVAL_DIR)),
            ("probes_eval_shift", Path(args.eval_shift_dir or phase4b.DEFAULT_EVAL_SHIFT_DIR)),
        )
        required = _validate_v3_task_eval_bytes(corpus, ce_slices, probe_paths)
        # Full-blob disjointness guard (#82) on every loaded split before prereg.
        evals = {task: corpus.task_eval_bytes(task) for task in getattr(corpus, "tasks", cl_data.task_names(getattr(args, "n_tasks", 3) or 3))}
        evals["FW_RET"] = corpus.fw_retain_bytes
        for name, path in probe_paths:
            if not path.exists():
                continue
            probe_limit = None if args.max_eval_bytes is None else max(required, int(args.max_eval_bytes))
            if probe_limit is None:
                if path.is_file():
                    blobs = {path.name: path.read_bytes()}
                else:
                    files = sorted(
                        (
                            child
                            for child in path.rglob("*")
                            if child.is_file() and child.name != phase4a.PROBE_MANIFEST_NAME
                        ),
                        key=lambda child: child.relative_to(path).as_posix(),
                    )
                    blobs = {
                        child.relative_to(path).as_posix(): child.read_bytes()
                        for child in files
                    }
            else:
                blobs = phase4a._load_probe_blobs(path, probe_limit)
            for domain, blob in blobs.items():
                evals[f"{name}/{domain}"] = blob
        training = {task: corpus.task_train_bytes(task) for task in getattr(corpus, "tasks", cl_data.task_names(getattr(args, "n_tasks", 3) or 3))}
        training["FW_replay"] = corpus.fw_replay_bytes
        training["synth_train"] = corpus.synth_train_stream
        multitask_data.assert_disjoint(evals, training)
        if args.max_eval_bytes is not None and args.max_eval_bytes < required:
            raise ValueError(f"CE ruler v3 needs --max-eval-bytes >= {required}")
    prereg = _prereg_dict(args, mode=f"cl_eval:{cl_arm}", data_identity=corpus.file_identity())
    prereg_hash = hash_payload(prereg)
    if args.print_prereg_hash or args.dry_run:
        return {
            "mode": "cl_eval",
            "cl_arm": cl_arm,
            "prereg_hash": prereg_hash,
            "prereg": prereg,
        }

    device = _resolve_device(args.device)

    recorded_base_sha = prereg.get("base_checkpoint_sha256")
    expected_base_sha = (
        recorded_base_sha.lower()
        if isinstance(recorded_base_sha, str)
        and len(recorded_base_sha) == 64
        and all(c in "0123456789abcdef" for c in recorded_base_sha.lower())
        else None
    )
    model, substrate, base_info = _build_base_model(
        args, device, verify_sha=True, expected_sha256=expected_base_sha
    )
    core_hash = moe_experts.compute_core_version_hash(model)
    split_layer = int(args.split_layer)
    pkg_meta = None
    locked_slots: set[int] = set()

    if cl_arm == "B0":
        n_experts = 1 + n_tasks
        max_experts = n_experts
        routing = "oracle"
        proto_kwargs: dict[str, Any] = {}
    elif cl_arm == "B2_COSINE_PROTO":
        if not args.core_v2_package:
            raise ValueError("--core-v2-package is required for B2_COSINE_PROTO")
        pkg_meta, pkg_arrays = load_core_v2_package(Path(args.core_v2_package))
        if not args.tiny_model and pkg_meta["core_version_hash"] != core_hash:
            raise RuntimeError(
                f"core_version_hash mismatch: checkpoint {core_hash[:12]} != "
                f"package {pkg_meta['core_version_hash'][:12]}"
            )
        split_layer = int(pkg_meta["split_layer"])
        k_pre = int(pkg_meta["k_pre"])
        n_experts = k_pre + max(4, n_tasks + int(reserve_replay_slot_flag))
        max_experts = n_experts
        routing = "proto"
        proto_kwargs = {
            "proto_layer": split_layer,
            "sim_threshold": float(args.sim_threshold),
            "centroid_update": "running_mean",
            "ema_mode": "standard",
            "claim_block": 4,
            "claim_block_mode": "consecutive",
            "lock_at_stage_end": True,
        }
    elif cl_arm == "JOINT":
        n_experts = 1
        max_experts = 1
        routing = "oracle"
        proto_kwargs = {}
    else:  # B2_PROTO (matched null control on Core-v1-CPT; opt-in --n-experts)
        n_experts = 4 if parsed_n_experts_arg is None else parsed_n_experts_arg
        max_experts = n_experts
        routing = "proto"
        proto_kwargs = {
            "proto_layer": split_layer,
            "sim_threshold": float(args.sim_threshold),
            "centroid_update": "running_mean",
            "ema_mode": "standard",
            "claim_block": 4,
            "claim_block_mode": "consecutive",
            "lock_at_stage_end": True,
        }

    reserved_replay_slot: int | None = None
    if reserve_replay_slot_flag:
        if replay_slot_arg is not None:
            reserved_replay_slot = int(replay_slot_arg)
        elif cl_arm == "B2_COSINE_PROTO":
            reserved_replay_slot = int(pkg_meta["k_pre"])
        else:
            reserved_replay_slot = 1 if n_experts > 1 else 0
        if not (0 <= reserved_replay_slot < n_experts):
            raise ValueError(
                f"--replay-slot {reserved_replay_slot} out of range for n_experts={n_experts}"
            )
        if cl_arm == "B2_COSINE_PROTO" and reserved_replay_slot < int(pkg_meta["k_pre"]):
            raise ValueError(
                f"--replay-slot {reserved_replay_slot} collides with locked "
                f"pretrain slots 0..{int(pkg_meta['k_pre']) - 1} in B2_COSINE_PROTO"
            )
        proto_kwargs["reserve_replay_slot"] = reserved_replay_slot
        proto_kwargs["replay_sources"] = ("fw_replay", "synth")

    parsed_expert_ranks = _parse_expert_ranks(getattr(args, "expert_ranks", None))
    expert_alphas_tuple: tuple[float, ...] | None = None
    if parsed_expert_ranks is not None:
        if len(parsed_expert_ranks) != n_experts:
            raise ValueError(
                f"--expert-ranks has {len(parsed_expert_ranks)} entries, "
                f"expected {n_experts} for --cl-arm {cl_arm}"
            )
        base_scale = float(args.alpha) / float(args.rank)
        expert_alphas_tuple = tuple(base_scale * float(r) for r in parsed_expert_ranks)

    cfg = moe_experts.ExpertConfig(
        n_experts=n_experts,
        max_experts=max_experts,
        rank=int(args.rank),
        alpha=float(args.alpha),
        expert_ranks=parsed_expert_ranks,
        expert_alphas=expert_alphas_tuple,
        top_k=1,
        routing=routing,
        warmup_steps=0,
        aux_alpha=0.0,
        capacity_factor=None,
        seed=int(args.seed),
        split_layer=split_layer,
        use_shared_expert=False,
        **proto_kwargs,
    )
    stack = moe_experts.attach_adapter_moe(model, cfg)
    allow_diag_over_cap = bool(getattr(args, "allow_diag_over_cap", False))
    core_count_init = int(
        sum(p.numel() for n, p in model.named_parameters() if not n.startswith("moe."))
    )
    # Count resident expert tensors directly from the attached stack. This
    # includes every allocated slot (including the replay-reserved expert) and
    # honors heterogeneous ranks; the denominator is the loaded core itself.
    allocated_init = int(stack.expert_parameter_count())
    cap_check = check_adr0027_allocated_cap(
        allocated_init,
        core_count_init,
        allow_diag_over_cap=allow_diag_over_cap,
        label=f"cl_eval:{cl_arm}",
    )
    print(
        f"[cl_eval] ADR-0027 check: allocated={allocated_init:,} "
        f"({cap_check['allocated_pct_of_core']:.2f}% of {core_count_init:,} core) "
        f"within_15pct={cap_check['allocated_within_adr0027_15pct']} "
        f"allow_diag_over_cap={allow_diag_over_cap} ranks={list(cfg.resolved_ranks)}",
        flush=True,
    )
    if is_joint:
        # JOINT is a single trainable LoRA expert; the oracle router's linear
        # projection is allocated but frozen and excluded from the optimizer.
        for param in stack.router_parameters():
            param.requires_grad_(False)

    if cl_arm == "B2_COSINE_PROTO":
        k_pre = int(pkg_meta["k_pre"])
        # Load trained pretrain experts e_0..e_{k_pre-1} into slots 0..k_pre-1
        for k in range(k_pre):
            prefix = f"expert.{k}."
            estate = {
                key[len(prefix) :]: val
                for key, val in pkg_arrays.items()
                if key.startswith(prefix)
            }
            stack.hotswap_expert_(k, estate)
            stack.set_expert_metadata(
                k,
                spawn_trigger="phase35_pretrain_locked",
                status="locked_pretrain",
                trust_tier="T2",
            )
            locked_slots.add(k)
        # Load learned unit-norm cosine prototypes w_0..w_{k_pre-1} into locked proto bank
        protos = torch.from_numpy(pkg_arrays["proto_centroids"]).to(device=device, dtype=torch.float32)
        protos = torch.nn.functional.normalize(protos, dim=-1)
        with torch.no_grad():
            stack.router.proto_centroids[:k_pre].copy_(protos)
            stack.router.proto_counts[:k_pre].fill_(1)
            stack.router.proto_filled[:k_pre].fill_(True)
            stack.router.proto_locked[:k_pre].fill_(True)

    model.to(device)
    model.train()

    # Optional leak-free centered L6 mean mu_6 computed strictly from train-only corpus
    seq_len = int(substrate["seq_len"])
    route_prefix_len = getattr(args, "route_prefix_len", None)
    resolved_prefix_len = resolve_route_prefix_len(route_prefix_len, seq_len)
    centered_l6_meta: dict[str, Any] = {"enabled": False}
    if centered_l6:
        if proto_mean_source == "cl_train":
            mean_bundle = p35_calib.compute_cl_train_l6_mean(
                model,
                Path(args.cl_data_dir),
                layer=split_layer,
                windows_per_source=int(args.centroid_windows_per_file),
                seq_len=seq_len,
                prefix_len=route_prefix_len,
                seed=int(args.centroid_seed),
                batch_size=max(1, int(args.batch_size)),
                device=device,
                precision=str(args.precision),
            )
            stack.set_proto_mean(mean_bundle["proto_mean"])
            centered_l6_meta = {
                "enabled": True,
                "proto_mean_source": "cl_train",
                "layer": int(mean_bundle["layer"]),
                "windows_per_source": int(mean_bundle["windows_per_source"]),
                "seed": int(mean_bundle["seed"]),
                "proto_mean_norm": float(mean_bundle["proto_mean_norm"]),
                "proto_mean_sha256": str(mean_bundle["proto_mean_sha256"]),
                "n_windows_total": int(mean_bundle["n_windows_total"]),
                "per_source_windows": mean_bundle["per_source_windows"],
                "cl_train_data_identity": mean_bundle["cl_train_data_identity"],
                "sim_threshold": float(args.sim_threshold),
            }
            print(
                f"[cl_eval] centered_l6_proto enabled: source=cl_train layer={split_layer} "
                f"windows_per_source={args.centroid_windows_per_file} "
                f"seed={args.centroid_seed} "
                f"norm={mean_bundle['proto_mean_norm']:.4f} "
                f"sha256={mean_bundle['proto_mean_sha256'][:12]}",
                flush=True,
            )
        else:
            mean_bundle = p35_calib.compute_phase35_l6_mean(
                model,
                Path(args.data_dir),
                layer=split_layer,
                n_windows_per_file=int(args.centroid_windows_per_file),
                seq_len=seq_len,
                prefix_len=route_prefix_len,
                seed=int(args.centroid_seed),
                batch_size=max(1, int(args.batch_size)),
            )
            stack.set_proto_mean(mean_bundle["proto_mean"])
            centered_l6_meta = {
                "enabled": True,
                "proto_mean_source": "phase35",
                "layer": int(mean_bundle["layer"]),
                "windows_per_file": int(mean_bundle["n_windows_per_file"]),
                "seed": int(mean_bundle["seed"]),
                "proto_mean_norm": float(mean_bundle["proto_mean_norm"]),
                "proto_mean_sha256": str(mean_bundle["proto_mean_sha256"]),
                "n_windows_total": int(mean_bundle["n_windows_total"]),
                "phase35_data_files": mean_bundle["phase35_data_identity"]["files"],
                "sim_threshold": float(args.sim_threshold),
            }
            print(
                f"[cl_eval] centered_l6_proto enabled: source=phase35 layer={split_layer} "
                f"windows_per_file={args.centroid_windows_per_file} "
                f"seed={args.centroid_seed} "
                f"norm={mean_bundle['proto_mean_norm']:.4f} "
                f"sha256={mean_bundle['proto_mean_sha256'][:12]}",
                flush=True,
            )
        model.train()

    # Build fresh AdamW over trainable LoRA (+ linear router for B0)
    expert_params = [p for p in stack.expert_parameters() if p.requires_grad]
    router_params = [p for p in stack.router_parameters() if p.requires_grad]
    groups = [{"role": "expert", "params": expert_params, "lr": float(args.adapter_lr), "weight_decay": 0.01}]
    if router_params:
        groups.append({"role": "router", "params": router_params, "lr": float(args.adapter_lr), "weight_decay": 0.0})
    all_params = [p for g in groups for p in g["params"]]
    all_cuda = all(p.is_cuda for p in all_params)
    optimizer = torch.optim.AdamW(
        groups, betas=(0.9, 0.95), fused=True
    ) if all_cuda else torch.optim.AdamW(groups, betas=(0.9, 0.95))
    optimizer_report = {
        "name": "AdamW",
        "betas": [0.9, 0.95],
        "grad_clip": float(args.grad_clip),
        "groups": [
            {
                "role": str(group.get("role", "")),
                "n_tensors": int(len(group["params"])),
                "n_elements": int(sum(int(p.numel()) for p in group["params"])),
                "lr": float(group["lr"]),
                "weight_decay": float(group["weight_decay"]),
            }
            for group in groups
        ],
        "n_tensors": int(sum(int(len(group["params"])) for group in groups)),
        "n_elements": int(
            sum(int(p.numel()) for group in groups for p in group["params"])
        ),
    }

    use_amp = bool(args.precision == "fp16-amp" and device.type == "cuda")
    scaler = phase4a.torch_amp_grad_scaler() if use_amp else None
    if scaler is not None:
        _assert_fp32_params(optimizer)
    scale_start = float(scaler.get_scale()) if scaler is not None else None
    rare_cfg = rare_byte_loss.RareByteConfig(
        upweight=bool(getattr(args, "rare_byte_upweight", False)),
        max_weight=float(getattr(args, "rare_byte_max_weight", rare_byte_loss.DEFAULT_MAX_WEIGHT)),
        rare_weight=getattr(args, "rare_byte_weight", None),
        anchor_lambda=float(getattr(args, "rare_byte_anchor_lambda", 0.0)),
    )
    rare_token_weights = rare_byte_loss.build_rare_byte_weight_table(
        rare_cfg,
        device=device,
        train_bytes=corpus.all_training_bytes() if rare_cfg.upweight else None,
    )
    rare_anchor = (
        rare_byte_loss.RareByteEmbeddingAnchor(
            model,
            anchor_lambda=rare_cfg.anchor_lambda,
            rare_bytes=rare_cfg.rare_bytes,
        )
        if rare_cfg.anchor_lambda > 0.0
        else None
    )
    forward_model = model
    upper_loss = None
    lower_trunk = None
    lower_trunk_fp16 = getattr(args, "lower_trunk_fp16", False)
    if (
        getattr(stack.router, "is_proto", False)
        and type(model) is pretrain.ArmModel
        and callable(getattr(stack, "frozen_split", None))
        and split_layer > 0
    ):
        upper_loss = _UpperLoss(
            model,
            split_layer,
            seq_len=int(substrate["seq_len"]) if args.compile else None,
            token_weights=rare_token_weights,
        )
        if args.compile:
            upper_loss = torch.compile(upper_loss, mode="default")
            lower_trunk = _LowerTrunk(model, split_layer, seq_len=int(substrate["seq_len"]))
            # CPU Inductor fuses reductions with different rounding from eager.
            # Keep exact CPU reference runs while using Inductor on the T4.
            if device.type == "cpu":
                lower_trunk = torch.compile(lower_trunk, backend="eager", mode="default")
            else:
                lower_trunk = torch.compile(lower_trunk, mode="default")
    elif args.compile:
        forward_model = torch.compile(model, mode="default")

    if lower_trunk_fp16 and (lower_trunk is None or not use_amp):
        raise ValueError("--lower-trunk-fp16 requires compiled CUDA fp16-amp proto training")

    # Build Phase 4b-compatible config facade for evaluate_stage_moe
    eval_compile = bool(getattr(args, "eval_compile", False))
    p4b_cfg = phase4b.Phase4bConfig(
        arm="B0" if cl_arm == "B0" else "B2_PROTO_V2",
        seed=int(args.seed),
        device=args.device,
        precision=args.precision,
        compile=bool(args.compile),
        eval_compile=eval_compile,
        route_prefix_len=route_prefix_len,
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        steps_per_task=int(args.steps_per_task),
        max_steps=args.max_steps,
        replay_ratio=0.25,
        replay_routing="label" if cl_arm == "B0" else "free",
        max_eval_bytes=int(args.max_eval_bytes),
        tiny_model=bool(args.tiny_model),
        data_dir=str(args.cl_data_dir),
        eval_dir=str(args.eval_dir),
        eval_shift_dir=str(args.eval_shift_dir),
        out=str(args.out) if args.out else None,
        write=False,
    )

    all_train_bytes = corpus.all_training_bytes()
    ngram_sample = cl_eval.corpus_sample_bytes(all_train_bytes, cl_eval.NGRAM_TRAIN_BYTES)

    # Diagnostic cosine similarity matrix vs locked pretrain centroids (train slices only)
    sim_diagnostics = None
    resolved_sim_threshold = float(args.sim_threshold)
    if cl_arm == "B2_COSINE_PROTO":
        sim_diagnostics = {}
        k_pre = int(pkg_meta["k_pre"])
        c_bank = stack.router.proto_centroids[:k_pre].detach()
        seq = int(substrate["seq_len"])
        for label, raw in (
            ("fw_replay_train", corpus.fw_replay_bytes),
            *((f"{t}_train", split.train_bytes) for t, split in corpus.tasks.items()),
        ):
            arr = np.frombuffer(raw, dtype=np.uint8)
            n = min(16, max(1, arr.size // seq))
            if arr.size < seq:
                continue
            chunk = arr[: n * seq].reshape(n, seq)
            ids = torch.from_numpy(chunk.astype(np.int64)).to(device)
            keys = stack.extract_keys(model, ids, layer=split_layer, prefix_len=route_prefix_len)
            keys = torch.nn.functional.normalize(keys, dim=-1)
            max_sims = (keys @ c_bank.T).max(dim=-1).values.cpu().numpy()
            sim_diagnostics[label] = {
                "mean_max_sim": float(max_sims.mean()),
                "p10_max_sim": float(np.percentile(max_sims, 10)),
                "p50_max_sim": float(np.percentile(max_sims, 50)),
                "p90_max_sim": float(np.percentile(max_sims, 90)),
            }
        if args.auto_sim_threshold and "fw_replay_train" in sim_diagnostics:
            # Calibrate solely from fw_replay_train (zero eval/future-task leakage).
            # Also keep proto_centroids aligned with unit-norm w_0..w_3.
            p10_fw = float(sim_diagnostics["fw_replay_train"]["p10_max_sim"])
            resolved_sim_threshold = max(0.25, min(0.92, p10_fw - 0.02))
            stack.router.config = stack.router.config.__class__(
                **{**stack.router.config.__dict__, "sim_threshold": resolved_sim_threshold}
            )
            print(
                f"[cl_eval] auto_sim_threshold={resolved_sim_threshold:.4f} (from fw_replay_train p10={p10_fw:.4f})",
                flush=True,
            )

    cuda_active = bool(device.type == "cuda" and torch.cuda.is_available())
    if cuda_active:
        torch.cuda.reset_peak_memory_stats()

    is_proto = bool(getattr(stack.router, "is_proto", False))
    expected_task_slots: dict[str, int | None] = {
        task: None for task in corpus.tasks
    }
    eval_amp = bool(args.precision == "fp16-amp" and device.type == "cuda")
    # Restrict batched eval strictly to safe B>1-invariant routing modes on CUDA.
    # Unpinned per-query eval runs B=1 per query/slice; keep B=1 on CPU (#78).
    eval_batch_size = phase4b._safe_eval_batch_size(p4b_cfg, stack, device) if hasattr(phase4b, "_safe_eval_batch_size") else 1
    eval_compile = bool(getattr(args, "eval_compile", False))
    unpinned_adapter = (
        cl_eval.ArmLogprobs(
            model,
            block=max(seq_len, 256),
            device=device,
            amp=eval_amp,
            compile=eval_compile,
            batch_size=eval_batch_size,
        )
        if is_proto
        else None
    )
    eval_points: dict[str, Any] = {}
    evaluation_stage_seconds: dict[str, float] = {}
    t_eval = time.perf_counter()
    from tmt3.cl import t0_cache

    def new_stage_cache():
        if route_prefix_len is None:
            return StageEvalCache()
        return StageEvalCache(route_prefix_len=route_prefix_len)

    def evaluate_t0():
        stage_eval_cache = new_stage_cache()
        point = phase4b.evaluate_stage_moe(
            p4b_cfg, corpus, model, stack, device,
            all_train_bytes=all_train_bytes, ngram_sample=ngram_sample,
            n_slices=ce_slices, ruler_version=ruler_version,
            stage_eval_cache=stage_eval_cache,
        )
        if is_proto:
            point["eval_routing"] = _record_proto_eval_routing(
                stack, model, corpus, p4b_cfg, device, layer=split_layer, seq_len=seq_len,
                route_prefix_len=route_prefix_len,
            )
            point["unpinned_per_query"] = _record_unpinned_eval_point(
                unpinned_adapter,
                stack,
                model,
                corpus,
                p4b_cfg,
                device,
                stage_label="T0",
                expected_task_slots=expected_task_slots,
                expected_fw_slot=None,
                layer=split_layer,
                seq_len=seq_len,
                route_prefix_len=route_prefix_len,
                n_experts=n_experts,
                n_slices=ce_slices,
                all_train_bytes=all_train_bytes,
                ruler_version=ruler_version,
                stage_eval_cache=stage_eval_cache,
            )
        return point

    eval_points["T0"] = t0_cache.evaluate(
        evaluate_t0, root=REPO_ROOT, anchor_hash=core_hash,
        slice_mode=ce_ruler.DEFAULT_SLICE_MODE, prefix_len=resolved_prefix_len,
        torch=torch, model=model, stack=stack, device=device, cfg=p4b_cfg,
        corpus=corpus, train=all_train_bytes, ngram=ngram_sample,
        load_probes=phase4a._load_probe_blobs, ruler_version=ruler_version,
        n_slices=ce_slices, substrate=substrate, arm=cl_arm,
        anchor_sha=base_info.get("base_sha256"),
    )
    evaluation_stage_seconds["T0"] = time.perf_counter() - t_eval

    stages_done: dict[str, Any] = {}
    global_step = 0
    tokens_trained = 0
    skipped_steps_total = 0
    overflow_skips_total = 0
    all_locked_steps_total = 0
    frozen_slots: set[int] = set(locked_slots)
    frozen_snapshots: dict[int, dict[str, Any]] = (
        _snapshot_frozen_slots(stack, frozen_slots)
        if freeze_locked_slots and frozen_slots
        else {}
    )
    freeze_stage_events: list[dict[str, Any]] = []
    freeze_stage_checks: dict[str, Any] = {}
    frozen_skipped_stages: dict[str, Any] = {}
    training_seconds = 0.0
    previous_label = "T0"
    order_free_stream = None
    if is_joint and order_free_joint:
        order_free_stream = cl_data.OrderFreeJointStream(
            corpus,
            steps_per_task=int(args.steps_per_task),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            seq_len=seq_len,
            seed=int(args.seed),
            replay_ratio=0.25,
            prior_replay_ratio=0.0,
            synth_ratio=cl_data.SYNTH_TRAIN_MIX,
        )
    joint_source_counts = {name: 0 for name in cl_data.SOURCE_ORDER}
    joint_stage_source_counts: dict[str, dict[str, int]] = {
        task_name: {name: 0 for name in cl_data.SOURCE_ORDER}
        for task_name in corpus.tasks
    }
    joint_stage_counts = {task_name: 0 for task_name in corpus.tasks}

    for stage_index, stage_name in enumerate(task_order):
        stage_label = f"after_{stage_name}"
        remaining = (
            None if args.max_steps is None
            else max(0, int(args.max_steps) - global_step)
        )
        planned = int(args.steps_per_task)
        stage_steps = planned if remaining is None else min(planned, remaining)
        if stage_steps <= 0:
            stages_done[stage_name] = {
                "stage": stage_name, "steps": 0, "steps_completed": 0,
                "tokens": 0, "loss": None, "router": {},
                "eval_elapsed_s": 0.0,
            }
            eval_points[stage_label] = phase4a._deepcopy_eval(
                eval_points[previous_label], copied_from=previous_label
            )
            evaluation_stage_seconds[stage_label] = 0.0
            previous_label = stage_label
            continue

        if order_free_stream is not None:
            stream = order_free_stream
        else:
            stream = cl_data.StageStream(
                corpus,
                stage_index=stage_index,
                steps=stage_steps,
                batch_size=int(args.batch_size),
                grad_accum=int(args.grad_accum),
                seq_len=seq_len,
                seed=int(args.seed),
                replay_ratio=0.25,
                prior_replay_ratio=0.0,
                synth_ratio=cl_data.SYNTH_TRAIN_MIX,
                task_order=task_order,
            )
        if is_joint and order_free_stream is None:
            stage_source_counts = {
                name: int(stream.source_counts.get(name, 0))
                for name in cl_data.SOURCE_ORDER
            }
            joint_stage_source_counts[stage_name] = stage_source_counts
            for name, value in stage_source_counts.items():
                joint_source_counts[name] += int(value)
            joint_stage_counts[stage_name] = (
                int(stream.steps)
                * int(args.batch_size)
                * int(args.grad_accum)
            )
        losses: list[float] = []
        skipped_stage = 0
        all_locked_steps_stage = 0
        zeroed_grad_rows_stage = 0
        dropped_sum = 0.0
        dropped_acc = None
        dropped_micros = 0
        routing_counts = [0] * stack.n_experts
        source_routing = {name: [0] * stack.n_experts for name in cl_data.SOURCE_ORDER}
        locked_skipped_docs = (
            {name: [0] * stack.n_experts for name in cl_data.SOURCE_ORDER}
            if freeze_locked_slots else {}
        )
        frozen_before_stage = sorted(frozen_slots)
        t_stage = time.perf_counter()
        tokens_stage = 0
        model.train()

        # Only the current stage and replay are eligible for training.
        # Restore the full bank for read-only majority and per-query routing.
        if "task_slots" in prereg:
            stage_slot = prereg["task_slots"][stage_index]
            stack.router.active_mask.zero_()
            stack.router.active_mask[[stage_slot, reserved_replay_slot]] = True
        slots_per_step = int(args.batch_size) * int(args.grad_accum)
        for local_step in range(stage_steps):
            stream_step = global_step if order_free_joint else local_step
            inputs, targets = stream.batch_for_step(stream_step)
            if is_joint:
                # JOINT is a single trainable adapter with oracle routing to
                # expert 0; labels are all zeros (never file-majority policy).
                labels = np.zeros(slots_per_step, dtype=np.int64)
            else:
                labels = phase4b.document_labels(
                    p4b_cfg, stream, corpus, step=local_step, stage_index=stage_index
                )
            if order_free_joint:
                step_choices = stream.choices_for_step(stream_step)
            else:
                choice_base = stream_step * slots_per_step
                step_choices = stream.choices[
                    choice_base : choice_base + slots_per_step
                ]
            stack.set_step(global_step)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            selected_union: set[int] = set()
            step_frozen_docs: list[tuple[str, int]] = []
            finite = True
            unscaled = False

            for micro in range(int(args.grad_accum)):
                lo = micro * int(args.batch_size)
                hi = lo + int(args.batch_size)
                micro_choices = step_choices[lo:hi]
                if is_proto:
                    ids = torch.from_numpy(
                        np.asarray(inputs[lo:hi]).astype(np.int64, copy=False)
                    ).to(device)
                    micro_sources = [
                        cl_data.SOURCE_ORDER[int(c)] for c in micro_choices
                    ]
                    split = (
                        stack.frozen_split(
                            model, ids, split_layer, lower_trunk=lower_trunk,
                            lower_trunk_fp16=lower_trunk_fp16, prefix_len=route_prefix_len,
                        )
                        if upper_loss is not None else None
                    )
                    if split is None:
                        if args.compile and forward_model is model:
                            forward_model = torch.compile(model, mode="default")
                        keys = stack.extract_keys(
                            model, ids, layer=split_layer, raw_inputs=inputs[lo:hi],
                            prefix_len=route_prefix_len,
                        )
                    else:
                        keys, hidden = split
                    stack.proto_assign(
                        keys, stage=stage_name, step=global_step, source=micro_sources
                    )
                stack.set_labels(torch.from_numpy(labels[lo:hi]))
                if is_proto:
                    if rare_token_weights is not None:
                        loss = _forward_loss(
                            upper_loss if split is not None else forward_model,
                            inputs[lo:hi], targets[lo:hi], device, use_amp,
                            x_tensor=ids, split_hidden=hidden if split is not None else None,
                            token_weights=rare_token_weights,
                        )
                    else:
                        loss = _forward_loss(
                            upper_loss if split is not None else forward_model,
                            inputs[lo:hi], targets[lo:hi], device, use_amp,
                            x_tensor=ids, split_hidden=hidden if split is not None else None,
                        )
                elif rare_token_weights is not None:
                    loss = _forward_loss(
                        forward_model, inputs[lo:hi], targets[lo:hi], device,
                        use_amp, token_weights=rare_token_weights,
                    )
                else:
                    # Keep the historical five-argument call for wrappers and
                    # monkeypatches that implement the original signature.
                    loss = _forward_loss(
                        forward_model, inputs[lo:hi], targets[lo:hi], device,
                        use_amp,
                    )
                if rare_anchor is not None:
                    anchor_loss = rare_anchor.loss(model)
                    if anchor_loss is not None:
                        loss = loss + anchor_loss.to(dtype=loss.dtype)
                loss_val = float(loss.detach().item())
                if not math.isfinite(loss_val):
                    finite = False
                    break
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += loss_val
                router_out = stack.last_router_output()
                if router_out is not None:
                    df = router_out.dropped_fraction.detach()
                    if df.device.type == "cuda":
                        df_d = df.to(dtype=torch.float64)
                        dropped_acc = df_d if dropped_acc is None else (dropped_acc + df_d)
                    else:
                        dropped_sum += float(df.item())
                    dropped_micros += 1
                    proto_slots = (
                        getattr(stack.router, "_last_proto_slots", None)
                        if (is_proto and stack.slots is None)
                        else None
                    )
                    if proto_slots is not None and len(proto_slots) == len(micro_choices):
                        top = proto_slots
                    else:
                        top = router_out.top_idx[:, 0].detach().cpu().tolist()
                    for idx_in_micro, e in enumerate(top):
                        ei = int(e)
                        routing_counts[ei] += 1
                        src_name = cl_data.SOURCE_ORDER[int(micro_choices[idx_in_micro])]
                        source_routing[src_name][ei] += 1
                        selected_union.add(ei)
                        if freeze_locked_slots and ei in frozen_slots:
                            step_frozen_docs.append((src_name, ei))

            if not finite:
                skipped_stage += 1
                skipped_steps_total += 1
                if scaler is not None:
                    overflow_skips_total += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            if freeze_locked_slots:
                stepped, zeroed = _apply_freeze_step_guard(
                    stack,
                    optimizer,
                    all_params,
                    selected_union=selected_union,
                    frozen_slots=frozen_slots,
                    grad_clip=float(args.grad_clip),
                    scaler=scaler,
                )
                if zeroed == -1:
                    skipped_stage += 1
                    skipped_steps_total += 1
                    if scaler is not None:
                        overflow_skips_total += 1
                    optimizer.zero_grad(set_to_none=True)
                    if scaler is not None:
                        scaler.update()
                    continue
                if not stepped:
                    all_locked_steps_stage += 1
                    all_locked_steps_total += 1
                else:
                    zeroed_grad_rows_stage += zeroed
                for src_name, ei in step_frozen_docs:
                    locked_skipped_docs[src_name][ei] += 1
            else:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    unscaled = True
                if not phase4a._grads_finite(all_params):
                    skipped_stage += 1
                    skipped_steps_total += 1
                    if scaler is not None:
                        overflow_skips_total += 1
                    optimizer.zero_grad(set_to_none=True)
                    if scaler is not None and unscaled:
                        scaler.update()
                    continue
                if frozen_slots:
                    stack.zero_locked_grads(frozen_slots)
                stack.protect_unselected(
                    optimizer, selected=selected_union, locked=frozen_slots or None
                )
                try:
                    torch.nn.utils.clip_grad_norm_(all_params, float(args.grad_clip))
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                finally:
                    stack.restore_unselected(optimizer)
            losses.append(step_loss / float(args.grad_accum))
            tokens_stage += int(args.batch_size) * int(args.grad_accum) * seq_len
            global_step += 1

        stage_elapsed = time.perf_counter() - t_stage
        training_seconds += stage_elapsed
        tokens_trained += tokens_stage
        stage_locked_skipped = None
        if freeze_locked_slots:
            locked_by_source = {}
            for source_name in cl_data.SOURCE_ORDER:
                docs_by_slot = [int(v) for v in locked_skipped_docs[source_name]]
                locked_by_source[source_name] = {
                    "docs_by_slot": docs_by_slot,
                    "tokens_by_slot": [int(v) * int(seq_len) for v in docs_by_slot],
                    "docs": int(sum(docs_by_slot)),
                    "tokens": int(sum(docs_by_slot)) * int(seq_len),
                }
            locked_slot1_by_source = {
                source_name: {
                    "docs": (
                        locked_by_source[source_name]["docs_by_slot"][1]
                        if stack.n_experts > 1 else 0
                    ),
                    "tokens": (
                        locked_by_source[source_name]["tokens_by_slot"][1]
                        if stack.n_experts > 1 else 0
                    ),
                }
                for source_name in cl_data.SOURCE_ORDER
            }
            stage_locked_skipped = {
                "frozen_slots": list(frozen_before_stage),
                "seq_len": int(seq_len),
                "by_source": locked_by_source,
                "slot1_by_source": locked_slot1_by_source,
                "totals": {
                    "docs": int(sum(v["docs"] for v in locked_by_source.values())),
                    "tokens": int(sum(v["tokens"] for v in locked_by_source.values())),
                },
            }
            frozen_skipped_stages[stage_name] = stage_locked_skipped
        frozen_check = None
        if freeze_locked_slots and frozen_snapshots:
            frozen_check = _verify_frozen_slots_unchanged(stack, frozen_snapshots)
            freeze_stage_checks[stage_name] = frozen_check
            if not frozen_check["all_bit_equal"]:
                raise RuntimeError(
                    f"frozen-slot immutability violated during stage {stage_name}: "
                    f"max_abs_diff={frozen_check['max_abs_diff']}"
                )
        stack.end_proto_stage(stage_name)
        if "task_slots" in prereg:
            stack.router.active_mask.fill_(True)
        excluded_for_stage: list[int] = (
            [int(reserved_replay_slot)] if reserved_replay_slot is not None else []
        )
        replay_protected_stage = (
            sorted(
                _replay_protected_slots(source_routing) | set(excluded_for_stage)
            )
            if (exclude_replay_slots_from_freeze or reserved_replay_slot is not None)
            else []
        )
        dom_task_slot = _resolve_stage_dominant_task_slot(
            source_routing,
            excluded_slots=excluded_for_stage,
            exclude_replay_slots=exclude_replay_slots_from_freeze,
        )
        expected_task_slots[stage_name] = dom_task_slot
        newly_frozen_slot = None
        already_frozen = False
        if freeze_locked_slots:
            dom_slot = dom_task_slot
            if dom_slot is not None and dom_slot not in excluded_for_stage:
                newly_frozen_slot = int(dom_slot)
                already_frozen = newly_frozen_slot in frozen_slots
                if not already_frozen:
                    frozen_slots.add(newly_frozen_slot)
                    frozen_snapshots[newly_frozen_slot] = _snapshot_frozen_slots(
                        stack, {newly_frozen_slot}
                    )[newly_frozen_slot]
            freeze_stage_events.append(
                {
                    "stage": stage_name,
                    "frozen_before": frozen_before_stage,
                    "dom_task_slot": newly_frozen_slot,
                    "already_frozen": already_frozen,
                    "frozen_after": sorted(frozen_slots),
                    "reserved_replay_slot": reserved_replay_slot,
                    "excluded_replay_slots": replay_protected_stage,
                    "router_proto_locked_after": (
                        [i for i, v in enumerate(stack.router.proto_locked.tolist()) if v]
                        if is_proto else []
                    ),
                    "all_locked_steps": all_locked_steps_stage,
                    "zeroed_grad_rows": zeroed_grad_rows_stage,
                    "locked_slot_skipped_docs": stage_locked_skipped["totals"]["docs"],
                    "locked_slot_skipped_tokens": stage_locked_skipped["totals"]["tokens"],
                    "locked_slot_skipped_slot1_by_source": locked_slot1_by_source,
                }
            )
        stage_report = {
            "stage": stage_name,
            "steps": stage_steps,
            "steps_completed": stage_steps - skipped_stage,
            "skipped_steps": skipped_stage,
            "all_locked_steps": all_locked_steps_stage,
            "zeroed_grad_rows": zeroed_grad_rows_stage,
            "frozen_slots_before": frozen_before_stage,
            "frozen_slots_after": sorted(frozen_slots),
            "frozen_slots_check": frozen_check,
            "tokens": tokens_stage,
            "tok_per_s": float(tokens_stage) / max(1e-6, stage_elapsed),
            "elapsed_s": float(stage_elapsed),
            "loss": float(np.mean(losses)) if losses else None,
            "router": {
                "assignment_counts": routing_counts,
                "source_routing": source_routing,
                "router_entropy": phase4b._assignment_entropy(routing_counts),
                "dropped_fraction": (
                    (
                        float(dropped_sum)
                        + (float(dropped_acc.item()) if dropped_acc is not None else 0.0)
                    )
                    / max(1, dropped_micros)
                ),
                "proto": stack.proto_report() if is_proto else None,
            },
        }
        if freeze_locked_slots:
            stage_report["locked_slot_skipped_by_source"] = locked_by_source
            stage_report["locked_slot_skipped_slot1_by_source"] = locked_slot1_by_source
            stage_report["locked_slot_skipped_totals"] = stage_locked_skipped["totals"]
        stages_done[stage_name] = stage_report
        t_eval = time.perf_counter()
        stage_eval_cache = new_stage_cache()
        eval_points[stage_label] = phase4b.evaluate_stage_moe(
            p4b_cfg, corpus, model, stack, device,
            all_train_bytes=all_train_bytes, ngram_sample=ngram_sample,
            n_slices=ce_slices, ruler_version=ruler_version,
            stage_eval_cache=stage_eval_cache,
        )
        if is_proto:
            eval_points[stage_label]["eval_routing"] = _record_proto_eval_routing(
                stack, model, corpus, p4b_cfg, device, layer=split_layer, seq_len=seq_len,
                route_prefix_len=route_prefix_len,
            )
            eval_points[stage_label]["unpinned_per_query"] = _record_unpinned_eval_point(
                unpinned_adapter,
                stack,
                model,
                corpus,
                p4b_cfg,
                device,
                stage_label=stage_label,
                expected_task_slots=expected_task_slots,
                expected_fw_slot=_expected_fw_slot_for_point(
                    eval_points[stage_label], stage_report
                ),
                layer=split_layer,
                seq_len=seq_len,
                route_prefix_len=route_prefix_len,
                n_experts=n_experts,
                n_slices=ce_slices,
                all_train_bytes=all_train_bytes,
                ruler_version=ruler_version,
                stage_eval_cache=stage_eval_cache,
            )
        evaluation_stage_seconds[stage_label] = time.perf_counter() - t_eval
        stage_report["eval_elapsed_s"] = evaluation_stage_seconds[stage_label]
        previous_label = stage_label

    derived = cl_eval.compute_derived_metrics(eval_points, task_order=task_order)
    if is_proto:
        _add_unpinned_derived(derived, eval_points, task_order=task_order)
    peak_vram = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        if cuda_active else 0.0
    )
    dynamo = phase4b._dynamo_counter_snapshot()
    core_count = int(
        sum(p.numel() for n, p in model.named_parameters() if not n.startswith("moe."))
    )
    active_cl_count = (
        int(stack.router.proto_filled.sum().item()) if is_proto else n_experts
    )
    per_expert = int(stack.expert_parameter_count() // max(1, stack.n_experts))
    router_all_params = int(stack.router.num_parameters())
    trainable_router_params = int(
        sum(int(p.numel()) for p in stack.router_parameters() if p.requires_grad)
    )
    trainable_adapter_params = int(
        sum(int(p.numel()) for p in stack.expert_parameters() if p.requires_grad)
    )

    joint_param_accounting: dict[str, Any] | None = None
    joint_stream_identity: dict[str, Any] | None = None
    joint_meta: dict[str, Any] | None = None
    if is_joint:
        joint_param_accounting = compute_joint_param_accounting(
            d_model=int(substrate["d_model"]),
            d_ff=int(substrate["d_ff"]),
            n_layers=int(substrate["n_layers"]),
            split_layer=split_layer,
            rank=int(args.rank),
            alpha=float(args.alpha),
            core_params=core_count,
        )
        if order_free_stream is not None:
            joint_stream_identity = order_free_stream.identity()
            executed_steps = int(global_step)
            if executed_steps < int(order_free_stream.total_steps):
                slots_per_step = int(order_free_stream.slots_per_step)
                executed_slots = executed_steps * slots_per_step
                joint_stream_identity["planned_total_steps"] = int(
                    order_free_stream.total_steps
                )
                joint_stream_identity["planned_total_slots"] = int(
                    order_free_stream.total_slots
                )
                joint_stream_identity["planned_total_tokens"] = int(
                    order_free_stream.total_tokens
                )
                joint_stream_identity["total_steps"] = executed_steps
                joint_stream_identity["total_slots"] = executed_slots
                joint_stream_identity["total_tokens"] = executed_slots * int(seq_len)
                joint_stream_identity["source_counts"] = (
                    order_free_stream.counts_for_steps(0, executed_steps)
                )
                joint_stream_identity["stage_counts"] = {
                    task_name: (
                        int(stages_done.get(task_name, {}).get("steps_completed", 0))
                        * slots_per_step
                    )
                    for task_name in corpus.tasks
                }
                step_cursor = 0
                stage_source_counts: dict[str, dict[str, int]] = {}
                for task_name in corpus.tasks:
                    s_steps = int(
                        stages_done.get(task_name, {}).get("steps_completed", 0)
                    )
                    stage_source_counts[task_name] = (
                        order_free_stream.counts_for_steps(
                            step_cursor, step_cursor + s_steps
                        )
                    )
                    step_cursor += s_steps
                joint_stream_identity["stage_source_counts"] = stage_source_counts
        else:
            slots_per_step = int(args.batch_size) * int(args.grad_accum)
            total_slots = int(sum(int(v) for v in joint_stage_counts.values()))
            total_steps = (
                int(total_slots // slots_per_step)
                if slots_per_step > 0 else 0
            )
            joint_stream_identity = {
                "kind": "sequential_joint",
                "perm_seed": None,
                "steps_per_task": int(args.steps_per_task),
                "total_steps": int(total_steps),
                "total_slots": int(total_slots),
                "slots_per_step": int(slots_per_step),
                "total_tokens": int(total_slots * int(seq_len)),
                "seq_len": int(seq_len),
                "batch_size": int(args.batch_size),
                "grad_accum": int(args.grad_accum),
                "seed": int(args.seed),
                "replay_ratio": 0.25,
                "prior_replay_ratio": 0.0,
                "synth_ratio": float(cl_data.SYNTH_TRAIN_MIX),
                "source_counts": {
                    name: int(joint_source_counts.get(name, 0))
                    for name in cl_data.SOURCE_ORDER
                },
                "stage_counts": {
                    name: int(joint_stage_counts.get(name, 0))
                    for name in corpus.tasks
                },
                "stage_source_counts": {
                    task_name: {
                        name: int(joint_stage_source_counts[task_name].get(name, 0))
                        for name in cl_data.SOURCE_ORDER
                    }
                    for task_name in corpus.tasks
                },
            }
        flattened_identity_keys = (
            "steps_per_task", "total_steps", "total_slots", "slots_per_step",
            "total_tokens", "seq_len", "batch_size", "grad_accum", "seed",
            "perm_seed", "replay_ratio", "prior_replay_ratio", "synth_ratio",
            "source_counts", "stage_counts", "stage_source_counts",
        )
        joint_meta = {
            "enabled": bool(order_free_joint),
            "order_free": bool(order_free_joint),
            "rank": int(args.rank),
            "alpha": float(args.alpha),
            "scale": float(args.alpha) / float(args.rank),
            "n_experts": int(n_experts),
            "max_experts": int(max_experts),
            "routing": str(routing),
            "use_shared_expert": False,
            "adapter_params": int(trainable_adapter_params),
            "router_params": 0,
            "router_all_params": int(router_all_params),
            **{
                key: _jsonable(joint_stream_identity.get(key))
                for key in flattened_identity_keys
            },
            "stream_identity": _jsonable(joint_stream_identity),
        }

    resolved_ranks = cfg.resolved_ranks
    per_slot_params = [
        _per_expert_params(
            d_model=int(substrate["d_model"]),
            d_ff=int(substrate["d_ff"]),
            upper_layers=int(substrate["n_layers"]) - int(split_layer),
            rank=r,
        )
        for r in resolved_ranks
    ]
    if is_proto:
        filled_flags = stack.router.proto_filled.tolist()
        active_adapter_params = int(
            sum(p for p, filled in zip(per_slot_params, filled_flags) if filled)
        )
    else:
        active_adapter_params = int(stack.expert_parameter_count())
    allocated_adapter_params = int(stack.expert_parameter_count())
    allocated_cap_report = check_adr0027_allocated_cap(
        allocated_adapter_params,
        core_count,
        allow_diag_over_cap=allow_diag_over_cap,
        label=f"cl_eval:{cl_arm}",
    )
    param_accounting = {
        "core_params": core_count,
        "per_expert_params": per_expert,
        "expert_ranks": [int(r) for r in resolved_ranks],
        "allocated_experts": stack.n_experts,
        "allocated_adapter_params": allocated_adapter_params,
        "allocated_pct_of_core": allocated_cap_report["allocated_pct_of_core"],
        "allocated_within_adr0027_15pct": allocated_cap_report["allocated_within_adr0027_15pct"],
        "adr0027_compliant": allocated_cap_report["adr0027_compliant"],
        "allow_diag_over_cap": allocated_cap_report["allow_diag_over_cap"],
        "adr0027_cap": allocated_cap_report["adr0027_cap"],
        "active_filled_experts": active_cl_count,
        "active_adapter_params": active_adapter_params,
        "active_pct_of_core": round(100.0 * active_adapter_params / max(1, core_count), 2),
        "active_within_adr0027_15pct": bool(active_adapter_params <= ADR0027_CAP * core_count),
        "router_params": int(trainable_router_params),
        "router_all_params": int(router_all_params),
    }
    print(
        f"[cl_eval] param_accounting: allocated={allocated_adapter_params:,} "
        f"({param_accounting['allocated_pct_of_core']:.2f}%, "
        f"within_15pct={param_accounting['allocated_within_adr0027_15pct']}) vs "
        f"active={active_adapter_params:,} "
        f"({param_accounting['active_pct_of_core']:.2f}%, "
        f"within_15pct={param_accounting['active_within_adr0027_15pct']}) "
        f"adr0027_compliant={param_accounting['adr0027_compliant']}",
        flush=True,
    )
    if is_joint:
        param_accounting["joint_param_accounting"] = _jsonable(joint_param_accounting)
        param_accounting["trainable_adapter_params"] = int(trainable_adapter_params)

    artifact = {
        "schema": ARTIFACT_SCHEMA,
        "status": "COMPLETED",
        "mode": "cl_eval",
        "cl_arm": cl_arm,
        "prereg_hash": prereg_hash,
        "prereg": prereg,
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_checkpoint": base_info,
        "core_version_hash": core_hash,
        "split_layer": split_layer,
        "resolved_sim_threshold": resolved_sim_threshold,
        "centered_l6_proto": centered_l6_meta,
        "locked_pretrain_slots": sorted(locked_slots),
        "freeze_locked_slots": {
            "enabled": freeze_locked_slots,
            "policy": (
                "dominant_task_slot_excluding_replay"
                if (freeze_locked_slots and (exclude_replay_slots_from_freeze or reserved_replay_slot is not None))
                else ("dominant_task_slot_at_stage_end" if freeze_locked_slots else None)
            ),
            "reserve_replay_slot": reserved_replay_slot,
            "exclude_replay_slots_from_freeze": exclude_replay_slots_from_freeze,
            "frozen_slots_final": sorted(frozen_slots) if freeze_locked_slots else sorted(locked_slots),
            "all_locked_steps_total": all_locked_steps_total,
            "stage_events": freeze_stage_events,
            "stage_checks": freeze_stage_checks,
            "locked_slot_skipped_by_stage": frozen_skipped_stages,
        },
        "sim_diagnostics": sim_diagnostics,
        "param_accounting": param_accounting,
        "optimizer": _jsonable(optimizer_report),
        "training": {
            "global_step": global_step,
            "tokens_trained": tokens_trained,
            "tok_per_s": float(tokens_trained) / max(1e-6, training_seconds),
            "elapsed_s": float(training_seconds),
            "skipped_steps": skipped_steps_total,
            "dropped_fraction": float(
                max(
                    (
                        float((s.get("router") or {}).get("dropped_fraction", 0.0))
                        for s in stages_done.values()
                    ),
                    default=0.0,
                )
            ),
            "peak_vram_mib": peak_vram,
            "stages": _jsonable(stages_done),
            "scaler": {
                "enabled": scaler is not None,
                "overflow_skips": overflow_skips_total,
                "scale_start": scale_start,
                "scale_end": float(scaler.get_scale()) if scaler is not None else None,
            },
            "graph_breaks": int(dynamo["graph_breaks"]),
            "recompiles": int(dynamo["recompiles"]),
        },
        "eval_max_bytes": int(args.max_eval_bytes),
        "evaluation": {
            "elapsed_s": float(sum(evaluation_stage_seconds.values())),
            "stages": _jsonable(evaluation_stage_seconds),
        },
        "eval": _jsonable(eval_points),
        "derived": _jsonable(derived),
        "elapsed_seconds": float(time.perf_counter() - t_start),
    }
    if is_joint:
        artifact["joint_param_accounting"] = _jsonable(joint_param_accounting)
        artifact["trainable_adapter_params"] = int(trainable_adapter_params)
        artifact["order_free_joint"] = _jsonable(joint_meta)
        artifact["stream_identity"] = _jsonable(joint_stream_identity)
    if task_order != TASK_ORDER:
        artifact["task_order"] = list(task_order)

    out_path = (
        Path(args.out)
        if getattr(args, "out", None)
        else (Path(args.out_dir) / f"cl_{cl_arm.lower()}.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if save_adapter:
        bundle_dir = (
            Path(save_adapter_dir_arg)
            if save_adapter_dir_arg
            else (Path(args.out_dir) / "adapters" / out_path.stem)
        )
        bundle_metadata = {
            "arm": cl_arm,
            "cl_arm": cl_arm,
            "order_free_joint": bool(order_free_joint),
            "rank": int(args.rank),
            "alpha": float(args.alpha),
            "expert_ranks": [int(r) for r in resolved_ranks],
            "allow_diag_over_cap": bool(allow_diag_over_cap),
            "adr0027_compliant": bool(param_accounting["adr0027_compliant"]),
            "split_layer": int(split_layer),
            "n_experts": int(n_experts),
            "max_experts": int(max_experts),
            "routing": str(routing),
            "sim_threshold": float(args.sim_threshold),
            "resolved_sim_threshold": float(resolved_sim_threshold),
            "centered_l6_proto": bool(centered_l6),
            "freeze_locked_slots": bool(freeze_locked_slots),
            "reserve_replay_slot": reserved_replay_slot,
            "exclude_replay_slots_from_freeze": bool(exclude_replay_slots_from_freeze),
            "locked_pretrain_slots": sorted(int(v) for v in locked_slots),
            "frozen_slots_final": sorted(
                int(v) for v in (frozen_slots if freeze_locked_slots else locked_slots)
            ),
            "core_version_hash": str(core_hash),
            "seed": int(args.seed),
            "prereg_hash": str(prereg_hash),
            "git_sha": artifact["git_sha"],
        }
        bundle = save_adapter_bundle(
            bundle_dir, model, stack, metadata=bundle_metadata
        )
        artifact["adapter_bundle"] = _jsonable(bundle)
        if hf_requested:
            upload = upload_adapter_bundle_to_hf(
                bundle_dir, repo_id=hf_repo, prefix=hf_prefix
            )
            artifact["hf_upload"] = _jsonable(upload)
    out_path.write_text(
        json.dumps(_jsonable(artifact), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return artifact


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", required=True, choices=("upcycle", "cpt", "cl_eval"))
    p.add_argument(
        "--cl-arm", default="B0",
        choices=("B0", "B2_COSINE_PROTO", "B2_PROTO", "JOINT"),
    )
    p.add_argument(
        "--order-free-joint", action="store_true", default=False,
        help=(
            "JOINT only: deterministically permute all task slots into an "
            "order-free joint stream (requires --mode cl_eval --cl-arm JOINT)"
        ),
    )
    p.add_argument("--base-checkpoint", default=None)
    p.add_argument("--core-v2-package", default=None)
    p.add_argument("--data-dir", default="results/phase35/data")
    p.add_argument("--upcycle-files", nargs="*", default=None)
    p.add_argument("--cl-data-dir", default="data/phase4a")
    p.add_argument("--eval-dir", default="data/probes/eval")
    p.add_argument("--eval-shift-dir", default="data/probes/eval_shift")
    p.add_argument("--out-dir", default="runs/phase35")
    p.add_argument("--out", default=None)
    p.add_argument("--split-layer", type=int, default=6)
    p.add_argument("--k-pre", type=int, default=4)
    p.add_argument(
        "--n-experts",
        type=int,
        default=None,
        help=(
            "cl_eval B2_PROTO: allocated expert slots (default: 4; "
            "e.g. 8 with --rank 12 --alpha 24.0 for 6,266,880 params = 12.70%% core)"
        ),
    )
    p.add_argument("--rank", type=int, default=16)
    p.add_argument(
        "--expert-ranks", default=None,
        help=(
            "optional comma-separated per-expert LoRA ranks for heterogeneous "
            "arms (e.g. '16,32,16,16'); length must match allocated n_experts"
        ),
    )
    p.add_argument(
        "--allow-diag-over-cap", action="store_true", default=False,
        help=(
            "allow resident/allocated adapter params above the ADR-0027 15%% "
            "cap for explicit diagnostic ceilings (e.g. r=64 or 8-slot L6)"
        ),
    )
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--cosine-scale", type=float, default=16.0)
    p.add_argument("--aux-loss-free", action="store_true", default=True)
    p.add_argument("--no-aux-loss-free", action="store_false", dest="aux_loss_free")
    p.add_argument("--aux-alpha", type=float, default=0.01)
    p.add_argument("--bias-update-rate", type=float, default=0.01)
    p.add_argument("--balance-bias-clip", type=float, default=2.0)
    p.add_argument("--adapter-dropout", type=float, default=0.20)
    p.add_argument("--base-lr", type=float, default=5e-5)
    p.add_argument("--adapter-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--sim-threshold", type=float, default=0.85)
    p.add_argument("--auto-sim-threshold", action="store_true")
    p.add_argument("--centered-l6-proto", action="store_true")
    p.add_argument(
        "--proto-mean-source",
        default="phase35",
        choices=("phase35", "cl_train"),
        help="leak-free source for centered L6 proto_mean (default: phase35)",
    )
    p.add_argument(
        "--route-prefix-len", type=int, choices=SUPPORTED_ROUTE_PREFIX_LENS, default=None,
        help="Mean-pool prototype keys over the first N bytes of each window.",
    )
    p.add_argument(
        "--freeze-locked-slots",
        action="store_true",
        help=(
            "after each CL stage finishes, freeze LoRA weights and AdamW state "
            "for that stage's dominant task slot (plus any pretrain locked slots) "
            "so leaked docs in later stages are read-only inference"
        ),
    )
    p.add_argument(
        "--reserve-replay-slot",
        action="store_true",
        help=(
            "reserve an unfrozen generalist/replay slot for fw_replay and synth "
            "so task routing/claims cannot steal it and stage-end freezing never "
            "locks it (prevents s2 and rev_s0 collisions)"
        ),
    )
    p.add_argument(
        "--replay-slot",
        type=int,
        default=None,
        help=(
            "slot index reserved when --reserve-replay-slot is set "
            "(default: 1 for B2_PROTO, k_pre for B2_COSINE_PROTO)"
        ),
    )
    p.add_argument(
        "--exclude-replay-slots-from-freeze",
        action="store_true",
        help=(
            "defense-in-depth: exclude dominant fw_replay/synth slots from "
            "dominant_task_slot_at_stage_end freezing"
        ),
    )
    p.add_argument("--centroid-windows-per-file", type=int, default=256)
    p.add_argument("--centroid-seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=6104)
    p.add_argument("--steps-per-task", type=int, default=600)
    p.add_argument(
        "--task-order",
        default=None,
        help="cl_eval: permutation of T1..TN for task-order stress tests",
    )
    p.add_argument("--n-tasks", type=int, default=None, help="cl_eval: 3..7 tasks (default 3)")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-eval-bytes", type=int, default=120000)
    p.add_argument(
        "--ce-ruler-version", type=int, choices=(2, 3), default=2,
        help="cl_eval: v2 keeps the 3-slice default; opt in to v3 with --ce-slices 16..32",
    )
    p.add_argument(
        "--ce-slices", type=int, default=cl_eval.DEFAULT_N_SLICES,
        help="cl_eval disjoint CE slice count (v3 requires 16..32)",
    )
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p.add_argument("--precision", default="fp32", choices=pretrain.PRECISIONS)
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--eval-compile",
        action="store_true",
        default=False,
        help="opt in to torch.compile for ArmLogprobs evaluation (default: eager)",
    )
    p.add_argument(
        "--lower-trunk-fp16", action="store_true", default=False,
        help="T4 probe only after compiled FP32 exceeds 80 ms/step and all routing fixtures pass",
    )
    p.add_argument(
        "--rare-byte-upweight", action="store_true", default=False,
        help="cl_eval opt-in I-16: capped inverse-frequency CE weighting on E49 rare bytes",
    )
    p.add_argument(
        "--rare-byte-max-weight", type=float, default=rare_byte_loss.DEFAULT_MAX_WEIGHT,
        help="cl_eval opt-in I-16: maximum weight cap for E49 rare bytes (default: 4.0)",
    )
    p.add_argument(
        "--rare-byte-weight", type=float, default=None,
        help="cl_eval opt-in I-16: explicit E49 rare-byte weight override in [1.0, max_weight]",
    )
    p.add_argument(
        "--rare-byte-anchor-lambda", type=float, default=0.0,
        help="cl_eval opt-in I-21: L2 MSE anchor weight on E49 embedding rows (no-op on frozen core)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--tiny-model", action="store_true")
    p.add_argument(
        "--save-adapter", action="store_true", default=False,
        help="cl_eval: save a compact checksummed adapter bundle (params + proto buffers)",
    )
    p.add_argument(
        "--save-adapter-dir", default=None,
        help="cl_eval: adapter bundle directory (default: <out-dir>/adapters/<out-stem>)",
    )
    p.add_argument(
        "--hf-upload-repo", default=None,
        help="cl_eval: Hugging Face repo id for guarded adapter bundle upload",
    )
    p.add_argument(
        "--hf-upload-prefix", default=None,
        help="cl_eval: upload prefix under adr0006_gap_to_joint/ or phase5_o1_reserve_het/",
    )
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--print-prereg-hash", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.lower_trunk_fp16 and (
        args.mode != "cl_eval" or not args.compile or args.precision != "fp16-amp"
    ):
        raise ValueError("--lower-trunk-fp16 requires --mode cl_eval --compile --precision fp16-amp")
    rare_cfg = rare_byte_loss.RareByteConfig(
        upweight=bool(args.rare_byte_upweight),
        max_weight=float(args.rare_byte_max_weight),
        rare_weight=args.rare_byte_weight,
        anchor_lambda=float(args.rare_byte_anchor_lambda),
    )
    if args.mode != "cl_eval" and (
        rare_cfg.enabled
        or args.rare_byte_weight is not None
        or args.rare_byte_max_weight != rare_byte_loss.DEFAULT_MAX_WEIGHT
    ):
        raise ValueError("rare-byte flags require --mode cl_eval")
    if args.ce_ruler_version == 2 and args.ce_slices != cl_eval.DEFAULT_N_SLICES:
        raise ValueError("nondefault --ce-slices requires --ce-ruler-version 3")
    if args.mode != "cl_eval" and (args.ce_ruler_version != 2 or args.ce_slices != 3):
        raise ValueError("--ce-ruler-version and --ce-slices require --mode cl_eval")
    ce_ruler.validate_ruler_config(args.ce_slices, args.ce_ruler_version)
    if args.ce_ruler_version == ce_ruler.PHASE5_RULER_VERSION:
        minimum = ce_ruler.min_disjoint_bytes(args.ce_slices, cl_eval.DEFAULT_SLICE_BYTES)
        if args.max_eval_bytes is not None and args.max_eval_bytes < minimum:
            raise ValueError(
                f"CE ruler v3 with {args.ce_slices} slices needs --max-eval-bytes "
                f">= {minimum}; got {args.max_eval_bytes}"
            )
    if args.mode in ("upcycle", "cpt"):
        result = run_upcycle_or_cpt(args)
    else:
        result = run_cl_eval(args)
    if args.print_prereg_hash and not args.dry_run:
        print(f"prereg_hash = {result['prereg_hash']}")
    elif args.dry_run:
        print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
    else:
        print(
            f"[done] mode={args.mode} prereg_hash={result['prereg_hash']} "
            f"status={result['status']}"
        )
        if args.mode == "cl_eval":
            print(f"ACQUIRE {json.dumps(result['derived'].get('ACQUIRE') or {}, sort_keys=True)}")
            print(f"RETAIN {json.dumps(result['derived'].get('RETAIN') or {}, sort_keys=True)}")
            print(f"BWT {result['derived'].get('BWT')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
