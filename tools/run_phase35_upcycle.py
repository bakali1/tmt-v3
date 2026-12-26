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
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.cl import upload as cl_upload  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.core import param_roles  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

PREREG_SCHEMA = "tmt3.phase35.upcycle.prereg.v1"
ARTIFACT_SCHEMA = "tmt3.phase35.upcycle.artifact.v1"
UPCYCLE_TOPICS = ("coding", "chess", "stories", "math", "fw_replay")
DEFAULT_UPCYCLE_FILES = tuple(f"{t}.txt" for t in UPCYCLE_TOPICS)
TASK_ORDER = ("T1", "T2", "T3")
EVAL_POINTS = ("T0", "after_T1", "after_T2", "after_T3")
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
        lo = int(step) * self.slots_per_step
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
        "cl_unfolded_with_shared_params": int(cl_unfolded_total),
        "cl_unfolded_with_shared_pct_of_core": round(100.0 * cl_unfolded_total / denom, 2),
        "note": (
            "e_shared is algebraically folded into Core-v2 weights at freeze time "
            "(W' = W + s*B@A); Core-v2 CL runs 4 locked pretrain + 3 active CL "
            "routed experts (7 total) under the ADR-0027 <=15% live adapter cap."
        ),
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
# Forward helper & scaler check
# ---------------------------------------------------------------------------
def _forward_loss(forward_model, inputs: np.ndarray, targets: np.ndarray, device, use_amp: bool):
    torch = pretrain.torch
    x = torch.from_numpy(np.asarray(inputs).astype(np.int64, copy=False)).to(device)
    y = torch.from_numpy(np.asarray(targets).astype(np.int64, copy=False)).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(use_amp)):
        logits = forward_model(x)
        flat = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
        )
        loss = flat.mean()
    return loss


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
    elif centered_l6 and args.base_checkpoint and Path(args.base_checkpoint).is_file():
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
        payload["freeze_locked_slots_policy"] = "dominant_task_slot_at_stage_end"
    return payload


def _build_base_model(args, device, *, verify_sha: bool = True):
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
            expected = (
                cl_upload.BASE_SHA256
                if verify_sha and not args.tiny_model and args.mode in ("upcycle", "cpt")
                else None
            )
            resolve_source = "local_path"
        else:
            pinned_ref = str(base_ref) in cl_upload.BASE_ALIASES
            expected_resolve = (
                cl_upload.BASE_SHA256
                if (verify_sha or args.mode == "cl_eval") and pinned_ref and not args.tiny_model
                else None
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
) -> dict[str, Any]:
    """Read-only per-eval-set slot routing histograms (never updates proto bank)."""
    torch = pretrain.torch
    if not getattr(stack.router, "is_proto", False):
        return {}
    was_training = bool(model.training)
    prev_idx = stack.router._proto_idx
    model.eval()
    hist: dict[str, Any] = {}

    sets: list[tuple[str, bytes]] = []
    for task in TASK_ORDER:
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
        if was_training:
            model.train()
    return hist


def _resolve_stage_dominant_task_slot(
    source_routing: Mapping[str, Sequence[int]],
) -> int | None:
    """Return the slot that received the most ``task`` docs in a stage.

    Used by ``--freeze-locked-slots`` at ``end_proto_stage`` so we freeze each
    completed task's own dominant slot without prematurely freezing a shared
    ``fw_replay`` slot (which in ``r3b`` / ``phase35`` ``th=0.50`` is later
    claimed as ``T2``'s dominant task slot, and in ``W1`` / ``cl_train``
    ``th=0.20`` continues receiving active ``fw_replay`` docs).
    """
    task_counts = [int(v) for v in (source_routing.get("task") or ())]
    if not task_counts or max(task_counts) <= 0:
        return None
    return int(np.argmax(task_counts))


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
    torch.nn.utils.clip_grad_norm_(all_params, float(grad_clip))
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    stack.restore_unselected(optimizer)
    return True, zeroed


# ---------------------------------------------------------------------------
# Mode 1 & 2: upcycle (Core-v2) / cpt (Core-v1-CPT null control)
# ---------------------------------------------------------------------------
def run_upcycle_or_cpt(args) -> dict[str, Any]:
    torch = pretrain.torch
    if str(getattr(args, "proto_mean_source", "phase35")) == "cl_train":
        raise ValueError("--proto-mean-source cl_train requires --mode cl_eval --centered-l6-proto")
    if bool(getattr(args, "freeze_locked_slots", False)):
        raise ValueError("--freeze-locked-slots requires --mode cl_eval with a proto router arm")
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
        torch.nn.utils.clip_grad_norm_(all_params, float(args.grad_clip))
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if stack is not None:
            stack.restore_unselected(optimizer)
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
                keys = stack.extract_keys(model, ids, layer=int(args.split_layer))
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
    if cl_arm not in ("B0", "B2_COSINE_PROTO", "B2_PROTO"):
        raise ValueError(f"unsupported --cl-arm {cl_arm!r}; choose B0, B2_COSINE_PROTO, B2_PROTO")
    centered_l6 = bool(getattr(args, "centered_l6_proto", False))
    proto_mean_source = str(getattr(args, "proto_mean_source", "phase35"))
    freeze_locked_slots = bool(getattr(args, "freeze_locked_slots", False))
    if proto_mean_source == "cl_train" and not centered_l6:
        raise ValueError("--proto-mean-source cl_train requires --centered-l6-proto")
    if centered_l6 and cl_arm != "B2_PROTO":
        raise ValueError("--centered-l6-proto requires --cl-arm B2_PROTO")
    if freeze_locked_slots and cl_arm not in ("B2_PROTO", "B2_COSINE_PROTO"):
        raise ValueError("--freeze-locked-slots requires --cl-arm B2_PROTO or B2_COSINE_PROTO")

    corpus = cl_data.load_corpus(Path(args.cl_data_dir), verify_disjoint=True)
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

    model, substrate, base_info = _build_base_model(args, device, verify_sha=False)
    core_hash = moe_experts.compute_core_version_hash(model)
    split_layer = int(args.split_layer)
    pkg_meta = None
    locked_slots: set[int] = set()

    if cl_arm == "B0":
        n_experts = 4
        max_experts = 4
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
        n_experts = k_pre + 4  # 4 locked pretrain + 4 free CL slots (K_total=8)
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
    else:  # B2_PROTO (matched null control on Core-v1-CPT)
        n_experts = 4
        max_experts = 4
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

    cfg = moe_experts.ExpertConfig(
        n_experts=n_experts,
        max_experts=max_experts,
        rank=int(args.rank),
        alpha=float(args.alpha),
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
    centered_l6_meta: dict[str, Any] = {"enabled": False}
    if centered_l6:
        if proto_mean_source == "cl_train":
            mean_bundle = p35_calib.compute_cl_train_l6_mean(
                model,
                Path(args.cl_data_dir),
                layer=split_layer,
                windows_per_source=int(args.centroid_windows_per_file),
                seq_len=int(substrate["seq_len"]),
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
                seq_len=int(substrate["seq_len"]),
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

    use_amp = bool(args.precision == "fp16-amp" and device.type == "cuda")
    scaler = phase4a.torch_amp_grad_scaler() if use_amp else None
    if scaler is not None:
        _assert_fp32_params(optimizer)
    scale_start = float(scaler.get_scale()) if scaler is not None else None
    forward_model = torch.compile(model, mode="default") if args.compile else model

    # Build Phase 4b-compatible config facade for evaluate_stage_moe
    p4b_cfg = phase4b.Phase4bConfig(
        arm="B0" if cl_arm == "B0" else "B2_PROTO_V2",
        seed=int(args.seed),
        device=args.device,
        precision=args.precision,
        compile=bool(args.compile),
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
            ("T1_train", corpus.tasks["T1"].train_bytes),
            ("T2_train", corpus.tasks["T2"].train_bytes),
            ("T3_train", corpus.tasks["T3"].train_bytes),
        ):
            arr = np.frombuffer(raw, dtype=np.uint8)
            n = min(16, max(1, arr.size // seq))
            if arr.size < seq:
                continue
            chunk = arr[: n * seq].reshape(n, seq)
            ids = torch.from_numpy(chunk.astype(np.int64)).to(device)
            keys = stack.extract_keys(model, ids, layer=split_layer)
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
    seq_len = int(substrate["seq_len"])
    eval_points: dict[str, Any] = {}
    eval_points["T0"] = phase4b.evaluate_stage_moe(
        p4b_cfg, corpus, model, stack, device,
        all_train_bytes=all_train_bytes, ngram_sample=ngram_sample,
    )
    if is_proto:
        eval_points["T0"]["eval_routing"] = _record_proto_eval_routing(
            stack, model, corpus, p4b_cfg, device, layer=split_layer, seq_len=seq_len
        )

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

    for stage_index, stage_name in enumerate(TASK_ORDER):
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
            }
            eval_points[stage_label] = phase4a._deepcopy_eval(
                eval_points[previous_label], copied_from=previous_label
            )
            previous_label = stage_label
            continue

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
        )
        losses: list[float] = []
        skipped_stage = 0
        all_locked_steps_stage = 0
        zeroed_grad_rows_stage = 0
        dropped_sum = 0.0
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

        for local_step in range(stage_steps):
            inputs, targets = stream.batch_for_step(local_step)
            labels = phase4b.document_labels(
                p4b_cfg, stream, corpus, step=local_step, stage_index=stage_index
            )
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
                slot_base = local_step * int(args.batch_size) * int(args.grad_accum) + lo
                if is_proto:
                    ids = torch.from_numpy(
                        np.asarray(inputs[lo:hi]).astype(np.int64, copy=False)
                    ).to(device)
                    micro_sources = [
                        cl_data.SOURCE_ORDER[int(c)]
                        for c in stream.choices[slot_base : slot_base + int(args.batch_size)]
                    ]
                    keys = stack.extract_keys(model, ids, layer=split_layer)
                    stack.proto_assign(
                        keys, stage=stage_name, step=global_step, source=micro_sources
                    )
                stack.set_labels(torch.from_numpy(labels[lo:hi]))
                loss = _forward_loss(
                    forward_model, inputs[lo:hi], targets[lo:hi], device, use_amp
                )
                if not bool(torch.isfinite(loss).item()):
                    finite = False
                    break
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.detach().cpu().item())
                routing = stack.last_router_output()
                if routing is not None:
                    dropped_sum += float(routing.dropped_fraction.detach().cpu().item())
                    dropped_micros += 1
                    top = routing.top_idx[:, 0].detach().cpu().tolist()
                    for idx_in_micro, e in enumerate(top):
                        ei = int(e)
                        routing_counts[ei] += 1
                        src_name = cl_data.SOURCE_ORDER[int(stream.choices[slot_base + idx_in_micro])]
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
                stack.protect_unselected(
                    optimizer, selected=selected_union, locked=frozen_slots or None
                )
                torch.nn.utils.clip_grad_norm_(all_params, float(args.grad_clip))
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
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
        newly_frozen_slot = None
        already_frozen = False
        if freeze_locked_slots:
            dom_slot = _resolve_stage_dominant_task_slot(source_routing)
            if dom_slot is not None:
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
                    float(dropped_sum) / max(1, dropped_micros)
                ),
                "proto": stack.proto_report() if is_proto else None,
            },
        }
        if freeze_locked_slots:
            stage_report["locked_slot_skipped_by_source"] = locked_by_source
            stage_report["locked_slot_skipped_slot1_by_source"] = locked_slot1_by_source
            stage_report["locked_slot_skipped_totals"] = stage_locked_skipped["totals"]
        stages_done[stage_name] = stage_report
        eval_points[stage_label] = phase4b.evaluate_stage_moe(
            p4b_cfg, corpus, model, stack, device,
            all_train_bytes=all_train_bytes, ngram_sample=ngram_sample,
        )
        if is_proto:
            eval_points[stage_label]["eval_routing"] = _record_proto_eval_routing(
                stack, model, corpus, p4b_cfg, device, layer=split_layer, seq_len=seq_len
            )
        previous_label = stage_label

    derived = cl_eval.compute_derived_metrics(eval_points)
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
            "policy": "dominant_task_slot_at_stage_end" if freeze_locked_slots else None,
            "frozen_slots_final": sorted(frozen_slots) if freeze_locked_slots else sorted(locked_slots),
            "all_locked_steps_total": all_locked_steps_total,
            "stage_events": freeze_stage_events,
            "stage_checks": freeze_stage_checks,
            "locked_slot_skipped_by_stage": frozen_skipped_stages,
        },
        "sim_diagnostics": sim_diagnostics,
        "param_accounting": {
            "core_params": core_count,
            "per_expert_params": per_expert,
            "allocated_experts": stack.n_experts,
            "allocated_adapter_params": int(stack.expert_parameter_count()),
            "allocated_pct_of_core": round(100.0 * stack.expert_parameter_count() / max(1, core_count), 2),
            "active_filled_experts": active_cl_count,
            "active_adapter_params": int(active_cl_count * per_expert),
            "active_pct_of_core": round(100.0 * (active_cl_count * per_expert) / max(1, core_count), 2),
            "active_within_adr0027_15pct": bool(active_cl_count * per_expert <= ADR0027_CAP * core_count),
            "router_params": int(stack.router.num_parameters()),
        },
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
        "eval": _jsonable(eval_points),
        "derived": _jsonable(derived),
        "elapsed_seconds": float(time.perf_counter() - t_start),
    }

    out_path = Path(args.out) if args.out else (Path(args.out_dir) / f"cl_{cl_arm.lower()}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_jsonable(artifact), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return artifact


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", required=True, choices=("upcycle", "cpt", "cl_eval"))
    p.add_argument("--cl-arm", default="B0", choices=("B0", "B2_COSINE_PROTO", "B2_PROTO"))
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
    p.add_argument("--rank", type=int, default=16)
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
        "--freeze-locked-slots",
        action="store_true",
        help=(
            "after each CL stage finishes, freeze LoRA weights and AdamW state "
            "for that stage's dominant task slot (plus any pretrain locked slots) "
            "so leaked docs in later stages are read-only inference"
        ),
    )
    p.add_argument("--centroid-windows-per-file", type=int, default=256)
    p.add_argument("--centroid-seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=6104)
    p.add_argument("--steps-per-task", type=int, default=600)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-eval-bytes", type=int, default=120000)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p.add_argument("--precision", default="fp32", choices=pretrain.PRECISIONS)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--tiny-model", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--print-prereg-hash", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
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
