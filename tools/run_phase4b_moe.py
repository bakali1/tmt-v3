#!/usr/bin/env python
"""Phase 4b Adapter-MoE harness runner.

Arms (forked from the immutable Phase 3 base ``phase3-window-final-step061035``)
-------------------------------------------------------------------------------
B0  oracle_k4        K=4 (1 shared + 3 domain) r=16 experts, task-label oracle
                     routing, label-routed replay (the upper bound)
B1  single_r64       one r=64 LoRA control (8,355,840 adapter params = 4 x A3)
B2  learned_top1_k4  K=4 r=16, learned pooled-context top-1 router, warmup,
                     Switch aux loss (alpha 0.01), capacity 1.25
B3  spawn_sleep_moe  one shared r=16 expert at start, surprise-gated spawn
                     across T1->T2->T3, one sleep-consolidation cycle per task
                     boundary over the append-only episodic store

Every arm runs the same matched budget: 1,800 steps x 8,192 tokens =
14,745,600 tokens (600 steps/task), the same Phase 4a stream (25%
``fw_replay`` + 10% ``synth_train``), a fresh AdamW (``reset_optimizer=True``),
and the same uniform ``--max-eval-bytes`` (default 120,000) CE ruler.
Effective batch: b8 on T4, or b4 x grad-accum 2 on rima - both 8,192 tokens.

Routing
-------
Document-level (per packed window) from the pooled embedding context.  B0 is
oracle (labels), B2 defaults to free routing with ``--replay-routing label`` as
the ablation, B3 routes freely with spawn/sleep.  ``--top-k 2`` is the top-2
ablation; ``--slot-count S < K`` exercises the in-place slot hot-swap path
(eager-only; the resident stack is the compile-safe path).

Pre-registration
----------------
``--print-prereg-hash`` / ``--dry-run`` print the sha256 of the canonical JSON
of the payload via ``tmt3.config.hash_payload``.  The payload pins the four
arms and their hyperparameters, the data manifest sha256, the matched
schedule, LRs, replay ratios, ``reset_optimizer``, eval points, spawn
``delta_bpb`` and the sleep caps.
"""

from __future__ import annotations

import argparse
import collections.abc
import copy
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

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _entry in (REPO_ROOT / "src", TOOLS_DIR):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import numpy as np  # noqa: E402

import run_phase4_cl as phase4a  # noqa: E402
from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.cl import upload as cl_upload  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.moe import arms as moe_arms  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.moe import package as moe_package  # noqa: E402
from tmt3.moe import sleep as moe_sleep  # noqa: E402
from tmt3.moe import spawn as moe_spawn  # noqa: E402
from tmt3.moe import upload as moe_upload  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

PREREG_SCHEMA = "tmt3.phase4b.moe.prereg.v1"
ARTIFACT_SCHEMA = "tmt3.phase4b.moe.artifact.v1"
EVAL_POINTS = ("T0", "after_T1", "after_T2", "after_T3")
TASK_ORDER = ("T1", "T2", "T3")
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "phase4a"
DEFAULT_EVAL_DIR = REPO_ROOT / "data" / "probes" / "eval"
DEFAULT_EVAL_SHIFT_DIR = REPO_ROOT / "data" / "probes" / "eval_shift"
DEFAULT_STEPS_PER_TASK = moe_arms.STEPS_PER_TASK
DEFAULT_MAX_EVAL_BYTES = cl_eval.DEFAULT_MAX_EVAL_BYTES
LN2 = math.log(2.0)


def _assignment_entropy(counts: Sequence[int]) -> float:
    """Shannon entropy (nats) of a routing histogram; ``ln K`` when uniform."""
    total = float(sum(int(c) for c in counts))
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if int(count) > 0:
            p = float(count) / total
            entropy -= p * math.log(p)
    return entropy


class Phase4bError(RuntimeError):
    """A Phase 4b run/configuration error."""


def _counter_jsonable(value: Any) -> Any:
    """Recursively convert torch._dynamo.utils.counters into JSON-safe data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, collections.abc.Mapping):
        return {
            str(key): _counter_jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, set)):
        return [_counter_jsonable(item) for item in value]
    try:
        return int(value)
    except Exception:  # noqa: BLE001 - unknown counter value type
        return str(value)


def _counter_lookup(counters: Any, paths: Sequence[tuple[str, ...]]) -> int | None:
    for path in paths:
        current = counters
        found = True
        for part in path:
            if isinstance(current, collections.abc.Mapping) and part in current:
                current = current[part]
            else:
                found = False
                break
        if found and isinstance(current, (int, float)) and not isinstance(current, bool):
            return int(current)
    return None


def _counter_scan(counters: Any, needles: Sequence[str]) -> int:
    total = 0
    if isinstance(counters, collections.abc.Mapping):
        for key, value in counters.items():
            key_text = str(key).lower()
            if (
                any(needle in key_text for needle in needles)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                total += int(value)
            elif isinstance(
                value, (collections.abc.Mapping, list, tuple, set)
            ):
                total += _counter_scan(value, needles)
            elif hasattr(value, "items"):
                total += _counter_scan(value, needles)
    elif isinstance(counters, (list, tuple, set)):
        for item in counters:
            total += _counter_scan(item, needles)
    elif hasattr(counters, "items"):
        try:
            total += _counter_scan(dict(counters.items()), needles)
        except Exception:  # noqa: BLE001 - defensive on torch counter variants
            return total
    return total


def _dynamo_counter_snapshot() -> dict[str, Any]:
    """Raw Dynamo counters + defensive graph_break/recompile reads.

    Safe on torch 2.7.1+cu126 (``defaultdict(Counter)`` keyed by category) and
    on newer torch versions where the counters shape may differ.
    """
    raw_obj: Any = None
    error: str | None = None
    try:
        from torch._dynamo import utils as dynamo_utils
        raw_obj = getattr(dynamo_utils, "counters", None)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    raw = _counter_jsonable(raw_obj) if raw_obj is not None else {}
    graph_breaks = _counter_lookup(
        raw_obj,
        (
            ("stats", "graph_break"),
            ("stats", "graph_breaks"),
            ("graph_break",),
            ("graph_breaks",),
        ),
    )
    if graph_breaks is None:
        graph_breaks = _counter_scan(raw_obj, ("graph_break", "graph break"))
    recompiles = _counter_lookup(
        raw_obj,
        (
            ("stats", "recompiles"),
            ("stats", "recompile"),
            ("recompiles",),
            ("recompile",),
            ("frames", "recompiles"),
        ),
    )
    if recompiles is None:
        recompiles = _counter_scan(raw_obj, ("recompile", "recompilation"))
    return {
        "available": raw_obj is not None,
        "error": error,
        "raw": raw,
        "graph_breaks": int(graph_breaks),
        "recompiles": int(recompiles),
    }


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Phase4bConfig:
    """One Phase 4b arm run."""

    arm: str = "B0"
    seed: int = 0
    device: str = "cpu"
    precision: str = "fp32"
    compile: bool = False
    eval_compile: bool = False
    batch_size: int = 4
    grad_accum: int = 2
    steps_per_task: int = DEFAULT_STEPS_PER_TASK
    max_steps: int | None = None
    replay_ratio: float | None = None
    replay_routing: str | None = None
    router_warmup: int | None = None
    top_k: int | None = None
    slot_count: int | None = None
    max_eval_bytes: int = DEFAULT_MAX_EVAL_BYTES
    generation_recall: bool = False
    repetition_penalty: float = 1.0
    eval_only: bool = False
    smoke_steps: int | None = None
    upload: bool = False
    tiny_model: bool = False
    base_checkpoint: str | None = None
    base_checkpoint_sha256: str | None = None
    allow_unverified_base: bool = False
    data_dir: str | None = None
    eval_dir: str | None = None
    eval_shift_dir: str | None = None
    run_dir: str | None = None
    out: str | None = None
    write: bool = True
    route_prefix_len: int | None = None

    # -- derived -----------------------------------------------------------
    @property
    def arm_norm(self) -> str:
        return str(self.arm).strip().upper()

    @property
    def hyperparams(self) -> dict[str, Any]:
        return moe_arms.ARM_HYPERPARAMS[self.arm_norm]

    @property
    def is_tiny(self) -> bool:
        return bool(self.tiny_model or self.smoke_steps is not None)

    @property
    def substrate(self) -> dict[str, Any]:
        return cl_train.TINY_SUBSTRATE if self.is_tiny else cl_train.BASE_SUBSTRATE

    @property
    def seq_len(self) -> int:
        return int(self.substrate["seq_len"])

    @property
    def effective_batch_tokens(self) -> int:
        return int(self.batch_size) * int(self.grad_accum) * self.seq_len

    @property
    def resolved_replay_ratio(self) -> float:
        if self.replay_ratio is not None:
            return float(self.replay_ratio)
        return float(self.hyperparams["replay_ratio"])

    @property
    def resolved_replay_routing(self) -> str:
        if self.replay_routing is not None:
            return str(self.replay_routing)
        return str(self.hyperparams["replay_routing"])

    @property
    def resolved_router_warmup(self) -> int:
        if self.router_warmup is not None:
            return int(self.router_warmup)
        return int(self.hyperparams["router_warmup"])

    @property
    def resolved_top_k(self) -> int:
        if self.top_k is not None:
            return int(self.top_k)
        return int(self.hyperparams["top_k"])

    @property
    def allocated_experts(self) -> int:
        return int(self.hyperparams["max_experts"])

    @property
    def per_task_steps(self) -> int:
        if self.smoke_steps is not None:
            return int(self.smoke_steps)
        return int(self.steps_per_task)

    @property
    def total_planned_steps(self) -> int:
        total = 3 * max(0, self.per_task_steps)
        if self.max_steps is not None:
            total = min(total, max(0, int(self.max_steps)))
        return total

    @property
    def data_dir_path(self) -> Path:
        return Path(self.data_dir) if self.data_dir else DEFAULT_DATA_DIR

    @property
    def eval_dir_path(self) -> Path:
        return Path(self.eval_dir) if self.eval_dir else DEFAULT_EVAL_DIR

    @property
    def eval_shift_dir_path(self) -> Path:
        return Path(self.eval_shift_dir) if self.eval_shift_dir else DEFAULT_EVAL_SHIFT_DIR

    @property
    def resolved_run_dir(self) -> Path:
        if self.run_dir:
            return Path(self.run_dir)
        return Path("runs") / f"phase4b-{self.arm_norm.lower()}-s{int(self.seed)}"

    @property
    def resolved_out(self) -> Path:
        if self.out:
            return Path(self.out)
        if self.arm_norm in moe_arms.EXTRA_ARMS:
            # Never overwrite the audited B*.json artifacts.
            return (
                Path("results") / "phase4b"
                / f"{moe_arms.display_name(self.arm_norm)}.json"
            )
        return Path("results") / f"phase4b-{self.arm_norm.lower()}-s{int(self.seed)}.json"

    def validate(self) -> None:
        arm = self.arm_norm
        if arm not in moe_arms.ALL_ARMS:
            raise Phase4bError(
                f"unknown arm {self.arm!r}; expected one of {moe_arms.ALL_ARMS}"
            )
        if self.base_checkpoint_sha256 is not None:
            _normalize_base_checkpoint_sha256(self.base_checkpoint_sha256)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise Phase4bError(f"seed must be a non-negative int, got {self.seed!r}")
        if self.device not in ("cpu", "cuda", "auto"):
            raise Phase4bError(f"device must be cpu/cuda/auto, got {self.device!r}")
        if self.precision not in pretrain.PRECISIONS:
            raise Phase4bError(
                f"precision must be one of {pretrain.PRECISIONS}, got {self.precision!r}"
            )
        if self.device == "cpu" and self.precision != "fp32":
            raise Phase4bError("the CPU profile is FP32; fp16-amp requires a cuda device")
        for name, value in (("batch-size", self.batch_size), ("grad-accum", self.grad_accum)):
            if isinstance(value, bool) or int(value) < 1:
                raise Phase4bError(f"{name} must be >= 1, got {value!r}")
        if int(self.steps_per_task) < 0:
            raise Phase4bError("steps-per-task must be >= 0")
        if self.smoke_steps is not None and int(self.smoke_steps) < 0:
            raise Phase4bError("smoke-steps must be >= 0")
        if self.max_steps is not None and int(self.max_steps) < 0:
            raise Phase4bError("max-steps must be >= 0")
        if self.resolved_top_k not in (1, 2):
            raise Phase4bError(f"top-k must be 1 or 2, got {self.resolved_top_k}")
        if self.resolved_top_k > self.allocated_experts:
            raise Phase4bError(
                f"top-k {self.resolved_top_k} > allocated experts {self.allocated_experts}"
            )
        if self.resolved_replay_routing not in ("label", "free"):
            raise Phase4bError(
                f"replay-routing must be label|free, got {self.resolved_replay_routing!r}"
            )
        if self.resolved_router_warmup < 0:
            raise Phase4bError("router-warmup must be >= 0")
        if self.slot_count is not None:
            if not 1 <= int(self.slot_count) <= self.allocated_experts:
                raise Phase4bError(
                    f"slot-count must be in [1, {self.allocated_experts}], "
                    f"got {self.slot_count}"
                )
            if self.compile:
                raise Phase4bError(
                    "slot hot-swap is eager-only (host-side swap decisions); "
                    "drop --compile or use the resident stack"
                )
            if self.upload:
                raise Phase4bError("package upload requires resident mode (no --slot-count)")
        replay = self.resolved_replay_ratio
        if not (0.0 <= replay <= 1.0):
            raise Phase4bError(f"replay ratio must be in [0, 1], got {replay!r}")
        try:
            cl_data.effective_mix(
                stage_index=0,
                replay_ratio=replay,
                prior_replay_ratio=0.0,
                synth_ratio=cl_data.SYNTH_TRAIN_MIX,
            )
        except ValueError as exc:
            raise Phase4bError(str(exc)) from None
        if not (float(self.repetition_penalty) > 0.0):
            raise Phase4bError("repetition-penalty must be > 0")
        if int(self.max_eval_bytes) < 80_003:
            raise Phase4bError(
                "max-eval-bytes must be >= 80,003 so the 3 x 20,000 B CE slices "
                f"are disjoint; got {self.max_eval_bytes!r}"
            )
        if self.upload and self.arm_norm not in moe_arms.ALL_ARMS:
            raise Phase4bError(f"no Phase 4b upload for arm {self.arm_norm}")

    def scaffold(self) -> dict[str, Any]:
        hp = self.hyperparams
        return {
            "arm": self.arm_norm,
            "seed": int(self.seed),
            "device": self.device,
            "precision": self.precision,
            "compile": {
                "torch_compile": bool(self.compile),
                "mode": "default" if self.compile else None,
            },
            "substrate": dict(self.substrate),
            "batch_size": int(self.batch_size),
            "grad_accum": int(self.grad_accum),
            "seq_len": self.seq_len,
            "effective_batch_tokens": self.effective_batch_tokens,
            "steps_per_task": self.per_task_steps,
            "max_steps": None if self.max_steps is None else int(self.max_steps),
            "total_planned_steps": self.total_planned_steps,
            "replay_ratio": self.resolved_replay_ratio,
            "replay_routing": self.resolved_replay_routing,
            "synth_train_mix": cl_data.SYNTH_TRAIN_MIX,
            "reset_optimizer": bool(hp["reset_optimizer"]),
            "top_k": self.resolved_top_k,
            "router_warmup": self.resolved_router_warmup,
            "slot_count": self.slot_count,
            "n_experts": int(hp["n_experts"]),
            "allocated_experts": self.allocated_experts,
            "rank": int(hp["rank"]),
            "lora_scale": float(hp["lora_scale"]),
            "max_eval_bytes": int(self.max_eval_bytes),
            "generation_recall": bool(self.generation_recall),
            "repetition_penalty": float(self.repetition_penalty),
            "eval_only": bool(self.eval_only),
            "tiny_model": bool(self.is_tiny),
            "run_dir": str(self.resolved_run_dir),
            "out": str(self.resolved_out),
        }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", default="B0", help="B0..B3")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p.add_argument("--precision", choices=pretrain.PRECISIONS, default="fp32")
    p.add_argument("--compile", action="store_true", dest="compile")
    p.add_argument(
        "--eval-compile",
        action="store_true",
        default=False,
        dest="eval_compile",
        help="opt in to torch.compile for ArmLogprobs evaluation (default: eager)",
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=None, help="alias for --steps-per-task")
    p.add_argument("--steps-per-task", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--replay", "--replay-ratio", dest="replay_ratio", type=float, default=None)
    p.add_argument(
        "--replay-routing", choices=("label", "free"), default=None,
        help="route replay documents by source label (label) or freely (free); "
             "default: B0/B1 label, B2/B3 free",
    )
    p.add_argument("--router-warmup", type=int, default=None)
    p.add_argument("--top-k", type=int, default=None, choices=(1, 2))
    p.add_argument("--slot-count", type=int, default=None)
    p.add_argument("--base-checkpoint", "--base-ckpt", "--base-tag",
                   dest="base_checkpoint", default=None)
    p.add_argument("--base-checkpoint-sha256", default=None,
                   help="expected 64-hex sha256 for a custom --base-checkpoint")
    p.add_argument("--allow-unverified-base", action="store_true",
                   help="opt in to load a custom --base-checkpoint without a "
                        "caller-supplied sha256")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--print-prereg-hash", action="store_true")
    p.add_argument("--max-eval-bytes", type=int, default=DEFAULT_MAX_EVAL_BYTES)
    p.add_argument("--generation-recall", action="store_true")
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=None)
    p.add_argument("--upload", action="store_true")
    p.add_argument("--tiny-model", action="store_true")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--eval-dir", default=None)
    p.add_argument("--eval-shift-dir", default=None)
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--json", action="store_true")
    return p


def config_from_args(args, parser: argparse.ArgumentParser) -> Phase4bConfig:
    if args.steps is not None and args.steps_per_task is not None and args.steps != args.steps_per_task:
        parser.error("--steps and --steps-per-task disagree")
    if args.steps is not None and args.smoke_steps is not None:
        parser.error("--steps and --smoke-steps are mutually exclusive")
    if args.steps_per_task is not None and args.smoke_steps is not None:
        parser.error("--steps-per-task and --smoke-steps are mutually exclusive")
    steps_per_task = (
        args.steps_per_task
        if args.steps_per_task is not None
        else (args.steps if args.steps is not None else DEFAULT_STEPS_PER_TASK)
    )
    cfg = Phase4bConfig(
        arm=args.arm,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
        compile=bool(args.compile),
        eval_compile=bool(getattr(args, "eval_compile", False)),
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        steps_per_task=steps_per_task,
        max_steps=args.max_steps,
        replay_ratio=args.replay_ratio,
        replay_routing=args.replay_routing,
        router_warmup=args.router_warmup,
        top_k=args.top_k,
        slot_count=args.slot_count,
        max_eval_bytes=args.max_eval_bytes,
        generation_recall=bool(args.generation_recall),
        repetition_penalty=float(args.repetition_penalty),
        eval_only=bool(args.eval_only),
        smoke_steps=args.smoke_steps,
        upload=bool(args.upload),
        tiny_model=bool(args.tiny_model),
        base_checkpoint=args.base_checkpoint,
        base_checkpoint_sha256=args.base_checkpoint_sha256,
        allow_unverified_base=bool(args.allow_unverified_base),
        data_dir=args.data_dir,
        eval_dir=args.eval_dir,
        eval_shift_dir=args.eval_shift_dir,
        run_dir=args.run_dir,
        out=args.out,
        write=not bool(args.no_write),
    )
    try:
        cfg.validate()
    except Phase4bError as exc:
        parser.error(str(exc))
    return cfg


# ---------------------------------------------------------------------------
# provenance / pre-registration
# ---------------------------------------------------------------------------
def git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:  # noqa: BLE001 - provenance is best-effort
        return "unknown"


def _probe_identities(cfg: Phase4bConfig) -> dict[str, Any]:
    return phase4a._probe_identities(cfg)


def _jsonable(value: Any) -> Any:
    return phase4a._jsonable(value)


def _json_hyperparams(arm: str) -> dict[str, Any]:
    hp = copy.deepcopy(moe_arms.ARM_HYPERPARAMS[arm])
    if isinstance(hp.get("betas"), tuple):
        hp["betas"] = list(hp["betas"])
    return hp


def prereg_payload(
    cfg: Phase4bConfig,
    corpus: cl_data.Phase4aCorpus | Mapping[str, Any],
    probes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Canonical pre-registration payload hashed by ``tmt3.config.hash_payload``."""
    if isinstance(corpus, cl_data.Phase4aCorpus):
        identity = corpus.file_identity()
        manifest_sha = corpus.manifest_sha256
        corpus_summary = corpus.summary()
        domain_split = {
            name: {
                "train_docs": len(corpus.tasks[name].train_docs),
                "eval_docs": len(corpus.tasks[name].eval_docs),
            }
            for name in TASK_ORDER
        }
        synth_eval_sha = corpus.file_info.get("synth_fact_eval.txt", {}).get("sha256")
    else:
        identity = dict(corpus)
        manifest_sha = identity.get("manifest_sha256")
        corpus_summary = dict(corpus)
        domain_split = {}
        synth_eval_sha = None
    selected = cfg.arm_norm
    hp = cfg.hyperparams
    param_counts = moe_arms.expected_param_counts(selected, cfg.substrate)
    spawn_cfg = dict(hp.get("spawn") or moe_arms.ARM_HYPERPARAMS["B3"]["spawn"])
    sleep_cfg = dict(hp.get("sleep") or moe_arms.ARM_HYPERPARAMS["B3"]["sleep"])
    payload = {
        "schema": PREREG_SCHEMA,
        "phase": "4b",
        "selected_arm": selected,
        "arms": {arm: _json_hyperparams(arm) for arm in moe_arms.ARMS},
        "arm_hyperparameters": _json_hyperparams(selected),
        "arm_parameter_arithmetic": param_counts,
        "matched_budget": {
            "steps": moe_arms.MATCHED_STEPS,
            "steps_per_task": moe_arms.STEPS_PER_TASK,
            "effective_batch_tokens": moe_arms.EFFECTIVE_BATCH_TOKENS,
            "tokens": moe_arms.MATCHED_TOKENS,
            "configs": ["T4 b8 x 1024", "rima b4 x accum 2 x 1024"],
            "note": (
                "every arm runs the same 1,800 optimizer steps and 14,745,600 "
                "tokens; --smoke-steps/--max-steps only shorten a plumbing run"
            ),
        },
        "data": {
            "manifest_sha256": manifest_sha,
            "corpus_identity_sha256": (
                corpus.file_identity_sha256()
                if isinstance(corpus, cl_data.Phase4aCorpus)
                else hash_payload(identity)
            ),
            "files": identity.get("files", {}),
            "byte_counts": identity.get("byte_counts", {}),
            "domain_split": domain_split,
            "summary": corpus_summary if isinstance(corpus, cl_data.Phase4aCorpus) else {},
            "never_train_or_index": [
                "T1_eval", "T2_eval", "T3_eval", "fw_retain_eval",
                "probes eval/eval_shift", "synth_fact_eval cards",
            ],
        },
        "schedule": {
            "tasks": list(TASK_ORDER),
            "steps_per_task": cfg.per_task_steps,
            "total_steps": cfg.total_planned_steps,
            "max_steps": None if cfg.max_steps is None else int(cfg.max_steps),
            "batch_size": int(cfg.batch_size),
            "grad_accum": int(cfg.grad_accum),
            "seq_len": cfg.seq_len,
            "effective_batch_tokens": cfg.effective_batch_tokens,
            "bytes_per_arm": cfg.total_planned_steps * cfg.effective_batch_tokens,
            "eval_points": list(EVAL_POINTS),
            "eval_schedule": "T0 before T1, then after each task T1/T2/T3",
        },
        "substrate": dict(cfg.substrate),
        "routing": {
            "granularity": "document",
            "pooled_context": "mean of the embedding output over the packed window",
            "mode": str(hp["routing"]),
            "top_k": cfg.resolved_top_k,
            "top_k_ablation": cfg.resolved_top_k == 2,
            "warmup_steps": cfg.resolved_router_warmup,
            "warmup_policy": "blend uniform -> learned linearly over warmup steps",
            "aux_loss": "switch: alpha * K * sum_i f_i * P_i",
            "aux_alpha": float(hp["aux_alpha"]),
            "capacity_factor": hp["capacity_factor"],
            "tie_break": "stable descending sort; exact ties keep the lower expert index",
            "replay_routing": cfg.resolved_replay_routing,
            "replay_routing_default": str(hp["replay_routing"]),
        },
        "experts": {
            "n_experts": int(hp["n_experts"]),
            "allocated_experts": cfg.allocated_experts,
            "rank": int(hp["rank"]),
            "alpha": float(hp["alpha"]),
            "scale": float(hp["lora_scale"]),
            "targets": list(moe_experts.lora_mod.LORA_TARGETS),
            "slot_count": cfg.slot_count,
            "resident_stack": True,
            "compile_safe": "static (K, ...) tensors, tensor-gather selection",
        },
        "spawn": {
            "enabled": selected in ("B3", "B3_FIXED", "B3_V2"),
            **spawn_cfg,
        },
        "sleep": {
            "enabled": selected in ("B3", "B3_FIXED", "B3_V2"),
            **sleep_cfg,
            "store": "append-only episodic slot store",
            "policy": (
                "trust-tier filter; clean win promotes, prior-task regression "
                "rolls back, unverified/inconclusive quarantines"
            ),
        },
        "evaluation": {
            "ruler": "tmt3.eval.ce_ruler.evaluate_ce",
            "max_eval_bytes": int(cfg.max_eval_bytes),
            "n_slices": int(cl_eval.DEFAULT_N_SLICES),
            "slice_bytes": int(cl_eval.DEFAULT_SLICE_BYTES),
            "probes": dict(probes or {}),
            "probe_sets": ["probes_eval", "probes_eval_shift"],
            "domain_eval_sets": ["T1_eval", "T2_eval", "T3_eval"],
            "retention_set": "fw_retain_eval",
            "synth_fact_eval": {
                "sha256": synth_eval_sha,
                "scoring": "teacher-forced CE over gold bytes, prompt + ' ' context",
                "breakdowns": ["kind", "domain"],
            },
            "ngram_baseline": {
                "sample_bytes_policy": (
                    f"deterministic bounded sample min({cl_eval.NGRAM_TRAIN_BYTES} B, corpus)"
                ),
                "sample_cap_bytes": int(cl_eval.NGRAM_TRAIN_BYTES),
            },
            "generation_recall": bool(cfg.generation_recall),
            "generation_repetition_penalty": float(cfg.repetition_penalty),
        },
        "optimizer_reset": {
            "reset_optimizer": bool(hp["reset_optimizer"]),
            "policy": "fresh AdamW at Phase 4b start; never load Phase 3 optimizer moments",
        },
        "compile": {
            "torch_compile": bool(cfg.compile),
            "mode": "default" if cfg.compile else None,
        },
        "device": cfg.device,
        "precision": cfg.precision,
        "seed": int(cfg.seed),
    }
    # Proto routing details are pinned only for the post-audit arms, so the
    # legacy B0-B3 payloads (and their hashes) stay byte-identical.
    if hp.get("proto") is not None:
        payload["routing"]["proto"] = dict(hp["proto"])
    if hp.get("expert_ranks") is not None:
        payload["experts"]["expert_ranks"] = [int(v) for v in hp["expert_ranks"]]
        payload["experts"]["expert_alphas"] = [
            float(v) for v in hp.get("expert_alphas") or ()
        ]
    return payload


def config_hash(
    cfg: Phase4bConfig,
    corpus: cl_data.Phase4aCorpus | Mapping[str, Any],
    probes: Mapping[str, Any] | None = None,
) -> str:
    return hash_payload(prereg_payload(cfg, corpus, probes))


def dry_run(cfg: Phase4bConfig) -> dict[str, Any]:
    corpus = cl_data.load_corpus(cfg.data_dir_path, verify_disjoint=True)
    probes = _probe_identities(cfg)
    payload = prereg_payload(cfg, corpus, probes)
    digest = hash_payload(payload)
    return {
        "schema": PREREG_SCHEMA,
        "arm": cfg.arm_norm,
        "seed": int(cfg.seed),
        "prereg_hash": digest,
        "prereg": payload,
        "resolved": cfg.scaffold(),
        "param_counts": payload["arm_parameter_arithmetic"],
        "corpus_summary": corpus.summary(),
        "probes": probes,
        "mode": {
            "dry_run": True,
            "tiny_model": bool(cfg.is_tiny),
            "torch_compile": bool(cfg.compile),
            "compile_mode": "default" if cfg.compile else None,
            "device": cfg.device,
            "precision": cfg.precision,
            "slot_count": cfg.slot_count,
        },
    }


def format_dry_run(result: Mapping[str, Any], *, hash_only: bool = False,
                   as_json: bool = False) -> str:
    if as_json:
        return json.dumps(_jsonable(result), indent=2, sort_keys=True)
    if hash_only:
        return f"prereg_hash = {result['prereg_hash']}"
    resolved = result["resolved"]
    counts = result["param_counts"]
    return "\n".join(
        [
            "phase4b dry-run",
            f"arm {result['arm']} seed {result['seed']}",
            f"prereg_hash = {result['prereg_hash']}",
            f"substrate {json.dumps(resolved['substrate'], sort_keys=True)}",
            f"steps_per_task {resolved['steps_per_task']} "
            f"total_planned_steps {resolved['total_planned_steps']} "
            f"effective_batch_tokens {resolved['effective_batch_tokens']}",
            f"replay_ratio {resolved['replay_ratio']} "
            f"replay_routing {resolved['replay_routing']} "
            f"top_k {resolved['top_k']} warmup {resolved['router_warmup']} "
            f"slots {resolved['slot_count']}",
            f"experts K={resolved['n_experts']} allocated={resolved['allocated_experts']} "
            f"rank {resolved['rank']}",
            f"param_counts {json.dumps(_jsonable(counts), sort_keys=True)}",
            f"out {resolved['out']}",
        ]
    )


# ---------------------------------------------------------------------------
# model assembly
# ---------------------------------------------------------------------------
def _resolve_device(device: str):
    torch = pretrain.torch
    if torch is None:
        raise Phase4bError("torch is not importable; set TMT_TORCH_SITE")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise Phase4bError("--device cuda requested but CUDA is not available")
    return torch.device(device)


def _normalize_base_checkpoint_sha256(value: Any) -> str:
    """Validate a caller-supplied expected sha256 (64 hex, normalized lower)."""
    text = str(value).strip()
    if len(text) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        raise Phase4bError(
            f"--base-checkpoint-sha256 must be a 64-hex sha256, got {value!r}"
        )
    return text.lower()


def _require_base_checkpoint_sha(cfg: Phase4bConfig) -> None:
    """Custom ``--base-checkpoint`` local files need an explicit expected
    sha256 (or the explicit ``--allow-unverified-base`` opt-in)."""
    if cfg.base_checkpoint_sha256 is not None:
        _normalize_base_checkpoint_sha256(cfg.base_checkpoint_sha256)
        return
    if cfg.allow_unverified_base:
        return
    raise Phase4bError(
        "custom --base-checkpoint requires --base-checkpoint-sha256 <sha256> "
        "or explicit opt-in via --allow-unverified-base"
    )


def _resolve_base_path(cfg: Phase4bConfig) -> str | None:
    if cfg.base_checkpoint is None:
        if cfg.is_tiny:
            return None
        base_ref: str | Path | None = cl_upload.BASE_TAG
    else:
        base_ref = cfg.base_checkpoint
    if isinstance(base_ref, str) and Path(base_ref).is_file():
        # Any local file on disk (even if named like a built-in alias) must
        # carry an explicit expected sha256 or explicit opt-in.
        _require_base_checkpoint_sha(cfg)
        return str(Path(base_ref))
    pinned_ref = (base_ref is None) or (str(base_ref) in cl_upload.BASE_ALIASES)
    if not pinned_ref and not cfg.is_tiny:
        raise Phase4bError(
            f"unpinned custom --base-checkpoint {base_ref!r} is not a local file "
            "and not in BASE_ALIASES; pass a local checkpoint path or a pinned alias"
        )
    resolved = cl_upload.resolve_base_checkpoint(
        base_ref,
        dest_dir=cfg.resolved_run_dir / "base",
        expected_sha256=(
            cl_upload.BASE_SHA256 if pinned_ref and not cfg.is_tiny else None
        ),
    )
    return str(resolved["path"])


def build_model(cfg: Phase4bConfig, device, *, base_path: str | None):
    """Assemble the base model, load weights and attach the arm's MoE stack."""
    torch = pretrain.torch
    if torch is None:
        raise Phase4bError("torch is not importable; set TMT_TORCH_SITE")
    pretrain_cfg = cl_train.build_pretrain_config(
        substrate=cfg.substrate,
        seq_len=cfg.seq_len,
        batch_size=int(cfg.batch_size),
        precision=cfg.precision,
        seed=int(cfg.seed),
        out_dir=str(cfg.resolved_run_dir),
    )
    model = cl_train.build_model(pretrain_cfg, device=device)
    base_info: dict[str, Any]
    if base_path is not None:
        base_ref = cfg.base_checkpoint
        is_local_file = base_ref is not None and Path(base_ref).is_file()
        is_pinned_base = (not is_local_file) and (
            base_ref is None or str(base_ref) in cl_upload.BASE_ALIASES
        )
        if is_pinned_base:
            if cfg.base_checkpoint_sha256 is not None:
                expected_sha = _normalize_base_checkpoint_sha256(
                    cfg.base_checkpoint_sha256
                )
            else:
                expected_sha = None if cfg.is_tiny else cl_upload.BASE_SHA256
            verify_sha = expected_sha is not None
        else:
            # Custom local --base-checkpoint: never self-attest the file's
            # own sha256; require the caller's expected sha or the opt-in.
            if cfg.base_checkpoint_sha256 is not None:
                expected_sha = _normalize_base_checkpoint_sha256(
                    cfg.base_checkpoint_sha256
                )
                verify_sha = True
            elif cfg.allow_unverified_base:
                expected_sha = None
                verify_sha = False
            else:
                raise Phase4bError(
                    "custom --base-checkpoint requires --base-checkpoint-sha256 "
                    "<sha256> or explicit opt-in via --allow-unverified-base"
                )
            if not Path(base_path).is_file():
                raise Phase4bError(
                    f"custom base checkpoint {base_path!r} is not a local file"
                )
        info = cl_train.load_base_weights(
            model,
            base_path,
            expected_sha256=expected_sha,
            verify_sha=verify_sha,
        )
        base_info = {
            "path": info["path"],
            "sha256": info["base_sha256"],
            "step": info["step"],
            "stream_pos": info["stream_pos"],
            "param_count": info["param_count"],
            "base_optimizer_state_loaded": False,
            "base_optimizer_entries_ignored": info["base_optimizer_entries_ignored"],
            "sha_verified": bool(expected_sha is not None and verify_sha),
        }
    elif cfg.is_tiny:
        base_info = {
            "path": None,
            "sha256": None,
            "source": "tiny_fresh_init",
            "seed": int(cfg.seed),
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "base_optimizer_state_loaded": False,
        }
    else:
        raise Phase4bError(
            "no base checkpoint resolved; pass --base-checkpoint PATH/HUB_TAG "
            "or use --tiny-model"
        )
    stack = moe_arms.build_arm_stack(
        model,
        cfg.arm_norm,
        seed=int(cfg.seed),
        top_k=cfg.resolved_top_k,
        slot_count=cfg.slot_count,
    )
    # Warmup is a runner knob; the arm table is the default.
    stack.router.config = stack.router.config.__class__(
        **{**stack.router.config.__dict__, "warmup_steps": cfg.resolved_router_warmup}
    )
    model.to(device)
    model.train()
    info = {
        "base": base_info,
        "pretrain_config": {
            "arm": pretrain_cfg.arm,
            "d_model": pretrain_cfg.d_model,
            "n_layers": pretrain_cfg.n_layers,
            "d_ff": pretrain_cfg.d_ff,
            "window": pretrain_cfg.window,
            "chunk": pretrain_cfg.chunk,
            "vocab": pretrain_cfg.vocab,
            "seq_len": pretrain_cfg.seq_len,
            "n_heads": int(pretrain_cfg.extras.get("n_heads", 8)),
        },
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "base_param_count": int(
            sum(p.numel() for n, p in model.named_parameters() if not n.startswith("moe."))
        ),
        "expert_param_count": int(stack.expert_parameter_count()),
        "expert_param_count_active": int(stack.active_expert_parameter_count()),
        "router_param_count": int(stack.router.num_parameters()),
        "moe_param_count": int(stack.num_parameters()),
        "stack": stack,
    }
    return model, pretrain_cfg, info


# ---------------------------------------------------------------------------
# labels for oracle / label-routed replay
# ---------------------------------------------------------------------------
def _prior_task_for_offsets(
    corpus: cl_data.Phase4aCorpus,
    stage_index: int,
    starts: np.ndarray,
    window_len: int,
) -> np.ndarray:
    """Which prior task a ``prior`` replay window came from (offset mapping)."""
    parts = [
        corpus.tasks[tuple(corpus.tasks)[i]].train_bytes for i in range(stage_index)
    ]
    data = b"\n\n".join(part for part in parts if part)
    if not data:
        return np.zeros(len(starts), dtype=np.int64)
    total = len(data)
    if total >= window_len:
        effective = np.asarray(starts, dtype=np.int64) % (total - window_len + 1)
    else:
        effective = np.asarray(starts, dtype=np.int64) % total
    bounds = np.cumsum([len(part) + 2 for part in parts])[:-1]
    return np.searchsorted(bounds, effective, side="right").astype(np.int64)


def document_labels(
    cfg: Phase4bConfig,
    stream: cl_data.StageStream,
    corpus: cl_data.Phase4aCorpus,
    *,
    step: int,
    stage_index: int,
) -> np.ndarray:
    """Per-document expert labels (-1 = route freely) for one optimizer step.

    ``oracle`` (B0) labels every document: task -> its domain expert, prior
    replay -> the source task expert, ``fw_replay``/``synth`` -> the shared
    expert 0.  ``label`` replay routing labels prior and fw_replay replay only
    (task documents stay free).  ``free`` labels nothing.
    """
    slots = int(cfg.batch_size) * int(cfg.grad_accum)
    base = int(step) * slots
    choices = stream.choices[base : base + slots]
    labels = np.full(slots, -1, dtype=np.int64)
    if int(cfg.hyperparams["n_experts"]) <= 1:
        # A single expert has nothing to route between.
        labels[:] = 0
        return labels
    oracle = cfg.arm_norm in ("B0", "B0_R64", "B0_ASYM")
    label_replay = oracle or cfg.resolved_replay_routing == "label"
    if oracle:
        labels[choices == 0] = 1 + int(stage_index)  # task -> its domain expert
        labels[choices == 1] = 0  # synth -> shared
        labels[choices == 2] = 0  # fw_replay -> shared
    elif label_replay:
        labels[choices == 2] = 0  # fw_replay -> shared
    prior_mask = choices == 3
    if label_replay and prior_mask.any():
        starts = stream.offsets["prior"][stream.ordinals[prior_mask]]
        prior_tasks = _prior_task_for_offsets(
            corpus, stage_index, starts, int(stream.window_len)
        )
        labels[prior_mask] = 1 + prior_tasks
    return labels


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
@dataclass
class _TrainState:
    optimizer: Any
    optimizer_report: dict[str, Any]
    params: list[Any]
    stack: Any
    spawner: Any = None
    store: Any = None
    global_step: int = 0
    grad_clip: float | None = None
    scaler: Any = None


def _forward_loss_moe(forward_model, inputs: np.ndarray, targets: np.ndarray, device, use_amp: bool):
    torch = pretrain.torch
    x = torch.from_numpy(np.asarray(inputs).astype(np.int64, copy=False)).to(device)
    y = torch.from_numpy(np.asarray(targets).astype(np.int64, copy=False)).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(use_amp)):
        logits = forward_model(x)
        flat = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
        )
        per_doc = flat.view(int(y.shape[0]), int(y.shape[1])).mean(dim=1)
        loss = flat.mean()
    return loss, per_doc


def _trust_tier_for_source(choice: int) -> str:
    # Task-stream windows are the pre-registered, ruler-verified corpus (T2);
    # replay/synth are auxiliary unverified pools (T1).
    return "T2" if int(choice) == 0 else "T1"


def _assert_scaler_fp32_params(optimizer) -> None:
    """GradScaler.unscale_ requires FP32 trainable grads; fail fast otherwise.

    LoRA adapters and the router are created as FP32 parameters; under
    autocast their GEMMs run in FP16 while backward writes FP32 grads.  If a
    trainable parameter were ever cast to FP16, ``unscale_`` would raise
    ``ValueError: Attempting to unscale FP16 gradients`` mid-step.
    """
    torch = pretrain.torch
    bad = [
        param
        for group in optimizer.param_groups
        for param in group["params"]
        if param.requires_grad and param.dtype != torch.float32
    ]
    if bad:
        dtypes = sorted({str(p.dtype) for p in bad})
        raise Phase4bError(
            "fp16-amp GradScaler requires FP32 trainable parameters so "
            f"unscale_ cannot hit FP16 grads; found {len(bad)} non-FP32 "
            f"parameter(s): {dtypes}"
        )


def _scaler_report(
    scaler, overflow_skips: int, scale_start: float | None
) -> dict[str, Any]:
    if scaler is None:
        return {
            "enabled": False,
            "overflow_skips": 0,
            "scale_start": None,
            "scale_end": None,
        }
    return {
        "enabled": True,
        "overflow_skips": int(overflow_skips),
        "scale_start": None if scale_start is None else float(scale_start),
        "scale_end": float(scaler.get_scale()),
    }


def _train_stage_moe(
    cfg: Phase4bConfig,
    model,
    forward_model,
    corpus: cl_data.Phase4aCorpus,
    state: _TrainState,
    *,
    stage_index: int,
    steps: int,
    device,
) -> dict[str, Any]:
    torch = pretrain.torch
    stage_name = TASK_ORDER[stage_index]
    stack = state.stack
    hp = cfg.hyperparams
    use_amp = bool(cfg.precision == "fp16-amp" and device.type == "cuda")
    scaler = state.scaler if use_amp else None
    if scaler is not None:
        _assert_scaler_fp32_params(state.optimizer)
    scale_start = float(scaler.get_scale()) if scaler is not None else None
    stream = cl_data.StageStream(
        corpus,
        stage_index=stage_index,
        steps=steps,
        batch_size=int(cfg.batch_size),
        grad_accum=int(cfg.grad_accum),
        seq_len=int(cfg.seq_len),
        seed=int(cfg.seed),
        replay_ratio=cfg.resolved_replay_ratio,
        prior_replay_ratio=0.0,
        synth_ratio=cl_data.SYNTH_TRAIN_MIX,
    )
    if steps <= 0:
        return {
            "stage": stage_name,
            "stage_index": int(stage_index),
            "steps": 0,
            "steps_completed": 0,
            "mix": dict(stream.effective_mix),
            "source_counts": stream.counts_for_steps(0, 0),
            "loss": None,
            "loss_tail": [],
            "aux_loss_mean": 0.0,
            "router": {},
            "spawn_events": [],
            "tok_per_s": 0.0,
            "elapsed_s": 0.0,
            "skipped_steps": 0,
            "tokens": 0,
            "key_extract_ms": 0.0,
            "key_extract_ms_per_step": 0.0,
            "proto_assign_ms": 0.0,
            "proto_assign_ms_per_step": 0.0,
            "peak_vram_mib": 0.0,
            "scaler": _scaler_report(scaler, 0, scale_start),
        }
    optimizer = state.optimizer
    params = state.params
    grad_clip = float(state.grad_clip if state.grad_clip is not None else hp["grad_clip"])
    model.train()
    micro_batch = int(cfg.batch_size)
    grad_accum = int(cfg.grad_accum)
    skipped_steps = 0
    overflow_skips = 0
    completed_step_indices: list[int] = []
    losses: list[float] = []
    aux_values: list[float] = []
    tokens_this_stage = 0
    start_time = time.perf_counter()
    n_experts = stack.n_experts
    router_stats: dict[str, Any] = {
        "step_count": 0,
        "assignment_counts": [0] * n_experts,
        "mean_prob_sums": [0.0] * n_experts,
        "dropped_fraction": [],
        "warmup_lambda": [],
        "capacity": None,
    }
    spawn_events: list[dict[str, Any]] = []
    proto = bool(getattr(stack.router, "is_proto", False))
    source_routing = {name: [0] * n_experts for name in cl_data.SOURCE_ORDER}
    source_totals = {name: 0 for name in cl_data.SOURCE_ORDER}
    key_extract_s = 0.0
    proto_assign_s = 0.0
    key_extract_calls = 0
    proto_assign_calls = 0
    cuda_active = bool(
        device.type == "cuda" and torch.cuda.is_available()
    )
    if cuda_active:
        torch.cuda.reset_peak_memory_stats()
    for local_step in range(int(steps)):
        inputs, targets = stream.batch_for_step(local_step)
        labels = document_labels(
            cfg, stream, corpus, step=local_step, stage_index=stage_index
        )
        stack.set_step(state.global_step)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        aux_total = 0.0
        doc_losses: list[float] = []
        doc_experts: list[int] = []
        doc_bytes: list[bytes] = []
        step_keys: list[Any] = []
        selected_union: set[int] = set()
        finite = True
        unscaled = False
        for micro in range(grad_accum):
            lo = micro * micro_batch
            hi = lo + micro_batch
            if proto:
                # Extra frozen-base forward: keys never drift with the adapter
                # state (adapters are inactive during this pass).
                ids = torch.from_numpy(
                    np.asarray(inputs[lo:hi]).astype(np.int64, copy=False)
                ).to(device)
                slot_base = local_step * micro_batch * grad_accum + lo
                micro_sources = [
                    cl_data.SOURCE_ORDER[int(choice)]
                    for choice in stream.choices[slot_base : slot_base + micro_batch]
                ]
                t0 = time.perf_counter()
                keys = stack.extract_keys(model, ids)
                t1 = time.perf_counter()
                stack.proto_assign(
                    keys, stage=stage_name, step=state.global_step,
                    source=micro_sources,
                )
                t2 = time.perf_counter()
                key_extract_s += t1 - t0
                proto_assign_s += t2 - t1
                key_extract_calls += 1
                proto_assign_calls += 1
                step_keys.append(keys.detach())
            stack.set_labels(torch.from_numpy(labels[lo:hi]))
            loss, per_doc = _forward_loss_moe(
                forward_model, inputs[lo:hi], targets[lo:hi], device, use_amp
            )
            aux = stack.pop_aux_loss()
            if not bool(torch.isfinite(loss).item()):
                finite = False
                break
            total_loss = loss + aux
            if scaler is not None:
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()
            step_loss += float(loss.detach().cpu().item())
            aux_total += float(aux.detach().cpu().item())
            doc_losses.extend(float(v) for v in per_doc.detach().cpu().tolist())
            routing = stack.last_router_output()
            doc_experts.extend(int(v) for v in routing.top_idx[:, 0].detach().cpu().tolist())
            doc_bytes.extend(
                np.asarray(inputs[lo:hi][i], dtype=np.uint8).tobytes()
                for i in range(int(inputs[lo:hi].shape[0]))
            )
            if stack.slots is not None:
                selected_union.update(int(s) for s in stack.slots.last_slots)
            else:
                selected_union.update(int(v) for v in routing.top_idx.detach().reshape(-1).tolist())
        if state.spawner is not None and finite:
            spawn_keys = torch.cat(step_keys, dim=0) if step_keys else None
            events = state.spawner.observe(
                doc_losses,
                stage=stage_name,
                step=state.global_step,
                keys=spawn_keys,
            )
            spawn_events.extend(event.to_dict() for event in events)
        if state.store is not None and finite:
            slot_assignment = (
                list(stack.slots.assignment) if stack.slots is not None else None
            )
            surprises = (
                state.spawner.last_surprises
                if state.spawner is not None and len(state.spawner.last_surprises) == len(doc_losses)
                else [0.0] * len(doc_losses)
            )
            for doc_index, doc_loss in enumerate(doc_losses):
                expert = int(doc_experts[doc_index])
                if slot_assignment is not None:
                    expert = int(slot_assignment[expert] if slot_assignment[expert] is not None else 0)
                choice = int(stream.choices[local_step * micro_batch * grad_accum + doc_index])
                state.store.add(
                    stage=stage_name,
                    step=state.global_step,
                    expert_id=expert,
                    source=cl_data.SOURCE_ORDER[choice],
                    loss_bpb=doc_loss / LN2,
                    surprise_bpb=float(surprises[doc_index]),
                    trust_tier=_trust_tier_for_source(choice),
                    payload_sha256=hashlib.sha256(doc_bytes[doc_index]).hexdigest(),
                )
        if finite and doc_experts:
            # Per-source routing histogram (task / fw_replay / synth), split
            # from the mixed stream so balance can be read per source.
            for doc_index, expert in enumerate(doc_experts):
                choice = int(
                    stream.choices[local_step * micro_batch * grad_accum + doc_index]
                )
                source_name = cl_data.SOURCE_ORDER[choice]
                source_totals[source_name] += 1
                if 0 <= int(expert) < len(source_routing[source_name]):
                    source_routing[source_name][int(expert)] += 1
        if finite and scaler is not None:
            scaler.unscale_(optimizer)
            unscaled = True
        if finite and not phase4a._grads_finite(params):
            finite = False
        if not finite:
            skipped_steps += 1
            if scaler is not None:
                overflow_skips += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and unscaled:
                # unscale_ recorded the non-finite grads; update() resets the
                # per-optimizer scaler state and backs off the scale.
                scaler.update()
            continue
        stack.protect_unselected(optimizer, selected=selected_union)
        try:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        finally:
            stack.restore_unselected(optimizer)
        completed_step_indices.append(int(local_step))
        losses.append(step_loss / float(grad_accum))
        aux_values.append(aux_total / float(grad_accum))
        tokens_this_stage += micro_batch * grad_accum * int(cfg.seq_len)
        snapshot = stack.last_router_stats()
        if snapshot:
            router_stats["step_count"] += 1
            for expert, count in enumerate(snapshot["assignment_counts"]):
                router_stats["assignment_counts"][expert] += int(count)
            for expert, prob in enumerate(snapshot["mean_prob"]):
                router_stats["mean_prob_sums"][expert] += float(prob)
            router_stats["dropped_fraction"].append(float(snapshot["dropped_fraction"]))
            router_stats["warmup_lambda"].append(float(snapshot["warmup_lambda"]))
            router_stats["capacity"] = snapshot["capacity"]
        state.global_step += 1
    elapsed = time.perf_counter() - start_time
    step_count = max(1, router_stats["step_count"])
    router_report = {
        "assignment_counts": router_stats["assignment_counts"],
        "assignment_fraction": [
            v / max(1, sum(router_stats["assignment_counts"]))
            for v in router_stats["assignment_counts"]
        ],
        "mean_prob": [v / step_count for v in router_stats["mean_prob_sums"]],
        "dropped_fraction_mean": (
            float(np.mean(router_stats["dropped_fraction"]))
            if router_stats["dropped_fraction"] else 0.0
        ),
        "warmup_lambda_last": (
            router_stats["warmup_lambda"][-1] if router_stats["warmup_lambda"] else 1.0
        ),
        "capacity": router_stats["capacity"],
        "active_experts": stack.active_expert_count(),
        "dead_experts": [
            e for e, c in enumerate(router_stats["assignment_counts"]) if c == 0
        ],
        "router_entropy": _assignment_entropy(router_stats["assignment_counts"]),
        "source_routing": {
            name: {
                "counts": list(source_routing[name]),
                "fractions": [
                    v / source_totals[name] if source_totals[name] else 0.0
                    for v in source_routing[name]
                ],
                "total": int(source_totals[name]),
            }
            for name in cl_data.SOURCE_ORDER
        },
        "proto": stack.proto_report() if proto else None,
    }
    completed_steps = max(1, int(steps - skipped_steps))
    key_extract_ms = key_extract_s * 1000.0
    proto_assign_ms = proto_assign_s * 1000.0
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        if cuda_active else 0.0
    )
    return {
        "stage": stage_name,
        "stage_index": int(stage_index),
        "steps": int(steps),
        "steps_completed": int(steps - skipped_steps),
        "mix": dict(stream.effective_mix),
        "source_counts": (
            actual_source_counts(stream, completed_step_indices)
            if skipped_steps > 0
            else stream.counts_for_steps(0, steps)
        ),
        "loss": float(np.mean(losses)) if losses else None,
        "loss_tail": losses[-10:],
        "aux_loss_mean": float(np.mean(aux_values)) if aux_values else 0.0,
        "router": router_report,
        "spawn_events": spawn_events,
        "tok_per_s": (float(tokens_this_stage) / elapsed) if elapsed > 0 else 0.0,
        "elapsed_s": float(elapsed),
        "skipped_steps": int(skipped_steps),
        "tokens": int(tokens_this_stage),
        "key_extract_ms": float(key_extract_ms),
        "key_extract_ms_per_step": float(key_extract_ms / completed_steps),
        "proto_assign_ms": float(proto_assign_ms),
        "proto_assign_ms_per_step": float(proto_assign_ms / completed_steps),
        "key_extract_calls": int(key_extract_calls),
        "proto_assign_calls": int(proto_assign_calls),
        "peak_vram_mib": float(peak_vram_mib),
        "scaler": _scaler_report(scaler, overflow_skips, scale_start),
    }


# ---------------------------------------------------------------------------
# evaluation (reuses the Phase 4a helpers; oracle labels per eval set)
# ---------------------------------------------------------------------------
def actual_source_counts(stream, step_indices: Sequence[int]) -> dict[str, int]:
    """Count stream sources over only the completed (non-skipped) step indices."""
    counts = {name: 0 for name in cl_data.SOURCE_ORDER}
    slots_per_step = int(stream.batch_size) * int(getattr(stream, "grad_accum", 1))
    for step_idx in step_indices:
        lo = int(step_idx) * slots_per_step
        hi = lo + slots_per_step
        for choice in stream.choices[lo:hi]:
            counts[cl_data.SOURCE_ORDER[int(choice)]] += 1
    return counts


def validate_eval_package(
    pkg,
    cfg: Phase4bConfig,
    *,
    path: Path | str | None = None,
    expected_core_version_hash: str | None = None,
) -> None:
    """Validate an eval-only adapter package matches ``cfg`` (arm/seed/core hash)."""
    expected_tag = moe_upload.expected_phase4b_tag(cfg.arm_norm, int(cfg.seed))
    where = path or getattr(pkg, "source_path", "<unknown>")
    pkg_tag = getattr(pkg, "tag", None)
    if pkg_tag is None or not str(pkg_tag).strip():
        raise ValueError(
            f"eval-only adapter package {where} has no tag; expected {expected_tag!r} "
            f"(arm={cfg.arm_norm}, seed={int(cfg.seed)})"
        )
    if str(pkg_tag) != str(expected_tag):
        raise ValueError(
            f"eval-only adapter package {where} "
            f"tag {pkg_tag!r} != expected {expected_tag!r} "
            f"(arm={cfg.arm_norm}, seed={int(cfg.seed)})"
        )
    pkg_core = getattr(pkg, "core_version_hash", None)
    if expected_core_version_hash is not None:
        if pkg_core is None or not str(pkg_core).strip():
            raise ValueError(
                f"eval-only adapter package {where} is missing core_version_hash; "
                f"expected {expected_core_version_hash!r}"
            )
        if str(pkg_core) != str(expected_core_version_hash):
            raise ValueError(
                f"eval-only adapter package {where} "
                f"core_version_hash {pkg_core!r} != expected {expected_core_version_hash!r}"
            )


def _proto_eval_policy(
    cfg: Phase4bConfig, stack, model, data: bytes, device, *,
    timing: dict[str, float] | None = None,
):
    """Pin one proto expert for an eval set from its frozen-base keys.

    Eval runs one slice at a time (``B=1``), so a single-element ``proto_idx``
    covers every slice of the set.  The bank is read-only here (``update=
    False``): evaluation never mutates the centroids.
    """
    if not getattr(stack.router, "is_proto", False) or not data:
        return None
    torch = pretrain.torch
    seq = int(cfg.seq_len)
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if raw.size >= seq:
        n = min(8, max(1, raw.size // seq))
        chunk = raw[: n * seq].reshape(n, seq)
    else:
        chunk = raw[None, :]
    ids = torch.from_numpy(chunk.astype(np.int64, copy=False)).to(device)
    t0 = time.perf_counter()
    if getattr(cfg, "route_prefix_len", None) is not None:
        ids = ids[:, :cfg.route_prefix_len]
    keys = stack.extract_keys(model, ids)
    t1 = time.perf_counter()
    idx = stack.proto_assign(keys, update=False).reshape(-1)
    t2 = time.perf_counter()
    if timing is not None:
        timing["key_extract_ms"] = float(timing.get("key_extract_ms", 0.0)) + (t1 - t0) * 1000.0
        timing["proto_assign_ms"] = float(timing.get("proto_assign_ms", 0.0)) + (t2 - t1) * 1000.0
    counts = torch.bincount(idx, minlength=int(stack.n_experts))
    slot = int(counts.argmax().item())
    if hasattr(stack.router, "pin_proto_slot"):
        stack.router.pin_proto_slot(slot, device=device)
    else:
        stack.router._proto_idx = torch.tensor(
            [[slot]], dtype=torch.long, device=device
        )
    return slot


def _safe_eval_batch_size(cfg: Phase4bConfig, stack, device) -> int:
    """Restrict batched eval strictly to routing modes invariant to B > 1.

    Batched eval is enabled on CUDA only for dense/base models, single-expert
    arms (B1), pinned oracle arms (B0/B0_R64/B0_ASYM), and explicitly pinned
    dropless proto evaluation.  Warmup round-robin (B2) and capacity-limited
    or stateful spawn/sleep arms (B3, B3_FIXED, B3_V2) are forced to B=1.
    """
    if getattr(device, "type", "cpu") != "cuda":
        return 1
    req = max(1, int(cfg.batch_size))
    if req <= 1:
        return 1
    if stack is None:
        return req
    router = getattr(stack, "router", None)
    if router is None:
        return req
    rcfg = getattr(router, "config", None)
    if rcfg is not None:
        if getattr(rcfg, "capacity_factor", None) is not None:
            return 1
        if int(getattr(rcfg, "warmup_steps", 0) or 0) > 0:
            return 1
    arm = str(getattr(cfg, "arm_norm", "")).upper()
    if arm in ("B2", "B3", "B3_FIXED", "B3_V2"):
        return 1
    if bool(getattr(router, "is_proto", False)):
        return req
    if int(getattr(stack, "n_experts", 1) or 1) <= 1:
        return req
    if arm in ("B0", "B0_R64", "B0_ASYM"):
        return req
    return 1


def evaluate_stage_moe(
    cfg: Phase4bConfig,
    corpus: cl_data.Phase4aCorpus,
    model,
    stack,
    device,
    *,
    all_train_bytes: bytes | None = None,
    ngram_sample: bytes | None = None,
    n_slices: int = cl_eval.DEFAULT_N_SLICES,
    ruler_version: int = 2,
    stage_eval_cache=None,
) -> dict[str, Any]:
    was_training = bool(model.training)
    model.eval()
    try:
        return _evaluate_stage_moe_impl(
            cfg, corpus, model, stack, device,
            all_train_bytes=all_train_bytes,
            ngram_sample=ngram_sample,
            n_slices=n_slices,
            ruler_version=ruler_version,
            stage_eval_cache=stage_eval_cache,
        )
    finally:
        model.train(was_training)


def _evaluate_stage_moe_impl(
    cfg: Phase4bConfig,
    corpus: cl_data.Phase4aCorpus,
    model,
    stack,
    device,
    *,
    all_train_bytes: bytes | None = None,
    ngram_sample: bytes | None = None,
    n_slices: int = cl_eval.DEFAULT_N_SLICES,
    ruler_version: int = 2,
    stage_eval_cache=None,
) -> dict[str, Any]:
    """Full primary (+ optional generation) eval at one stage.

    Identical to :func:`run_phase4_cl.evaluate_stage` except that a B0 oracle
    run sets the expert label per eval set (T_i_eval -> expert i, probes and
    retention -> shared) before scoring it.
    """
    if all_train_bytes is None:
        all_train_bytes = corpus.all_training_bytes()
    if ngram_sample is None:
        ngram_sample = cl_eval.corpus_sample_bytes(
            all_train_bytes, cl_eval.NGRAM_TRAIN_BYTES
        )
    amp = bool(cfg.precision == "fp16-amp" and device.type == "cuda")
    eval_block = max(int(cfg.seq_len), 256)
    # Restrict batched eval strictly to safe B>1-invariant routing modes on CUDA.
    # Force B=1 for B2 warmup, B3 capacity-limited/stateful arms, and CPU (#78).
    eval_batch_size = _safe_eval_batch_size(cfg, stack, device)
    adapter = cl_eval.ArmLogprobs(
        model,
        block=eval_block,
        device=device,
        amp=amp,
        compile=bool(getattr(cfg, "eval_compile", False)),
        batch_size=eval_batch_size,
    )
    if stage_eval_cache is not None:
        from tmt3.cl.eval_dedup import StageCECacheAdapter
        adapter = StageCECacheAdapter(adapter, stage_eval_cache, stack, model)
    oracle = cfg.arm_norm in ("B0", "B0_R64", "B0_ASYM")
    point: dict[str, Any] = {}
    eval_proto_timing: dict[str, float] = {
        "key_extract_ms": 0.0, "proto_assign_ms": 0.0,
    }

    def policy(expert: int) -> None:
        stack.set_label_policy(expert if oracle else -1)

    probe_blobs: dict[str, dict[str, bytes]] = {}
    for set_name, path in (
        ("probes_eval", cfg.eval_dir_path),
        ("probes_eval_shift", cfg.eval_shift_dir_path),
    ):
        if not Path(path).exists():
            point[set_name] = {
                "status": "SKIPPED",
                "path_name": Path(path).name,
                "reason": f"probe path does not exist: {path}",
            }
            continue
        policy(0)
        blobs = phase4a._load_probe_blobs(Path(path), cfg.max_eval_bytes)
        probe_blobs[set_name] = blobs
        routed = _proto_eval_policy(
            cfg, stack, model, b"".join(blobs.values()), device,
            timing=eval_proto_timing,
        )
        result = phase4a._eval_ce_for_set(
            adapter,
            blobs,
            all_train_bytes=all_train_bytes,
            ngram_sample=ngram_sample,
            max_eval_bytes=cfg.max_eval_bytes,
            n_slices=n_slices,
            ruler_version=ruler_version,
        )
        result["path_name"] = Path(path).name
        result["files"] = sorted(blobs)
        result["routed_expert"] = routed
        point[set_name] = result

    for index, task in enumerate(getattr(corpus, "tasks", None) or cl_data.TASK_NAMES):
        policy(1 + index)
        routed = _proto_eval_policy(
            cfg, stack, model, corpus.task_eval_bytes(task), device,
            timing=eval_proto_timing,
        )
        result = phase4a._eval_ce_for_set(
            adapter,
            {task: corpus.task_eval_bytes(task)},
            all_train_bytes=all_train_bytes,
            ngram_sample=ngram_sample,
            max_eval_bytes=cfg.max_eval_bytes,
            n_slices=n_slices,
            ruler_version=ruler_version,
        )
        if result.get("status") == "MEASURED":
            point[f"{task}_eval"] = {
                "status": "MEASURED",
                "bpb": (result.get("per_domain_bpb") or {}).get(task),
                "se_bpb": (result.get("per_domain_se_bpb") or {}).get(task),
                "nats_per_byte": (result.get("per_domain_nats_per_byte") or {}).get(task),
                "se": (result.get("per_domain_se_nats_per_byte") or {}).get(task),
                "n_slices": result.get("n_slices"),
                "n_bytes": result.get("n_bytes"),
                "bounds": (result.get("bounds") or {}).get(task),
                "ngram_baseline_bpb": (
                    result.get("ngram_baseline_bpb") or {}
                ).get(task),
                "ngram_train_bytes": result.get("ngram_train_bytes"),
                "ngram_baseline_policy": result.get("ngram_baseline_policy"),
                "overlap_guard": result.get("overlap_guard"),
                "overlap_guard_bytes": result.get("overlap_guard_bytes"),
                "routed_label": 1 + index if oracle else None,
                "routed_expert": routed,
            }
        else:
            point[f"{task}_eval"] = {
                "status": result.get("status", "FAILED"),
                "reason": result.get("reason"),
            }

    policy(0)
    fw_retain_routed = _proto_eval_policy(
        cfg, stack, model, corpus.fw_retain_bytes, device,
        timing=eval_proto_timing,
    )
    is_proto = bool(getattr(stack.router, "is_proto", False))
    fw_retain_idx = stack.router._proto_idx if is_proto else None
    fw_retain_pinned = bool(getattr(stack.router, "_proto_idx_pinned", False)) if is_proto else False
    retention_result = phase4a._eval_ce_for_set(
        adapter,
        {"fw_retain_eval": corpus.fw_retain_bytes},
        all_train_bytes=all_train_bytes,
        ngram_sample=ngram_sample,
        max_eval_bytes=cfg.max_eval_bytes,
        n_slices=n_slices,
        ruler_version=ruler_version,
    )
    retention_result["files"] = ["fw_retain_eval.txt"]
    retention_result["routed_expert"] = fw_retain_routed
    point["fw_retain_eval"] = retention_result

    # Eval-only secondary diagnostics: score the probe sets through the
    # fw_retain slot without changing the primary probes_eval routing above.
    if is_proto:
        for set_name, path in (
            ("probes_eval", cfg.eval_dir_path),
            ("probes_eval_shift", cfg.eval_shift_dir_path),
        ):
            if not Path(path).exists() or set_name not in probe_blobs:
                continue
            if (
                bool(getattr(stack.router, "is_proto", False))
                and int(stack.config.top_k) == 1
                and not bool(model.training)
                and getattr(adapter, "retrieval", None) is None
                and fw_retain_routed is not None
                and fw_retain_routed == point[set_name].get("routed_expert")
                and point[set_name].get("status") == "MEASURED"
            ):
                diagnostic = copy.deepcopy(point[set_name])
                diagnostic["routed_expert"] = fw_retain_routed
                diagnostic["routing_policy"] = "fw_retain_slot_diagnostic"
                if stage_eval_cache is not None:
                    stage_eval_cache.fw_probe_reuses += 1
            else:
                prev_idx = stack.router._proto_idx
                prev_pinned = bool(getattr(stack.router, "_proto_idx_pinned", False))
                try:
                    stack.router._proto_idx = fw_retain_idx
                    if hasattr(stack.router, "_proto_idx_pinned"):
                        stack.router._proto_idx_pinned = fw_retain_pinned
                    try:
                        diagnostic = phase4a._eval_ce_for_set(
                            adapter,
                            probe_blobs[set_name],
                            all_train_bytes=all_train_bytes,
                            ngram_sample=ngram_sample,
                            max_eval_bytes=cfg.max_eval_bytes,
                            n_slices=n_slices,
                            ruler_version=ruler_version,
                        )
                    except Exception as exc:  # noqa: BLE001
                        diagnostic = {
                            "status": "FAILED",
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                finally:
                    stack.router._proto_idx = prev_idx
                    if hasattr(stack.router, "_proto_idx_pinned"):
                        stack.router._proto_idx_pinned = prev_pinned
                diagnostic["path_name"] = Path(path).name
                diagnostic["files"] = sorted(probe_blobs[set_name])
                diagnostic["routed_expert"] = fw_retain_routed
                diagnostic["routing_policy"] = "fw_retain_slot_diagnostic"
            point[f"{set_name}_fw_slot"] = diagnostic

    # Route synth_fact_eval through its own proto slot *before* scoring (the
    # previous code scored with fw_retain's stale _proto_idx and only logged
    # the synth slot afterwards).  Restore _proto_idx even if scoring fails.
    synth_prev_idx = stack.router._proto_idx if is_proto else None
    synth_prev_pinned = bool(getattr(stack.router, "_proto_idx_pinned", False)) if is_proto else False
    synth_routed = None
    try:
        if is_proto:
            synth_routed = _proto_eval_policy(
                cfg, stack, model, corpus.synth_eval_file_bytes, device,
                timing=eval_proto_timing,
            )
        try:
            point["synth_fact_eval"] = cl_eval.score_synth_fact_eval(
                adapter,
                corpus.synth_eval_cards,
                corpus.synth_eval_queries,
                train_data=all_train_bytes,
                check_overlap=True,
            )
        except Exception as exc:  # noqa: BLE001
            point["synth_fact_eval"] = {
                "status": "FAILED",
                "reason": f"{type(exc).__name__}: {exc}",
            }
    finally:
        if is_proto:
            stack.router._proto_idx = synth_prev_idx
            if hasattr(stack.router, "_proto_idx_pinned"):
                stack.router._proto_idx_pinned = synth_prev_pinned
    if is_proto and isinstance(point.get("synth_fact_eval"), dict):
        point["synth_fact_eval"]["routed_expert"] = synth_routed

    if cfg.generation_recall:
        try:
            cases = cl_eval.synth_generation_cases(corpus.synth_eval_queries)
            cases.extend(cl_eval.short_domain_prompt_cases(corpus))
            point["generation_recall"] = cl_eval.evaluate_generation_recall(
                model,
                cases,
                device=device,
                repetition_penalty=float(cfg.repetition_penalty),
            )
        except Exception as exc:  # noqa: BLE001
            point["generation_recall"] = {
                "status": "FAILED",
                "reason": f"{type(exc).__name__}: {exc}",
            }
    if getattr(stack.router, "is_proto", False):
        point["proto_eval_timing_ms"] = dict(eval_proto_timing)
    stack.set_label_policy(-1)
    return point


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run_phase4b(cfg: Phase4bConfig) -> dict[str, Any]:
    cfg.validate()
    started_at = time.perf_counter()
    device = _resolve_device(cfg.device)
    corpus = cl_data.load_corpus(cfg.data_dir_path, verify_disjoint=True)
    probes = _probe_identities(cfg)
    prereg = prereg_payload(cfg, corpus, probes)
    prereg_hash = hash_payload(prereg)

    base_path = _resolve_base_path(cfg)
    model, pretrain_cfg, model_info = build_model(cfg, device, base_path=base_path)
    stack = model_info["stack"]
    arm = cfg.arm_norm

    optimizer = None
    optimizer_report: dict[str, Any] = {
        "trainable": False, "optimizer": None, "reset_optimizer": False,
        "fresh_optimizer": False, "state_entries_before_step": 0,
        "moments_zero": True, "param_count": 0, "param_elements": 0,
        "lr": None, "weight_decay": None, "grad_clip": None, "betas": None,
        "fused": False,
    }
    params: list[Any] = []
    scaler = None
    if not cfg.eval_only:
        optimizer, optimizer_report = moe_arms.build_moe_optimizer(stack, arm)
        optimizer_report["adamw_state_no_phase3_moments"] = True
        optimizer_report["base_optimizer_state_loaded"] = False
        params = [
            param
            for group in optimizer.param_groups
            for param in group["params"]
        ]
        if cfg.precision == "fp16-amp" and device.type == "cuda":
            try:
                scaler = phase4a.torch_amp_grad_scaler()
            except Exception as exc:  # noqa: BLE001 - fail fast, never silent FP32
                raise Phase4bError(
                    f"GradScaler initialization failed under fp16-amp: {exc}"
                ) from exc
            _assert_scaler_fp32_params(optimizer)

    # -- optional adapter package for eval-only resume ---------------------
    loaded_package = None
    if cfg.eval_only:
        adapter_dir = cfg.resolved_run_dir / "adapters"
        candidates = sorted(adapter_dir.glob("*.npz")) if adapter_dir.is_dir() else []
        if candidates:
            loaded_package = moe_package.load_adapter_package(candidates[-1])
            # The package must match the live base model, so pin the
            # expected core_version_hash computed from that model.
            expected_core_version_hash = moe_experts.compute_core_version_hash(model)
            validate_eval_package(
                loaded_package,
                cfg,
                path=candidates[-1],
                expected_core_version_hash=expected_core_version_hash,
            )
            moe_package.apply_adapter_package(stack, loaded_package)

    # -- B3 wake/sleep components -----------------------------------------
    spawner = None
    store = None
    consolidator = None
    if arm in ("B3", "B3_FIXED", "B3_V2") and not cfg.eval_only:
        spawn_cfg = moe_spawn.SpawnConfig(**dict(cfg.hyperparams["spawn"]))
        spawner = moe_spawn.SurpriseSpawner(spawn_cfg, stack, seed=int(cfg.seed))
        store = moe_sleep.EpisodicSlotStore()
        consolidator = moe_sleep.SleepConsolidator(
            stack, store, moe_sleep.SleepConfig(**dict(cfg.hyperparams["sleep"]))
        )

    training_state = _TrainState(
        optimizer=optimizer,
        optimizer_report=optimizer_report,
        params=params,
        stack=stack,
        spawner=spawner,
        store=store,
        grad_clip=float(cfg.hyperparams["grad_clip"]),
        scaler=scaler,
    )

    all_train_bytes = corpus.all_training_bytes()
    ngram_sample = cl_eval.corpus_sample_bytes(
        all_train_bytes, cl_eval.NGRAM_TRAIN_BYTES
    )

    forward_model = model
    if cfg.compile:
        torch = pretrain.torch
        forward_model = torch.compile(model, mode="default")
    torch = pretrain.torch
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    eval_points: dict[str, Any] = {}
    stages_done: dict[str, Any] = {}
    sleep_reports: dict[str, Any] = {}
    skipped_steps_total = 0
    tokens_trained = 0
    training_seconds = 0.0
    saved_packages: list[dict[str, Any]] = []

    # -- T0 evaluation -----------------------------------------------------
    eval_points["T0"] = evaluate_stage_moe(
        cfg, corpus, model, stack, device,
        all_train_bytes=all_train_bytes, ngram_sample=ngram_sample,
    )

    if cfg.eval_only:
        derived = cl_eval.compute_derived_metrics(eval_points)
        artifact = _assemble_artifact(
            cfg, corpus, probes, prereg, prereg_hash, model_info,
            optimizer_report=optimizer_report, stages_done=stages_done,
            eval_points=eval_points, derived=derived,
            sleep_reports=sleep_reports, spawner=spawner,
            skipped_steps_total=0, training_seconds=0.0,
            elapsed_seconds=time.perf_counter() - started_at,
            tokens_trained=0, checkpoints=saved_packages,
            package_loaded=loaded_package is not None,
            status="EVAL_ONLY",
        )
        _write_artifact(cfg, artifact)
        return artifact

    # -- three task stages -------------------------------------------------
    previous_point_label = "T0"
    for stage_index, stage_name in enumerate(TASK_ORDER):
        stage_label = f"after_{stage_name}"
        remaining = (
            None if cfg.max_steps is None
            else max(0, int(cfg.max_steps) - int(training_state.global_step))
        )
        planned = int(cfg.per_task_steps)
        stage_steps = planned if remaining is None else min(planned, remaining)
        if stage_steps > 0:
            stage_metrics = _train_stage_moe(
                cfg, model, forward_model, corpus, training_state,
                stage_index=stage_index, steps=int(stage_steps), device=device,
            )
        else:
            cap_scaler = (
                training_state.scaler
                if (cfg.precision == "fp16-amp" and device.type == "cuda")
                else None
            )
            stage_metrics = {
                "stage": stage_name, "stage_index": stage_index, "steps": 0,
                "steps_completed": 0, "note": "max-steps cap reached; no update",
                "loss": None, "router": {}, "spawn_events": [],
                "tok_per_s": 0.0, "elapsed_s": 0.0, "skipped_steps": 0, "tokens": 0,
                "mix": cl_data.effective_mix(
                    stage_index=stage_index,
                    replay_ratio=cfg.resolved_replay_ratio,
                    prior_replay_ratio=0.0,
                    synth_ratio=cl_data.SYNTH_TRAIN_MIX,
                ),
                "source_counts": {name: 0 for name in cl_data.SOURCE_ORDER},
                "loss_tail": [], "aux_loss_mean": 0.0,
                "key_extract_ms": 0.0,
                "key_extract_ms_per_step": 0.0,
                "proto_assign_ms": 0.0,
                "proto_assign_ms_per_step": 0.0,
                "peak_vram_mib": 0.0,
                "scaler": _scaler_report(
                    cap_scaler,
                    0,
                    float(cap_scaler.get_scale()) if cap_scaler is not None else None,
                ),
            }
        stages_done[stage_name] = stage_metrics
        skipped_steps_total += int(stage_metrics.get("skipped_steps", 0))
        training_seconds += float(stage_metrics.get("elapsed_s", 0.0))
        tokens_trained += int(stage_metrics.get("tokens", 0))

        stack.end_proto_stage(stage_name)
        eval_points[stage_label] = (
            evaluate_stage_moe(
                cfg, corpus, model, stack, device,
                all_train_bytes=all_train_bytes, ngram_sample=ngram_sample,
            )
            if stage_steps > 0
            else phase4a._deepcopy_eval(
                eval_points[previous_point_label], copied_from=previous_point_label
            )
        )

        # -- sleep consolidation at the task boundary (B3) ----------------
        # A 0-step stage (e.g. T2/T3 under --max-steps 1) has no new evidence;
        # running the consolidator would spuriously quarantine deferred
        # candidates on a delta_bpb of exactly 0.0.
        if consolidator is not None and stage_steps > 0:
            gate = _make_sleep_gate(
                cfg, eval_points, stage_index, previous_point_label, stack
            )
            report = consolidator.run(stage_name, gate)
            sleep_reports[stage_name] = report.to_dict()

        # -- adapter package at the stage boundary ------------------------
        if cfg.write and cfg.slot_count is None and (
            stage_steps > 0 or stage_index == len(TASK_ORDER) - 1
        ):
            saved_packages.append(
                _save_stage_package(
                    cfg, model_info, stack, stage=stage_name,
                    global_step=training_state.global_step,
                    prereg_hash=prereg_hash,
                    final=(stage_index == len(TASK_ORDER) - 1),
                )
            )
        previous_point_label = stage_label

    derived = cl_eval.compute_derived_metrics(eval_points)
    artifact = _assemble_artifact(
        cfg, corpus, probes, prereg, prereg_hash, model_info,
        optimizer_report=optimizer_report, stages_done=stages_done,
        eval_points=eval_points, derived=derived,
        sleep_reports=sleep_reports, spawner=spawner,
        skipped_steps_total=skipped_steps_total,
        training_seconds=training_seconds,
        elapsed_seconds=time.perf_counter() - started_at,
        tokens_trained=tokens_trained, checkpoints=saved_packages,
        package_loaded=False, status="COMPLETED",
    )

    if cfg.upload:
        if not saved_packages:
            raise Phase4bError("--upload requested but no adapter package was saved")
        remote = hub.open_remote()
        if remote is None:
            raise Phase4bError(
                "--upload requires the HF remote (set TMT_HUB_REMOTE=hf and HF token)"
            )
        tag = moe_upload.expected_phase4b_tag(arm, int(cfg.seed))
        upload_result = moe_upload.guarded_upload_phase4b(
            remote, saved_packages[-1]["path"], tag=tag, arm=arm, seed=int(cfg.seed)
        )
        artifact["upload"] = upload_result

    _write_artifact(cfg, artifact)
    return artifact


def _make_sleep_gate(cfg: Phase4bConfig, eval_points: Mapping[str, Any], stage_index: int, previous_label: str, stack=None):
    stage_label = f"after_{TASK_ORDER[stage_index]}"
    task = TASK_ORDER[stage_index]

    def gate(expert_id: int, stage: str) -> dict[str, Any] | None:
        # A candidate spawned at an earlier stage is re-evaluated at later
        # boundaries (SleepConsolidator keeps "deferred" candidates).  Its
        # delta from THIS stage's eval would mix two tasks, so require the
        # candidate's own stage: a mismatch is an explicit deferral, never a
        # silent promote/quarantine.
        if stack is not None:
            created_stage = stack.expert_metadata(int(expert_id)).get("created_stage")
            if created_stage is not None and str(created_stage) != task:
                return {
                    "stage_mismatch": True,
                    "candidate_stage": str(created_stage),
                    "gate_stage": task,
                    "delta_bpb": 0.0,
                    "prior_delta_bpb": {},
                    "gate_bytes": 0,
                }
        now = phase4a_eval_bpb(eval_points, stage_label, f"{task}_eval")
        before = phase4a_eval_bpb(eval_points, previous_label, f"{task}_eval")
        if now is None or before is None:
            return None
        prior = {}
        for index in range(stage_index):
            prior_task = TASK_ORDER[index]
            a = phase4a_eval_bpb(eval_points, stage_label, f"{prior_task}_eval")
            b = phase4a_eval_bpb(eval_points, previous_label, f"{prior_task}_eval")
            if a is not None and b is not None:
                prior[prior_task] = a - b
        return {
            "delta_bpb": now - before,
            "prior_delta_bpb": prior,
            "gate_bytes": int(cfg.max_eval_bytes),
        }

    return gate


def phase4a_eval_bpb(points: Mapping[str, Any], stage: str, set_name: str) -> float | None:
    entry = (points.get(stage) or {}).get(set_name)
    if not isinstance(entry, Mapping) or entry.get("status") != "MEASURED":
        return None
    value = entry.get("bpb")
    return None if value is None else float(value)


def _save_stage_package(cfg: Phase4bConfig, model_info, stack, *, stage: str, global_step: int, prereg_hash: str, final: bool):
    base_info = dict(model_info.get("base") or {})
    base_meta = {
        "tag": cl_upload.BASE_TAG if not cfg.is_tiny else "tiny-fresh-init",
        "sha256": base_info.get("sha256") or (
            "tiny-fresh-init" if cfg.is_tiny else cl_upload.BASE_SHA256
        ),
        "size_bytes": None if cfg.is_tiny else cl_upload.BASE_SIZE_BYTES,
        "repo": cl_upload.BASE_REPO,
        "tiny_model": bool(cfg.is_tiny),
    }
    path = (
        cfg.resolved_run_dir
        / "adapters"
        / f"phase4b-{cfg.arm_norm.lower()}-s{int(cfg.seed)}-after-{stage.lower()}.npz"
    )
    tag = moe_upload.expected_phase4b_tag(cfg.arm_norm, int(cfg.seed))
    summary = moe_package.save_adapter_package(
        path,
        stack=stack,
        base_checkpoint=base_meta,
        lora_config={
            "rank": int(cfg.hyperparams["rank"]),
            "alpha": float(cfg.hyperparams["alpha"]),
            "scale": float(cfg.hyperparams["lora_scale"]),
            "targets": list(moe_experts.lora_mod.LORA_TARGETS),
            "n_experts": int(cfg.hyperparams["n_experts"]),
            "allocated_experts": int(cfg.allocated_experts),
            "top_k": int(cfg.resolved_top_k),
            "routing": str(cfg.hyperparams["routing"]),
            **(
                {
                    "expert_ranks": [
                        int(v) for v in cfg.hyperparams["expert_ranks"]
                    ],
                    "expert_alphas": [
                        float(v) for v in cfg.hyperparams["expert_alphas"]
                    ],
                }
                if cfg.hyperparams.get("expert_ranks") is not None else {}
            ),
        },
        tag=tag,
        arm=cfg.arm_norm,
        seed=int(cfg.seed),
        step=int(global_step),
        stream_pos=int(global_step) * int(cfg.effective_batch_tokens),
        extra_state={"stage": stage, "final": bool(final), "prereg_hash": str(prereg_hash)},
    )
    return summary


def _assemble_artifact(
    cfg: Phase4bConfig,
    corpus: cl_data.Phase4aCorpus,
    probes: Mapping[str, Any],
    prereg: Mapping[str, Any],
    prereg_hash: str,
    model_info: Mapping[str, Any],
    *,
    optimizer_report: Mapping[str, Any],
    stages_done: Mapping[str, Any],
    eval_points: Mapping[str, Any],
    derived: Mapping[str, Any],
    sleep_reports: Mapping[str, Any],
    spawner,
    skipped_steps_total: int,
    training_seconds: float,
    elapsed_seconds: float,
    tokens_trained: int,
    checkpoints: Sequence[Mapping[str, Any]],
    package_loaded: bool,
    status: str,
) -> dict[str, Any]:
    stack = model_info["stack"]
    tok_per_s = (
        float(tokens_trained) / float(training_seconds) if training_seconds > 0 else 0.0
    )
    metadata = [stack.expert_metadata(e) for e in range(stack.n_experts)]
    scaler_reports = [
        stage.get("scaler")
        for stage in stages_done.values()
        if isinstance(stage, Mapping)
        and isinstance(stage.get("scaler"), Mapping)
    ]
    scaler_summary = {
        "enabled": any(bool(report.get("enabled")) for report in scaler_reports),
        "overflow_skips": sum(
            int(report.get("overflow_skips") or 0) for report in scaler_reports
        ),
        "scale_start": next(
            (
                report.get("scale_start")
                for report in scaler_reports
                if report.get("scale_start") is not None
            ),
            None,
        ),
        "scale_end": next(
            (
                report.get("scale_end")
                for report in reversed(scaler_reports)
                if report.get("scale_end") is not None
            ),
            None,
        ),
    }
    dynamo = _dynamo_counter_snapshot()
    artifact = {
        "schema": ARTIFACT_SCHEMA,
        "status": status,
        "arm": cfg.arm_norm,
        "seed": int(cfg.seed),
        "prereg_hash": prereg_hash,
        "prereg": prereg,
        "provenance": {
            "git_sha": git_sha(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config": cfg.scaffold(),
            "corpus": corpus.summary(),
            "corpus_manifest_sha256": corpus.manifest_sha256,
            "corpus_identity_sha256": corpus.file_identity_sha256(),
            "probes": probes,
            "base_checkpoint": dict(model_info.get("base") or {}),
            "substrate": {
                "name": "tiny" if cfg.is_tiny else "phase3-window-final-step061035",
                "config": model_info.get("pretrain_config"),
                "param_count": model_info.get("param_count"),
                "base_param_count": model_info.get("base_param_count"),
                "expert_param_count": model_info.get("expert_param_count"),
                "expert_param_count_active": model_info.get("expert_param_count_active"),
                "router_param_count": model_info.get("router_param_count"),
                "moe_param_count": model_info.get("moe_param_count"),
            },
            "hyperparameters": _jsonable(cfg.hyperparams),
            "platform": {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "system": platform.system(),
            },
            "mode": {
                "device": cfg.device,
                "precision": cfg.precision,
                "torch_compile": bool(cfg.compile),
                "compile_mode": "default" if cfg.compile else None,
                "tiny_model": bool(cfg.is_tiny),
                "eval_only": bool(cfg.eval_only),
                "slot_count": cfg.slot_count,
            },
        },
        "moe": {
            "param_arithmetic": moe_arms.expected_param_counts(cfg.arm_norm, cfg.substrate),
            "param_contract": moe_arms.assert_param_contract(),
            "experts": _jsonable(metadata),
            "active_experts": stack.active_expert_count(),
            "slot_count": cfg.slot_count,
            "slot_swaps": stack.slots.swaps if stack.slots is not None else 0,
            "routing": {
                "top_k": cfg.resolved_top_k,
                "replay_routing": cfg.resolved_replay_routing,
                "router_warmup": cfg.resolved_router_warmup,
                "aux_alpha": float(cfg.hyperparams["aux_alpha"]),
                "capacity_factor": cfg.hyperparams["capacity_factor"],
            },
            "proto": (
                stack.proto_report()
                if getattr(stack.router, "is_proto", False)
                else None
            ),
            "spawn": (
                spawner.report()
                if spawner is not None
                else {"enabled": False}
            ),
            "sleep": dict(sleep_reports),
            "package_loaded": bool(package_loaded),
        },
        "schedule": {
            "tasks": list(TASK_ORDER),
            "steps_per_task": cfg.per_task_steps,
            "total_planned_steps": cfg.total_planned_steps,
            "max_steps": cfg.max_steps,
            "effective_batch_tokens": cfg.effective_batch_tokens,
            "eval_points": list(EVAL_POINTS),
            "matched_budget": {
                "steps": moe_arms.MATCHED_STEPS,
                "tokens": moe_arms.MATCHED_TOKENS,
            },
            "synth_train_mix": cl_data.SYNTH_TRAIN_MIX,
            "replay_ratio": cfg.resolved_replay_ratio,
        },
        "training": {
            "optimizer": _jsonable(optimizer_report),
            "reset_optimizer": bool(cfg.hyperparams["reset_optimizer"]),
            "phase3_optimizer_loaded": False,
            "stages": _jsonable(stages_done),
            "skipped_steps": int(skipped_steps_total),
            "scaler": scaler_summary,
            "tokens_trained": int(tokens_trained),
            "tok_per_s": tok_per_s,
            "elapsed_s": float(training_seconds),
            "global_step": int(sum(int(v.get("steps_completed", 0)) for v in stages_done.values())),
            "graph_breaks": int(dynamo["graph_breaks"]),
            "recompiles": int(dynamo["recompiles"]),
            "dynamo_counters": dynamo,
        },
        "eval": _jsonable(eval_points),
        "derived": _jsonable(derived),
        "checkpoints": _jsonable(list(checkpoints)),
        "elapsed_seconds": float(elapsed_seconds),
        "tok_per_s": tok_per_s,
        "skipped_steps": int(skipped_steps_total),
    }
    return artifact


def _write_artifact(cfg: Phase4bConfig, artifact: Mapping[str, Any]) -> None:
    # ``--no-write`` suppresses repo/state writes (packages, checkpoints) but
    # must still honour an explicitly requested ``--out`` JSON artifact.
    if not (cfg.write or cfg.out is not None):
        return
    path = cfg.resolved_out
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(_jsonable(artifact), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def format_summary(artifact: Mapping[str, Any]) -> str:
    training = artifact.get("training") or {}
    derived = artifact.get("derived") or {}
    lines = [
        f"phase4b {artifact.get('status')} arm {artifact.get('arm')} "
        f"seed {artifact.get('seed')} prereg_hash {artifact.get('prereg_hash')}",
        f"steps {training.get('global_step', 0)} "
        f"skipped_steps {training.get('skipped_steps', 0)} "
        f"tok/s {training.get('tok_per_s', 0.0):.1f} "
        f"elapsed_s {artifact.get('elapsed_seconds', 0.0):.2f}",
    ]
    scaler = training.get("scaler") or {}
    if scaler.get("enabled"):
        lines.append(
            f"scaler overflow_skips {scaler.get('overflow_skips', 0)} "
            f"scale {scaler.get('scale_start')}->{scaler.get('scale_end')}"
        )
    lines.extend(
        [
            f"ACQUIRE {json.dumps(derived.get('ACQUIRE') or {}, sort_keys=True)}",
            f"RETAIN {json.dumps(derived.get('RETAIN') or {}, sort_keys=True)}",
            f"BWT {derived.get('BWT')}",
        ]
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args, parser)
    if args.dry_run or args.print_prereg_hash:
        try:
            result = dry_run(cfg)
        except (Phase4bError, OSError, ValueError) as exc:
            parser.error(str(exc))
        hash_only = bool(args.print_prereg_hash and not args.dry_run)
        print(format_dry_run(result, hash_only=hash_only, as_json=bool(args.json)))
        return 0
    try:
        artifact = run_phase4b(cfg)
    except (
        Phase4bError,
        moe_upload.Phase4bUploadGuardError,
        moe_package.PackageError,
        hub.HubError,
        OSError,
        ValueError,
    ) as exc:
        parser.error(str(exc))
    print(format_summary(artifact))
    if args.json:
        print(json.dumps(_jsonable(artifact), indent=2, sort_keys=True))
    if cfg.write or cfg.out is not None:
        print(f"\nwrote {cfg.resolved_out}")
    return 0 if artifact["status"] in ("COMPLETED", "EVAL_ONLY") else 2


if __name__ == "__main__":
    raise SystemExit(main())
