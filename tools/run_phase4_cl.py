#!/usr/bin/env python
"""Phase 4a continual-learning harness runner.

Arms (forked from the immutable Phase 3 base ``phase3-window-final-step061035``)
------------------------------------------------------------------------------
A0  frozen eval-only floor (no update, no replay)
A1  full AdamW, new docs only (no replay), lr 1e-4, wd 0.1, clip 1.0,
    betas (0.9, 0.95), fresh optimizer (``reset_optimizer=True``)
A2  full AdamW + 25% ``fw_replay`` mix, otherwise identical to A1
A3  LoRA r=16 alpha=32 (scale 2.0) on q,k,v,o,gate,up,down, base frozen,
    lr 3e-4, wd 0.01, clip 1.0, fresh optimizer over adapters only
A4  frozen base + non-parametric retrieval store over current + prior task
    train docs and ``synth_train`` cards (top-k=3, <=512-byte prefix)

Every trained arm (A1-A3) also receives ``synth_train`` as a fixed 10% mix
component of its per-step task stream; it is never appended as a fourth task.
Domain corpora t1/t2/t3 are split by document: the first ``floor(0.9 * n)``
documents form the training stream and the remaining documents are the held-out
``T1_eval`` / ``T2_eval`` / ``T3_eval`` slices.  Held-out documents are never
trained on, indexed for retrieval, or included in the overlap guard's training
bytes.

Primary eval is teacher-forced CE/bpb +/- SE through
:mod:`tmt3.eval.ce_ruler`, bounded to <= ``--max-eval-bytes`` per domain blob
(default 120,000 B; the CE ruler needs >= 80,003 B for 3 disjoint 20,000 B
slices, enforced by --max-eval-bytes).  The overlap guard
receives the full training corpus; the order-8 n-gram baseline receives only a
deterministic bounded <= 1 MiB sample (labelled as such in the artefact).

Pre-registration
----------------
``--print-prereg-hash`` / ``--dry-run`` print the sha256 of the canonical JSON
of the pre-registered payload via :func:`tmt3.config.hash_payload`.  The payload
pins the arms, data manifest sha256 / corpus identity, schedule, LRs, replay
ratio, ``reset_optimizer`` and eval points; the artefact repeats the same
payload next to the hash.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _entry in (REPO_ROOT / "src", TOOLS_DIR):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import numpy as np  # noqa: E402

from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import retrieval as cl_retrieval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.cl import upload as cl_upload  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

PREREG_SCHEMA = "tmt3.phase4a.cl.prereg.v1"
ARTIFACT_SCHEMA = "tmt3.phase4a.cl.artifact.v1"
EVAL_POINTS = ("T0", "after_T1", "after_T2", "after_T3")
TASK_ORDER = ("T1", "T2", "T3")
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "phase4a"
DEFAULT_EVAL_DIR = REPO_ROOT / "data" / "probes" / "eval"
DEFAULT_EVAL_SHIFT_DIR = REPO_ROOT / "data" / "probes" / "eval_shift"
PROBE_MANIFEST_NAME = "manifest.json"
DEFAULT_STEPS_PER_TASK = 600
DEFAULT_MAX_EVAL_BYTES = cl_eval.DEFAULT_MAX_EVAL_BYTES


class Phase4Error(RuntimeError):
    """A Phase 4a run/configuration error."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Phase4Config:
    """One Phase 4a arm run."""

    arm: str = "A0"
    seed: int = 0
    device: str = "cpu"
    precision: str = "fp32"
    compile: bool = False
    batch_size: int = 4
    grad_accum: int = 2
    steps_per_task: int = DEFAULT_STEPS_PER_TASK
    max_steps: int | None = None
    replay_ratio: float | None = None
    prior_replay_ratio: float = 0.0
    lora: bool = False
    lora_rank: int = 16
    lora_alpha: float = 32.0
    base_checkpoint: str | None = None
    run_dir: str | None = None
    out: str | None = None
    resume: str | None = None
    max_eval_bytes: int = DEFAULT_MAX_EVAL_BYTES
    generation_recall: bool = False
    repetition_penalty: float = 1.0
    eval_only: bool = False
    smoke_steps: int | None = None
    upload: bool = False
    tiny_model: bool = False
    data_dir: str | None = None
    eval_dir: str | None = None
    eval_shift_dir: str | None = None
    retriever_dir: str | None = None
    force_hashing: bool = False
    write: bool = True

    # -- derived -----------------------------------------------------------
    @property
    def arm_norm(self) -> str:
        return str(self.arm).strip().upper()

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
        return float(cl_data.DEFAULT_REPLAY.get(self.arm_norm, 0.0))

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
        return Path("runs") / f"phase4a-{self.arm_norm.lower()}-s{int(self.seed)}"

    @property
    def resolved_out(self) -> Path:
        if self.out:
            return Path(self.out)
        return Path("results") / f"phase4a-{self.arm_norm.lower()}-s{int(self.seed)}.json"

    def validate(self) -> None:
        arm = self.arm_norm
        if arm not in cl_train.ARMS:
            raise Phase4Error(f"unknown arm {self.arm!r}; expected one of {cl_train.ARMS}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise Phase4Error(f"seed must be a non-negative int, got {self.seed!r}")
        if self.device not in ("cpu", "cuda", "auto"):
            raise Phase4Error(f"device must be cpu/cuda/auto, got {self.device!r}")
        if self.precision not in pretrain.PRECISIONS:
            raise Phase4Error(
                f"precision must be one of {pretrain.PRECISIONS}, got {self.precision!r}"
            )
        if self.device == "cpu" and self.precision != "fp32":
            raise Phase4Error("the CPU profile is FP32; fp16-amp requires a cuda device")
        if isinstance(self.batch_size, bool) or int(self.batch_size) < 1:
            raise Phase4Error("batch-size must be >= 1")
        if isinstance(self.grad_accum, bool) or int(self.grad_accum) < 1:
            raise Phase4Error("grad-accum must be >= 1")
        if int(self.steps_per_task) < 0:
            raise Phase4Error("steps-per-task must be >= 0")
        if self.smoke_steps is not None and int(self.smoke_steps) < 0:
            raise Phase4Error("smoke-steps must be >= 0")
        if self.max_steps is not None and int(self.max_steps) < 0:
            raise Phase4Error("max-steps must be >= 0")
        if self.arm_norm == "A3":
            if self.lora_rank != 16 or float(self.lora_alpha) != 32.0:
                raise Phase4Error(
                    "Phase 4a A3 is locked to LoRA r=16, alpha=32 (scale 2.0); "
                    f"got r={self.lora_rank}, alpha={self.lora_alpha}"
                )
        if self.lora and self.arm_norm != "A3":
            raise Phase4Error("--lora is only valid with --arm A3")
        replay = self.resolved_replay_ratio
        prior = float(self.prior_replay_ratio)
        if not (0.0 <= replay <= 1.0):
            raise Phase4Error(f"replay ratio must be in [0, 1], got {replay!r}")
        if not (0.0 <= prior <= 1.0):
            raise Phase4Error(f"prior replay ratio must be in [0, 1], got {prior!r}")
        try:
            cl_data.effective_mix(
                stage_index=0,
                replay_ratio=replay,
                prior_replay_ratio=prior,
                synth_ratio=cl_data.SYNTH_TRAIN_MIX,
            )
        except ValueError as exc:
            raise Phase4Error(str(exc)) from None
        if not (float(self.repetition_penalty) > 0.0):
            raise Phase4Error(
                f"repetition-penalty must be > 0, got {self.repetition_penalty!r}"
            )
        if int(self.max_eval_bytes) < 80_003:
            raise Phase4Error(
                "max-eval-bytes must be >= 80,003 so the 3 x 20,000 B CE slices "
                f"are disjoint; got {self.max_eval_bytes!r}"
            )
        if self.upload and self.arm_norm not in ("A1", "A2", "A3"):
            raise Phase4Error(
                f"Phase 4a uploads exist only for trained arms A1/A2/A3; got {self.arm_norm}"
            )
        if self.compile and not isinstance(self.compile, bool):
            raise Phase4Error("compile must be a bool")
        if self.is_tiny and self.base_checkpoint is None:
            pass  # fresh deterministic tiny model; no 49M base required

    def scaffold(self) -> dict[str, Any]:
        substrate = dict(self.substrate)
        return {
            "arm": self.arm_norm,
            "seed": int(self.seed),
            "device": self.device,
            "precision": self.precision,
            "compile": {
                "torch_compile": bool(self.compile),
                "mode": "default" if self.compile else None,
            },
            "substrate": substrate,
            "batch_size": int(self.batch_size),
            "grad_accum": int(self.grad_accum),
            "seq_len": self.seq_len,
            "effective_batch_tokens": self.effective_batch_tokens,
            "steps_per_task": self.per_task_steps,
            "max_steps": None if self.max_steps is None else int(self.max_steps),
            "total_planned_steps": self.total_planned_steps,
            "replay_ratio": self.resolved_replay_ratio,
            "prior_replay_ratio": float(self.prior_replay_ratio),
            "synth_train_mix": cl_data.SYNTH_TRAIN_MIX,
            "reset_optimizer": self.arm_norm in ("A1", "A2", "A3"),
            "lora": {
                "enabled": self.arm_norm == "A3",
                "rank": int(self.lora_rank),
                "alpha": float(self.lora_alpha),
                "scale": float(self.lora_alpha) / float(self.lora_rank),
                "targets": list(cl_train.ARM_HYPERPARAMS["A3"]["lora_targets"]),
            },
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
    p.add_argument("--arm", default="A0", help="A0..A4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p.add_argument("--precision", choices=pretrain.PRECISIONS, default="fp32")
    p.add_argument("--compile", action="store_true", dest="compile")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=None, help="alias for --steps-per-task")
    p.add_argument("--steps-per-task", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--replay", "--replay-ratio", dest="replay_ratio", type=float, default=None)
    p.add_argument("--prior-replay", "--prior-replay-ratio",
                   dest="prior_replay_ratio", type=float, default=0.0)
    p.add_argument("--lora", action="store_true", help="enable the A3 LoRA arm")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--base-checkpoint", "--base-ckpt", "--base-tag",
                   dest="base_checkpoint", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--resume", nargs="?", const="auto", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--print-prereg-hash", action="store_true")
    p.add_argument("--max-eval-bytes", type=int, default=DEFAULT_MAX_EVAL_BYTES)
    p.add_argument("--generation-recall", action="store_true")
    p.add_argument(
        "--repetition-penalty", type=float, default=1.0,
        help="generation recall repetition penalty (>1 mildly penalises repeats)",
    )
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=None)
    p.add_argument("--upload", action="store_true")
    p.add_argument("--tiny-model", action="store_true")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--eval-dir", default=None)
    p.add_argument("--eval-shift-dir", default=None)
    p.add_argument("--retriever-dir", default=None)
    p.add_argument("--force-hashing", action="store_true")
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--json", action="store_true")
    return p


def config_from_args(args, parser: argparse.ArgumentParser) -> Phase4Config:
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
    cfg = Phase4Config(
        arm=args.arm,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
        compile=bool(args.compile),
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        steps_per_task=steps_per_task,
        max_steps=args.max_steps,
        replay_ratio=args.replay_ratio,
        prior_replay_ratio=args.prior_replay_ratio,
        lora=bool(args.lora),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        base_checkpoint=args.base_checkpoint,
        run_dir=args.run_dir,
        out=args.out,
        resume=args.resume,
        max_eval_bytes=args.max_eval_bytes,
        generation_recall=bool(args.generation_recall),
        repetition_penalty=float(args.repetition_penalty),
        eval_only=bool(args.eval_only),
        smoke_steps=args.smoke_steps,
        upload=bool(args.upload),
        tiny_model=bool(args.tiny_model),
        data_dir=args.data_dir,
        eval_dir=args.eval_dir,
        eval_shift_dir=args.eval_shift_dir,
        retriever_dir=args.retriever_dir,
        force_hashing=bool(args.force_hashing),
        write=not bool(args.no_write),
    )
    try:
        cfg.validate()
    except Phase4Error as exc:
        parser.error(str(exc))
    return cfg


# ---------------------------------------------------------------------------
# provenance / preregistration
# ---------------------------------------------------------------------------
def git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:  # noqa: BLE001 - provenance is best-effort
        return "unknown"


def _sha256_file(path: Path) -> str:
    return cl_data.sha256_file(path)


def _probe_identity(path: Path) -> dict[str, Any]:
    path = Path(path)
    entry: dict[str, Any] = {"path_name": path.name, "exists": path.is_file() or path.is_dir()}
    if not entry["exists"]:
        entry["files"] = {}
        return entry
    if path.is_file():
        files = [path]
        base = path.parent
    else:
        files = sorted(
            (
                child
                for child in path.rglob("*")
                if child.is_file() and child.name != PROBE_MANIFEST_NAME
            ),
            key=lambda child: child.relative_to(path).as_posix(),
        )
        base = path
    entry["files"] = {
        child.relative_to(base).as_posix(): {
            "sha256": _sha256_file(child),
            "bytes": child.stat().st_size,
        }
        for child in files
    }
    return entry


def _resolve_device(device: str) -> Any:
    torch = pretrain.torch
    if torch is None:
        raise Phase4Error("torch is not importable; set TMT_TORCH_SITE")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise Phase4Error("--device cuda requested but CUDA is not available")
    return torch.device(device)


def prereg_payload(
    cfg: Phase4Config,
    corpus: cl_data.Phase4aCorpus | Mapping[str, Any],
    probes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Canonical pre-registration payload hashed by ``tmt3.config.hash_payload``."""
    if isinstance(corpus, cl_data.Phase4aCorpus):
        identity = corpus.file_identity()
        manifest_sha = corpus.manifest_sha256
        corpus_summary = corpus.summary()
    else:
        identity = dict(corpus)
        manifest_sha = identity.get("manifest_sha256")
        corpus_summary = dict(corpus)
    probe_payload = dict(probes or {})
    hp = cl_train.ARM_HYPERPARAMS
    arms = {name: copy.deepcopy(hp[name]) for name in cl_train.ARMS}
    # Tuples canonicalise to JSON arrays; keep explicit JSON-friendly forms.
    for arm_name, entry in arms.items():
        if isinstance(entry.get("betas"), tuple):
            entry["betas"] = list(entry["betas"])
        if isinstance(entry.get("lora_targets"), tuple):
            entry["lora_targets"] = list(entry["lora_targets"])
    selected_arm = cfg.arm_norm
    replay_ratio = cfg.resolved_replay_ratio
    prior_ratio = float(cfg.prior_replay_ratio)
    payload = {
        "schema": PREREG_SCHEMA,
        "phase": "4a",
        "selected_arm": selected_arm,
        "arms": arms,
        "arm_hyperparameters": {
            "optimizer": hp[selected_arm]["optimizer"],
            "lr": hp[selected_arm]["lr"],
            "weight_decay": hp[selected_arm]["weight_decay"],
            "grad_clip": hp[selected_arm]["grad_clip"],
            "betas": (
                list(hp[selected_arm]["betas"])
                if hp[selected_arm]["betas"] is not None
                else None
            ),
            "reset_optimizer": hp[selected_arm]["reset_optimizer"],
            "replay_ratio": replay_ratio,
            "prior_replay_ratio": prior_ratio,
            "synth_train_mix": cl_data.SYNTH_TRAIN_MIX,
            "lora": {
                "enabled": selected_arm == "A3",
                "rank": int(cfg.lora_rank),
                "alpha": float(cfg.lora_alpha),
                "scale": float(cfg.lora_alpha) / float(cfg.lora_rank),
                "targets": list(hp["A3"]["lora_targets"]) if selected_arm == "A3" else [],
            },
            "synthetic_mix_policy": (
                "synth_train is a per-step 10% component of the task stream for "
                "all trained arms (A1-A3); never a fourth task"
            ),
            "replay_pool": "fw_replay (all documents; disjoint from eval probes/retention)",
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
            "domain_split": {
                "rule": "blank-line documents; first floor(0.9 * n_docs) train, rest eval",
                "train_fraction": 0.9,
                "tasks": {
                    name: {
                        "train_docs": len(corpus.tasks[name].train_docs),
                        "eval_docs": len(corpus.tasks[name].eval_docs),
                    }
                    for name in TASK_ORDER
                }
                if isinstance(corpus, cl_data.Phase4aCorpus)
                else {},
            },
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
            "effective_batch_tokens": cfg.effective_batch_tokens,
            "batch_size": int(cfg.batch_size),
            "grad_accum": int(cfg.grad_accum),
            "seq_len": cfg.seq_len,
            "bytes_per_arm": cfg.total_planned_steps * cfg.effective_batch_tokens,
            "eval_points": list(EVAL_POINTS),
            "eval_schedule": "T0 before T1, then after each task T1/T2/T3",
        },
        "substrate": dict(cfg.substrate),
        "evaluation": {
            "ruler": "tmt3.eval.ce_ruler.evaluate_ce",
            "max_eval_bytes": int(cfg.max_eval_bytes),
            "n_slices": int(cl_eval.DEFAULT_N_SLICES),
            "slice_bytes": int(cl_eval.DEFAULT_SLICE_BYTES),
            "probes": probe_payload,
            "probe_sets": ["probes_eval", "probes_eval_shift"],
            "domain_eval_sets": ["T1_eval", "T2_eval", "T3_eval"],
            "retention_set": "fw_retain_eval",
            "synth_fact_eval": {
                "sha256": corpus.file_info.get("synth_fact_eval.txt", {}).get("sha256")
                if isinstance(corpus, cl_data.Phase4aCorpus)
                else None,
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
            "retrieval": {
                "enabled": selected_arm == "A4",
                "top_k": int(cl_retrieval.TOP_K),
                "max_prefix_bytes": int(cl_retrieval.MAX_PREFIX_BYTES),
                "chunk_chars": int(cl_retrieval.DEFAULT_CHUNK_CHARS),
                "embedder": (
                    "local MiniLM snapshot via --retriever-dir when available, "
                    "else CPU hashing stand-in (stand-in:hashing:v1)"
                ),
                "indexed_sources": ["T1..T_i train docs (cumulative)", "synth_train cards"],
                "never_indexed": ["domain eval slices", "fw_retain_eval", "probes", "synth_fact_eval cards"],
            },
        },
        "optimizer_reset": {
            "reset_optimizer": bool(hp[selected_arm]["reset_optimizer"]),
            "policy": "fresh AdamW at Phase 4a start; never load Phase 3 optimizer moments",
        },
        "compile": {
            "torch_compile": bool(cfg.compile),
            "mode": "default" if cfg.compile else None,
        },
        "device": cfg.device,
        "precision": cfg.precision,
        "seed": int(cfg.seed),
    }
    return payload


def config_hash(
    cfg: Phase4Config,
    corpus: cl_data.Phase4aCorpus | Mapping[str, Any],
    probes: Mapping[str, Any] | None = None,
) -> str:
    return hash_payload(prereg_payload(cfg, corpus, probes))


def _probe_identities(cfg: Phase4Config) -> dict[str, Any]:
    return {
        "probes_eval": _probe_identity(cfg.eval_dir_path),
        "probes_eval_shift": _probe_identity(cfg.eval_shift_dir_path),
    }


def dry_run(cfg: Phase4Config) -> dict[str, Any]:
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
        "corpus_summary": corpus.summary(),
        "probes": probes,
        "mode": {
            "dry_run": True,
            "tiny_model": bool(cfg.is_tiny),
            "torch_compile": bool(cfg.compile),
            "compile_mode": "default" if cfg.compile else None,
            "device": cfg.device,
            "precision": cfg.precision,
        },
    }


def format_dry_run(result: Mapping[str, Any], *, hash_only: bool = False,
                   as_json: bool = False) -> str:
    if as_json:
        return json.dumps(_jsonable(result), indent=2, sort_keys=True)
    if hash_only:
        return f"prereg_hash = {result['prereg_hash']}"
    lines = [
        "phase4a dry-run",
        f"arm {result['arm']} seed {result['seed']}",
        f"prereg_hash = {result['prereg_hash']}",
        f"substrate {json.dumps(result['resolved']['substrate'], sort_keys=True)}",
        f"steps_per_task {result['resolved']['steps_per_task']} "
        f"total_planned_steps {result['resolved']['total_planned_steps']} "
        f"effective_batch_tokens {result['resolved']['effective_batch_tokens']}",
        f"replay_ratio {result['resolved']['replay_ratio']} "
        f"prior_replay_ratio {result['resolved']['prior_replay_ratio']} "
        f"synth_train_mix {result['resolved']['synth_train_mix']}",
        f"compile {result['resolved']['compile']['torch_compile']}",
        f"tiny_model {result['resolved']['tiny_model']} "
        f"eval_only {result['resolved']['eval_only']}",
        f"max_eval_bytes {result['resolved']['max_eval_bytes']}",
        f"out {result['resolved']['out']}",
    ]
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return None
        return value
    return value


def _deepcopy_eval(point: Mapping[str, Any], *, copied_from: str | None = None) -> dict[str, Any]:
    out = copy.deepcopy(dict(point))
    if copied_from is not None:
        out["copied_from"] = copied_from
        out["smaller_than"] = "identical model state; stage metrics copied from an earlier eval point"
    return out


# ---------------------------------------------------------------------------
# model / checkpoint helpers
# ---------------------------------------------------------------------------
def _build_phase4_model(cfg: Phase4Config, device, *, base_path: str | None):
    """Assemble the arm model, load base weights (or tiny init) and attach LoRA."""
    torch = pretrain.torch
    if torch is None:
        raise Phase4Error("torch is not importable; set TMT_TORCH_SITE")
    pretrain_cfg = cl_train.build_pretrain_config(
        substrate=cfg.substrate,
        seq_len=cfg.seq_len,
        batch_size=int(cfg.batch_size),
        precision=cfg.precision,
        seed=int(cfg.seed),
        out_dir=str(cfg.resolved_run_dir),
    )
    model = cl_train.build_model(pretrain_cfg, device=device)
    base_info: dict[str, Any] | None = None
    if base_path is not None:
        verify_sha = (
            not cfg.is_tiny
            and (cfg.base_checkpoint is None
                 or str(cfg.base_checkpoint) in cl_upload.BASE_ALIASES)
        )
        expected = cl_upload.BASE_SHA256 if verify_sha else None
        base_info = cl_train.load_base_weights(
            model, base_path, expected_sha256=expected, verify_sha=True
        )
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
        raise Phase4Error(
            "no base checkpoint resolved; pass --base-checkpoint PATH/HUB_TAG or use --tiny-model"
        )
    adapters = cl_train.attach_arm_adapters(
        model,
        cfg.arm_norm,
        seed=int(cfg.seed),
        lora_rank=int(cfg.lora_rank),
        lora_alpha=float(cfg.lora_alpha),
    )
    model.to(device)
    model.eval() if cfg.arm_norm in ("A0", "A4", "A3") else model.train()
    # Keep base params frozen for A3 (attach_lora already did this); A0/A4 all frozen.
    if cfg.arm_norm in ("A0", "A4"):
        for p in model.parameters():
            p.requires_grad_(False)
    param_count = int(sum(p.numel() for p in model.parameters()))
    base_param_count = int(sum(
        p.numel() for name, p in model.named_parameters() if not name.startswith("lora.")
    ))
    lora_param_count = int(
        sum(p.numel() for name, p in model.named_parameters() if name.startswith("lora."))
    )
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
        "param_count": param_count,
        "base_param_count": base_param_count,
        "lora_param_count": lora_param_count,
        "lora": (
            {
                "rank": int(cfg.lora_rank),
                "alpha": float(cfg.lora_alpha),
                "scale": float(cfg.lora_alpha) / float(cfg.lora_rank),
                "targets": list(cl_train.ARM_HYPERPARAMS["A3"]["lora_targets"]),
                "parameters": int(adapters.num_parameters()) if adapters is not None else 0,
            }
            if adapters is not None
            else None
        ),
        "adapters": adapters,
    }
    return model, pretrain_cfg, info


def _resolve_base_path(cfg: Phase4Config) -> str | None:
    if cfg.base_checkpoint is None:
        if cfg.is_tiny:
            return None
        base_ref: str | Path | None = cl_upload.BASE_TAG
    else:
        base_ref = cfg.base_checkpoint
    if isinstance(base_ref, str) and Path(base_ref).is_file():
        return str(Path(base_ref))
    # Tiny model with an explicit local checkpoint path loads those weights;
    # a non-tiny run resolves local hub / HF remote read-only.
    pinned_ref = (base_ref is None) or (str(base_ref) in cl_upload.BASE_ALIASES)
    resolved = cl_upload.resolve_base_checkpoint(
        base_ref,
        dest_dir=cfg.resolved_run_dir / "base",
        expected_sha256=(
            cl_upload.BASE_SHA256 if pinned_ref and not cfg.is_tiny else None
        ),
    )
    return str(resolved["path"])


def _latest_checkpoint(run_dir: Path) -> Path | None:
    ckpts = sorted((run_dir / "checkpoints").glob("phase4a-*.npz"))
    if not ckpts:
        ckpts = sorted((run_dir / "checkpoints").glob("*.npz"))
    return ckpts[-1] if ckpts else None


def _checkpoint_tag(arm: str, seed: int) -> str:
    return cl_upload.expected_phase4a_tag(arm, seed)


def _checkpoint_path(run_dir: Path, arm: str, seed: int, global_step: int) -> Path:
    return (
        run_dir
        / "checkpoints"
        / f"phase4a-{arm.lower()}-s{int(seed)}-step{int(global_step):06d}.npz"
    )


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------
@dataclass
class _TrainingState:
    optimizer: Any
    optimizer_report: dict[str, Any]
    params: list[Any]
    stream: cl_data.StageStream | None = None
    grad_clip: float | None = None
    scaler: Any = None


def _forward_loss(forward_model, inputs: np.ndarray, targets: np.ndarray,
                  device, use_amp: bool):
    torch = pretrain.torch
    x = torch.from_numpy(np.asarray(inputs).astype(np.int64, copy=False)).to(device)
    y = torch.from_numpy(np.asarray(targets).astype(np.int64, copy=False)).to(device)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=bool(use_amp),
    ):
        logits = forward_model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )
    return loss


def _grads_finite(params: Sequence[Any]) -> bool:
    torch = pretrain.torch
    grads_by_device: dict[Any, list[Any]] = {}
    for param in params:
        grad = getattr(param, "grad", None)
        if grad is None or int(grad.numel()) == 0:
            continue
        if grad.is_sparse:
            grad = grad.coalesce().values()
            if int(grad.numel()) == 0:
                continue
        grads_by_device.setdefault(grad.device, []).append(grad)
    if not grads_by_device:
        return True
    use_foreach = hasattr(torch, "_foreach_norm")
    for dev_grads in grads_by_device.values():
        if use_foreach:
            by_dtype: dict[Any, list[Any]] = {}
            for grad in dev_grads:
                by_dtype.setdefault(grad.dtype, []).append(grad)
            if len(by_dtype) == 1:
                norms = torch._foreach_norm(dev_grads, ord=float("inf"))
                finite = bool(torch.isfinite(torch.stack(norms)).all().item())
            else:
                flags = [
                    torch.isfinite(
                        torch.stack(torch._foreach_norm(gs, ord=float("inf")))
                    ).all()
                    for gs in by_dtype.values()
                ]
                finite = bool(torch.stack(flags).all().item())
        else:
            finite = bool(
                torch.stack([torch.isfinite(g).all() for g in dev_grads])
                .all()
                .item()
            )
        if not finite:
            return False
    return True


def _train_stage(
    cfg: Phase4Config,
    model,
    forward_model,
    corpus: cl_data.Phase4aCorpus,
    state: _TrainingState,
    *,
    stage_index: int,
    steps: int,
    device,
) -> dict[str, Any]:
    """Run one task stage's deterministic mixed stream."""
    torch = pretrain.torch
    arm = cfg.arm_norm
    stage_name = TASK_ORDER[stage_index]
    hp = cl_train.ARM_HYPERPARAMS[arm]
    use_amp = bool(cfg.precision == "fp16-amp" and device.type == "cuda")
    scaler = state.scaler
    stream = cl_data.StageStream(
        corpus,
        stage_index=stage_index,
        steps=steps,
        batch_size=int(cfg.batch_size),
        grad_accum=int(cfg.grad_accum),
        seq_len=int(cfg.seq_len),
        seed=int(cfg.seed),
        replay_ratio=cfg.resolved_replay_ratio,
        prior_replay_ratio=float(cfg.prior_replay_ratio),
        synth_ratio=cl_data.SYNTH_TRAIN_MIX,
    )
    state.stream = stream
    if steps <= 0 or not hp["trainable"]:
        return {
            "stage": stage_name,
            "stage_index": int(stage_index),
            "steps": int(max(0, steps)),
            "steps_completed": 0,
            "trainable": bool(hp["trainable"]),
            "mix": dict(stream.effective_mix),
            "source_counts": stream.counts_for_steps(0, 0),
            "loss": None,
            "loss_tail": [],
            "tok_per_s": 0.0,
            "elapsed_s": 0.0,
            "skipped_steps": 0,
            "finite_checks": {"steps_checked": 0, "nonfinite_loss": 0, "nonfinite_grad": 0},
            "tokens": 0,
        }

    params = state.params
    optimizer = state.optimizer
    grad_clip = float(state.grad_clip if state.grad_clip is not None else hp["grad_clip"])
    model.train()
    # Keep frozen base modules in eval mode? A3 base params frozen but dropout is
    # absent from ArmModel; train() is harmless. Norms etc have no dropout.
    skipped_steps = 0
    finite_checks = {"steps_checked": 0, "nonfinite_loss": 0, "nonfinite_grad": 0}
    losses: list[float] = []
    tokens_this_stage = 0
    start_time = time.perf_counter()
    micro_batch = int(cfg.batch_size)
    grad_accum = int(cfg.grad_accum)
    for local_step in range(int(steps)):
        inputs, targets = stream.batch_for_step(local_step)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        finite = True
        for micro in range(grad_accum):
            lo = micro * micro_batch
            hi = lo + micro_batch
            loss = _forward_loss(
                forward_model, inputs[lo:hi], targets[lo:hi], device, use_amp
            ) / float(grad_accum)
            if not bool(torch.isfinite(loss).item()):
                finite = False
                finite_checks["nonfinite_loss"] += 1
                break
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.detach().cpu().item())
        finite_checks["steps_checked"] += 1
        if finite:
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
            if not _grads_finite(params):
                finite = False
                finite_checks["nonfinite_grad"] += 1
        if not finite:
            skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                scaler.update()
            continue
        total_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
        if use_amp and scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        losses.append(float(step_loss))
        tokens_this_stage += micro_batch * grad_accum * int(cfg.seq_len)
    elapsed = time.perf_counter() - start_time
    return {
        "stage": stage_name,
        "stage_index": int(stage_index),
        "steps": int(steps),
        "steps_completed": int(steps),
        "trainable": True,
        "mix": dict(stream.effective_mix),
        "source_counts": stream.counts_for_steps(0, steps),
        "loss": float(np.mean(losses)) if losses else None,
        "loss_tail": losses[-10:],
        "tok_per_s": (float(tokens_this_stage) / elapsed) if elapsed > 0 else 0.0,
        "elapsed_s": float(elapsed),
        "skipped_steps": int(skipped_steps),
        "finite_checks": finite_checks,
        "tokens": int(tokens_this_stage),
        "grad_norm_last": (
            float(total_norm.detach().cpu().item()) if 'total_norm' in locals() else None
        ),
    }


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def _read_bounded(path: Path, limit: int) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(int(limit))


def _load_probe_blobs(path: Path, max_eval_bytes: int) -> dict[str, bytes]:
    path = Path(path)
    if path.is_file():
        return {path.name: _read_bounded(path, max_eval_bytes)}
    files = sorted(
        (
            child
            for child in path.rglob("*")
            if child.is_file() and child.name != PROBE_MANIFEST_NAME
        ),
        key=lambda child: child.relative_to(path).as_posix(),
    )
    return {
        child.relative_to(path).as_posix(): _read_bounded(child, max_eval_bytes)
        for child in files
    }


def _eval_ce_for_set(
    adapter: cl_eval.ArmLogprobs,
    blobs: Mapping[str, bytes],
    *,
    all_train_bytes: bytes,
    ngram_sample: bytes,
    max_eval_bytes: int,
    n_slices: int = cl_eval.DEFAULT_N_SLICES,
    ruler_version: int = 2,
) -> dict[str, Any]:
    if not blobs:
        return {"status": "SKIPPED", "reason": "probe set contains no files"}
    try:
        return cl_eval.evaluate_ce_sets(
            adapter,
            blobs,
            train_data=all_train_bytes,
            ngram_train=ngram_sample,
            max_eval_bytes=max_eval_bytes,
            n_slices=n_slices,
            ruler_version=ruler_version,
        )
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        return {"status": "FAILED", "reason": f"{type(exc).__name__}: {exc}"}


def evaluate_stage(
    cfg: Phase4Config,
    corpus: cl_data.Phase4aCorpus,
    model,
    device,
    *,
    retrieval_index=None,
    all_train_bytes: bytes | None = None,
    ngram_sample: bytes | None = None,
) -> dict[str, Any]:
    """Run the full primary (+ optional generation) eval at one stage."""
    if all_train_bytes is None:
        all_train_bytes = corpus.all_training_bytes()
    if ngram_sample is None:
        ngram_sample = cl_eval.corpus_sample_bytes(
            all_train_bytes, cl_eval.NGRAM_TRAIN_BYTES
        )
    amp = bool(cfg.precision == "fp16-amp" and device.type == "cuda")
    eval_block = max(int(cfg.seq_len), 256)
    adapter = cl_eval.ArmLogprobs(
        model,
        block=eval_block,
        device=device,
        amp=amp,
        retrieval=retrieval_index,
    )
    point: dict[str, Any] = {}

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
        blobs = _load_probe_blobs(Path(path), cfg.max_eval_bytes)
        result = _eval_ce_for_set(
            adapter,
            blobs,
            all_train_bytes=all_train_bytes,
            ngram_sample=ngram_sample,
            max_eval_bytes=cfg.max_eval_bytes,
        )
        result["path_name"] = Path(path).name
        result["files"] = sorted(blobs)
        point[set_name] = result

    # Domain eval: T1_eval/T2_eval/T3_eval are the held-out last 10% docs.
    domain_blobs = {
        task: corpus.task_eval_bytes(task) for task in TASK_ORDER
    }
    domain_result = _eval_ce_for_set(
        adapter,
        domain_blobs,
        all_train_bytes=all_train_bytes,
        ngram_sample=ngram_sample,
        max_eval_bytes=cfg.max_eval_bytes,
    )
    point["domain_eval"] = domain_result
    if domain_result.get("status") == "MEASURED":
        for task in TASK_ORDER:
            per_dom = domain_result.get("per_domain_bpb", {})
            per_dom_se = domain_result.get("per_domain_se_bpb", {})
            per_dom_nats = domain_result.get("per_domain_nats_per_byte", {})
            per_dom_se_nats = domain_result.get("per_domain_se_nats_per_byte", {})
            point[f"{task}_eval"] = {
                "status": "MEASURED",
                "bpb": per_dom.get(task),
                "se_bpb": per_dom_se.get(task),
                "nats_per_byte": per_dom_nats.get(task),
                "se": per_dom_se_nats.get(task, per_dom_se.get(task)),
                "n_slices": domain_result.get("n_slices"),
                "n_bytes": domain_result.get("n_bytes"),
                "bounds": (domain_result.get("bounds") or {}).get(task),
                "ngram_baseline_bpb": (
                    domain_result.get("ngram_baseline_bpb", {}).get(task)
                ),
                "ngram_train_bytes": domain_result.get("ngram_train_bytes"),
                "ngram_baseline_policy": domain_result.get("ngram_baseline_policy"),
                "overlap_guard": domain_result.get("overlap_guard"),
                "overlap_guard_bytes": domain_result.get("overlap_guard_bytes"),
            }
    else:
        for task in TASK_ORDER:
            point[f"{task}_eval"] = {
                "status": domain_result.get("status", "FAILED"),
                "reason": domain_result.get("reason"),
            }

    # FineWeb retention set: all documents are held-out eval bytes.
    retention_blobs = {"fw_retain_eval": corpus.fw_retain_bytes}
    retention_result = _eval_ce_for_set(
        adapter,
        retention_blobs,
        all_train_bytes=all_train_bytes,
        ngram_sample=ngram_sample,
        max_eval_bytes=cfg.max_eval_bytes,
    )
    retention_result["files"] = ["fw_retain_eval.txt"]
    point["fw_retain_eval"] = retention_result

    # Synthetic fact eval (teacher-forced exact-span CE; held-out cards).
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

    if cfg.generation_recall:
        try:
            cases = cl_eval.synth_generation_cases(corpus.synth_eval_queries)
            cases.extend(cl_eval.short_domain_prompt_cases(corpus))
            point["generation_recall"] = cl_eval.evaluate_generation_recall(
                model,
                cases,
                device=device,
                retrieval=retrieval_index,
                repetition_penalty=float(cfg.repetition_penalty),
            )
        except Exception as exc:  # noqa: BLE001
            point["generation_recall"] = {
                "status": "FAILED",
                "reason": f"{type(exc).__name__}: {exc}",
            }
    if retrieval_index is not None:
        point["retrieval_stats"] = retrieval_index.stats()
    return point


# ---------------------------------------------------------------------------
# main run
# ---------------------------------------------------------------------------
def run_phase4(cfg: Phase4Config) -> dict[str, Any]:
    cfg.validate()
    started_at = time.perf_counter()
    device = _resolve_device(cfg.device)
    corpus = cl_data.load_corpus(cfg.data_dir_path, verify_disjoint=True)
    probes = _probe_identities(cfg)
    prereg = prereg_payload(cfg, corpus, probes)
    prereg_hash = hash_payload(prereg)

    base_path = _resolve_base_path(cfg)
    model, pretrain_cfg, model_info = _build_phase4_model(cfg, device, base_path=base_path)
    arm = cfg.arm_norm

    optimizer = None
    optimizer_report: dict[str, Any] = {
        "trainable": False,
        "optimizer": None,
        "reset_optimizer": False,
        "fresh_optimizer": False,
        "state_entries_before_step": 0,
        "moments_zero": True,
        "param_count": 0,
        "param_elements": 0,
        "lr": None,
        "weight_decay": None,
        "grad_clip": None,
        "betas": None,
    }
    params: list[Any] = []
    scaler = None
    if arm in ("A1", "A2", "A3"):
        optimizer, optimizer_report = cl_train.build_cl_optimizer(model, arm)
        optimizer_report["adamw_state_no_phase3_moments"] = True
        optimizer_report["base_optimizer_state_loaded"] = False
        # Explicit fresh-moment verification: torch optimizer.state is empty.
        if optimizer.state:
            raise Phase4Error("fresh optimizer unexpectedly carries state")
        if arm == "A3":
            params = [p for p in model.lora.parameters() if p.requires_grad]
        else:
            params = [p for p in model.parameters() if p.requires_grad]
        if cfg.precision == "fp16-amp" and device.type == "cuda":
            try:
                scaler = torch_amp_grad_scaler()
            except Exception:  # noqa: BLE001
                scaler = None
        grad_clip = float(cl_train.ARM_HYPERPARAMS[arm]["grad_clip"])
    else:
        grad_clip = None

    # -- resume / state restore ------------------------------------------
    stages_done: dict[str, Any] = {}
    eval_points: dict[str, Any] = {}
    skipped_steps_total = 0
    finite_checks_total = {"steps_checked": 0, "nonfinite_loss": 0, "nonfinite_grad": 0}
    elapsed_seconds = 0.0
    training_seconds = 0.0
    tokens_trained = 0
    saved_checkpoints: list[dict[str, Any]] = []
    resume_stage_done = -1
    resume_global_step = 0
    resume_path: Path | None = None
    if cfg.resume is not None:
        if cfg.resume == "auto":
            resume_path = _latest_checkpoint(cfg.resolved_run_dir)
            if resume_path is None:
                raise Phase4Error(
                    f"--resume found no Phase 4a checkpoint under {cfg.resolved_run_dir}"
                )
        else:
            resume_path = Path(cfg.resume)
            if not resume_path.is_file():
                raise Phase4Error(f"--resume checkpoint does not exist: {resume_path}")
        payload = hub.load_checkpoint(resume_path)
        extra = payload.extra_state or {}
        if extra.get("phase") != "phase4a":
            raise Phase4Error(
                f"{resume_path}: not a Phase 4a checkpoint (missing phase4a metadata)"
            )
        if str(extra.get("arm", "")).upper() != arm:
            raise Phase4Error(
                f"{resume_path}: checkpoint arm {extra.get('arm')!r} != requested {arm!r}"
            )
        if extra.get("seed") is not None and int(extra.get("seed")) != int(cfg.seed):
            raise Phase4Error(
                f"{resume_path}: checkpoint seed {extra.get('seed')!r} != requested {cfg.seed!r}"
            )
        # Restore weights (A3 adapters only; A1/A2 full weights) and moments.
        cl_train.load_adapter_tensors(model, payload.params, arm)
        cl_train.load_optimizer_state(
            optimizer, model, arm, payload.optimizer,
            step=int(extra.get("global_step", payload.step)),
        )
        if extra.get("eval_points"):
            eval_points = copy.deepcopy(extra["eval_points"])
        stages_done = copy.deepcopy(extra.get("stages", {}))
        skipped_steps_total = int(extra.get("skipped_steps", 0))
        finite_checks_total.update(extra.get("finite_checks", {}))
        elapsed_seconds = float(extra.get("elapsed_seconds", 0.0))
        training_seconds = float(extra.get("training_seconds", 0.0))
        tokens_trained = int(extra.get("tokens_trained", 0))
        saved_checkpoints = list(extra.get("checkpoints", []))
        resume_meta = hub._checkpoint_meta(resume_path, strict=True)
        current_entry = {
            "path": str(resume_path),
            "arm": arm,
            "seed": int(cfg.seed),
            "kind": "adapter" if arm == "A3" else "weights",
            "step": int(resume_meta.get("step", payload.step)),
            "stream_pos": int(resume_meta.get("stream_pos", 0)),
            "params": len(payload.params),
            "param_arrays": len(payload.optimizer),
            "sha256": hub.sha256_file(resume_path),
            "tag": _checkpoint_tag(arm, int(cfg.seed)),
        }
        if not any(
            str(entry.get("path")) == str(resume_path)
            or (
                entry.get("step") == current_entry["step"]
                and entry.get("kind") == current_entry["kind"]
            )
            for entry in saved_checkpoints
        ):
            saved_checkpoints.append(current_entry)
        resume_stage_done = int(extra.get("last_completed_stage_index", -1))
        resume_global_step = int(extra.get("global_step", payload.step))

    # -- A4 retrieval embedder (fixed across stages) ----------------------
    retrieval_embedder = None
    retrieval_kind = None
    retrieval_note = None
    embed_cache: dict = {}
    if arm == "A4":
        retrieval_embedder, retrieval_kind, retrieval_note = cl_retrieval.resolve_embedder(
            cfg.retriever_dir, force_hashing=bool(cfg.force_hashing)
        )

    def make_retrieval_index(stage_index: int):
        if arm != "A4":
            return None
        return cl_retrieval.build_retrieval_index(
            corpus,
            stage_index=int(stage_index),
            embedder=retrieval_embedder,
            chunk_chars=cl_retrieval.DEFAULT_CHUNK_CHARS,
            top_k=cl_retrieval.TOP_K,
            max_prefix_bytes=cl_retrieval.MAX_PREFIX_BYTES,
            embed_cache=embed_cache,
        )

    all_train_bytes = corpus.all_training_bytes()
    ngram_sample = cl_eval.corpus_sample_bytes(
        all_train_bytes, cl_eval.NGRAM_TRAIN_BYTES
    )

    forward_model = model
    if cfg.compile:
        torch = pretrain.torch
        forward_model = torch.compile(model, mode="default")

    training_state = _TrainingState(
        optimizer=optimizer,
        optimizer_report=optimizer_report,
        params=params,
        grad_clip=grad_clip,
        scaler=scaler,
    )
    arm_trainable = arm in ("A1", "A2", "A3")

    # -- T0 evaluation -----------------------------------------------------
    if "T0" not in eval_points:
        t0_index = make_retrieval_index(-1) if arm == "A4" else None
        eval_points["T0"] = evaluate_stage(
            cfg, corpus, model, device,
            retrieval_index=t0_index,
            all_train_bytes=all_train_bytes,
            ngram_sample=ngram_sample,
        )
        if arm == "A4":
            eval_points["T0"]["retrieval_policy"] = {
                "embedder_kind": retrieval_kind,
                "embedder_note": retrieval_note,
                "stage_index": -1,
            }

    if cfg.eval_only:
        derived = cl_eval.compute_derived_metrics(eval_points)
        artifact = _assemble_artifact(
            cfg, corpus, probes, prereg, prereg_hash, model_info,
            optimizer_report=optimizer_report,
            stages_done=stages_done,
            eval_points=eval_points,
            derived=derived,
            skipped_steps_total=skipped_steps_total,
            finite_checks_total=finite_checks_total,
            training_seconds=training_seconds,
            elapsed_seconds=elapsed_seconds + (time.perf_counter() - started_at),
            tokens_trained=tokens_trained,
            checkpoints=saved_checkpoints,
            retrieval_meta={
                "enabled": arm == "A4",
                "embedder_kind": retrieval_kind,
                "embedder_note": retrieval_note,
            },
            status="EVAL_ONLY",
        )
        _write_artifact(cfg, artifact)
        return artifact

    # -- stages ------------------------------------------------------------
    global_step = resume_global_step
    previous_point_label = "T0"
    for stage_index, stage_name in enumerate(TASK_ORDER):
        stage_label = f"after_{stage_name}"
        remaining_budget = (
            None
            if cfg.max_steps is None
            else max(0, int(cfg.max_steps) - int(global_step))
        )
        planned_steps = int(cfg.per_task_steps)
        stage_steps = planned_steps if remaining_budget is None else min(planned_steps, remaining_budget)

        if stage_index <= resume_stage_done:
            # Already completed and evaluated before the resume checkpoint.
            previous_point_label = stage_label
            if stage_label not in eval_points:
                # Checkpoint without eval point is inconsistent; rebuild it.
                t_idx = make_retrieval_index(stage_index) if arm == "A4" else None
                eval_points[stage_label] = evaluate_stage(
                    cfg, corpus, model, device,
                    retrieval_index=t_idx,
                    all_train_bytes=all_train_bytes,
                    ngram_sample=ngram_sample,
                )
            continue

        if not arm_trainable:
            # Frozen arms: no training stream.  A0 metrics are invariant, so
            # copy T0; A4 grows its retrieval store with each completed task.
            if arm == "A0":
                if stage_label not in eval_points:
                    eval_points[stage_label] = _deepcopy_eval(eval_points["T0"])
                stages_done[stage_name] = {
                    "stage": stage_name,
                    "stage_index": stage_index,
                    "steps": 0,
                    "steps_completed": 0,
                    "trainable": False,
                    "note": "frozen arm (A0); eval-only",
                }
            else:  # A4
                if stage_label not in eval_points:
                    t_idx = make_retrieval_index(stage_index)
                    eval_points[stage_label] = evaluate_stage(
                        cfg, corpus, model, device,
                        retrieval_index=t_idx,
                        all_train_bytes=all_train_bytes,
                        ngram_sample=ngram_sample,
                    )
                    eval_points[stage_label]["retrieval_policy"] = {
                        "embedder_kind": retrieval_kind,
                        "embedder_note": retrieval_note,
                        "stage_index": stage_index,
                    }
                stages_done[stage_name] = {
                    "stage": stage_name,
                    "stage_index": stage_index,
                    "steps": 0,
                    "steps_completed": 0,
                    "trainable": False,
                    "note": "frozen arm (A4); retrieval store grows with task train docs",
                }
            previous_point_label = stage_label
            continue

        # Trained arms A1-A3.
        if stage_steps > 0:
            stage_metrics = _train_stage(
                cfg, model, forward_model, corpus, training_state,
                stage_index=stage_index, steps=int(stage_steps), device=device,
            )
            stages_done[stage_name] = stage_metrics
            global_step += int(stage_steps)
            skipped_steps_total += int(stage_metrics.get("skipped_steps", 0))
            for key in finite_checks_total:
                finite_checks_total[key] += int(
                    stage_metrics.get("finite_checks", {}).get(key, 0)
                )
            training_seconds += float(stage_metrics.get("elapsed_s", 0.0))
            tokens_trained += int(stage_metrics.get("tokens", 0))
            if stage_label not in eval_points:
                eval_points[stage_label] = evaluate_stage(
                    cfg, corpus, model, device,
                    retrieval_index=None,
                    all_train_bytes=all_train_bytes,
                    ngram_sample=ngram_sample,
                )
        else:
            # Max-step cap exhausted: model state unchanged, copy prior metrics.
            if stage_label not in eval_points:
                eval_points[stage_label] = _deepcopy_eval(
                    eval_points[previous_point_label],
                    copied_from=previous_point_label,
                )
            stages_done[stage_name] = {
                "stage": stage_name,
                "stage_index": stage_index,
                "steps": 0,
                "steps_completed": 0,
                "trainable": True,
                "mix": cl_data.effective_mix(
                    stage_index=stage_index,
                    replay_ratio=cfg.resolved_replay_ratio,
                    prior_replay_ratio=float(cfg.prior_replay_ratio),
                    synth_ratio=cl_data.SYNTH_TRAIN_MIX,
                ),
                "source_counts": {name: 0 for name in cl_data.SOURCE_ORDER},
                "loss": None,
                "loss_tail": [],
                "tok_per_s": 0.0,
                "elapsed_s": 0.0,
                "skipped_steps": 0,
                "finite_checks": {"steps_checked": 0, "nonfinite_loss": 0, "nonfinite_grad": 0},
                "tokens": 0,
                "note": "max-steps cap reached; no update in this stage",
            }

        # Save a checkpoint at every trained stage boundary.
        if stage_steps > 0 and optimizer is not None:
            checkpoint_elapsed = elapsed_seconds + (time.perf_counter() - started_at)
            ckpt_path = _checkpoint_path(
                cfg.resolved_run_dir, arm, int(cfg.seed), global_step
            )
            rng = np.random.default_rng([int(cfg.seed), int(global_step), 0x4A])
            extra_state = {
                "phase": "phase4a",
                "arm": arm,
                "seed": int(cfg.seed),
                "prereg_hash": prereg_hash,
                "last_completed_stage_index": int(stage_index),
                "stage_steps_done": int(stage_steps),
                "global_step": int(global_step),
                "steps_per_task": int(cfg.per_task_steps),
                "max_steps": cfg.max_steps,
                "replay_ratio": cfg.resolved_replay_ratio,
                "prior_replay_ratio": float(cfg.prior_replay_ratio),
                "synth_train_mix": cl_data.SYNTH_TRAIN_MIX,
                "eval_points": _jsonable(eval_points),
                "stages": _jsonable(stages_done),
                "skipped_steps": int(skipped_steps_total),
                "finite_checks": dict(finite_checks_total),
                "elapsed_seconds": float(checkpoint_elapsed),
                "training_seconds": float(training_seconds),
                "tokens_trained": int(tokens_trained),
                "checkpoints": _jsonable(saved_checkpoints),
                "optimizer_report": _jsonable(optimizer_report),
            }
            if arm == "A3":
                base_ref = model_info.get("base") or {}
                base_meta = {
                    "tag": cl_upload.BASE_TAG,
                    "sha256": base_ref.get("base_sha256") or base_ref.get("sha256"),
                    "size_bytes": cl_upload.BASE_SIZE_BYTES,
                    "repo": cl_upload.BASE_REPO,
                }
                if base_meta["sha256"] is None and cfg.is_tiny:
                    base_meta["sha256"] = "tiny-fresh-init"
                    base_meta["tiny_model"] = True
                lora_config = {
                    "rank": int(cfg.lora_rank),
                    "alpha": float(cfg.lora_alpha),
                    "scale": float(cfg.lora_alpha) / float(cfg.lora_rank),
                    "targets": list(cl_train.ARM_HYPERPARAMS["A3"]["lora_targets"]),
                }
            else:
                base_meta = {
                    "tag": cl_upload.BASE_TAG if not cfg.is_tiny else "tiny-fresh-init",
                    "sha256": (model_info.get("base") or {}).get("base_sha256")
                    or (model_info.get("base") or {}).get("sha256")
                    or ("tiny-fresh-init" if cfg.is_tiny else cl_upload.BASE_SHA256),
                    "size_bytes": cl_upload.BASE_SIZE_BYTES if not cfg.is_tiny else None,
                    "repo": cl_upload.BASE_REPO,
                }
                if cfg.is_tiny and base_meta["sha256"] == "tiny-fresh-init":
                    base_meta["tiny_model"] = True
                lora_config = None
            ckpt_info = cl_train.save_arm_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                arm=arm,
                seed=int(cfg.seed),
                step=int(global_step),
                stream_pos=int(global_step) * int(cfg.effective_batch_tokens),
                rng=rng,
                base_checkpoint=base_meta,
                lora_config=lora_config,
                extra_state=extra_state,
            )
            ckpt_info["sha256"] = hub.sha256_file(ckpt_path)
            ckpt_info["tag"] = _checkpoint_tag(arm, int(cfg.seed))
            saved_checkpoints.append(ckpt_info)
        previous_point_label = stage_label

    derived = cl_eval.compute_derived_metrics(eval_points)
    total_elapsed = elapsed_seconds + (time.perf_counter() - started_at)
    artifact = _assemble_artifact(
        cfg, corpus, probes, prereg, prereg_hash, model_info,
        optimizer_report=optimizer_report,
        stages_done=stages_done,
        eval_points=eval_points,
        derived=derived,
        skipped_steps_total=skipped_steps_total,
        finite_checks_total=finite_checks_total,
        training_seconds=training_seconds,
        elapsed_seconds=total_elapsed,
        tokens_trained=tokens_trained,
        checkpoints=saved_checkpoints,
        retrieval_meta={
            "enabled": arm == "A4",
            "embedder_kind": retrieval_kind,
            "embedder_note": retrieval_note,
        },
        status="COMPLETED",
    )

    # -- optional guarded HF upload (A1/A2/A3 only; never latest) ---------
    if cfg.upload:
        if arm not in ("A1", "A2", "A3"):
            raise cl_upload.UploadGuardError(
                f"Phase 4a uploads exist only for trained arms A1/A2/A3; got {arm}"
            )
        if not saved_checkpoints:
            raise Phase4Error("--upload requested but no trained checkpoint was saved")
        remote = hub.open_remote()
        if remote is None:
            raise Phase4Error(
                "--upload requires the HF remote (set TMT_HUB_REMOTE=hf and HF token)"
            )
        final_ckpt = saved_checkpoints[-1]
        tag = _checkpoint_tag(arm, int(cfg.seed))
        kind = "adapter" if arm == "A3" else "weights"
        upload_result = cl_upload.guarded_upload(
            remote,
            final_ckpt["path"],
            tag=tag,
            arm=arm,
            seed=int(cfg.seed),
            kind=kind,
        )
        artifact["upload"] = upload_result

    _write_artifact(cfg, artifact)
    return artifact


def torch_amp_grad_scaler():
    torch = pretrain.torch
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def _assemble_artifact(
    cfg: Phase4Config,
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
    skipped_steps_total: int,
    finite_checks_total: Mapping[str, Any],
    training_seconds: float,
    elapsed_seconds: float,
    tokens_trained: int,
    checkpoints: Sequence[Mapping[str, Any]],
    retrieval_meta: Mapping[str, Any],
    status: str,
) -> dict[str, Any]:
    tok_per_s = (
        float(tokens_trained) / float(training_seconds)
        if training_seconds > 0
        else 0.0
    )
    base_info = dict(model_info.get("base") or {})
    retrieval_artifact = dict(retrieval_meta)
    if cfg.arm_norm == "A4":
        retrieval_artifact["stages"] = {
            stage: (eval_points.get(stage) or {}).get("retrieval_stats")
            for stage in EVAL_POINTS
            if (eval_points.get(stage) or {}).get("retrieval_stats") is not None
        }
    # Keep only content facts / paths; no optimizer moments leak here.
    param_count = int(model_info.get("param_count", 0))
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
            "base_checkpoint": base_info,
            "substrate": {
                "name": "tiny" if cfg.is_tiny else "phase3-window-final-step061035",
                "config": model_info.get("pretrain_config"),
                "param_count": param_count,
                "base_param_count": model_info.get("base_param_count"),
                "lora_param_count": model_info.get("lora_param_count"),
                "lora": model_info.get("lora"),
            },
            "hyperparameters": _jsonable(cl_train.ARM_HYPERPARAMS[cfg.arm_norm]),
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
            },
        },
        "schedule": {
            "tasks": list(TASK_ORDER),
            "steps_per_task": cfg.per_task_steps,
            "total_planned_steps": cfg.total_planned_steps,
            "max_steps": cfg.max_steps,
            "effective_batch_tokens": cfg.effective_batch_tokens,
            "eval_points": list(EVAL_POINTS),
            "synth_train_mix": cl_data.SYNTH_TRAIN_MIX,
            "replay_ratio": cfg.resolved_replay_ratio,
            "prior_replay_ratio": float(cfg.prior_replay_ratio),
        },
        "training": {
            "optimizer": _jsonable(optimizer_report),
            "reset_optimizer": bool(cl_train.ARM_HYPERPARAMS[cfg.arm_norm]["reset_optimizer"]),
            "phase3_optimizer_loaded": False,
            "stages": _jsonable(stages_done),
            "skipped_steps": int(skipped_steps_total),
            "finite_checks": _jsonable(dict(finite_checks_total)),
            "tokens_trained": int(tokens_trained),
            "tok_per_s": tok_per_s,
            "elapsed_s": float(training_seconds),
            "global_step": int(
                sum(int(v.get("steps_completed", 0)) for v in stages_done.values())
            ),
        },
        "eval": _jsonable(eval_points),
        "derived": _jsonable(derived),
        "retrieval": _jsonable(retrieval_artifact),
        "checkpoints": _jsonable(list(checkpoints)),
        "elapsed_seconds": float(elapsed_seconds),
        "tok_per_s": tok_per_s,
        "skipped_steps": int(skipped_steps_total),
        "finite_checks": _jsonable(dict(finite_checks_total)),
    }
    return artifact


def _write_artifact(cfg: Phase4Config, artifact: Mapping[str, Any]) -> None:
    if not cfg.write:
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
    lines = [
        f"phase4a {artifact.get('status')} arm {artifact.get('arm')} "
        f"seed {artifact.get('seed')} prereg_hash {artifact.get('prereg_hash')}",
    ]
    training = artifact.get("training") or {}
    lines.append(
        f"steps {training.get('global_step', 0)} "
        f"skipped_steps {training.get('skipped_steps', 0)} "
        f"tok/s {training.get('tok_per_s', 0.0):.1f} "
        f"elapsed_s {artifact.get('elapsed_seconds', 0.0):.2f}"
    )
    derived = artifact.get("derived") or {}
    acq = derived.get("ACQUIRE") or {}
    ret = derived.get("RETAIN") or {}
    lines.append(f"ACQUIRE {json.dumps(acq, sort_keys=True)}")
    lines.append(f"RETAIN {json.dumps(ret, sort_keys=True)}")
    lines.append(f"BWT {derived.get('BWT')}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args, parser)
    if args.dry_run or args.print_prereg_hash:
        try:
            result = dry_run(cfg)
        except (Phase4Error, OSError, ValueError) as exc:
            parser.error(str(exc))
        hash_only = bool(args.print_prereg_hash and not args.dry_run)
        print(format_dry_run(result, hash_only=hash_only, as_json=bool(args.json)))
        return 0
    try:
        artifact = run_phase4(cfg)
    except (Phase4Error, cl_upload.UploadGuardError, hub.HubError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(format_summary(artifact))
    if args.json:
        print(json.dumps(_jsonable(artifact), indent=2, sort_keys=True))
    if cfg.write:
        print(f"\nwrote {cfg.resolved_out}")
    return 0 if artifact["status"] in ("COMPLETED", "EVAL_ONLY", "STOPPED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
