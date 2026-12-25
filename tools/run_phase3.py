#!/usr/bin/env python
"""Phase 3 ``window`` (8/80) runner scaffold: locked substrate, guarded budget, prereg hash.

Plan: TMT-UNIFIED-PLAN.md §8 Phase 3 on the Phase 2 LOCKED winner - ``window``
(Arm A, ``n_heads`` 8 / ``head_dim`` 80; ADR-0019 addendum 2026-12-18). This is a
thin CLI over the frozen trainer interface (:mod:`tmt3.train.pretrain`): the
training loop is never re-implemented here.

Locked substrate
    arm window, d_model 640, 12 layers, d_ff 1280, window 512, chunk 64,
    n_heads 8 (head_dim 80), byte vocab, seq_len 1024, precision fp16-amp,
    lr 3e-4, weight decay 0.1, grad clip 1.0, seed 0, and an effective batch of
    8192 tokens (micro-batch x grad accumulation x seq_len).

Recipe (defaults)
    500M tokens = 61,035 steps at 8192 tokens/step; an early safety checkpoint
    at step 1,000, then a promotion/eval every 2,500 steps, the explicit extra
    checkpoint/eval at the 100M-token milestone (step 12,208) and the final one
    (step 61,035) - 27 promotion boundaries in total.
    ``val_fraction`` 0.01 (~5,900 windows at a 600M-token corpus) is the internal
    validation split; internal val is IN-DOMAIN (held-out windows of the
    FineWeb-Edu training stream), while the ``eval``/``eval_shift`` probes are
    OUT-OF-DOMAIN transfer probes. Wall-clock hard cap 11 h - at the measured
    1.32 CU/h that is <= 14.52 CU, i.e. >= 43.84 CU left from a 58.36 CU
    balance - with an abort guard at <= 41.0 CU. A resume prices only the
    REMAINING steps at the accepted Phase B throughput
    (``RESUME_STEP_TOK_PER_S``), capped at the same 11 h; an unresolvable
    resume point falls back to the full cap.

How a run is organised (thin, resumable, observable)
    The trainer promotes at segment boundaries only, so the runner drives one
    ``train_arm`` call per promotion boundary (the early step, the 2,500-step
    grid, the 100M milestone and the final step) and chains them through the
    trainer's own ``resume_from`` path: weights, AdamW moments, GradScaler, RNG,
    data order and the step/token counters are restored exactly on the same
    device, so the split run reproduces the unbroken one. The corpus is loaded
    ONCE into a uint8 id array (memmap for a single file) and handed to every
    segment as ``train_arm(..., ids_cache=...)``, so the promotion segments
    never re-read/re-encode it. Each segment returns that promotion's bpb/bpb_se,
    loss, tok/s, skipped steps and its checkpoint; the checkpoint supplies the
    optimizer-state count and its exact byte size, and the optional external
    eval re-scores it read-only. The wall-clock cap is checked before every
    segment, so the overshoot is bounded by one promotion interval (2,500
    steps).

Per-promotion artefacts and disk hygiene
    Every promotion writes ``results/phase3-window-step{N}.json`` (the final
    consolidated artefact stays ``results/phase3-window.json``) and copies the
    trainer's ``metrics_<arm>.json`` to ``metrics_<arm>-step{N}.json`` before the
    next segment can overwrite it. After each promotion - and once more after a
    verified HF drain - superseded intermediate checkpoints are pruned from
    ``run_dir/checkpoints``, always keeping the latest checkpoint (the next
    resume), the 100M milestone, the best-val checkpoint and the final one; a
    checkpoint is only deleted when its bytes re-verify in the local hub and,
    when ``--sync`` is active, only after the sync queue reports its manifest
    digest SYNCED (i.e. the remote upload was verified).

Sync
    ``--sync`` requires ``hub.remote_kind() == "hf"`` (``TMT_HUB_REMOTE=hf``).
    A local remote is a no-op mirror, so it is refused - there is deliberately
    no ``--allow-local-sync`` bypass. The runner enqueues each promotion
    manifest itself (promoted=True, retain=None, final only for the last one)
    and drains at exit; a FAILED drain stops the run loudly. Promotions are
    enqueued under the dedicated ``phase3-`` namespace so
    ``--resume-from-hub`` can never pick up a smoke-run checkpoint.

Resume from the HF mirror (``--resume-from-hub``)
    Requires ``TMT_HUB_REMOTE=hf``. Selects the newest Phase 3 checkpoint by
    tag on the mirror (never the global ``refs/latest.json``, which a smoke run
    can move), downloads its blob through the hub remote, re-hashes it,
    cross-checks the pinned store fields via ``hub.pull`` and verifies the
    run-dir copy before resuming. A candidate that fails verification is
    skipped with its reason and the next one is tried.

External eval (decision: OFF by default)
    ``--eval-probes`` opts in to CE on the ``eval``/``eval_shift`` probe sets
    (``--eval-probe NAME=PATH`` overrides; a missing path is recorded SKIPPED,
    never silently dropped). When enabled it runs ONLY at the 100M milestone
    (step 12,208) and the final promotion (step 61,035), keeping every
    intermediate promotion cheap; CE/bpb per probe set are recorded at those
    two points. The CE ruler (tmt3.eval.ce_ruler) scores every held-out byte
    with a forward pass, so this roughly doubles-to-triples the eval cost -
    off by default keeps the pre-registration honest about it. Probe bytes are
    only ever read in eval mode, never trained on, and the overlap guard runs
    against the training corpus when ``--eval-overlap-guard`` is on (the
    default). The order-8 n-gram baseline quoted beside each CE is trained on
    a bounded deterministic 1 MiB sample of the corpus (``NGRAM_TRAIN_BYTES``),
    never the whole corpus; the overlap guard still checks the full bytes.

Pre-registration
    ``--print-config-hash`` / ``--dry-run`` resolve the config and print
    ``config_hash = tmt3.config.hash_payload(prereg_payload)``: the sha256 of the
    canonical JSON (sorted keys, no whitespace) of the pre-registered payload,
    which includes the corpus manifest sha256. Record that hash in RESULTS.md
    before the run; the run artefact repeats it next to the same payload so the
    pre-registration can be checked afterwards.

torch.compile (``--compile``)
    Off by default. When on, the trainer wraps the arm in ``torch.compile``
    (default mode, no max-autotune) and still runs the locked fp16-amp profile
    (autocast + GradScaler). It is a speed knob only: the locked substrate,
    effective batch and CU guards are unchanged, and the flag is part of the
    pre-registered payload (so enabling it changes the config hash).

Usage
    python tools/run_phase3.py --print-config-hash --data data/corpus-phase3
    python tools/run_phase3.py --dry-run --data data/corpus-phase3
    TMT_HUB_REMOTE=hf python tools/run_phase3.py --data data/corpus-phase3 \\
        --sync --colab-balance-cu 58.36
"""

from __future__ import annotations

import argparse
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
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _entry in (REPO_ROOT / "src", TOOLS_DIR):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import numpy as np  # noqa: E402

from run_bakeoff import git_sha, resolve_data  # noqa: E402
from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.eval import ce_ruler  # noqa: E402
from tmt3.train import pretrain, sync_hook  # noqa: E402
from tmt3.train.pretrain import BAKEOFF_ARMS, PretrainConfig  # noqa: E402


class Phase3Error(RuntimeError):
    """A Phase 3 refusal: locked-substrate violation, bad guard, or bad sync."""


# ---------------------------------------------------------------------------
# locked substrate and recipe constants
# ---------------------------------------------------------------------------

#: The Phase 3 substrate, LOCKED by the Phase 2 closeout (ADR-0019 addendum).
LOCKED_SUBSTRATE: dict[str, Any] = {
    "arm": "window",
    "d_model": 640,
    "n_layers": 12,
    "d_ff": 1280,
    "window": 512,
    "chunk": 64,
    "n_heads": 8,
    "head_dim": 80,
    "vocab": "byte",
    "seq_len": 1024,
}

#: Explicit Path 3 backbone bake-off presets. Default remains ``window`` with
#: 100% unchanged substrate, paths, CLI flags and prereg hash.
PRESETS: dict[str, dict[str, Any]] = {
    "window": {
        "run_name": "phase3-window-8x80",
        "substrate": dict(LOCKED_SUBSTRATE),
        "delta_kernel": None,
        "out": REPO_ROOT / "results" / "phase3-window.json",
        "run_dir": REPO_ROOT / "runs" / "phase3-window",
    },
    "tmt0-50m": {
        "run_name": "phase3-tmt0-50m",
        "substrate": {
            "arm": "tmt0",
            "d_model": 768,
            "n_layers": 12,
            "d_ff": 1536,
            "window": 512,
            "chunk": 64,
            "n_heads": 8,
            "head_dim": 96,
            "vocab": "byte",
            "seq_len": 1024,
        },
        "delta_kernel": None,
        "out": (
            REPO_ROOT / "results" / "path3_bakeoff" / "tmt0-50m" / "phase3-tmt0-50m.json"
        ),
        "run_dir": REPO_ROOT / "runs" / "path3_bakeoff" / "tmt0-50m",
    },
    "hybrid-49m": {
        "run_name": "phase3-hybrid-49m",
        "substrate": {
            "arm": "hybrid",
            "d_model": 640,
            "n_layers": 12,
            "d_ff": 1280,
            "window": 512,
            "chunk": 64,
            "n_heads": 8,
            "head_dim": 80,
            "vocab": "byte",
            "seq_len": 1024,
        },
        "delta_kernel": "reference",
        "out": (
            REPO_ROOT
            / "results"
            / "path3_bakeoff"
            / "hybrid-49m"
            / "phase3-hybrid-49m.json"
        ),
        "run_dir": REPO_ROOT / "runs" / "path3_bakeoff" / "hybrid-49m",
    },
}
PRESET_CHOICES = tuple(PRESETS)

#: The T4 precision profile of the run (fp16-amp; the CPU profile is fp32 only).
LOCKED_PRECISION = "fp16-amp"
LOCKED_LR = 3e-4
LOCKED_WD = 0.1
LOCKED_GRAD_CLIP = 1.0
LOCKED_SEED = 0

#: Effective batch in tokens: micro-batch x grad accumulation x seq_len.
EFFECTIVE_BATCH_TOKENS = 8192

#: Accepted Phase B throughput measurement on the T4 target for one locked
#: 8,192-token step: b8 + torch.compile reaches 27,806.89 tok/s, i.e.
#: 8192 / 27,806.89 ~ 0.294603 s per optimizer step. This ONLY tightens the
#: budget projection of the guard when a run resumes (it prices
#: total_steps - start_step instead of the full schedule); it never relaxes the
#: hard max_wall_hours cap (the projection is capped at it) nor the CU abort
#: floor.
RESUME_STEP_TOK_PER_S = 27_806.89
RESUME_SECONDS_PER_STEP = EFFECTIVE_BATCH_TOKENS / RESUME_STEP_TOK_PER_S

DEFAULT_TOKENS = 500_000_000
DEFAULT_PROMOTE_EVERY = 2_500
#: Early safety checkpoint: one promotion at this step before the 2,500 grid.
DEFAULT_EARLY_STEP = 1_000
DEFAULT_MILESTONE_TOKENS = 100_000_000
DEFAULT_VAL_FRACTION = 0.01
DEFAULT_EVAL_BATCH = 16
DEFAULT_EVAL_MAX_WINDOWS = 4096
DEFAULT_MAX_WALL_HOURS = 11.0
DEFAULT_ABORT_BELOW_CU = 41.0
#: Measured T4 billing rate (RESULTS.md: 3.08 CU for a 2.33 h bake-off run ~ 1.32 CU/h).
DEFAULT_CU_PER_HOUR = 1.32
DEFAULT_OUT = REPO_ROOT / "results" / "phase3-window.json"
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "phase3-window"

#: Corpus metadata file inside a data directory (never trained on).
MANIFEST_NAME = "manifest.json"
#: Required checkpoint-hub remote for --sync; there is no local bypass.
SYNC_REMOTE_REQUIRED = "hf"
#: NO-REGRESSION tolerance used for the sync decision (the trainer's own default).
NO_REGRESSION_TOL = 0.02
#: Probe set names used by --eval-probes when no explicit --eval-probe is passed.
DEFAULT_PROBE_SETS = (("eval", "eval"), ("eval_shift", "eval_shift"))
#: Cap on the order-8 n-gram baseline's training table beside each probe CE.
#: This only bounds the expensive pure-Python n-gram ingest: the overlap guard
#: still checks the probes against the FULL corpus bytes (corpus_bytes), and
#: the sample is a deterministic multi-shard prefix, never a 600 MB read.
NGRAM_TRAIN_BYTES = 1_048_576

#: Reclaim policy (hash-pinned in the prereg payload): after an external VM
#: reclaim the run may auto-relaunch at most twice, only while the remaining
#: Colab balance and the cumulative Phase 3 spend stay inside the envelope, and
#: only from a verified HF checkpoint at/after step 1,000 - never from step 0.
RECLAIM_MAX_RELAUNCHES = 2
RECLAIM_MIN_BALANCE_CU = 42.5
RECLAIM_MAX_PHASE3_SPEND_CU = 14.0
#: Phase 3 spend already incurred before this window (Phase C reclaim).
RECLAIM_SPENT_CU = 0.79
RECLAIM_MIN_CHECKPOINT_STEP = 1_000

#: Dedicated Phase 3 namespace on the HF mirror. Smoke runs never use it, so
#: --resume-from-hub can never pick a smoke checkpoint (it also deliberately
#: ignores the global refs/latest.json pointer, which a smoke run could move).
PHASE3_HUB_PREFIX = "phase3-"
_PHASE3_HUB_TAG = re.compile(r"^phase3-window-(?:final-)?step(\d+)$")

PREREG_SCHEMA = "tmt3.phase3.prereg.v1"
ARTIFACT_SCHEMA = "tmt3.phase3.artifact.v1"

VAL_WINDOWS_NOTE = (
    "val_fraction 0.01 holds out 1% of the packed windows for internal "
    "validation (~5,900 windows at a 600M-token corpus; train_arm computes the "
    "exact count from the pinned corpus). Internal val is IN-DOMAIN; the "
    "eval/eval_shift probes are OUT-OF-DOMAIN transfer probes"
)

#: What each number measures - recorded in every artefact so an in-domain val
#: CE is never read as a transfer result (or the other way around).
EVAL_SEMANTICS = {
    "internal_val": {
        "domain": "IN-DOMAIN",
        "note": (
            "held-out packed windows of the Phase 3 FineWeb-Edu training "
            "corpus (train_arm's val split), scored as per-window CE mean ± SE"
        ),
        "batch": DEFAULT_EVAL_BATCH,
        "max_windows": DEFAULT_EVAL_MAX_WINDOWS,
    },
    "external_probes": {
        "domain": "OUT-OF-DOMAIN",
        "sets": ["eval", "eval_shift"],
        "note": (
            "read-only transfer probes scored with the CE ruler; never trained "
            "on, and only run at the 100M milestone and the final promotion "
            "when --eval-probes is enabled"
        ),
    },
    "comparability": (
        "internal val and probe CE measure different distributions; they are "
        "recorded side by side but must not be compared directly"
    ),
}

_STEP_RE = re.compile(r"step(\d+)")


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Phase3Config:
    """One Phase 3 run: locked substrate + budget + guards + IO switches."""

    # -- preset & locked substrate (only the preset's locked values are accepted)
    preset: str = "window"
    arm: str = "window"
    d_model: int = 640
    n_layers: int = 12
    d_ff: int = 1280
    window: int = 512
    chunk: int = 64
    n_heads: int = 8
    head_dim: int = 80
    vocab: str = "byte"
    seq_len: int = 1024
    delta_kernel: str | None = None
    precision: str = LOCKED_PRECISION
    lr: float = LOCKED_LR
    wd: float = LOCKED_WD
    grad_clip: float = LOCKED_GRAD_CLIP
    seed: int = LOCKED_SEED

    # -- budget ------------------------------------------------------------
    tokens: int = DEFAULT_TOKENS
    #: Micro-batch fed to the model; grad_accum keeps the effective batch at 8192.
    batch_size: int = 8
    grad_accum: int = 1
    promote_every: int = DEFAULT_PROMOTE_EVERY
    #: Early safety checkpoint at this step (0 disables it).
    early_step: int = DEFAULT_EARLY_STEP
    #: Extra checkpoint/eval trigger at this many tokens (0 disables it).
    milestone_tokens: int = DEFAULT_MILESTONE_TOKENS
    #: Optional early stopping boundary (keeps the 500M prereg recipe unchanged).
    stop_at_step: int | None = None
    #: Optional smoke-only cap (e.g. MX150 FP32 ``--max-steps 1``); never alters prereg.
    max_steps: int | None = None
    val_fraction: float = DEFAULT_VAL_FRACTION
    #: Internal-val eval batch and the deterministic stride cap (VRAM/time).
    eval_batch: int = DEFAULT_EVAL_BATCH
    eval_max_windows: int = DEFAULT_EVAL_MAX_WINDOWS
    #: Wrap the arm in torch.compile (default mode). Off by default; allowed
    #: with the locked fp16-amp profile, and part of the prereg hash.
    torch_compile: bool = False
    #: When sync is off, also prune unreferenced hub blobs for pruned intermediates.
    prune_hub: bool = False

    # -- guards ------------------------------------------------------------
    max_wall_hours: float = DEFAULT_MAX_WALL_HOURS
    abort_below_cu: float = DEFAULT_ABORT_BELOW_CU
    cu_per_hour: float = DEFAULT_CU_PER_HOUR
    #: Preflight inputs (parsed from `colab usage` only when explicitly asked).
    colab_balance_cu: float | None = None
    colab_usage_rate: float | None = None
    #: Wall hours already spent by earlier sessions of the same run.
    elapsed_hours_before: float = 0.0

    # -- IO ----------------------------------------------------------------
    data: tuple[str, ...] = ()
    out: Path = DEFAULT_OUT
    run_dir: Path = DEFAULT_RUN_DIR
    sync: bool = False
    resume: bool = False
    resume_from: str | None = None
    #: Pull the newest verified Phase 3 checkpoint from the HF mirror first.
    resume_from_hub: bool = False
    eval_probes: bool = False
    eval_overlap_guard: bool = True
    probe_sets: tuple[tuple[str, str], ...] = ()
    write: bool = True

    # -- derived -----------------------------------------------------------
    @property
    def effective_batch_tokens(self) -> int:
        """micro-batch x grad accumulation x seq_len (locked to 8192)."""
        return int(self.batch_size) * int(self.grad_accum) * int(self.seq_len)

    @property
    def total_steps(self) -> int:
        """Optimizer steps for the token budget (>= 1)."""
        return max(1, int(self.tokens) // self.effective_batch_tokens)

    @property
    def trained_tokens(self) -> int:
        return self.total_steps * self.effective_batch_tokens

    @property
    def milestone_step(self) -> int | None:
        """First step at/after the milestone token count (None when disabled)."""
        return milestone_step(self.milestone_tokens)

    def validate(self) -> None:
        """Refuse anything outside the chosen preset's locked substrate and budget."""
        if self.preset not in PRESETS:
            raise Phase3Error(
                f"unknown preset {self.preset!r}; expected one of {PRESET_CHOICES}"
            )
        preset_spec = PRESETS[self.preset]
        locked_substrate = preset_spec["substrate"]
        locked_kernel = preset_spec["delta_kernel"]
        if self.arm not in BAKEOFF_ARMS:
            raise Phase3Error(
                f"unknown arm {self.arm!r}; preset {self.preset!r} is locked to "
                f"{locked_substrate['arm']!r} (known arms {BAKEOFF_ARMS})"
            )
        for name, locked in locked_substrate.items():
            got = getattr(self, name)
            if got != locked:
                if self.preset == "window":
                    raise Phase3Error(
                        f"locked substrate field {name}={got!r} != {locked!r}: Phase 3 is "
                        "the Phase 2 LOCKED window 8/80 substrate (ADR-0019 addendum)"
                    )
                raise Phase3Error(
                    f"preset {self.preset!r} locked substrate field {name}={got!r} "
                    f"!= {locked!r}"
                )
        if locked_kernel is not None and self.delta_kernel != locked_kernel:
            raise Phase3Error(
                f"preset {self.preset!r} locks delta_kernel={locked_kernel!r}, "
                f"got {self.delta_kernel!r}"
            )
        if locked_kernel is None and self.delta_kernel is not None:
            raise Phase3Error(
                f"preset {self.preset!r} does not use delta_kernel={self.delta_kernel!r}"
            )
        if self.d_model // self.n_heads != self.head_dim:
            raise Phase3Error(
                f"head_dim {self.head_dim} != d_model // n_heads "
                f"({self.d_model} // {self.n_heads})"
            )
        if self.precision not in pretrain.PRECISIONS:
            raise Phase3Error(
                f"unknown precision {self.precision!r}; expected one of {pretrain.PRECISIONS}"
            )
        is_smoke = self.max_steps is not None
        if self.max_steps is not None:
            if (
                isinstance(self.max_steps, bool)
                or not isinstance(self.max_steps, int)
                or self.max_steps < 1
            ):
                raise Phase3Error(
                    f"max_steps must be an int >= 1, got {self.max_steps!r}"
                )
        if self.stop_at_step is not None:
            if (
                isinstance(self.stop_at_step, bool)
                or not isinstance(self.stop_at_step, int)
                or self.stop_at_step < 1
            ):
                raise Phase3Error(
                    f"stop_at_step must be an int >= 1, got {self.stop_at_step!r}"
                )
        if self.precision != LOCKED_PRECISION and not (
            is_smoke and self.precision == "fp32"
        ):
            raise Phase3Error(
                f"precision {self.precision!r} != locked {LOCKED_PRECISION!r} "
                "(the T4 profile; the CPU profile is fp32)"
            )
        if not isinstance(self.torch_compile, bool):
            raise Phase3Error(
                f"torch_compile must be a bool, got {self.torch_compile!r}"
            )
        # --compile is explicitly allowed with the locked fp16-amp profile
        # (autocast + GradScaler around the compiled callable); it is a speed
        # knob and never relaxes a substrate or budget guard.
        if self.torch_compile and self.precision != LOCKED_PRECISION:
            raise Phase3Error(
                f"--compile needs the {LOCKED_PRECISION!r} T4 profile, "
                f"got {self.precision!r}"
            )
        for name, value in (
            ("lr", self.lr),
            ("wd", self.wd),
            ("grad_clip", self.grad_clip),
        ):
            locked = {"lr": LOCKED_LR, "wd": LOCKED_WD, "grad_clip": LOCKED_GRAD_CLIP}[name]
            if float(value) != float(locked):
                raise Phase3Error(f"locked {name}={value!r} != {locked!r}")
        if int(self.seed) != LOCKED_SEED:
            raise Phase3Error(f"locked seed={self.seed!r} != {LOCKED_SEED!r}")
        for name, value in (
            ("batch_size", self.batch_size),
            ("grad_accum", self.grad_accum),
            ("tokens", self.tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise Phase3Error(f"{name} must be an int >= 1, got {value!r}")
        effective = self.effective_batch_tokens
        if effective != EFFECTIVE_BATCH_TOKENS:
            valid = [
                f"({micro},{accum})"
                for micro in (8, 4, 2, 1)
                for accum in (1, 2, 4, 8)
                if micro * accum * self.seq_len == EFFECTIVE_BATCH_TOKENS
            ]
            overshoot = (
                f" A b{self.batch_size} micro-batch at seq_len {self.seq_len} is "
                f"already {self.batch_size * self.seq_len} tokens/step, and "
                "accumulation can only multiply it - it cannot restore "
                f"{EFFECTIVE_BATCH_TOKENS}."
                if self.batch_size * self.seq_len >= EFFECTIVE_BATCH_TOKENS
                else ""
            )
            raise Phase3Error(
                f"effective batch = batch_size({self.batch_size}) x "
                f"grad_accum({self.grad_accum}) x seq_len({self.seq_len}) = "
                f"{effective} tokens != locked {EFFECTIVE_BATCH_TOKENS}; valid "
                f"(micro-batch, grad-accum) pairs at seq_len {self.seq_len}: "
                f"{', '.join(valid)}.{overshoot}"
            )
        if self.promote_every < 1:
            raise Phase3Error(f"promote_every must be >= 1, got {self.promote_every!r}")
        if (
            isinstance(self.early_step, bool)
            or not isinstance(self.early_step, int)
            or self.early_step < 0
        ):
            raise Phase3Error(
                f"early_step must be an int >= 0 (0 disables), got {self.early_step!r}"
            )
        if self.milestone_tokens < 0:
            raise Phase3Error(
                f"milestone_tokens must be >= 0 (0 disables), got {self.milestone_tokens!r}"
            )
        if not 0.0 < float(self.val_fraction) < 1.0:
            raise Phase3Error(f"val_fraction must be in (0, 1), got {self.val_fraction!r}")
        for name in ("eval_batch", "eval_max_windows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise Phase3Error(f"{name} must be an int >= 1, got {value!r}")
        if self.resume_from is not None and self.resume_from_hub:
            raise Phase3Error(
                "--resume-from (local path) and --resume-from-hub are mutually "
                "exclusive: pick one source"
            )
        if not float(self.max_wall_hours) > 0:
            raise Phase3Error(
                f"max_wall_hours must be > 0, got {self.max_wall_hours!r}"
            )
        if float(self.abort_below_cu) < 0:
            raise Phase3Error(
                f"abort_below_cu must be >= 0, got {self.abort_below_cu!r}"
            )
        if not float(self.cu_per_hour) > 0:
            raise Phase3Error(f"cu_per_hour must be > 0, got {self.cu_per_hour!r}")
        if float(self.elapsed_hours_before) < 0:
            raise Phase3Error(
                f"elapsed_hours_before must be >= 0, got {self.elapsed_hours_before!r}"
            )


# ---------------------------------------------------------------------------
# corpus identity + pre-registered payload/hash
# ---------------------------------------------------------------------------
def resolve_corpus(cfg: Phase3Config) -> tuple[list[Path], dict]:
    """``--data`` path(s) -> (file list, provenance); empty when none is given."""
    if not cfg.data:
        return [], {"status": "NONE", "reason": "no --data supplied"}
    return resolve_data(list(cfg.data))


def corpus_identity(provenance: dict | None) -> dict:
    """The corpus fields that enter the pre-registered hash.

    Only content-derived values are hashed (manifest sha256, file count, total
    bytes) - never absolute paths - so the same pinned corpus hashes the same
    on every machine/checkout.
    """
    if not provenance or provenance.get("status") != "RESOLVED":
        return {"manifest_sha256": None, "n_files": None, "total_bytes": None}
    return {
        "manifest_sha256": provenance.get("manifest_sha256"),
        "n_files": int(provenance["n_files"]),
        "total_bytes": int(provenance["total_bytes"]),
    }


def resolve_probe_sets(cfg: Phase3Config) -> list[tuple[str, str]]:
    """Probe sets to score: explicit pairs, else eval/eval_shift when opted in."""
    if not cfg.eval_probes:
        return []
    if cfg.probe_sets:
        return [tuple(pair) for pair in cfg.probe_sets]
    return list(DEFAULT_PROBE_SETS)


def probe_promotion(cfg: Phase3Config, step: int) -> bool:
    """True iff out-of-domain probes run at this promotion.

    ``--eval-probes`` is off by default; when enabled the probes run ONLY at
    the 100M milestone and the final promotion, so every intermediate
    2,500-step promotion (including the early step-1,000 safety checkpoint)
    stays cheap (the CE ruler scores every held-out byte).
    """
    if not cfg.eval_probes:
        return False
    step = int(step)
    return step == cfg.milestone_step or step == int(cfg.total_steps)


def prereg_payload(
    cfg: Phase3Config, corpus: dict, probe_sets: list[tuple[str, str]] | None = None
) -> dict:
    """The pre-registered payload; its canonical-JSON sha256 is the config hash."""
    probe_sets = resolve_probe_sets(cfg) if probe_sets is None else list(probe_sets)
    spec = PRESETS[cfg.preset]
    substrate = {name: getattr(cfg, name) for name in LOCKED_SUBSTRATE}
    if spec["delta_kernel"] is not None:
        substrate["delta_kernel"] = cfg.delta_kernel
    return {
        "schema": PREREG_SCHEMA,
        "run_name": spec["run_name"],
        "phase": 3,
        "substrate": substrate,
        "optimizer": {
            "lr": cfg.lr,
            "weight_decay": cfg.wd,
            "grad_clip": cfg.grad_clip,
            "seed": cfg.seed,
        },
        "compile": {
            "torch_compile": bool(cfg.torch_compile),
            "mode": "default",
        },
        "budget": {
            "tokens": cfg.tokens,
            "steps": cfg.total_steps,
            "trained_tokens": cfg.trained_tokens,
            "micro_batch": cfg.batch_size,
            "grad_accum": cfg.grad_accum,
            "effective_batch_tokens": EFFECTIVE_BATCH_TOKENS,
            "promote_every": cfg.promote_every,
            "early_step": cfg.early_step,
            "milestone_tokens": cfg.milestone_tokens,
            "val_fraction": cfg.val_fraction,
        },
        "guards": {
            "max_wall_hours": cfg.max_wall_hours,
            "abort_below_cu": cfg.abort_below_cu,
            "cu_per_hour": cfg.cu_per_hour,
        },
        "reclaim": {
            "trigger": "external VM reclaim",
            "max_auto_relaunches": RECLAIM_MAX_RELAUNCHES,
            "allowed_only_if": {
                "balance_cu_gt": RECLAIM_MIN_BALANCE_CU,
                "cumulative_phase3_spend_cu_lt": RECLAIM_MAX_PHASE3_SPEND_CU,
                "phase3_spend_already_incurred_cu": RECLAIM_SPENT_CU,
                "verified_hub_checkpoint_min_step": RECLAIM_MIN_CHECKPOINT_STEP,
            },
            "hub_repo": hub.DEFAULT_HF_REPO,
            "checkpoint_verified": (
                "manifest + blob re-hash on the HF mirror before any resume"
            ),
            "never_restart_from_step": 0,
            "policy": (
                "on an external VM reclaim: auto-relaunch at most "
                f"{RECLAIM_MAX_RELAUNCHES} times, only when the Colab balance is "
                f"> {RECLAIM_MIN_BALANCE_CU:g} CU, the cumulative Phase 3 spend "
                f"(including the {RECLAIM_SPENT_CU:g} CU already spent) is "
                f"< {RECLAIM_MAX_PHASE3_SPEND_CU:g} CU, and a verified checkpoint "
                f">= step {RECLAIM_MIN_CHECKPOINT_STEP} exists on "
                f"{hub.DEFAULT_HF_REPO}; resume from it, never from step 0"
            ),
        },
        "sync": {"remote_kind_required": SYNC_REMOTE_REQUIRED},
        "corpus": corpus,
        "eval": {
            "eval_probes": bool(cfg.eval_probes),
            "probe_sets": [list(pair) for pair in probe_sets],
            "probe_schedule": "100M milestone and final promotion only",
            "probe_domain": "OUT-OF-DOMAIN transfer probes",
            "internal_val_domain": "IN-DOMAIN FineWeb-Edu held-out windows",
            "internal_val_batch": cfg.eval_batch,
            "internal_val_max_windows": cfg.eval_max_windows,
        },
    }


def config_hash(
    cfg: Phase3Config, corpus: dict, probe_sets: list[tuple[str, str]] | None = None
) -> str:
    """``tmt3.config.hash_payload`` of the pre-registered payload."""
    return hash_payload(prereg_payload(cfg, corpus, probe_sets))


# ---------------------------------------------------------------------------
# guards: wall-clock cap and CU abort floor
# ---------------------------------------------------------------------------
def resume_start_step(cfg: Phase3Config, *, remote=None) -> int | None:
    """The step the next resume would start from, or None when unresolvable.

    Never downloads a checkpoint: ``--resume-from`` reads the local checkpoint
    metadata, ``--resume-from-hub`` lists the Phase 3 tags on the hub remote
    (via :func:`phase3_hub_candidates` - never the global ``refs/latest.json``,
    which a smoke run can move), and ``--resume`` reads the newest local
    checkpoint's metadata. Any failure (hub error, unreadable checkpoint, no
    remote) returns None so the caller falls back to the full max_wall_hours
    projection instead of ever assuming a resume point.
    """
    try:
        if cfg.resume_from is not None:
            return int(checkpoint_summary(cfg.resume_from)["step"])
        if cfg.resume_from_hub:
            if hub.remote_kind() != SYNC_REMOTE_REQUIRED:
                return None
            remote = hub.open_remote() if remote is None else remote
            if remote is None:
                return None
            candidates = phase3_hub_candidates(remote)
            return int(candidates[0]["step"]) if candidates else None
        if cfg.resume:
            path = latest_checkpoint(Path(cfg.run_dir))
            return None if path is None else int(checkpoint_summary(path)["step"])
    except (hub.HubError, Phase3Error, OSError, KeyError, TypeError, ValueError):
        return None
    return None


def guard_report(
    cfg: Phase3Config, *, remote=None, start_step: int | None = None
) -> dict:
    """Audit the wall-clock / CU envelope; ``ok`` is None until a balance is known.

    Never raises: the dry run records the same block, and a False ``ok`` is
    turned into a refusal by :func:`check_guards` before any training.

    When a resume is requested the projection prices only the steps still
    ahead: ``start_step`` is resolved from the resume checkpoint (see
    :func:`resume_start_step`; ``remote``/``start_step`` let a test inject a
    fake remote or a known step) and the wall hours are
    ``(total_steps - start_step) * RESUME_SECONDS_PER_STEP / 3600``, capped at
    ``max_wall_hours``. RESUME_SECONDS_PER_STEP comes from the accepted Phase B
    measurement (b8 + torch.compile, 27,806.89 tok/s); this only tightens the
    projection for a resume - the hard max_wall_hours cap and the CU abort
    floor still apply, and an unresolvable resume falls back to pricing the
    full max_wall_hours.
    """
    rate = (
        float(cfg.colab_usage_rate)
        if cfg.colab_usage_rate is not None
        else float(cfg.cu_per_hour)
    )
    resume_requested = bool(cfg.resume or cfg.resume_from or cfg.resume_from_hub)
    if start_step is None and resume_requested:
        start_step = resume_start_step(cfg, remote=remote)
    remaining_steps = (
        None if start_step is None else max(0, int(cfg.total_steps) - int(start_step))
    )
    if remaining_steps is None:
        projected_hours = float(cfg.max_wall_hours)
    else:
        projected_hours = min(
            float(cfg.max_wall_hours),
            remaining_steps * RESUME_SECONDS_PER_STEP / 3600.0,
        )
    projected = projected_hours * rate
    balance = None if cfg.colab_balance_cu is None else float(cfg.colab_balance_cu)
    projected_balance = None if balance is None else balance - projected
    ok: bool | None = None
    reason: str | None = None
    if balance is not None:
        ok = bool(balance > cfg.abort_below_cu and projected_balance >= cfg.abort_below_cu)
        if not ok:
            if remaining_steps is None:
                basis = f"{cfg.max_wall_hours:g} h x {rate:g} CU/h"
            else:
                basis = (
                    f"{projected_hours:.2f} h for {remaining_steps} remaining steps "
                    f"(resume from step {start_step}) x {rate:g} CU/h"
                )
            reason = (
                f"balance {balance:g} CU - projected spend {projected:.2f} CU "
                f"({basis}) = {projected_balance:.2f} CU < abort floor "
                f"{cfg.abort_below_cu:g} CU"
            )
    return {
        "max_wall_hours": float(cfg.max_wall_hours),
        "abort_below_cu": float(cfg.abort_below_cu),
        "cu_per_hour": float(cfg.cu_per_hour),
        "usage_rate_cu_per_hour": rate,
        "resume_requested": resume_requested,
        "start_step": None if start_step is None else int(start_step),
        "remaining_steps": remaining_steps,
        "projected_hours": projected_hours,
        "balance_cu": balance,
        "projected_spend_cu": projected,
        "projected_balance_cu": projected_balance,
        "ok": ok,
        "reason": reason,
        "inputs_source": (
            "no balance supplied: pass --colab-balance-cu or --colab-usage FILE "
            "(the guard is PENDING, never assumed)"
        )
        if balance is None
        else "preflight inputs; not part of the prereg hash",
    }


def check_guards(
    cfg: Phase3Config, *, remote=None, start_step: int | None = None
) -> dict:
    """The guard report, refusing to start when the cap/floor envelope is violated."""
    report = guard_report(cfg, remote=remote, start_step=start_step)
    if report["ok"] is False:
        raise Phase3Error(f"CU guard refuses this run: {report['reason']}")
    return report


# ---------------------------------------------------------------------------
# sync gating (hf only, no local bypass)
# ---------------------------------------------------------------------------
def remote_kind_info() -> dict:
    """``$TMT_HUB_REMOTE`` as (kind, error); never raises."""
    try:
        return {"remote_kind": hub.remote_kind(), "error": None}
    except hub.HubError as exc:
        return {"remote_kind": None, "error": str(exc)}


def require_hf_remote(kind: str) -> None:
    """Refuse --sync against anything but the hf remote (a local one is a no-op)."""
    if kind != SYNC_REMOTE_REQUIRED:
        raise Phase3Error(
            f"--sync needs TMT_HUB_REMOTE={SYNC_REMOTE_REQUIRED!r} (the "
            f"{hub.DEFAULT_HF_REPO} mirror), got {kind!r}: a local hub is a no-op "
            "mirror and there is deliberately no --allow-local-sync bypass"
        )


def open_phase3_sync_hook(cfg: Phase3Config):
    """The sync hook for this run, or None; refuses a non-hf remote first."""
    if not cfg.sync:
        return None
    require_hf_remote(hub.remote_kind())
    return sync_hook.open_sync_hook(cfg.run_dir)


def sync_block(cfg: Phase3Config, *, hook_opened: bool = False) -> dict:
    """Artefact sync record (dry run included): policy, queue, entries, drain."""
    info = remote_kind_info()
    return {
        "requested": bool(cfg.sync),
        "required_remote_kind": SYNC_REMOTE_REQUIRED,
        "remote_kind": info["remote_kind"],
        "remote_error": info["error"],
        "would_refuse": bool(cfg.sync and info["remote_kind"] != SYNC_REMOTE_REQUIRED),
        "no_local_bypass": True,
        "hook_opened": bool(hook_opened),
        "queue_path": None,
        "enqueued": [],
        "entries": [],
        "drain": None,
        "drain_error": None,
    }


# ---------------------------------------------------------------------------
# schedule: promotion boundaries and resume chaining
# ---------------------------------------------------------------------------
def milestone_step(milestone_tokens: int) -> int | None:
    """First step whose cumulative tokens reach ``milestone_tokens`` (ceil)."""
    tokens = int(milestone_tokens)
    if tokens <= 0:
        return None
    return -(-tokens // EFFECTIVE_BATCH_TOKENS)


def promotion_steps(
    total_steps: int,
    promote_every: int,
    milestone: int | None = None,
    start_step: int = 0,
    early_step: int | None = DEFAULT_EARLY_STEP,
) -> list[int]:
    """Segment boundaries: early step + promotion grid + milestone + final, after ``start``.

    Each boundary is the end of one resume-chained ``train_arm`` segment, i.e.
    exactly one promotion (checkpoint + internal eval + optional external eval).
    ``early_step`` is the early safety checkpoint (None/0 disables it). Every
    boundary is strictly greater than ``start_step``, so a resumed run never
    re-runs a promotion it already completed; the milestone and final steps are
    only added when they are still ahead.
    """
    total_steps, promote_every, start_step = (
        int(total_steps),
        int(promote_every),
        int(start_step),
    )
    if promote_every < 1:
        raise Phase3Error(f"promote_every must be >= 1, got {promote_every}")
    if total_steps <= start_step:
        raise Phase3Error(
            f"nothing to run: start step {start_step} >= target {total_steps}"
        )
    first = (start_step // promote_every + 1) * promote_every
    boundaries = set(range(first, total_steps, promote_every))
    if early_step is not None and start_step < int(early_step) < total_steps:
        boundaries.add(int(early_step))
    if milestone is not None and start_step < int(milestone) < total_steps:
        boundaries.add(int(milestone))
    boundaries.add(total_steps)
    return sorted(boundaries)


def latest_checkpoint(out_dir: Path) -> Path | None:
    """Newest checkpoint under ``out_dir/checkpoints`` (mirrors the trainer's rank)."""
    candidates = list((Path(out_dir) / "checkpoints").glob("*.npz"))
    if not candidates:
        return None

    def rank(path: Path) -> tuple[int, float]:
        match = _STEP_RE.search(path.stem)
        return (int(match.group(1)) if match else -1, path.stat().st_mtime)

    return max(candidates, key=rank)


def start_checkpoint(cfg: Phase3Config) -> Path | None:
    """The checkpoint a resumed run starts from (``--resume-from`` wins).

    Precedence: an explicit local ``--resume-from`` path, then
    ``--resume-from-hub`` (newest verified Phase 3 checkpoint pulled from the
    HF mirror into ``run_dir``), then ``--resume`` (newest local checkpoint).
    """
    if cfg.resume_from is not None:
        path = Path(cfg.resume_from)
        if not path.is_file():
            raise Phase3Error(f"--resume-from checkpoint does not exist: {path}")
        return path
    if cfg.resume_from_hub:
        return resume_from_hub(Path(cfg.run_dir))
    if cfg.resume:
        path = latest_checkpoint(Path(cfg.run_dir))
        if path is None:
            raise Phase3Error(
                f"--resume requested but {Path(cfg.run_dir) / 'checkpoints'} holds "
                "no checkpoint"
            )
        return path
    return None


# ---------------------------------------------------------------------------
# resume from the HF mirror (Phase 3 namespace only - never smoke checkpoints)
# ---------------------------------------------------------------------------
def phase3_hub_tag(tag: str) -> str:
    """Namespace a promotion tag under the Phase 3 prefix (idempotent)."""
    tag = str(tag)
    return tag if tag.startswith(PHASE3_HUB_PREFIX) else PHASE3_HUB_PREFIX + tag


def phase3_hub_candidates(remote) -> list[dict]:
    """Phase 3 manifests on the remote, newest step first.

    Only tags in the Phase 3 namespace are considered. ``refs/latest.json`` is
    deliberately not consulted: it is a single global pointer that a smoke run
    can move, and Phase 3 resume must never pull a smoke checkpoint.
    """
    rows: list[dict] = []
    for tag in remote.list_tags():
        match = _PHASE3_HUB_TAG.match(str(tag))
        if not match:
            continue
        sha256 = remote.remote_sha256(tag)
        if sha256 is None:
            continue
        rows.append({"step": int(match.group(1)), "tag": str(tag), "sha256": str(sha256)})
    return sorted(rows, key=lambda row: (row["step"], row["tag"]), reverse=True)


def resume_from_hub(run_dir: str | Path, *, remote=None) -> Path:
    """Pull the newest verified Phase 3 checkpoint from HF into ``run_dir``.

    Requires ``TMT_HUB_REMOTE=hf``. The blob is downloaded through the hub
    remote, re-hashed, cross-checked against the manifest's pinned store fields
    by ``hub.pull`` and finally verified at its run-dir destination - a resume
    never starts from unverified bytes. A newer candidate that fails
    verification is skipped with its reason and the next one is tried.
    """
    kind = hub.remote_kind()
    if kind != SYNC_REMOTE_REQUIRED:
        raise Phase3Error(
            f"--resume-from-hub needs TMT_HUB_REMOTE={SYNC_REMOTE_REQUIRED!r}, "
            f"got {kind!r} (the Phase 3 namespace lives on the HF mirror)"
        )
    if remote is None:
        remote = hub.open_remote()
    candidates = phase3_hub_candidates(remote)
    if not candidates:
        raise Phase3Error(
            f"no Phase 3 checkpoint on {hub.hf_repo_id()!r} "
            f"(tags prefixed {PHASE3_HUB_PREFIX!r}); smoke refs are never used"
        )
    failures: list[str] = []
    for candidate in candidates:
        try:
            manifest = remote.download_manifest(candidate["sha256"])
            if _PHASE3_HUB_TAG.match(manifest.tag) is None:
                raise hub.HubCorruptionError(
                    f"manifest record is tagged {manifest.tag!r}, outside the "
                    "Phase 3 namespace"
                )
            remote.download_blob(manifest.sha256)
            checkout = hub.pull(manifest)
        except hub.HubError as exc:
            failures.append(f"{candidate['tag']}: {type(exc).__name__}: {exc}")
            continue
        dest = Path(run_dir) / "checkpoints" / f"{manifest.tag}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(Path(checkout).read_bytes())
        if not hub.verify(dest, manifest):
            failures.append(f"{candidate['tag']}: run-dir copy did not verify")
            dest.unlink(missing_ok=True)
            continue
        return dest
    raise Phase3Error(
        "no Phase 3 checkpoint could be verified: " + "; ".join(failures)
    )


# ---------------------------------------------------------------------------
# the trainer config (thin passthrough)
# ---------------------------------------------------------------------------
def pretrain_config(
    cfg: Phase3Config,
    *,
    steps: int,
    out_dir: str | Path | None = None,
    resume: bool = False,
    resume_from: str | None = None,
    promote_every: int | None = None,
) -> PretrainConfig:
    """The frozen trainer config for one segment of this run.

    ``sync`` is always False here: the runner owns the hook so it can label the
    final promotion correctly (the trainer marks every segment end final).
    """
    extras: dict[str, Any] = {
        "n_heads": cfg.n_heads,
        "promote_every": cfg.promote_every if promote_every is None else promote_every,
        "val_fraction": cfg.val_fraction,
        "eval_batch": cfg.eval_batch,
        "eval_max_windows": cfg.eval_max_windows,
        "grad_clip": cfg.grad_clip,
        "torch_compile": bool(cfg.torch_compile),
    }
    if cfg.delta_kernel is not None:
        extras["delta_kernel"] = cfg.delta_kernel
    if cfg.grad_accum != 1:
        extras["grad_accum"] = cfg.grad_accum
    return PretrainConfig(
        arm=cfg.arm,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        window=cfg.window,
        chunk=cfg.chunk,
        vocab=cfg.vocab,
        seq_len=cfg.seq_len,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        wd=cfg.wd,
        steps=int(steps),
        seed=cfg.seed,
        precision=cfg.precision,
        sync=False,
        out_dir=str(cfg.run_dir if out_dir is None else out_dir),
        resume=bool(resume),
        resume_from=resume_from,
        extras=extras,
    )


def pretrain_supports_grad_accum() -> bool:
    """Capability probe: does the current train_arm read ``extras['grad_accum']``?

    The trainer is owned elsewhere, so this reads its source instead of
    assuming. Today it does not: a requested accumulation is refused at run
    time rather than silently training at the micro-batch size.
    """
    try:
        import inspect

        return "grad_accum" in inspect.getsource(pretrain.train_arm)
    except (OSError, TypeError):  # pragma: no cover - source always available here
        return False


def check_grad_accum_support(cfg: Phase3Config) -> None:
    """Refuse grad accumulation the trainer cannot honour (never a silent downgrade)."""
    if cfg.grad_accum == 1 or pretrain_supports_grad_accum():
        return
    raise Phase3Error(
        f"--grad-accum {cfg.grad_accum} with --batch-size {cfg.batch_size} was "
        f"requested to keep the effective batch at {cfg.effective_batch_tokens} "
        "tokens, but the current tmt3.train.pretrain.train_arm has no gradient "
        f"accumulation: it would silently train at {cfg.batch_size * cfg.seq_len} "
        "tokens per step. Refusing; run --batch-size 8 --grad-accum 1 or land "
        "accumulation in pretrain first."
    )


# ---------------------------------------------------------------------------
# checkpoint summary (lazy npz read: no weight arrays materialised)
# ---------------------------------------------------------------------------
def checkpoint_summary(path: str | Path) -> dict:
    """Step, stream position and optimizer-state count of one checkpoint."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as payload:
            meta = json.loads(str(payload[hub.META_KEY].item()))
            optimizer_entries = sum(
                1 for key in payload.files if key.startswith(hub.OPT_PREFIX)
            )
            parameter_entries = sum(
                1 for key in payload.files if key.startswith(hub.PARAM_PREFIX)
            )
    except (OSError, ValueError, KeyError) as exc:
        raise Phase3Error(f"cannot read checkpoint summary {path}: {exc}") from exc
    extra = meta.get("extra_state") or {}
    return {
        "step": int(meta["step"]),
        "stream_pos": int(meta["stream_pos"]),
        "optimizer_entries": optimizer_entries,
        "parameter_entries": parameter_entries,
        "optimizer_steps": extra.get("optimizer_steps"),
        "skipped_steps": extra.get("skipped_steps"),
        "best_bpb": extra.get("best_bpb"),
        "has_grad_scaler": "grad_scaler" in extra,
    }


# ---------------------------------------------------------------------------
# disk hygiene: prune superseded intermediates, never the resume point
# ---------------------------------------------------------------------------
def checkpoint_step(path: str | Path) -> int | None:
    """Step parsed from a checkpoint file name, or None when unparsable."""
    match = _STEP_RE.search(Path(path).stem)
    return int(match.group(1)) if match else None


def checkpoint_keep_set(
    checkpoints,
    *,
    latest: str | Path | None = None,
    best_val: str | Path | None = None,
    milestone_step: int | None = None,
    final_step: int | None = None,
) -> set[Path]:
    """The protected checkpoints of one prune pass (pure: paths in, paths out).

    Always kept: the latest checkpoint (the next segment resumes from it), the
    100M milestone checkpoint, the best-val checkpoint and the final
    checkpoint. Everything else in ``checkpoints`` is a superseded
    intermediate and may be pruned once its bytes are safe in the hub.
    """
    paths = [Path(path) for path in checkpoints]
    keep: set[Path] = set()
    if latest is not None:
        keep.add(Path(latest))
    if best_val is not None:
        keep.add(Path(best_val))
    for path in paths:
        step = checkpoint_step(path)
        if step is None:
            continue
        if milestone_step is not None and step == int(milestone_step):
            keep.add(path)
        if final_step is not None and step == int(final_step):
            keep.add(path)
    return keep


def plan_prune(checkpoints, keep) -> dict[str, list[Path]]:
    """Split checkpoints into ``keep``/``prune`` lists (pure, order preserving)."""
    keep_set = {Path(path) for path in keep}
    candidates = [Path(path) for path in checkpoints]
    return {
        "keep": [path for path in candidates if path in keep_set],
        "prune": [path for path in candidates if path not in keep_set],
    }


def best_val_checkpoint(run_dir: str | Path) -> Path | None:
    """The checkpoint where best bpb first reached its minimum (metadata only).

    Each checkpoint records the session-best bpb at save time; that value is
    non-increasing, so the earliest checkpoint carrying the global minimum is
    the improving one. Reads only the npz metadata, never the weights.
    """
    best: tuple[float, int, Path] | None = None
    for path in sorted((Path(run_dir) / "checkpoints").glob("*.npz")):
        try:
            summary = checkpoint_summary(path)
        except Phase3Error:
            continue
        value, step = summary.get("best_bpb"), summary.get("step")
        if value is None or step is None:
            continue
        row = (float(value), int(step), path)
        if best is None or row[:2] < best[:2]:
            best = row
    return None if best is None else best[2]


def prune_checkpoints(
    run_dir: str | Path,
    *,
    keep,
    dry_run: bool = False,
    require_synced: bool = False,
    synced_sha256=None,
    prune_hub: bool = False,
) -> dict:
    """Delete superseded run-dir checkpoints whose bytes are safe in the hub.

    A checkpoint is only ever removed when its manifest resolves in the local
    hub AND the hub blob re-hashes to it: the content-addressed copy is the
    source of truth, and anything without a verified hub copy is kept with its
    reason. With ``require_synced`` (set when ``--sync`` is active) the
    manifest digest must also be in ``synced_sha256`` - the sync queue's
    SYNCED entries, i.e. the remote upload was verified - so a checkpoint that
    is still PENDING/HELD is never deleted locally before it is safe remotely.
    When ``prune_hub`` is True (and ``require_synced`` is False), the hub blob,
    manifest and ref for a pruned checkpoint are also removed if no kept
    checkpoint shares the same digest.
    ``keep`` is :func:`checkpoint_keep_set` (latest, 100M, best-val, final).
    """
    root = Path(run_dir) / "checkpoints"
    plan = plan_prune(sorted(root.glob("*.npz")), keep)
    synced = None if synced_sha256 is None else {str(sha) for sha in synced_sha256}
    kept_sha256: set[str] = set()
    if prune_hub and not require_synced:
        for path in plan["keep"]:
            try:
                kept_sha256.add(hub.load_manifest(path.stem).sha256)
            except hub.HubError:
                pass
    removed: list[dict] = []
    skipped: list[dict] = []
    hub_bytes_freed = 0
    for path in plan["prune"]:
        try:
            manifest = hub.load_manifest(path.stem)
        except hub.HubError as exc:
            skipped.append({"path": str(path), "reason": f"no hub manifest: {exc}"})
            continue
        if require_synced and (synced is None or manifest.sha256 not in synced):
            skipped.append(
                {
                    "path": str(path),
                    "reason": (
                        "sync not verified: the queue digest is not SYNCED "
                        "(remote upload unconfirmed)"
                    ),
                }
            )
            continue
        if not hub.verify(hub.blob_path(manifest.sha256), manifest):
            skipped.append(
                {"path": str(path), "reason": "hub bytes do not verify"}
            )
            continue
        size = path.stat().st_size
        if not dry_run:
            path.unlink()
            if prune_hub and not require_synced and manifest.sha256 not in kept_sha256:
                bp = hub.blob_path(manifest.sha256)
                if bp.is_file():
                    hub_bytes_freed += bp.stat().st_size
                    bp.unlink()
                mp = hub.hub_root() / "manifests" / f"{manifest.sha256}.json"
                if mp.is_file():
                    mp.unlink()
                rp = hub.hub_root() / "refs" / path.stem
                if rp.is_file():
                    rp.unlink()
        removed.append({"path": str(path), "bytes": size, "sha256": manifest.sha256})
    return {
        "dry_run": bool(dry_run),
        "require_synced": bool(require_synced),
        "kept": [str(path) for path in plan["keep"]],
        "removed": removed,
        "skipped": skipped,
        "bytes_freed": sum(item["bytes"] for item in removed),
        "hub_bytes_freed": hub_bytes_freed,
    }


# ---------------------------------------------------------------------------
# corpus ids: ONE load for the whole run (uint8, memmap when possible)
# ---------------------------------------------------------------------------
def corpus_ids(files) -> np.ndarray:
    """One uint8 id array for the resolved corpus files, loaded once.

    The byte front-end is the identity, so the corpus bytes ARE the token ids:
    a single file is memmapped (no copy, page-cache friendly) and several files
    are copied once into one preallocated array. Passing this to
    ``train_arm(..., ids_cache=...)`` removes the per-segment full-corpus
    reload/re-encode across all promotion segments.
    """
    paths = [Path(path) for path in files]
    if not paths:
        raise Phase3Error("corpus_ids needs at least one corpus file")
    total = sum(path.stat().st_size for path in paths)
    if total <= 0:
        raise Phase3Error("corpus is empty: at least one byte is required")
    if len(paths) == 1:
        return np.memmap(paths[0], dtype=np.uint8, mode="r", shape=(total,))
    ids = np.empty(total, dtype=np.uint8)
    offset = 0
    for path in paths:
        chunk = np.fromfile(path, dtype=np.uint8)
        ids[offset : offset + chunk.size] = chunk
        offset += chunk.size
    return ids[:offset]


# ---------------------------------------------------------------------------
# per-promotion artefacts (never one overwritten metrics file)
# ---------------------------------------------------------------------------
def promotion_artifact_path(out: str | Path, step: int) -> Path:
    """``results/phase3-window-step{N}.json`` next to the consolidated artefact."""
    out = Path(out)
    return out.with_name(f"{out.stem}-step{int(step)}.json")


def copy_trainer_metrics(
    run_dir: str | Path, arm: str, step: int
) -> Path | None:
    """Copy ``metrics_<arm>.json`` to its step-named file before it is overwritten."""
    source = Path(run_dir) / f"metrics_{arm}.json"
    if not source.is_file():
        return None
    dest = Path(run_dir) / f"metrics_{arm}-step{int(step):06d}.json"
    dest.write_bytes(source.read_bytes())
    return dest


# ---------------------------------------------------------------------------
# external eval (opt-in): CE ruler over read-only probe sets
# ---------------------------------------------------------------------------
def corpus_bytes(files) -> bytes:
    """Concatenate the resolved corpus files (the overlap guard's training bytes)."""
    return b"".join(Path(path).read_bytes() for path in files)


def corpus_sample(files, limit_bytes: int = NGRAM_TRAIN_BYTES) -> bytes:
    """Bounded, deterministic corpus sample for the n-gram baseline ONLY.

    This is the order-8 baseline's training table, never the overlap guard's:
    the guard still checks the probe slices against the FULL corpus bytes
    (:func:`corpus_bytes`).  Every shard contributes ``limit_bytes //
    len(files)`` bytes read from its start - only those sample portions are
    ever read, never the whole corpus - and any shortfall (a shard shorter
    than its share, or the integer remainder) is filled deterministically by
    reading further from the shards in order.  The result is
    ``min(limit_bytes, total corpus bytes)`` long.
    """
    paths = [Path(path) for path in files]
    limit = max(0, int(limit_bytes))
    if not paths or limit == 0:
        return b""
    per_file = limit // len(paths)
    chunks: list[bytes] = []
    for path in paths:
        with open(path, "rb") as handle:
            chunks.append(handle.read(per_file))
    total = sum(len(chunk) for chunk in chunks)
    for index, path in enumerate(paths):
        if total >= limit:
            break
        with open(path, "rb") as handle:
            handle.seek(len(chunks[index]))
            extra = handle.read(limit - total)
        chunks[index] += extra
        total += len(extra)
    return b"".join(chunks)


def load_probe_slices(path: str | Path) -> dict[str, bytes]:
    """Probe directory -> {relative file name: bytes}; manifest.json is metadata."""
    path = Path(path)
    files = sorted(
        (
            child
            for child in path.rglob("*")
            if child.is_file() and child.name != MANIFEST_NAME
        ),
        key=lambda child: child.relative_to(path).as_posix(),
    )
    if not files:
        raise Phase3Error(f"probe directory contains no files: {path}")
    return {child.relative_to(path).as_posix(): child.read_bytes() for child in files}


class ArmLogprobs:
    """CE-ruler model protocol over a trained ArmModel, read-only.

    ``logprobs(data)`` returns ``(len(data), 256)`` with row t = log P(data[t] |
    data[:t]). The model is fed in ``block``-sized chunks while each window
    layer carries its bounded KV cache (the same stateful path
    :mod:`tmt3.core.decode` uses), so every position sees exactly the context a
    full forward would: a query at position p only ever needs the last
    ``window`` keys of each layer, and the cache holds exactly those. The
    chunked forward is therefore exact, not an approximation, and costs
    O(tokens x window) instead of O(tokens^2).
    """

    def __init__(
        self,
        model,
        *,
        block: int,
        device,
        amp: bool = False,
        vocab: int = 256,
    ) -> None:
        self.model = model
        self.block = int(block)
        self.device = device
        self.amp = bool(amp)
        self.vocab = int(vocab)
        self._caches: list[Any] = []

    def _forward(self, ids):
        """ArmModel.forward with per-layer state (window/delta/tmt0)."""
        model = self.model
        x = model.frontend.embed(ids)
        for index, (holder, norm, mlp_norm, mlp) in enumerate(
            zip(model.blocks, model.norms, model.mlp_norms, model.mlps)
        ):
            nx = norm(x)
            if holder.kind == "window":
                out, self._caches[index] = holder.block.forward(
                    nx, self._caches[index]
                )
            elif holder.kind == "delta":
                out, self._caches[index] = holder.block.chunkwise(
                    nx, self._caches[index]
                )
            elif holder.kind == "tmt0":
                out, self._caches[index] = holder.block.forward(
                    nx, self._caches[index]
                )
            else:
                raise Phase3Error(
                    "cached eval supports window/delta/tmt0 layers only; got "
                    f"{holder.kind!r} at layer {index}"
                )
            x = x + out
            x = x + mlp(mlp_norm(x))
        return model.frontend.logits(model.final_norm(x))

    def logprobs(self, data: bytes) -> np.ndarray:
        torch = pretrain.torch
        if torch is None:  # pragma: no cover - callers gate on torch first
            raise Phase3Error("external eval needs torch")
        buf = np.frombuffer(bytes(data), dtype=np.uint8)
        n = int(buf.size)
        out = np.full((n, self.vocab), -np.inf, dtype=np.float64)
        if n == 0:
            return out
        out[0] = -math.log(self.vocab)  # row 0 is never scored by the ruler
        self._caches = [None] * len(self.model.blocks)
        carry = None
        for start in range(0, n, self.block):
            stop = min(start + self.block, n)
            ids = torch.from_numpy(buf[start:stop].astype(np.int64))[None]
            with torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.amp,
            ):
                logits = self._forward(ids.to(self.device))
            logp = torch.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
            if carry is not None:
                out[start] = carry
            out[start + 1 : stop] = logp[: stop - start - 1]
            carry = logp[-1]
        return out


def load_eval_model(pretrain_cfg: PretrainConfig, checkpoint: str | Path, device):
    """A fresh ArmModel with the checkpoint's weights (eval mode, no optimizer)."""
    torch = pretrain.torch
    if torch is None:
        raise Phase3Error("external eval needs torch; set TMT_TORCH_SITE")
    model = pretrain.ArmModel(pretrain_cfg)
    payload = hub.load_checkpoint(checkpoint)
    named = dict(model.named_parameters())
    missing = sorted(set(named) - set(payload.params))
    unknown = sorted(set(payload.params) - set(named))
    if missing or unknown:
        raise Phase3Error(
            f"checkpoint {checkpoint} does not match the model: missing "
            f"{missing[:5]}, unknown {unknown[:5]}"
        )
    with torch.no_grad():
        for name, param in named.items():
            value = torch.from_numpy(np.array(payload.params[name]))
            if tuple(value.shape) != tuple(param.shape):
                raise Phase3Error(
                    f"checkpoint parameter {name!r}: shape {tuple(value.shape)} "
                    f"!= model {tuple(param.shape)}"
                )
            param.copy_(value.to(dtype=param.dtype))
    model.to(device)
    model.eval()
    return model


def evaluate_probe_set(
    cfg: Phase3Config,
    model,
    probe_path: str,
    *,
    data_files=(),
) -> dict:
    """One probe set's CE via the CE ruler; failures are recorded, never fatal."""
    path = Path(probe_path)
    if not path.exists():
        return {
            "status": "SKIPPED",
            "path": str(path),
            "reason": f"probe path does not exist: {path}",
        }
    try:
        slices = load_probe_slices(path)
        data_files = tuple(data_files)
        guarded = bool(cfg.eval_overlap_guard and data_files)
        # The overlap guard checks the FULL corpus bytes (C-level containment);
        # the order-8 baseline gets only a bounded deterministic sample - the
        # pure-Python n-gram ingest of the whole corpus is not viable.
        train_data = corpus_bytes(data_files) if guarded else None
        ngram_train = corpus_sample(data_files) if guarded else None
        device = next(model.parameters()).device
        adapter = ArmLogprobs(
            model,
            block=cfg.seq_len,
            device=device,
            amp=bool(cfg.precision == "fp16-amp" and device.type == "cuda"),
        )
        result = ce_ruler.evaluate_ce(
            adapter, slices, train_data=train_data, ngram_train=ngram_train
        )
    except Exception as exc:  # noqa: BLE001 - recorded with its exact reason
        return {
            "status": "FAILED",
            "path": str(path),
            "reason": f"{type(exc).__name__}: {exc}",
        }
    return {
        "status": "MEASURED",
        "path": str(path),
        "row": result.as_row(),
        "nats_per_byte": result.nats_per_byte,
        "bpb": result.nats_per_byte / math.log(2.0),
        "se": result.se,
        "per_domain": result.per_domain,
        "per_domain_se": result.per_domain_se,
        "ngram_baseline": result.ngram_baseline,
        "n_slices": result.n_slices,
        "n_bytes": result.n_bytes,
        "overlap_guard": bool(train_data is not None),
        "overlap_guard_bytes": None if train_data is None else len(train_data),
        "ngram_train_bytes": None if ngram_train is None else len(ngram_train),
    }


def evaluate_promotion(
    cfg: Phase3Config,
    pretrain_cfg: PretrainConfig,
    checkpoint: str | Path,
    probe_sets: list[tuple[str, str]],
    *,
    data_files=(),
) -> dict:
    """Read-only external CE of one promotion checkpoint on every probe set.

    Disabled by default (``--eval-probes`` opts in). The checkpoint is loaded
    into a throwaway eval model; no probe byte ever reaches training.
    """
    if not cfg.eval_probes:
        return {
            "status": "DISABLED",
            "reason": (
                "--eval-probes not passed (default off: the CE ruler scores every "
                "held-out byte with a forward pass)"
            ),
            "sets": {},
        }
    if not probe_sets:
        return {"status": "SKIPPED", "reason": "no probe sets resolved", "sets": {}}
    if pretrain.torch is None:
        return {"status": "FAILED", "reason": "torch is not importable", "sets": {}}
    torch = pretrain.torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = load_eval_model(pretrain_cfg, checkpoint, device)
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal to the run
        return {
            "status": "FAILED",
            "checkpoint": str(checkpoint),
            "reason": f"{type(exc).__name__}: {exc}",
            "sets": {},
        }
    sets = {
        name: evaluate_probe_set(cfg, model, path, data_files=data_files)
        for name, path in probe_sets
    }
    del model
    statuses = {entry["status"] for entry in sets.values()}
    status = (
        "MEASURED"
        if "MEASURED" in statuses
        else ("FAILED" if "FAILED" in statuses else "SKIPPED")
    )
    return {
        "status": status,
        "checkpoint": str(checkpoint),
        "sets": sets,
        "note": (
            "read-only CE at a promotion: the checkpoint is scored in eval mode "
            "and no probe byte is ever trained on"
        ),
    }


# ---------------------------------------------------------------------------
# artefact
# ---------------------------------------------------------------------------
def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(*args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = proc.stdout.strip()
    return value if proc.returncode == 0 and value else None


def provenance_block() -> dict:
    """Run provenance: git identity (staged via git bundle => non-null), host, python."""
    sha = git_sha()
    return {
        "git_sha": sha,
        "git_sha_available": sha is not None,
        "git_sha_source": (
            "git rev-parse HEAD in the run tree; Phase 3 stages the repo via git "
            "bundle, so a non-null sha is expected (null means no git history)"
        ),
        "git_head_tree": _git("rev-parse", "HEAD^{tree}"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def _jsonable(payload):
    """Strict JSON: numpy scalars to Python, non-finite floats to a marker."""
    if isinstance(payload, dict):
        return {str(key): _jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_jsonable(value) for value in payload]
    if isinstance(payload, np.generic):
        payload = payload.item()
    if isinstance(payload, float) and not math.isfinite(payload):
        return f"non-finite({payload!r})"
    return payload


def write_artifact(artifact: dict, path: str | Path) -> Path:
    """Write the artefact as sorted-key, indented JSON (atomic replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_jsonable(artifact), indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


DESIGN_NOTES = {
    "promotions": (
        "one resume-chained train_arm segment per promotion boundary (early "
        "step 1,000 + 2,500-step grid + 100M milestone + final): the trainer's "
        "tested resume path restores weights, AdamW, GradScaler, RNG, data order "
        "and counters exactly, and each segment returns that promotion's metrics "
        "without duplicating the loop"
    ),
    "memory": (
        "the corpus is loaded ONCE as uint8 ids (memmap for one file) and reused "
        "by every segment via train_arm(ids_cache=...); packed windows stay uint8 "
        "and are converted to long only per training/eval batch. A 600 MB corpus "
        "is ~600 MB, not ~17 GB of Python ints / 4.8 GB int64"
    ),
    "external_eval": (
        "OFF by default; --eval-probes opts in and then runs ONLY at the 100M "
        "milestone and the final promotion (never at the early or intermediate "
        "2,500-step promotions). Probes are scored read-only with the CE ruler, "
        "never trained on. The overlap guard checks the full corpus bytes; the "
        "order-8 n-gram baseline beside each CE is trained on a bounded "
        "deterministic 1 MiB multi-shard sample (NGRAM_TRAIN_BYTES), because a "
        "full-corpus pure-Python n-gram ingest is not viable. Internal val is "
        "IN-DOMAIN; probes are OUT-OF-DOMAIN transfer measurements"
    ),
    "internal_eval": (
        "batched validation (default 16, cfg.extras['eval_batch']), per-window CE "
        "via reduction='none' so mean/SE semantics match the old one-at-a-time "
        "loop; above 4096 val windows a deterministic stride subsample bounds one "
        "promotion to ~1-3 min and eval_windows_used/total are recorded"
    ),
    "grad_accum": (
        "micro-batch x grad-accum is validated to keep the effective batch at "
        "8,192 tokens; a non-1 accumulation is refused at run time while "
        "train_arm has no accumulation support (never a silent downgrade). b16/b32 "
        "are not enabled: at seq_len 1024 b16 is already 16,384 tokens/step and "
        "accumulation only multiplies"
    ),
    "compile": (
        "--compile wraps the arm in torch.compile (default mode, no "
        "max-autotune) with the locked fp16-amp autocast/GradScaler profile; it "
        "is off by default, part of the prereg hash, and never relaxes a "
        "substrate, batching or CU guard. Checkpoints stay unwrapped "
        "(no _orig_mod. names), so compiled and eager runs resume each other"
    ),
    "sync": (
        "--sync requires TMT_HUB_REMOTE=hf; the local hub is a no-op mirror and "
        "there is deliberately no --allow-local-sync bypass. Promotions are "
        "enqueued under the dedicated phase3- namespace"
    ),
    "disk_hygiene": (
        "after each promotion (and after a verified HF drain) superseded "
        "intermediates are pruned from run_dir/checkpoints, always keeping the "
        "latest checkpoint (next resume), the 100M milestone, the best-val and the "
        "final one; deletion requires the bytes to re-verify in the local hub and, "
        "with --sync active, the queue digest to be SYNCED (remote verified)"
    ),
    "resume_from_hub": (
        "--resume-from-hub needs TMT_HUB_REMOTE=hf; it selects the newest Phase 3 "
        "manifest by tag from the mirror (never the global latest ref, which a "
        "smoke run can move), downloads, re-hashes, cross-checks the pinned store "
        "fields and verifies the run-dir copy before resuming"
    ),
    "wall_clock": (
        "the 11 h cap is checked before every segment, so overshoot is bounded by "
        "one promotion interval (<= 2,500 steps ~ 20.5M tokens)"
    ),
    "colab_usage": (
        "colab usage is only read when --colab-usage FILE / --query-colab-usage is "
        "passed; balance/rate are preflight inputs, not part of the prereg hash"
    ),
}


def base_artifact(
    cfg: Phase3Config,
    *,
    payload: dict,
    config_hash_value: str,
    corpus: dict,
    data_provenance: dict,
    guards: dict,
    sync: dict,
) -> dict:
    """The artefact skeleton every run (and the dry run) fills in."""
    milestone = cfg.milestone_step
    return {
        "tool": "run_phase3",
        "schema": ARTIFACT_SCHEMA,
        "date": timestamp(),
        "status": "DRY_RUN",
        "prereg": {
            "payload": payload,
            "config_hash": config_hash_value,
            "hash_mechanism": (
                "tmt3.config.hash_payload: sha256 of canonical JSON "
                "(sort_keys=True, separators=(',', ':'), ensure_ascii=True)"
            ),
        },
        "corpus": {
            **corpus,
            "corpus_hash": hash_payload(corpus),
            "note": (
                "manifest_sha256 pins the corpus manifest.json; corpus_hash is the "
                "canonical-JSON hash of this identity (manifest sha + files + bytes)"
            ),
        },
        "data": data_provenance,
        "provenance": provenance_block(),
        "recipe": resolved_config(cfg),
        "mode": {
            "torch_compile": bool(cfg.torch_compile),
            "label": "compiled" if cfg.torch_compile else "eager",
            "compile_mode": "default" if cfg.torch_compile else None,
            "note": (
                "torch.compile in the default mode (no max-autotune); off by "
                "default and part of the prereg payload/config hash"
            ),
        },
        "guards": guards,
        "sync": sync,
        "design": dict(DESIGN_NOTES),
        "eval_semantics": _jsonable(
            {
                **EVAL_SEMANTICS,
                "internal_val": {
                    **EVAL_SEMANTICS["internal_val"],
                    "val_fraction": cfg.val_fraction,
                    "batch": cfg.eval_batch,
                    "max_windows": cfg.eval_max_windows,
                },
            }
        ),
        "external_eval_schedule": {
            "enabled": bool(cfg.eval_probes),
            "promotion_steps": (
                sorted(
                    {
                        step
                        for step in (cfg.milestone_step, cfg.total_steps)
                        if step is not None
                    }
                )
                if cfg.eval_probes
                else []
            ),
            "note": (
                "when --eval-probes is on, the out-of-domain probes run only at "
                "the 100M milestone and the final promotion"
            ),
        },
        "promotions": [],
        "disk_hygiene": {"passes": []},
        "milestone_100m": {
            "status": (
                "DISABLED"
                if milestone is None
                else ("NOT_REACHED" if milestone >= cfg.total_steps else "PENDING")
            ),
            "tokens": cfg.milestone_tokens,
            "step": milestone,
            "promotion_step": None,
            "note": (
                "an extra checkpoint/eval trigger at the 100M-token milestone, in "
                "addition to the early step-1,000 checkpoint and the 2,500-step "
                "promotion grid"
            ),
        },
        "final": None,
        "resume": {"requested": False},
        "wall_clock": {
            "max_wall_hours": float(cfg.max_wall_hours),
            "elapsed_hours_before": float(cfg.elapsed_hours_before),
            "elapsed_s": None,
            "elapsed_hours": None,
            "stopped": False,
            "stop_step": None,
        },
    }


def resolved_config(cfg: Phase3Config) -> dict:
    """The fully resolved recipe (the PretrainConfig plus derived schedule)."""
    trainer = pretrain_config(cfg, steps=cfg.total_steps)
    return {
        "pretrain": asdict(trainer),
        "total_steps": cfg.total_steps,
        "trained_tokens": cfg.trained_tokens,
        "tokens_per_optimizer_step": cfg.effective_batch_tokens,
        "promote_every": cfg.promote_every,
        "early_step": cfg.early_step,
        "promotion_steps": promotion_steps(
            cfg.total_steps,
            cfg.promote_every,
            cfg.milestone_step,
            early_step=cfg.early_step,
        ),
        "milestone_step": cfg.milestone_step,
        "milestone_note": (
            "first step at/after 100M tokens; also a checkpoint/eval boundary"
        ),
        "val_windows_note": VAL_WINDOWS_NOTE,
    }


def scaffold_artifact(
    cfg: Phase3Config,
    *,
    data_files: list[Path] | None = None,
    data_provenance: dict | None = None,
    guards: dict | None = None,
) -> dict:
    """Resolve the config and build the artefact without training (dry-run core)."""
    cfg.validate()
    if data_provenance is None:
        data_files, data_provenance = resolve_corpus(cfg)
    corpus = corpus_identity(data_provenance)
    probes = resolve_probe_sets(cfg)
    payload = prereg_payload(cfg, corpus, probes)
    return base_artifact(
        cfg,
        payload=payload,
        config_hash_value=hash_payload(payload),
        corpus=corpus,
        data_provenance=data_provenance,
        guards=guard_report(cfg) if guards is None else guards,
        sync=sync_block(cfg),
    )


def dry_run(cfg: Phase3Config) -> dict:
    """Hash + resolved config, no training and no network (pre-registration mode)."""
    artifact = scaffold_artifact(cfg)
    return {
        "config_hash": artifact["prereg"]["config_hash"],
        "prereg": artifact["prereg"]["payload"],
        "resolved": artifact["recipe"],
        "corpus": artifact["corpus"],
        "guards": artifact["guards"],
        "sync": artifact["sync"],
    }


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------
def promotion_record(
    *,
    step: int,
    metrics: dict,
    summary: dict,
    external_eval: dict,
    wall_s: float,
    elapsed_s: float,
    milestone: bool,
    checkpoint_bytes: int | None = None,
) -> dict:
    """One promotion row: the trainer's metrics + the checkpoint's own summary."""
    measured = {
        "bpb": metrics.get("bpb"),
        "bpb_se": metrics.get("bpb_se"),
        "train_loss": metrics.get("loss"),
        "tok_per_s": metrics.get("tok_per_s"),
        "skipped_steps": metrics.get("skipped_steps"),
        "optimizer_steps": metrics.get("optimizer_steps"),
        "eval_windows_used": metrics.get("eval_windows_used"),
        "eval_windows_total": metrics.get("eval_windows_total"),
    }
    tags = metrics.get("checkpoints") or []
    return {
        "step": int(step),
        "tokens": metrics.get("tokens"),
        "checkpoint_tag": tags[-1] if tags else None,
        "checkpoint_bytes": (
            None if checkpoint_bytes is None else int(checkpoint_bytes)
        ),
        "manifest": metrics.get("final_manifest"),
        "optimizer_state_entries": summary.get("optimizer_entries"),
        "parameter_entries": summary.get("parameter_entries"),
        "loss_tail": metrics.get("loss_tail"),
        "wall_s": wall_s,
        "elapsed_s": elapsed_s,
        "milestone_100m": bool(milestone),
        "external_eval": external_eval,
        "missing": sorted(name for name, value in measured.items() if value is None),
        **measured,
    }


def promotion_artifact(artifact: dict, record: dict, metrics: dict, step: int) -> dict:
    """One self-contained per-promotion artefact (written under its step name)."""
    return {
        "tool": "run_phase3",
        "schema": ARTIFACT_SCHEMA,
        "date": timestamp(),
        "config_hash": artifact["prereg"]["config_hash"],
        "step": int(step),
        "milestone_100m": bool(record.get("milestone_100m")),
        "promotion": record,
        "trainer_metrics": metrics,
    }


def run_phase3(cfg: Phase3Config) -> dict:
    """Run the pre-registered Phase 3 schedule as resume-chained segments."""
    cfg.validate()
    if not cfg.data:
        raise Phase3Error("--data is required to train (omit it only for --dry-run)")
    check_grad_accum_support(cfg)
    guards = check_guards(cfg)
    data_files, data_provenance = resolve_corpus(cfg)
    artifact = scaffold_artifact(
        cfg,
        data_files=data_files,
        data_provenance=data_provenance,
        guards=guards,
    )
    artifact["status"] = "RUNNING"

    # ONE corpus load for every segment: uint8 ids (memmap for a single file),
    # handed to train_arm as ids_cache so the promotions never re-read it.
    corpus = corpus_ids(data_files)
    artifact["memory"] = {
        "ids_cache": {
            "dtype": str(corpus.dtype),
            "tokens": int(corpus.size),
            "loaded_once": True,
            "backing": (
                "numpy memmap" if isinstance(corpus, np.memmap) else "one uint8 array"
            ),
        },
        "windows": "uint8 packed windows; converted to long per batch only",
    }

    start_ckpt = start_checkpoint(cfg)
    start_step = checkpoint_summary(start_ckpt)["step"] if start_ckpt is not None else 0
    if start_step >= cfg.total_steps:
        raise Phase3Error(
            f"resume checkpoint {start_ckpt} is at step {start_step} >= target "
            f"{cfg.total_steps}; nothing to run"
        )
    if cfg.milestone_step is not None and start_step >= cfg.milestone_step:
        artifact["milestone_100m"]["status"] = "ALREADY_CROSSED"
        artifact["milestone_100m"]["note"] = (
            "the resumed checkpoint is already past the 100M-token milestone; "
            "it is not re-evaluated as a milestone"
        )
    artifact["resume"] = {
        "requested": bool(cfg.resume or cfg.resume_from or cfg.resume_from_hub),
        "resume": bool(cfg.resume),
        "resume_from_arg": cfg.resume_from,
        "resume_from_hub": bool(cfg.resume_from_hub),
        "start_checkpoint": None if start_ckpt is None else str(start_ckpt),
        "start_step": start_step,
        "note": (
            "resume restores weights, AdamW, GradScaler, RNG, data order and "
            "counters; the split run reproduces the unbroken run on the same device"
        ),
    }
    boundaries = promotion_steps(
        cfg.total_steps,
        cfg.promote_every,
        cfg.milestone_step,
        start_step,
        early_step=cfg.early_step,
    )
    stop_cap = None
    if cfg.stop_at_step is not None:
        stop_cap = int(cfg.stop_at_step)
    if cfg.max_steps is not None:
        smoke_cap = int(start_step) + int(cfg.max_steps)
        stop_cap = smoke_cap if stop_cap is None else min(stop_cap, smoke_cap)
    if stop_cap is not None:
        if stop_cap <= start_step:
            raise Phase3Error(
                f"stop cap {stop_cap} <= start step {start_step}; nothing to run"
            )
        boundaries = [step for step in boundaries if step <= stop_cap]
        if stop_cap < cfg.total_steps and stop_cap not in boundaries:
            boundaries.append(stop_cap)
            boundaries.sort()
    artifact["schedule"] = {
        "start_step": start_step,
        "target_step": cfg.total_steps,
        "stop_cap": stop_cap,
        "remaining_promotion_steps": boundaries,
    }

    hook = open_phase3_sync_hook(cfg)
    if hook is not None:
        artifact["sync"].update(
            hook_opened=True, queue_path=str(hook.queue.path)
        )

    started = time.monotonic()
    best_bpb: float | None = None
    previous_step = start_step
    previous_checkpoint = None if start_ckpt is None else str(start_ckpt)
    failure: BaseException | None = None

    def prune_now(step: int, latest: Path, when: str) -> None:
        """Keep latest/100M/best-val/final; delete only hub-verified others.

        With ``--sync`` the delete additionally waits for the queue entry to be
        SYNCED: local pruning never runs ahead of a verified remote upload.
        """
        candidates = sorted((Path(cfg.run_dir) / "checkpoints").glob("*.npz"))
        keep = checkpoint_keep_set(
            candidates,
            latest=latest,
            best_val=best_val_checkpoint(cfg.run_dir),
            milestone_step=cfg.milestone_step,
            final_step=cfg.total_steps,
        )
        # The newest checkpoint on disk is what a later --resume would pick:
        # never prune it, even when the run just failed before recording it.
        newest = latest_checkpoint(Path(cfg.run_dir))
        if newest is not None:
            keep.add(newest)
        prune_kwargs: dict[str, Any] = {
            "keep": keep,
            "require_synced": hook is not None,
            "synced_sha256": (
                None
                if hook is None
                else {entry.sha256 for entry in hook.queue.synced()}
            ),
        }
        if cfg.prune_hub and hook is None:
            prune_kwargs["prune_hub"] = True
        report = prune_checkpoints(cfg.run_dir, **prune_kwargs)
        report.update(
            step=int(step),
            when=when,
            kept_steps=sorted(
                checkpoint_step(path) for path in keep if checkpoint_step(path) is not None
            ),
        )
        artifact["disk_hygiene"]["passes"].append(report)

    try:
        for index, end in enumerate(boundaries):
            elapsed_h = (
                cfg.elapsed_hours_before + (time.monotonic() - started) / 3600.0
            )
            if elapsed_h >= cfg.max_wall_hours:
                artifact["status"] = "STOPPED_WALL_CLOCK"
                artifact["wall_clock"].update(stopped=True, stop_step=previous_step)
                break
            first = index == 0
            segment = pretrain_config(
                cfg,
                steps=end,
                resume=bool(cfg.resume and first),
                resume_from=(
                    (str(start_ckpt) if start_ckpt is not None else None)
                    if first
                    else previous_checkpoint
                ),
                promote_every=0,
            )
            segment_started = time.monotonic()
            # ids_cache: the corpus was loaded once above; data_files is not
            # read again by the trainer for this segment.
            metrics = pretrain.train_arm(segment, data_files, ids_cache=corpus)
            wall_s = time.monotonic() - segment_started
            tags = metrics.get("checkpoints") or []
            if not tags:
                raise Phase3Error(
                    "train_arm returned no checkpoint tag; cannot record the promotion"
                )
            checkpoint = Path(cfg.run_dir) / "checkpoints" / f"{tags[-1]}.npz"
            summary = checkpoint_summary(checkpoint)
            if not cfg.eval_probes:
                external = evaluate_promotion(
                    cfg,
                    segment,
                    checkpoint,
                    resolve_probe_sets(cfg),
                    data_files=data_files,
                )
            elif probe_promotion(cfg, end):
                external = evaluate_promotion(
                    cfg,
                    segment,
                    checkpoint,
                    resolve_probe_sets(cfg),
                    data_files=data_files,
                )
            else:
                external = {
                    "status": "SKIPPED",
                    "reason": (
                        "out-of-domain probes run only at the 100M milestone and "
                        "the final promotion (--eval-probes schedule)"
                    ),
                    "sets": {},
                }
            record = promotion_record(
                step=end,
                metrics=metrics,
                summary=summary,
                external_eval=external,
                wall_s=wall_s,
                elapsed_s=time.monotonic() - started,
                milestone=(end == cfg.milestone_step),
                checkpoint_bytes=checkpoint.stat().st_size,
            )
            record["checkpoint_path"] = str(checkpoint)
            copied = copy_trainer_metrics(cfg.run_dir, cfg.arm, end)
            record["trainer_metrics_path"] = None if copied is None else str(copied)
            if hook is not None and metrics.get("final_manifest"):
                no_regression = (
                    None
                    if best_bpb is None or metrics.get("bpb") is None
                    else bool(metrics["bpb"] <= best_bpb * (1.0 + NO_REGRESSION_TOL))
                )
                manifest = hub.Manifest.from_dict(metrics["final_manifest"])
                # Dedicated Phase 3 namespace: resume-from-hub filters on it
                # and can never pick a smoke-run checkpoint.
                enqueued = replace(manifest, tag=phase3_hub_tag(manifest.tag))
                entry = hook.enqueue(
                    enqueued,
                    promoted=True,
                    retain=None,
                    no_regression=no_regression,
                    final=bool(end == cfg.total_steps),
                )
                record["sync"] = {
                    "enqueued": True,
                    "seq": entry.seq,
                    "state": entry.state,
                    "final": entry.final,
                    "no_regression": entry.no_regression,
                    "hub_tag": enqueued.tag,
                }
                artifact["sync"]["enqueued"].append(entry.to_dict())
            artifact["promotions"].append(record)
            if cfg.write:
                write_artifact(
                    promotion_artifact(artifact, record, metrics, end),
                    promotion_artifact_path(cfg.out, end),
                )
            if end == cfg.milestone_step:
                artifact["milestone_100m"].update(
                    status="RECORDED", promotion_step=end
                )
            if metrics.get("bpb") is not None:
                best_bpb = (
                    metrics["bpb"]
                    if best_bpb is None
                    else min(best_bpb, metrics["bpb"])
                )
            previous_step, previous_checkpoint = end, str(checkpoint)
            # Never prune the checkpoint the next segment resumes from.
            prune_now(end, checkpoint, "promotion")
    except BaseException as exc:  # noqa: BLE001 - recorded, then re-raised
        failure = exc
        artifact["status"] = "FAILED"
        artifact["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        elapsed_s = time.monotonic() - started
        artifact["wall_clock"].update(
            elapsed_s=elapsed_s,
            elapsed_hours=cfg.elapsed_hours_before + elapsed_s / 3600.0,
        )
        if hook is not None:
            try:
                artifact["sync"]["drain"] = asdict(hook.drain_at_exit())
            except BaseException as exc:  # noqa: BLE001 - a failed drain stops the run
                artifact["sync"]["drain_error"] = f"{type(exc).__name__}: {exc}"
                if failure is None:
                    failure = exc
                    artifact["status"] = "FAILED"
                    artifact["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                artifact["sync"]["entries"] = [
                    entry.to_dict() for entry in hook.queue.entries()
                ]
        if artifact["promotions"]:
            last = artifact["promotions"][-1]
            prune_now(
                last["step"],
                Path(last["checkpoint_path"]),
                "after_sync" if hook is not None else "final",
            )

    last = artifact["promotions"][-1] if artifact["promotions"] else None
    complete = last is not None and last["step"] == cfg.total_steps
    stopped_at_cap = (
        stop_cap is not None
        and stop_cap < cfg.total_steps
        and last is not None
        and last["step"] == stop_cap
    )
    artifact["final"] = {
        "complete": complete,
        "target_step": cfg.total_steps,
        "stopped_at_step": stop_cap if stopped_at_cap else None,
        "promotion": last,
    }
    if artifact["milestone_100m"]["status"] == "PENDING":
        reached = last is not None and last["step"] >= (cfg.milestone_step or 0)
        artifact["milestone_100m"]["status"] = "RECORDED" if reached else "NOT_REACHED"
    if artifact["status"] == "RUNNING":
        if complete:
            artifact["status"] = "COMPLETED"
        elif stopped_at_cap:
            artifact["status"] = "STOPPED_AT_STEP"
        else:
            artifact["status"] = "INCOMPLETE"

    if cfg.write:
        write_artifact(artifact, cfg.out)
    if failure is not None:
        raise failure
    return artifact


# ---------------------------------------------------------------------------
# colab usage (read only when explicitly requested)
# ---------------------------------------------------------------------------
_NUMBER = r"(-?[0-9]+(?:\.[0-9]+)?)"


def parse_colab_usage(text: str) -> dict:
    """Best-effort balance/rate from a saved ``colab usage`` output (JSON or text).

    JSON mappings may carry ``balance_cu``/``balance`` and
    ``usage_rate_cu_per_hour``/``usage_rate``/``rate``; text is matched for
    ``balance: 58.36 CU`` and ``usage rate: 1.32 CU/hr``. Missing values stay
    None - an explicit ``--colab-balance-cu`` is always authoritative.
    """
    result: dict[str, Any] = {"balance_cu": None, "usage_rate_cu_per_hour": None}
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        for key in ("balance_cu", "balance", "cu_balance"):
            if payload.get(key) is not None:
                result["balance_cu"] = float(payload[key])
                break
        for key in ("usage_rate_cu_per_hour", "usage_rate", "rate"):
            if payload.get(key) is not None:
                result["usage_rate_cu_per_hour"] = float(payload[key])
                break
        if result["balance_cu"] is not None or result["usage_rate_cu_per_hour"] is not None:
            return result
    balance = re.search(rf"balance[^0-9\-]*{_NUMBER}", text, re.IGNORECASE)
    rate = re.search(
        rf"(?:usage\s*rate|rate)[^0-9\-]*{_NUMBER}", text, re.IGNORECASE
    )
    if balance:
        result["balance_cu"] = float(balance.group(1))
    if rate:
        result["usage_rate_cu_per_hour"] = float(rate.group(1))
    return result


def query_colab_usage(timeout_s: float = 30.0) -> dict:
    """Run ``colab usage`` once - only when explicitly asked - and parse it."""
    try:
        proc = subprocess.run(
            ["colab", "usage"], capture_output=True, text=True, timeout=timeout_s
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Phase3Error(f"cannot run `colab usage`: {exc}") from exc
    text = (proc.stdout or "") + (proc.stderr or "")
    parsed = parse_colab_usage(text)
    parsed["exit_code"] = proc.returncode
    return parsed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_argument_group("mode")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve and print the prereg hash + config; never trains",
    )
    mode.add_argument(
        "--print-config-hash",
        action="store_true",
        help="print the prereg config hash and a resolved summary; never trains",
    )
    mode.add_argument("--json", action="store_true", help="print the full JSON payload")
    mode.add_argument(
        "--compile",
        action="store_true",
        help="wrap the arm in torch.compile (default mode; off by default, "
        "allowed with the locked fp16-amp profile)",
    )

    substrate = parser.add_argument_group("locked substrate (only the preset's locked value is accepted)")
    substrate.add_argument("--preset", choices=PRESET_CHOICES, default="window",
                           help="substrate preset (default: window; bake-off: tmt0-50m, hybrid-49m)")
    substrate.add_argument("--arm", choices=BAKEOFF_ARMS, default=None,
                           help="locked by --preset (window for default preset)")
    substrate.add_argument("--precision", choices=pretrain.PRECISIONS, default=None,
                           help="locked: fp16-amp (fp32 only with --max-steps smoke)")

    budget = parser.add_argument_group("budget and batching")
    budget.add_argument("--tokens", type=int, default=None, help="token budget")
    budget.add_argument("--steps", type=int, default=None,
                        help="optimizer steps (converted to tokens; not with --tokens)")
    budget.add_argument("--stop-at-step", type=int, default=None,
                        help="stop cleanly at this step without altering the 500M prereg recipe")
    budget.add_argument("--max-steps", type=int, default=None,
                        help="smoke-only step cap (enables fp32 for CPU/MX150 smokes)")
    budget.add_argument("--batch-size", type=int, default=None, help="micro-batch")
    budget.add_argument("--grad-accum", type=int, default=None,
                        help="gradient accumulation; batch x accum x seq_len must stay 8192")
    budget.add_argument("--promote-every", type=int, default=None,
                        help="promotion/eval cadence in steps (default 2500)")
    budget.add_argument("--early-step", type=int, default=None,
                        help="early safety checkpoint at this step (default 1000; 0 disables)")
    budget.add_argument("--milestone-tokens", type=int, default=None,
                        help="extra checkpoint/eval trigger (default 100M; 0 disables)")
    budget.add_argument("--val-fraction", type=float, default=None,
                        help="internal validation split (default 0.01)")
    budget.add_argument("--eval-batch", type=int, default=None,
                        help="internal-val eval batch (default 16)")
    budget.add_argument("--eval-max-windows", type=int, default=None,
                        help="cap val windows per eval via a deterministic stride (default 4096)")

    guards = parser.add_argument_group("guards")
    guards.add_argument("--max-wall-hours", type=float, default=None,
                        help="wall-clock hard cap (default 11 h)")
    guards.add_argument("--abort-below-cu", type=float, default=None,
                        help="abort guard: refuse when the balance would fall to this (default 41)")
    guards.add_argument("--cu-per-hour", type=float, default=None,
                        help="billing rate for the projection (default 1.32 CU/h)")
    guards.add_argument("--colab-balance-cu", type=float, default=None,
                        help="current Colab balance in CU (preflight input)")
    guards.add_argument("--colab-usage-rate", type=float, default=None,
                        help="observed CU/hour (overrides --cu-per-hour in the projection)")
    guards.add_argument("--colab-usage", type=Path, metavar="FILE", default=None,
                        help="saved `colab usage` output (JSON or text) to parse")
    guards.add_argument("--query-colab-usage", action="store_true",
                        help="run `colab usage` once and parse it (network; explicit only)")
    guards.add_argument("--elapsed-hours-before", type=float, default=None,
                        help="wall hours already spent by earlier sessions of this run")

    io_group = parser.add_argument_group("data, io and run control")
    io_group.add_argument("--data", action="extend", nargs="+", default=None,
                          metavar="PATH", help="corpus path(s); a directory expands")
    io_group.add_argument("--out", type=Path, default=None,
                          help="artefact path (default results/phase3-window.json)")
    io_group.add_argument("--run-dir", type=Path, default=None,
                          help="checkpoints/metrics directory (default runs/phase3-window)")
    io_group.add_argument("--sync", action="store_true",
                          help="mirror promotions to the hub; requires TMT_HUB_REMOTE=hf")
    io_group.add_argument("--resume", action="store_true",
                          help="resume the newest checkpoint under --run-dir")
    io_group.add_argument("--resume-from", default=None, metavar="PATH",
                          help="explicit checkpoint (.npz) to resume from")
    io_group.add_argument("--resume-from-hub", action="store_true",
                          help="pull the newest verified Phase 3 checkpoint from the "
                               "HF mirror first (requires TMT_HUB_REMOTE=hf)")
    io_group.add_argument("--eval-probes", action="store_true",
                          help="score eval/ and eval_shift/ CE read-only at the 100M "
                               "milestone and the final promotion")
    io_group.add_argument("--eval-probe", action="append", default=None,
                          metavar="NAME=PATH", help="probe set override (repeatable)")
    io_group.add_argument("--no-eval-overlap-guard", action="store_true",
                          help="skip the probe-vs-corpus overlap guard (not recommended)")
    io_group.add_argument("--prune-hub", action="store_true",
                          help="when --sync is off, also remove local hub blobs for pruned intermediates")
    io_group.add_argument("--no-write", action="store_true", help="do not write the artefact")
    return parser


def _probe_sets_arg(raw: list[str] | None, parser: argparse.ArgumentParser):
    if not raw:
        return None
    pairs = []
    for item in raw:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            parser.error(f"--eval-probe expects NAME=PATH, got {item!r}")
        pairs.append((name, path))
    return tuple(pairs)


def config_from_args(args, parser: argparse.ArgumentParser) -> Phase3Config:
    """Build the Phase3Config from parsed arguments (validation included)."""
    preset_name = getattr(args, "preset", "window") or "window"
    if preset_name not in PRESETS:
        parser.error(f"unknown preset {preset_name!r}")
    preset_spec = PRESETS[preset_name]
    overrides: dict[str, Any] = {
        "preset": preset_name,
        **preset_spec["substrate"],
        "delta_kernel": preset_spec["delta_kernel"],
        "out": preset_spec["out"],
        "run_dir": preset_spec["run_dir"],
    }
    if args.arm is not None:
        overrides["arm"] = args.arm
    if args.precision is not None:
        overrides["precision"] = args.precision
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        overrides["grad_accum"] = args.grad_accum
    if args.tokens is not None and args.steps is not None:
        parser.error("pass --tokens or --steps, not both")
    if args.tokens is not None:
        overrides["tokens"] = args.tokens
    if args.steps is not None:
        overrides["tokens"] = args.steps * EFFECTIVE_BATCH_TOKENS
    for name, value in (
        ("stop_at_step", args.stop_at_step),
        ("max_steps", args.max_steps),
        ("promote_every", args.promote_every),
        ("early_step", args.early_step),
        ("milestone_tokens", args.milestone_tokens),
        ("val_fraction", args.val_fraction),
        ("eval_batch", args.eval_batch),
        ("eval_max_windows", args.eval_max_windows),
        ("max_wall_hours", args.max_wall_hours),
        ("abort_below_cu", args.abort_below_cu),
        ("cu_per_hour", args.cu_per_hour),
        ("elapsed_hours_before", args.elapsed_hours_before),
    ):
        if value is not None:
            overrides[name] = value
    if args.data:
        overrides["data"] = tuple(args.data)
    if args.out is not None:
        overrides["out"] = args.out
    if args.run_dir is not None:
        overrides["run_dir"] = args.run_dir
    overrides["sync"] = bool(args.sync)
    overrides["resume"] = bool(args.resume)
    overrides["resume_from"] = args.resume_from
    overrides["resume_from_hub"] = bool(args.resume_from_hub)
    if args.resume_from and args.resume_from_hub:
        parser.error("--resume-from and --resume-from-hub are mutually exclusive")
    overrides["write"] = not args.no_write
    overrides["eval_probes"] = bool(args.eval_probes)
    overrides["eval_overlap_guard"] = not args.no_eval_overlap_guard
    overrides["torch_compile"] = bool(args.compile)
    overrides["prune_hub"] = bool(getattr(args, "prune_hub", False))
    probe_sets = _probe_sets_arg(args.eval_probe, parser)
    if probe_sets is not None:
        overrides["probe_sets"] = probe_sets
        if not args.eval_probes:
            parser.error("--eval-probe requires --eval-probes")

    usage = None
    if args.colab_usage is not None and args.query_colab_usage:
        parser.error("pass --colab-usage FILE or --query-colab-usage, not both")
    if args.colab_usage is not None:
        try:
            usage = parse_colab_usage(Path(args.colab_usage).read_text(encoding="utf-8"))
        except OSError as exc:
            parser.error(f"cannot read --colab-usage file: {exc}")
    elif args.query_colab_usage:
        try:
            usage = query_colab_usage()
        except Phase3Error as exc:
            parser.error(str(exc))
    balance = args.colab_balance_cu
    rate = args.colab_usage_rate
    if usage is not None:
        if balance is None:
            balance = usage.get("balance_cu")
        if rate is None:
            rate = usage.get("usage_rate_cu_per_hour")
    if balance is not None:
        overrides["colab_balance_cu"] = balance
    if rate is not None:
        overrides["colab_usage_rate"] = rate

    cfg = Phase3Config(**overrides)
    try:
        cfg.validate()
    except Phase3Error as exc:
        parser.error(str(exc))
    return cfg


def format_dry_run(result: dict, *, hash_only: bool, as_json: bool) -> str:
    if as_json:
        return json.dumps(_jsonable(result), indent=2, sort_keys=True)
    lines = [f"config_hash {result['config_hash']}"]
    if hash_only:
        return "\n".join(lines)
    recipe = result["resolved"]
    trainer = recipe["pretrain"]
    lines += [
        f"schema {result['prereg']['schema']}",
        f"steps {recipe['total_steps']} trained_tokens {recipe['trained_tokens']}",
        f"micro_batch {trainer['batch_size']} grad_accum "
        f"{trainer['extras'].get('grad_accum', 1)} "
        f"effective_batch {recipe['tokens_per_optimizer_step']}",
        f"compile {trainer['extras'].get('torch_compile')}",
        f"promotion_steps {recipe['promotion_steps']}",
        f"milestone_step {recipe['milestone_step']}",
        f"corpus_manifest_sha256 {result['corpus']['manifest_sha256']}",
        f"guards ok={result['guards']['ok']} "
        f"projected_hours={result['guards']['projected_hours']:.2f} "
        f"projected_spend_cu={result['guards']['projected_spend_cu']:.2f} "
        f"projected_balance_cu={result['guards']['projected_balance_cu']}",
        f"sync requested={result['sync']['requested']} "
        f"remote_kind={result['sync']['remote_kind']} "
        f"would_refuse={result['sync']['would_refuse']}",
    ]
    return "\n".join(lines)


def format_summary(artifact: dict) -> str:
    lines = [
        f"status {artifact['status']}",
        f"config_hash {artifact['prereg']['config_hash']}",
        f"promotions {len(artifact['promotions'])} "
        f"final_step {artifact['final']['target_step'] if artifact['final'] else None} "
        f"complete {artifact['final']['complete'] if artifact['final'] else None}",
    ]
    if artifact["promotions"]:
        last = artifact["promotions"][-1]
        lines.append(
            f"last step {last['step']} bpb {last['bpb']} tok_per_s {last['tok_per_s']}"
        )
    sync = artifact["sync"]
    lines.append(
        f"sync requested={sync['requested']} remote_kind={sync['remote_kind']} "
        f"enqueued={len(sync['enqueued'])}"
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args, parser)
    if args.dry_run or args.print_config_hash:
        try:
            result = dry_run(cfg)
        except (Phase3Error, OSError, ValueError) as exc:
            parser.error(str(exc))
        hash_only = bool(args.print_config_hash and not args.dry_run)
        print(format_dry_run(result, hash_only=hash_only, as_json=args.json))
        return 0
    try:
        artifact = run_phase3(cfg)
    except Phase3Error as exc:
        parser.error(str(exc))
    print(format_summary(artifact))
    if args.json:
        print(json.dumps(_jsonable(artifact), indent=2, sort_keys=True))
    if cfg.write:
        print(f"\nwrote {cfg.out}")
    return 0 if artifact["status"] in ("COMPLETED", "STOPPED_WALL_CLOCK", "STOPPED_AT_STEP") else 2


if __name__ == "__main__":
    raise SystemExit(main())
