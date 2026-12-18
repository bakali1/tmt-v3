#!/usr/bin/env python
"""Phase 2 substrate bake-off runner: arms A/B/C at matched tokens -> decision.

Plan: TMT-UNIFIED-PLAN.md §8 Phase 2 (substrate + speed bake-off) and §7.1
ruler 3 (speed ruler); D1. Frozen interface: :mod:`tmt3.train.pretrain`
(``PretrainConfig``, ``BAKEOFF_ARMS``, ``train_arm``).

Arms
    A ``window``  windowed transformer (reference)
    B ``hybrid``  hybrid delta + window (proposed default)
    C ``tmt0``    fixed TMT0 (prev-layer-feeds-state, wd-exempt log-spaced decays)

Sequence
    1 THROUGHPUT GUARD - a short timed probe of every arm runs first. If Arm C
      would need more than ``cap_ratio`` (default 3x) the slowest other arm's
      projected wall clock for the matched-token budget, the cap is published
      and Arm C runs for fewer tokens (marked ``tokens_capped``). Arm C never
      consumes the whole budget.
    2 SCREENING - every arm at matched tokens/bytes, screening seed.
    3 DECISION - best bpb subject to MX150 >=15 tok/s (p99 <=200 ms) and parity
      pass; a bpb difference within the combined SE is noise, not a win, so it
      falls through to the speed tie-break (tie -> faster arm). Applied here by
      code, never by prose.
    4 WINNER RERUN - the winner is rerun on seed 2 and the result is confirmed
      against the screening number (or the decision is marked PROVISIONAL).
    5 ARTEFACT - results/bakeoff.json (gitignored) + a compact printed table.

Metric contract (what this runner reads from ``train_arm``'s returned dict)
    bpb, bpb_se                     held-out bits per byte + standard error
    train_tok_s                     training throughput (tokens/s)
    inference_tok_s, inference_p99_ms, vram_mb
                                    MX150 generation fields; when absent they
                                    are PENDING with the exact rima command
    parity                          per-check relative error, e.g.
                                    {"chunkwise_vs_sequential": 3e-5} (delta)
                                    {"trace_vs_bptt": {"within_layer": ..,
                                     "end_to_end": ..}} (TMT0).
                                    Gated checks (within-layer, delta) pass/fail
                                    against a tolerance and gate eligibility;
                                    PRICED checks (TMT0 end-to-end, F7) are kept
                                    visible with no tol/pass and never gate.
    parity_tol                      optional tolerance override (scalar or per
                                    check); without one the tolerance is
                                    dtype-aware: fp32 -> 1e-4, fp16/bfloat16 ->
                                    1e-3 (§4.4; the dtype is read from the arm's
                                    reported precision, else settings.dtype)
    dtype / precision               the arm's numeric precision, when reported
    bytes_seen, checkpoint_tags     optional provenance
Every field is recorded for every arm: a missing field is PENDING with a
reason, never omitted (UNMEASURED != PASS).

Precision, strictness and sync
    --precision fp32|fp16-amp sets the training precision of every arm
    (default fp32). --measure-inference is FP32 on the MX150 only (ArmModel
    eval, no autocast): asking it for fp16-amp is a parser error. --sync
    against a local TMT_HUB_REMOTE would mirror nothing, so it is refused
    before any arm runs unless --allow-local-sync is passed. The delta kernel
    never falls back to the reference path silently: DeltaBlock gets
    extras allow_fallback=False unless --allow-fla-fallback is passed.

Data and the MX150 floor
    --data PATH (repeatable) feeds the corpus sample to train_arm; a directory
    expands to its sorted file list and its root manifest.json sha256 is
    recorded in the artefact (the manifest pins the files - nothing re-hashes
    every file).
    --measure-inference measures the floor without training: a fixed greedy
    decode loop reports inference_tok_s, inference_p99_ms and vram_mb per arm
    to results/bakeoff_mx150.json. --decode-mode selects the loop:
    naive_no_cache (default: one full ArmModel.forward over the growing ids per
    token) or stateful_cache (prefill the prompt once per repeat through
    tmt3.core.decode, then one-token steps on the per-layer KV/recurrent
    state). Stateful prefill is timed separately (prefill_s, prefill_ms_mean)
    and excluded from inference_tok_s and inference_p99_ms, which cover
    generated decode steps only; the mode is recorded in the artefact config
    and every arm record.
    --mx150-results PATH injects those three fields into the screening entries
    before decide(). Only a device "mx150", ``measure_inference`` artefact with
    ``decode_mode == "stateful_cache"`` and FP32 precision is accepted, and its
    config must match this bake-off's shape/protocol (d_model, n_layers,
    per-arm n_heads, seq_len, prompt/gen/repeats); anything else is rejected
    with the field and both values - a stale pre-W-C15 artefact is never
    reused. An arm absent from it stays PENDING. The rima exception is
    explicit: rima has no FLA Triton kernel, so a hybrid arm measured on the
    reference delta fallback (``allow_fallback: true``) is accepted only when
    ``--mx150-allow-fallback-hybrid`` is passed, and that policy is recorded.

Locked contract (do not change without a new ADR)
    Speed tie-break     a bpb tie inside the combined SE is broken by
                        ``train_tok_s`` - never ``inference_tok_s``. The MX150
                        floor already gates serving speed; the tie-break
                        compares training cost.
    Tie reference       every eligible arm is compared with ``best_arm`` (the
                        lowest-bpb arm) only. Chained comparisons are
                        transitive-noise traps: A~B and B~C does not make A~C.
    Decode contract     ``inference_tok_s`` and ``inference_p99_ms`` cover
                        steady-state decode steps only. Prompt prefill is timed
                        separately (``prefill_s``, ``prefill_ms_mean``,
                        ``prefill_tok_s``) and sanity-checked (finite, > 0).
    p99                 nearest rank over the decode samples. With the default
                        32 generated tokens x 3 repeats = 96 samples,
                        ceil(0.99 * 96) = 96, so the p99 IS the maximum sample
                        (a 96-sample nearest-rank p99 has no interpolation).
    Heads               locked per arm: hybrid (B) = 10 heads (head_dim 64 at
                        d_model 640); window (A) and tmt0 (C) = 8 heads
                        (head_dim 80). 10 * 64 == 8 * 80 == 640.

Usage
    python tools/run_bakeoff.py --quick            # gate-sized, CPU
    python tools/run_bakeoff.py --data data/wave2_sample --tokens 20000000
    # on rima (device must resolve to an MX150; the file is rejected otherwise):
    ssh baku@rima 'cd <repo> && .venv/bin/python tools/run_bakeoff.py \
        --measure-inference --decode-mode stateful_cache \
        --out results/bakeoff_mx150.json'
    # on the T4, with the rima file injected before decide():
    python tools/run_bakeoff.py --data data/wave2_sample \
        --mx150-results results/bakeoff_mx150.json --device t4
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
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

# Runnable straight from the repo root like the sibling tools: the package
# lives in src/, which is not installed into the venv.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tmt3 import checkpoint_hub  # noqa: E402
from tmt3.core import decode  # noqa: E402
from tmt3.train import pretrain  # noqa: E402
from tmt3.train.pretrain import BAKEOFF_ARMS, PretrainConfig  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "bakeoff.json"
DEFAULT_MX150_OUT = REPO_ROOT / "results" / "bakeoff_mx150.json"

#: Arm labels of the plan (§8 Phase 2).
ARM_LABELS = {"window": "A", "hybrid": "B", "tmt0": "C"}

#: Locked per-arm head counts (2026-12-18): Arm B hybrid uses head_dim 64
#: (10 heads at d_model 640), while window and tmt0 keep the 8-head reference.
#: 10 * 64 == 8 * 80 == 640: the locked d_model is unchanged.
ARM_N_HEADS = {"hybrid": 10}

#: The locked speed tie-break metric. The MX150 floor already gates inference
#: speed; a bpb tie is broken by training throughput - never inference_tok_s.
SPEED_TIE_BREAK_METRIC = "train_tok_s"

#: The arm the throughput guard protects (the fixed-TMT0 arm).
GUARD_ARM = "tmt0"

#: Wall-clock cap for the guard arm: cap_ratio x the slowest other arm.
THROUGHPUT_CAP_RATIO = 3.0

#: Short timed probe (steps) used to measure throughput before committing.
PROBE_STEPS = 8

#: Decision-rule constraints (§8 Phase 2): MX150 floor and p99 cap.
MIN_INFERENCE_TOK_S = 15.0
MAX_INFERENCE_P99_MS = 200.0

#: Default parity tolerance (§4.4: rel-err <= 1e-4 against the fp32 reference).
PARITY_TOL = 1e-4

#: FP16/BF16 parity tolerance (same rationale as tools/bench_kernel.py: half
#: precision carries ~3 decimal digits, so an FP16 kernel arm is judged at 1e-3).
PARITY_TOL_FP16 = 1e-3

#: Dtype-aware parity defaults (canonical dtype name -> tolerance).
PARITY_TOL_BY_DTYPE = {
    "float32": PARITY_TOL,
    "float16": PARITY_TOL_FP16,
    "bfloat16": PARITY_TOL_FP16,
}

#: dtype spellings a train_arm record (or the settings fallback) may use.
DTYPE_ALIASES = {
    "float32": "float32", "fp32": "float32", "float": "float32", "single": "float32",
    "float16": "float16", "fp16": "float16", "fp16-amp": "float16", "half": "float16",
    "bfloat16": "bfloat16", "bf16": "bfloat16",
}

#: Seed-2 confirmation fallback tolerance (nats/byte) used ONLY when a bpb SE
#: is missing and ``--allow-seed2-fallback-tol`` is passed explicitly (the §7.1
#: NO-REGRESSION default is max(0.02, 2 x pilot SE)); a missing SE is PENDING
#: without that opt-in, never a silent 0.02.
SEED2_BPB_TOL = 0.02

#: The decision rule, from §8 Phase 2 (applied by :func:`decide`). The bpb
#: comparison is SE-aware: a difference within the combined SE is noise, not a
#: win, so it falls through to the speed tie-break on train_tok_s.
DECISION_RULE = (
    "best bpb subject to MX150 >= 15 tok/s (p99 <= 200 ms) and parity pass; "
    "a bpb difference within the combined SE (sqrt(se_a^2 + se_b^2)) is not a "
    "bpb win; tie -> faster arm by train_tok_s (never inference_tok_s)"
)

#: Metric fields recorded for every arm (PENDING marked, never omitted).
METRIC_FIELDS = (
    "bpb",
    "bpb_se",
    "train_tok_s",
    "inference_tok_s",
    "inference_p99_ms",
    "vram_mb",
    "bytes_seen",
)

#: Fields that need the MX150 host; PENDING entries carry the exact command.
MX150_FIELDS = ("inference_tok_s", "inference_p99_ms", "vram_mb")

#: The only device label that may satisfy the MX150 floor. A t4/cpu
#: measurement never can, so a results file with another label is rejected.
MX150_DEVICE_LABEL = "mx150"

#: The MX150 injection contract: only a stateful-cache FP32
#: ``measure_inference`` artefact may satisfy the floor. Anything else is
#: stale or not comparable and is rejected with the reason.
MX150_REQUIRED_MODE = "measure_inference"
MX150_REQUIRED_DECODE_MODE = "stateful_cache"
MX150_REQUIRED_PRECISION = "fp32"

#: Artefact config fields that must match the current bake-off settings when
#: the file is loaded for injection (a stale shape is never reused).
MX150_PROTOCOL_FIELDS = (
    "d_model",
    "n_layers",
    "seq_len",
    "prompt_len",
    "gen_tokens",
    "repeats",
    "prompt_seed",
)

#: Corpus manifest name inside a data directory: metadata, never trained on.
MANIFEST_NAME = "manifest.json"

#: Greedy-decode measurement modes: the original naive loop (one full
#: ``ArmModel.forward`` per token, no cache) and the stateful per-layer cache
#: from :mod:`tmt3.core.decode` (prefill once, then one-token steps).
DECODE_MODES = ("naive_no_cache", "stateful_cache")

#: Default decode mode: keep the naive no-cache loop so existing floor
#: artefacts stay comparable; ``--decode-mode stateful_cache`` opts into the
#: cached path (recorded in the artefact either way).
DECODE_MODE = "naive_no_cache"
INFERENCE_PROMPT_LEN = 16
INFERENCE_GEN_TOKENS = 32
INFERENCE_REPEATS = 3
INFERENCE_PROMPT_SEED = 1234

#: Aliases accepted from train_arm's dict (first hit wins, canonical first).
METRIC_ALIASES = {
    "bpb": ("bpb",),
    "bpb_se": ("bpb_se", "bpb_stderr", "se"),
    "train_tok_s": ("train_tok_s", "tok_s", "tok_per_s"),
    "inference_tok_s": ("inference_tok_s", "gen_tok_s"),
    "inference_p99_ms": ("inference_p99_ms", "p99_ms"),
    "vram_mb": ("vram_mb", "vram"),
    "bytes_seen": ("bytes_seen", "n_bytes"),
}

#: §4.4 parity contracts per arm: (check name). Window attention has none.
PARITY_CONTRACTS = {
    "window": (),
    "hybrid": ("chunkwise_vs_sequential",),
    "tmt0": ("trace_vs_bptt_within_layer", "trace_vs_bptt_end_to_end"),
}

#: §4.4 PRICED checks per arm (LOCKED 2026-12-17, F7): measured and recorded
#: in every artefact, but never gated - no tolerance, no pass/fail, and never a
#: reason to disqualify an arm. Within-layer exactness stays the gate.
PARITY_PRICED = {
    "window": (),
    "hybrid": (),
    "tmt0": ("trace_vs_bptt_end_to_end",),
}

#: The MX150 host (same convention as tools/check_embedder.py).
MX150_SSH_HOST = os.environ.get("TMT_MX150_SSH", "baku@rima")


def mx150_command(arms: tuple[str, ...] = BAKEOFF_ARMS) -> str:
    """Exact command that produces an injectable MX150 artefact on rima.

    ``--decode-mode stateful_cache`` is explicit: injection only accepts the
    steady-state cached decode (prefill excluded from tok/s and p99).
    """
    arm_args = " ".join(arms)
    return (
        f"ssh {MX150_SSH_HOST} 'cd {REPO_ROOT} && .venv/bin/python "
        f"tools/run_bakeoff.py --measure-inference --decode-mode stateful_cache "
        f"--arms {arm_args} --out results/bakeoff_mx150.json'"
    )


# ---------------------------------------------------------------------------
# locked per-arm shape (W-A2): hybrid 10 heads / head_dim 64, others 8 / 80
# ---------------------------------------------------------------------------
def arm_n_heads(settings: "BakeoffSettings", arm: str) -> int:
    """Head count for one arm: hybrid is locked at 10, others use settings.n_heads.

    At the locked d_model 640 the hybrid therefore runs head_dim 64
    (10 * 64 = 640) while window and tmt0 stay at 8 heads (head_dim 80).
    """
    if arm == "hybrid":
        return int(ARM_N_HEADS["hybrid"])
    return int(settings.n_heads)


def arm_head_dim(settings: "BakeoffSettings", arm: str) -> int:
    """Per-head width for one arm (640 // 10 = 64 hybrid, 640 // 8 = 80 else)."""
    return int(settings.d_model) // arm_n_heads(settings, arm)


def arm_shapes(settings: "BakeoffSettings") -> dict[str, dict[str, int]]:
    """The locked per-arm shape map recorded in every artefact."""
    return {
        arm: {"n_heads": arm_n_heads(settings, arm), "head_dim": arm_head_dim(settings, arm)}
        for arm in settings.arms
    }


def arm_shape(settings: "BakeoffSettings", arm: str) -> dict:
    """One arm's full shape record (MX150 compatibility + seed-2 rerun check)."""
    return {
        "arm": arm,
        "d_model": int(settings.d_model),
        "n_layers": int(settings.n_layers),
        "n_heads": arm_n_heads(settings, arm),
        "head_dim": arm_head_dim(settings, arm),
        "d_ff": int(settings.d_ff),
        "window": int(settings.window),
        "chunk": int(settings.chunk),
        "seq_len": int(settings.seq_len),
        "batch_size": int(settings.batch_size),
        "vocab": str(settings.vocab),
        "precision": str(settings.precision),
    }


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BakeoffSettings:
    """One bake-off configuration: arms, token budget, seeds and constraints."""

    arms: tuple[str, ...] = BAKEOFF_ARMS
    tokens: int = 20_000_000
    batch_size: int = 8
    seq_len: int = 1024
    screening_seed: int = 0
    winner_seed: int = 2
    probe_steps: int = PROBE_STEPS
    cap_ratio: float = THROUGHPUT_CAP_RATIO
    min_inference_tok_s: float = MIN_INFERENCE_TOK_S
    max_inference_p99_ms: float = MAX_INFERENCE_P99_MS
    #: None -> dtype-aware defaults (fp32 1e-4, fp16/bf16 1e-3); an explicit
    #: scalar or per-check dict overrides them and is recorded per check.
    parity_tol: float | dict | None = None
    #: Fallback precision when an arm does not report its dtype.
    dtype: str = "float32"
    #: Training precision of every arm (PretrainConfig.precision): one of
    #: pretrain.PRECISIONS ("fp32" | "fp16-amp"). Explicit fp32 default.
    precision: str = "fp32"
    #: Delta chunkwise kernel request for the hybrid arm (D1: compiled FLA
    #: Triton). Resolves to the reference path with a recorded reason when fla
    #: is unavailable; arms without delta layers report used=None.
    delta_kernel: str = "fla"
    #: Let the delta kernel fall back to the reference path when fla is
    #: unavailable. Strict by default: a bake-off/parity run must not silently
    #: compare a different kernel than the one requested.
    allow_fallback: bool = False
    #: Injection policy for the rima reference-fallback exception: rima has no
    #: FLA Triton kernel, so a hybrid MX150 measurement made on the reference
    #: delta path (allow_fallback: true) is accepted only when this is set.
    #: Recorded in the artefact provenance either way.
    mx150_allow_fallback_hybrid: bool = False
    #: Allow the seed-2 confirmation to use the 0.02 nats/byte tolerance when a
    #: bpb SE is missing. Strict by default: a missing SE is PENDING, never a
    #: silent 0.02 fallback.
    allow_seed2_fallback_tol: bool = False
    #: Model shape every arm is built at (recorded in the artefact too).
    d_model: int = 640
    n_layers: int = 12
    d_ff: int = 1280
    window: int = 512
    chunk: int = 64
    vocab: str = "byte"
    n_heads: int = 8
    device: str = "cpu"
    run_dir: str = "runs/bakeoff"
    #: Opaque data payload, passed through to train_arm unchanged.
    data: object = None
    #: Resolved corpus provenance for the artefact (files, bytes, manifest sha256).
    data_provenance: dict | None = None
    #: ``--measure-inference`` artefact injected before decide() (mx150 only).
    mx150_results: Path | None = None
    #: Greedy-decode measurement knobs (naive, no KV cache).
    inference_prompt_len: int = INFERENCE_PROMPT_LEN
    inference_gen_tokens: int = INFERENCE_GEN_TOKENS
    inference_repeats: int = INFERENCE_REPEATS
    inference_prompt_seed: int = INFERENCE_PROMPT_SEED
    #: How --measure-inference decodes: one of DECODE_MODES. Recorded in the
    #: artefact config and in every arm record; naive_no_cache is the default.
    decode_mode: str = DECODE_MODE
    sync: bool = False
    #: Allow --sync when TMT_HUB_REMOTE resolves to the local backend. The
    #: local hook would be a no-op mirror (remote None), so it is refused by
    #: default before any arm runs.
    allow_local_sync: bool = False
    out: Path = DEFAULT_OUT
    write: bool = True

    @property
    def tokens_per_step(self) -> int:
        return int(self.batch_size) * int(self.seq_len)

    def validate(self) -> None:
        if not self.arms:
            raise ValueError("arms must not be empty")
        unknown = [arm for arm in self.arms if arm not in BAKEOFF_ARMS]
        if unknown:
            raise ValueError(f"unknown arm(s) {unknown}; known arms: {BAKEOFF_ARMS}")
        if len(set(self.arms)) != len(self.arms):
            raise ValueError(f"arms must be unique, got {self.arms}")
        for name, value, low in (
            ("tokens", self.tokens, 1),
            ("batch_size", self.batch_size, 1),
            ("seq_len", self.seq_len, 1),
            ("probe_steps", self.probe_steps, 1),
            ("d_model", self.d_model, 1),
            ("n_layers", self.n_layers, 1),
            ("d_ff", self.d_ff, 1),
            ("window", self.window, 1),
            ("chunk", self.chunk, 1),
            ("n_heads", self.n_heads, 1),
            ("inference_prompt_len", self.inference_prompt_len, 1),
            ("inference_gen_tokens", self.inference_gen_tokens, 1),
            ("inference_repeats", self.inference_repeats, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an int >= {low}, got {value!r}")
        if self.d_model % self.n_heads:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        # Per-arm heads: hybrid is locked at 10 (head_dim 64 at d_model 640),
        # window/tmt0 use settings.n_heads. Every selected arm must divide.
        for arm in self.arms:
            heads = arm_n_heads(self, arm)
            if self.d_model % heads:
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by the {arm} "
                    f"arm's n_heads ({heads})"
                )
        if str(self.vocab) not in pretrain.VOCAB_SIZES:
            raise ValueError(
                f"unknown vocab {self.vocab!r}; expected one of "
                f"{tuple(pretrain.VOCAB_SIZES)}"
            )
        if self.cap_ratio <= 0:
            raise ValueError(f"cap_ratio must be > 0, got {self.cap_ratio!r}")
        if self.min_inference_tok_s <= 0:
            raise ValueError(
                f"min_inference_tok_s must be > 0, got {self.min_inference_tok_s!r}"
            )
        if self.max_inference_p99_ms <= 0:
            raise ValueError(
                f"max_inference_p99_ms must be > 0, got {self.max_inference_p99_ms!r}"
            )
        if self.parity_tol is not None:
            if isinstance(self.parity_tol, dict):
                bad = {
                    name: value
                    for name, value in self.parity_tol.items()
                    if value is None or float(value) <= 0
                }
                if bad:
                    raise ValueError(
                        f"parity_tol entries must be > 0, got {bad!r}"
                    )
            elif self.parity_tol <= 0:
                raise ValueError(f"parity_tol must be > 0, got {self.parity_tol!r}")
        if str(self.dtype).lower() not in DTYPE_ALIASES:
            raise ValueError(
                f"unknown dtype {self.dtype!r}; expected one of "
                f"{tuple(PARITY_TOL_BY_DTYPE)} (aliases {tuple(DTYPE_ALIASES)})"
            )
        if self.precision not in pretrain.PRECISIONS:
            raise ValueError(
                f"unknown precision {self.precision!r}; expected one of "
                f"{pretrain.PRECISIONS}"
            )
        if self.decode_mode not in DECODE_MODES:
            raise ValueError(
                f"unknown decode_mode {self.decode_mode!r}; expected one of "
                f"{DECODE_MODES}"
            )
        if self.screening_seed == self.winner_seed:
            raise ValueError(
                "screening_seed and winner_seed must differ "
                f"(both {self.screening_seed})"
            )


#: Gate-sized run (fast enough for pytest: tiny token budget, 2-step probe).
QUICK = BakeoffSettings(tokens=8 * 8192, probe_steps=2)
#: Default run: the real shape, with a budget the operator overrides.
DEFAULT = BakeoffSettings()


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def git_sha(root: Path = REPO_ROOT) -> str | None:
    """Current git SHA, or None when git / the repository is not available."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else None


def _jsonable(payload):
    """Recursively convert the artefact into strict JSON-compatible values.

    numpy scalars/arrays become Python values, and a non-finite float becomes
    a visible marker string (``"non-finite(nan)"``): ``json.dumps`` would
    otherwise emit the non-standard ``NaN``/``Infinity`` literals. The marker
    keeps the fact visible instead of silently dropping it.
    """
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a repo dependency
        np = None
    if isinstance(payload, dict):
        return {str(key): _jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_jsonable(value) for value in payload]
    if np is not None:
        if isinstance(payload, np.integer):
            return int(payload)
        if isinstance(payload, np.floating):
            payload = float(payload)
        elif isinstance(payload, np.ndarray):
            return _jsonable(payload.tolist())
        elif isinstance(payload, np.bool_):
            return bool(payload)
    if isinstance(payload, float) and not math.isfinite(payload):
        return f"non-finite({payload!r})"
    return payload


def write_artifact(artifact: dict, path: Path) -> Path:
    """Write the JSON artefact (atomic replace). results/*.json is gitignored."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(artifact), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# data: --data PATH -> a deterministic file list + provenance
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    """sha256 of one file (used for the corpus manifest, never every data file)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_data(paths) -> tuple[list[Path], dict]:
    """Resolve ``--data`` path(s) into one deterministic file list + provenance.

    A file is taken as-is; a directory expands to its sorted regular files
    (sorted by path relative to that directory, recursively). ``manifest.json``
    at a directory root is corpus metadata - it is excluded from training and
    its sha256 is recorded instead of re-hashing every data file.

    Returns ``(files, provenance)``; ``files`` is a list of resolved ``Path``
    objects, which :func:`tmt3.train.pretrain._as_bytes` concatenates in order.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    requested: list[str] = []
    files: list[Path] = []
    manifests: list[dict] = []
    excluded: list[str] = []
    raw_paths = list(paths)
    if not raw_paths:
        raise ValueError("--data needs at least one path")
    for raw in raw_paths:
        path = Path(raw).expanduser().resolve()
        requested.append(str(path))
        if not path.exists():
            raise FileNotFoundError(f"data path does not exist: {path}")
        if path.is_file():
            files.append(path)
            continue
        if not path.is_dir():
            raise ValueError(f"data path is neither a file nor a directory: {path}")
        children = sorted(
            (child for child in path.rglob("*") if child.is_file()),
            key=lambda child: child.relative_to(path).as_posix(),
        )
        manifest = path / MANIFEST_NAME
        if manifest.is_file():
            excluded.append(str(manifest))
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"corpus manifest {manifest} is not valid JSON: {exc}"
                ) from exc
            declared = payload.get("files") if isinstance(payload, dict) else None
            declared_files = (
                sorted(str(name) for name in declared) if isinstance(declared, dict) else []
            )
            kept = [child for child in children if child != manifest]
            expanded_names = sorted(child.relative_to(path).as_posix() for child in kept)
            manifests.append(
                {
                    "dir": str(path),
                    "path": str(manifest),
                    "sha256": _sha256_file(manifest),
                    "declared_total_bytes": (
                        payload.get("total_bytes") if isinstance(payload, dict) else None
                    ),
                    "declared_files": declared_files,
                    "matches_expanded_files": (
                        expanded_names == declared_files if declared_files else None
                    ),
                }
            )
        else:
            kept = children
        if not kept:
            raise ValueError(f"data directory contains no files: {path}")
        files.extend(kept)
    total_bytes = sum(path.stat().st_size for path in files)
    if total_bytes <= 0:
        raise ValueError("data is empty (0 bytes); at least one non-empty file is required")
    provenance = {
        "status": "RESOLVED",
        "requested": requested,
        "files": [str(path) for path in files],
        "n_files": len(files),
        "total_bytes": total_bytes,
        "manifests": manifests,
        "manifest_sha256": (
            manifests[0]["sha256"] if len(manifests) == 1 else None
        ),
        "excluded": excluded,
        "note": (
            "directories expand to their sorted file list; a root manifest.json "
            "is metadata and is never trained on"
        ),
    }
    return files, provenance


def data_block(settings: BakeoffSettings) -> dict:
    """The artefact's data record: resolved provenance, or an honest NONE."""
    if settings.data is None:
        return {
            "status": "NONE",
            "reason": (
                "no data supplied; pass --data PATH "
                "(train_arm cannot train without a corpus)"
            ),
        }
    if settings.data_provenance is not None:
        return dict(settings.data_provenance)
    data = settings.data
    if isinstance(data, (bytes, bytearray, memoryview)):
        detail = {"bytes": len(data)}
    elif isinstance(data, str):
        detail = {"str_bytes": len(data.encode("utf-8"))}
    elif isinstance(data, os.PathLike):
        detail = {"path": str(data)}
    else:
        detail = {"type": type(data).__name__}
    return {
        "status": "SUPPLIED",
        **detail,
        "note": "in-process data; no CLI provenance recorded",
    }


# ---------------------------------------------------------------------------
# metric normalisation: every field present, PENDING marked with a reason
# ---------------------------------------------------------------------------
def _metric(value, *, reason: str | None = None, command: str | None = None) -> dict:
    """One metric field: MEASURED, NONFINITE (raw marker), or PENDING.

    A non-finite number was measured, but it is never a valid value: it is
    recorded as NONFINITE with its raw marker (``"nan"``/``"inf"``) and no
    numeric value - strict JSON has no NaN/Infinity literals - so no floor or
    cap can ever pass on it. It is NOT PENDING: the measurement happened.
    """
    if value is None:
        return {
            "status": "PENDING",
            "value": None,
            "reason": reason or "not reported by train_arm",
            "command": command,
        }
    number = float(value)
    if not math.isfinite(number):
        return {
            "status": "NONFINITE",
            "value": None,
            "raw_value": repr(number),
            "reason": f"non-finite measurement ({number!r}): not a valid value",
            "command": None,
        }
    return {"status": "MEASURED", "value": number, "reason": None, "command": None}


def _nonfinite_marker(metric: dict) -> str | None:
    """The raw marker of a non-finite metric, else None.

    Checks the recorded status first, then the value defensively (an entry
    built outside :func:`_metric` may still carry a NaN float).
    """
    if metric.get("status") == "NONFINITE":
        return str(metric.get("raw_value") or "non-finite")
    value = metric.get("value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            return repr(number)
    return None


def _finite_or_none(value) -> float | None:
    """The number when finite, else None (non-finite is never a usable value)."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _fmt_check_value(check: dict) -> str:
    """A parity check's value for a reason string: number, raw marker or '?'."""
    if check.get("value") is not None:
        return f"{float(check['value']):.3g}"
    return str(check.get("raw_value") or "?")


def _raw_value(raw: dict, field_name: str):
    for key in METRIC_ALIASES[field_name]:
        if raw.get(key) is not None:
            return raw[key]
    return None


def _parity_values(raw_parity: dict | None) -> dict:
    """Flatten the TMT0 nested form into the two split contract names."""
    values = dict(raw_parity or {})
    nested = values.pop("trace_vs_bptt", None)
    if isinstance(nested, dict):
        if nested.get("within_layer") is not None:
            values.setdefault("trace_vs_bptt_within_layer", nested["within_layer"])
        if nested.get("end_to_end") is not None:
            values.setdefault("trace_vs_bptt_end_to_end", nested["end_to_end"])
    return values


def _parity_number(value) -> float | None:
    """Numeric relative error from a numeric value or a modelled parity entry."""
    if value is None:
        return None
    if isinstance(value, dict):
        raw_value = value.get("value")
        return None if raw_value is None else float(raw_value)
    return float(value)


def _declares_priced(value) -> bool:
    """True when a ``parity`` entry declares itself priced, not gated.

    Priced shape (LOCKED 2026-12-17): ``gated: false`` / ``pass: None`` with
    no ``tol`` and a measured ``value``. A legacy numeric value (or a gated
    entry with a tol/pass) is not priced; pricing is per contract below too.
    """
    if not isinstance(value, dict):
        return False
    if value.get("gated") is False:
        return True
    return (
        "value" in value
        and value.get("value") is not None
        and value.get("pass", None) is None
        and "tol" not in value
    )


def _check_tol(parity_tol, name: str, default: float) -> float:
    value = _explicit_tol(parity_tol, name)
    return float(default if value is None else value)


def parity_tolerance(dtype: str = "float32") -> float:
    """Dtype-aware parity default: fp32 -> 1e-4, fp16/bfloat16 -> 1e-3 (§4.4)."""
    canonical = DTYPE_ALIASES.get(str(dtype).lower())
    return PARITY_TOL_BY_DTYPE.get(canonical, PARITY_TOL)


def arm_dtype(raw: dict, fallback: str = "float32") -> tuple[str, str]:
    """(canonical dtype, where it came from) for one arm's metrics record.

    train_arm reports ``precision`` ("fp32" | "fp16-amp"); ``dtype`` and
    ``amp_dtype`` are accepted aliases. Without a reported dtype the settings
    fallback is used.
    """
    raw = dict(raw or {})
    for key in ("dtype", "precision", "amp_dtype"):
        value = raw.get(key)
        if value is None:
            continue
        canonical = DTYPE_ALIASES.get(str(value).lower())
        if canonical is not None:
            return canonical, f"train_arm.{key}={value!r}"
        return (
            DTYPE_ALIASES.get(str(fallback).lower(), "float32"),
            f"unrecognised train_arm.{key}={value!r}; fell back to settings.dtype",
        )
    canonical = DTYPE_ALIASES.get(str(fallback).lower(), "float32")
    return canonical, f"settings.dtype={fallback!r}"


def _explicit_tol(parity_tol, name: str) -> float | None:
    """The explicitly supplied tolerance for ``name`` (None when absent)."""
    if parity_tol is None:
        return None
    if isinstance(parity_tol, dict):
        value = parity_tol.get(name)
        return None if value is None else float(value)
    return float(parity_tol)


def _resolve_tol(parity_tol, name: str, settings_tol, dtype_default: float, dtype: str):
    """(tol, source): arm override > settings override > dtype-aware default."""
    value = _explicit_tol(parity_tol, name)
    if value is not None:
        return value, "arm override (train_arm.parity_tol)"
    value = _explicit_tol(settings_tol, name)
    if value is not None:
        return value, "settings override (BakeoffSettings.parity_tol)"
    return float(dtype_default), f"dtype-aware default ({dtype})"


def normalize_parity(
    raw: dict,
    arm: str,
    *,
    default_tol: float | dict | None = None,
    dtype: str = "float32",
) -> dict:
    """§4.4 parity block for one arm: every contracted check, pass/fail/PENDING.

    Window attention has no §4.4 parity contract (NOT_APPLICABLE). A contracted
    GATED check that train_arm did not report is PENDING - never a pass.

    PRICED checks (F7: the TMT0 end-to-end trace-vs-BPTT gap; ``gated: false``
    in the report or listed in :data:`PARITY_PRICED`) are carried into the
    artefact as ``{"value": ..., "priced": true, "gated": false}`` with no
    tolerance and ``pass: None``. They are recorded for visibility and never
    make the arm ineligible or flip ``parity_pass``; only gated checks gate.

    Tolerance precedence per gated check (recorded as ``tol_source``):
    ``train_arm.parity_tol`` override > ``default_tol`` (the bake-off settings)
    > dtype-aware default (fp32 1e-4, fp16/bfloat16 1e-3).
    """
    contract = PARITY_CONTRACTS.get(arm, ())
    priced_contract = set(PARITY_PRICED.get(arm, ()))
    arm_dtype_name, dtype_source = arm_dtype(raw, fallback=dtype)
    dtype_default = parity_tolerance(arm_dtype_name)
    if not contract:
        return {
            "status": "NOT_APPLICABLE",
            "pass": None,
            "reason": f"no §4.4 parity contract is listed for arm {arm!r}",
            "dtype": arm_dtype_name,
            "dtype_source": dtype_source,
            "dtype_default_tol": dtype_default,
            "checks": {},
        }
    values = _parity_values(raw.get("parity"))
    tol_raw = raw.get("parity_tol")
    checks: dict[str, dict] = {}
    for name in contract:
        value = values.get(name)
        number = _parity_number(value)
        # A non-finite relative error is a measured failure, never a pass: it
        # is kept as a raw marker (strict JSON has no NaN/Infinity literals)
        # and a gated check's pass is False. For a priced check it stays
        # visible with pass None - pricing never gates.
        marker = (
            repr(number) if number is not None and not math.isfinite(number) else None
        )
        recorded = number if marker is None else None
        if name in priced_contract or _declares_priced(value):
            measured = recorded is not None
            checks[name] = {
                "status": (
                    "NONFINITE" if marker else ("MEASURED" if measured else "PENDING")
                ),
                "value": recorded,
                "raw_value": marker,
                "priced": True,
                "gated": False,
                "tol": None,
                "tol_source": "priced metric (no tolerance; not gated)",
                "pass": None,
                "reason": (
                    f"non-finite priced parity value ({marker}): recorded, never a pass"
                    if marker
                    else None
                    if measured
                    else "train_arm did not report this priced parity check"
                ),
            }
            continue
        tol, tol_source = _resolve_tol(
            tol_raw, name, default_tol, dtype_default, arm_dtype_name
        )
        checks[name] = {
            "status": (
                "NONFINITE" if marker else ("MEASURED" if recorded is not None else "PENDING")
            ),
            "value": recorded,
            "raw_value": marker,
            "priced": False,
            "gated": True,
            "tol": tol,
            "tol_source": tol_source,
            "pass": (
                False
                if marker
                else None
                if recorded is None
                else bool(recorded <= tol)
            ),
            "reason": (
                f"non-finite parity value ({marker}): never a pass"
                if marker
                else None
                if recorded is not None
                else "train_arm did not report this parity check"
            ),
        }
    gated = [check for check in checks.values() if check["gated"]]
    if any(check["status"] == "PENDING" for check in gated):
        status, passed = "PENDING", None
    elif all(check["pass"] for check in gated):
        status, passed = "MEASURED", True
    else:
        status, passed = "FAIL", False
    return {
        "status": status,
        "pass": passed,
        "reason": None,
        "dtype": arm_dtype_name,
        "dtype_source": dtype_source,
        "dtype_default_tol": dtype_default,
        "checks": checks,
    }


def normalize_metrics(
    raw: dict | None,
    arm: str,
    *,
    tol: float | dict | None = None,
    dtype: str = "float32",
    error: str | None = None,
    steps: int | None = None,
    tokens: int | None = None,
    tokens_capped: bool = False,
    device: str = "cpu",
    seed: int | None = None,
    shape: dict | None = None,
) -> dict:
    """One arm's record: all metric fields (PENDING marked), parity, provenance.

    ``seed`` and ``shape`` are the run's actual values (the runner passes them
    explicitly): the seed-2 confirmation verifies the rerun seed and that the
    rerun shape matches the screening shape. ``raw``'s own ``seed`` is kept
    when no explicit value is supplied.
    """
    raw = dict(raw or {})
    if error is not None:
        train_status = "FAILED"
    elif raw:
        train_status = "MEASURED"
    else:
        train_status = "PENDING"
    raw_seed = raw.get("seed")
    if seed is None and raw_seed is not None:
        seed = int(raw_seed)

    entry: dict = {
        "arm": arm,
        "label": ARM_LABELS.get(arm, arm),
        "train_status": train_status,
        "error": error,
        "seed": None if seed is None else int(seed),
        "shape": dict(shape) if shape is not None else None,
        "steps": steps,
        "tokens": tokens,
        "tokens_capped": bool(tokens_capped),
        "checkpoint_tags": list(raw.get("checkpoint_tags") or []),
        "reported_keys": sorted(str(key) for key in raw),
    }

    missing_reason = "train_arm did not report it"
    if error is not None:
        missing_reason = f"the arm failed before reporting it ({error})"
    for name in METRIC_FIELDS:
        value = _raw_value(raw, name)
        if name in MX150_FIELDS:
            pending_reason = (
                f"{missing_reason}; MX150 fields come from the rima host"
                if value is None
                else None
            )
            if value is None and device == "mx150":
                pending_reason = f"{missing_reason} on this MX150 host either"
            entry[name] = _metric(
                value, reason=pending_reason, command=mx150_command((arm,))
            )
        else:
            entry[name] = _metric(value, reason=None if value is not None else missing_reason)

    entry["parity"] = normalize_parity(raw, arm, default_tol=tol, dtype=dtype)
    entry["parity_pass"] = entry["parity"]["pass"]
    return entry


# ---------------------------------------------------------------------------
# throughput guard
# ---------------------------------------------------------------------------
def probe_arm(
    arm: str,
    base: PretrainConfig,
    data,
    steps: int,
    sync_hook=None,
    *,
    n_heads: int | None = None,
) -> dict:
    """One short timed run of an arm; records tok/s (reported or wall-clock).

    ``n_heads`` is the arm's locked head count (hybrid 10, window/tmt0 8 at the
    default): the probe must time the same shape the real run will train.
    """
    extras = dict(base.extras)
    if n_heads is not None:
        extras["n_heads"] = int(n_heads)
    cfg = replace(base, arm=arm, steps=int(steps), extras=extras)
    tokens = int(steps) * cfg.batch_size * cfg.seq_len
    start = time.perf_counter()
    try:
        raw = pretrain.train_arm(cfg, data, sync_hook=sync_hook) or {}
        wall_s = time.perf_counter() - start
        # Resolve through the canonical alias map: train_arm emits "tok_per_s"
        # (the steady-state training loop rate), not the canonical
        # "train_tok_s". Reading the literal key fell back to tokens / whole-call
        # wall clock, which includes eval/checkpoint/startup overhead.
        reported = _raw_value(raw, "train_tok_s")
        if reported is not None and float(reported) > 0:
            tok_s, source = float(reported), "train_tok_s"
        elif wall_s > 0:
            tok_s, source = tokens / wall_s, "wall_clock"
        else:  # pragma: no cover - a clock is always positive
            tok_s, source = None, None
        return {
            "status": "MEASURED",
            "reason": None,
            "steps": int(steps),
            "tokens": tokens,
            "wall_s": wall_s,
            "tok_s": tok_s,
            "tok_s_source": source,
        }
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed silently
        return {
            "status": "FAILED",
            "reason": f"{type(exc).__name__}: {exc}",
            "steps": int(steps),
            "tokens": tokens,
            "wall_s": time.perf_counter() - start,
            "tok_s": None,
            "tok_s_source": None,
        }


def probe_arms(settings: BakeoffSettings, base: PretrainConfig, matched_steps: int,
               sync_hook=None) -> dict:
    """Probe every arm (short timed run) before the matched-token commitment."""
    steps = max(1, min(int(settings.probe_steps), int(matched_steps)))
    probes = {
        arm: probe_arm(
            arm,
            base,
            settings.data,
            steps,
            sync_hook=sync_hook,
            n_heads=arm_n_heads(settings, arm),
        )
        for arm in settings.arms
    }
    probes["_meta"] = {
        "probe_steps": steps,
        "probe_tokens_per_arm": steps * base.batch_size * base.seq_len,
        "probe_wall_s": sum(p.get("wall_s") or 0.0 for p in probes.values() if isinstance(p, dict)),
        "note": "short timed measurement; the guard uses the projected full-budget wall clock",
    }
    return probes


def plan_budget(
    probes: dict,
    matched_tokens: int,
    tokens_per_step: int,
    *,
    cap_ratio: float = THROUGHPUT_CAP_RATIO,
    guard_arm: str = GUARD_ARM,
) -> dict:
    """Apply the throughput guard: cap the guard arm at cap_ratio x the slowest other.

    The cap is wall-clock seconds for the matched-token budget, measured from
    the probes. When projected guard-arm time exceeds it, the guard arm runs
    fewer tokens (a whole number of steps), marked ``tokens_capped``.
    """
    matched_steps = max(1, int(matched_tokens) // int(tokens_per_step))
    result = {
        "guard_arm": guard_arm,
        "cap_ratio": float(cap_ratio),
        "matched_tokens": int(matched_tokens),
        "matched_steps": matched_steps,
        "status": "PENDING",
        "triggered": None,
        "cap_s": None,
        "reason": None,
        "arm_c": {
            "steps": matched_steps,
            "tokens": matched_steps * int(tokens_per_step),
            "truncated": False,
            "tok_s": None,
            "projected_s": None,
            "reason": "guard not evaluated",
        },
    }
    if guard_arm not in probes or not isinstance(probes.get(guard_arm), dict):
        result["reason"] = f"guard arm {guard_arm!r} is not in this run"
        result["status"] = "NOT_APPLICABLE"
        return result

    guard = probes[guard_arm]
    others = {
        arm: probe
        for arm, probe in probes.items()
        if arm != guard_arm
        and isinstance(probe, dict)
        and probe.get("status") == "MEASURED"
        and probe.get("tok_s")
    }
    if not others or not guard.get("tok_s") or guard.get("status") != "MEASURED":
        result["reason"] = (
            "the guard arm or every other arm needs a measured tok/s first "
            f"(guard: {guard.get('status')}, others measured: {sorted(others)})"
        )
        result["arm_c"]["reason"] = result["reason"]
        return result

    slowest_arm = max(others, key=lambda arm: matched_tokens / others[arm]["tok_s"])
    slowest_s = matched_tokens / others[slowest_arm]["tok_s"]
    cap_s = cap_ratio * slowest_s
    guard_tok_s = float(guard["tok_s"])
    projected_s = matched_tokens / guard_tok_s
    triggered = projected_s > cap_s

    steps = matched_steps
    if triggered:
        allowed_tokens = cap_s * guard_tok_s
        steps = min(matched_steps, max(1, int(allowed_tokens // tokens_per_step)))

    result.update(
        {
            "status": "MEASURED",
            "triggered": bool(triggered),
            "cap_s": cap_s,
            "slowest_other_arm": slowest_arm,
            "slowest_other_projected_s": slowest_s,
            "reason": None,
        }
    )
    result["arm_c"] = {
        "steps": steps,
        "tokens": steps * int(tokens_per_step),
        "truncated": steps < matched_steps,
        "tok_s": guard_tok_s,
        "projected_s": projected_s,
        "reason": (
            f"cap {cap_s:.1f}s = {cap_ratio:g}x the slowest other arm "
            f"({slowest_arm}, {slowest_s:.1f}s projected); Arm C at "
            f"{guard_tok_s:.0f} tok/s would need {projected_s:.1f}s -> "
            f"ran {steps}/{matched_steps} steps "
            f"({steps * tokens_per_step}/{matched_tokens} tokens)"
            if triggered
            else (
                f"{projected_s:.1f}s projected <= cap {cap_s:.1f}s "
                f"({cap_ratio:g}x the slowest other arm, {slowest_arm})"
            )
        ),
    }
    return result


# ---------------------------------------------------------------------------
# decision rule (§8 Phase 2) - applied by code, never by prose
# ---------------------------------------------------------------------------
def arm_eligibility(
    entry: dict,
    *,
    min_inference_tok_s: float = MIN_INFERENCE_TOK_S,
    max_inference_p99_ms: float = MAX_INFERENCE_P99_MS,
) -> dict:
    """Whether one arm satisfies the decision constraints, and why not.

    A non-finite metric (bpb, inference tok/s, p99) makes the arm ineligible
    with a clear reason: it never passes a floor/cap (``nan < 15`` is False,
    which must not be read as a pass). None stays PENDING, an exceedance FAIL,
    exactly as before. Non-finite is not PENDING - it was measured.
    """
    reasons: list[str] = []
    pending = False

    bpb_marker = _nonfinite_marker(entry["bpb"])
    if bpb_marker is not None:
        reasons.append(f"bpb non-finite ({bpb_marker})")
    elif entry["bpb"]["value"] is None:
        reasons.append("bpb PENDING")
        pending = True

    inference_marker = _nonfinite_marker(entry["inference_tok_s"])
    inference = entry["inference_tok_s"]["value"]
    if inference_marker is not None:
        reasons.append(f"MX150 inference tok/s non-finite ({inference_marker})")
    elif inference is None:
        reasons.append("MX150 inference tok/s PENDING")
        pending = True
    elif inference < min_inference_tok_s:
        reasons.append(
            f"MX150 inference {inference:g} tok/s < {min_inference_tok_s:g} tok/s floor"
        )

    p99_marker = _nonfinite_marker(entry["inference_p99_ms"])
    p99 = entry["inference_p99_ms"]["value"]
    if p99_marker is not None:
        reasons.append(f"MX150 p99 non-finite ({p99_marker})")
    elif p99 is None:
        reasons.append("MX150 p99 PENDING")
        pending = True
    elif p99 > max_inference_p99_ms:
        reasons.append(f"MX150 p99 {p99:g} ms > {max_inference_p99_ms:g} ms cap")

    parity = entry["parity"]
    if parity["status"] == "PENDING":
        reasons.append("parity PENDING")
        pending = True
    elif parity["status"] == "FAIL":
        # Only GATED checks can fail; priced checks carry pass=None and stay
        # visible in the artefact without ever making an arm ineligible.
        failed = ", ".join(
            f"{name}={_fmt_check_value(check)}>{check['tol']:g}"
            for name, check in parity["checks"].items()
            if check.get("gated", True) and check["pass"] is False
        )
        reasons.append(f"parity FAIL ({failed})")
    # NOT_APPLICABLE (window attention) is not a failure: nothing is contracted.

    return {"eligible": not reasons, "reasons": reasons, "pending": pending}


def _bpb_comparison(entry: dict, best_entry: dict) -> dict:
    """SE-aware bpb comparison of one arm against the best-bpb arm.

    A difference within the combined SE ``sqrt(se_a^2 + se_b^2)`` is noise,
    not a bpb win. Without SEs it degrades to the exact-tie check. A
    non-finite SE is unavailable (same fallback), and a non-finite bpb is not
    comparable at all - never a NaN ``combined`` that breaks :func:`decide`.

    Single reference (locked): ``best_entry`` is always ``best_arm``, never
    the previous arm in a chain. Comparing A with B and B with C would let
    noise chain (A~B, B~C) while A and C are far apart.
    """
    se = _finite_or_none(entry["bpb_se"]["value"])
    best_se = _finite_or_none(best_entry["bpb_se"]["value"])
    bpb = _finite_or_none(entry["bpb"]["value"])
    best = _finite_or_none(best_entry["bpb"]["value"])
    if bpb is None or best is None:
        return {
            "bpb": bpb,
            "bpb_se": se,
            "best_bpb": best,
            "best_bpb_se": best_se,
            "bpb_diff": None,
            "combined_se": None,
            "within_combined_se": False,
            "rule": "non-finite bpb: not comparable",
        }
    diff = abs(bpb - best)
    combined = None if (se is None or best_se is None) else math.hypot(se, best_se)
    if combined is None:
        within = math.isclose(bpb, best, rel_tol=1e-9, abs_tol=0.0)
        rule = "exact bpb tie (SE unavailable)"
    else:
        within = diff <= combined or math.isclose(bpb, best, rel_tol=1e-9, abs_tol=0.0)
        rule = "|bpb_a - bpb_b| <= sqrt(se_a^2 + se_b^2)"
    return {
        "bpb": bpb,
        "bpb_se": se,
        "best_bpb": best,
        "best_bpb_se": best_se,
        "bpb_diff": diff,
        "combined_se": combined,
        "within_combined_se": bool(within),
        "rule": rule,
    }


def decide(
    arms: dict[str, dict],
    *,
    min_inference_tok_s: float = MIN_INFERENCE_TOK_S,
    max_inference_p99_ms: float = MAX_INFERENCE_P99_MS,
) -> dict:
    """Apply the locked decision rule to normalized arm entries.

    best bpb subject to MX150 >= min tok/s (p99 <= max) and parity pass.
    A bpb difference within the combined SE (sqrt(se_a^2 + se_b^2)) is not a
    bpb win: those arms fall through to the speed tie-break, and an equal-speed
    tie is reported as such. Pure function: the gate exercises it.

    Locked contract: the speed tie-break metric is :data:`SPEED_TIE_BREAK_METRIC`
    = ``train_tok_s`` (never ``inference_tok_s``; the MX150 floor already gates
    serving speed), and every arm is compared with ``best_arm`` only (a single
    reference - no transitive chaining).
    """
    order = [arm for arm in BAKEOFF_ARMS if arm in arms]
    order += sorted(arm for arm in arms if arm not in order)
    rows = {
        arm: arm_eligibility(
            arms[arm],
            min_inference_tok_s=min_inference_tok_s,
            max_inference_p99_ms=max_inference_p99_ms,
        )
        for arm in order
    }
    # Defensive guarantee: a non-finite bpb can never win. arm_eligibility
    # already rejects it; this keeps the decision below on finite numbers even
    # if an externally built entry slipped through, so ``tied`` is never empty
    # once ``eligible`` is non-empty.
    for arm in order:
        if rows[arm]["eligible"] and _finite_or_none(arms[arm]["bpb"]["value"]) is None:
            rows[arm]["eligible"] = False
            rows[arm]["reasons"].append("bpb non-finite (defensive check)")
    eligible = [arm for arm in order if rows[arm]["eligible"]]

    def speed(arm: str) -> float:
        # Locked: train_tok_s, never inference_tok_s (SPEED_TIE_BREAK_METRIC).
        value = _finite_or_none(arms[arm][SPEED_TIE_BREAK_METRIC]["value"])
        return float("-inf") if value is None else value

    tied: list[str] = []
    speed_tie: list[str] = []
    comparisons: dict[str, dict] = {}
    best_arm = None
    best_bpb = None
    tie_broken = False
    if eligible:
        best_arm = min(
            eligible, key=lambda arm: (arms[arm]["bpb"]["value"], order.index(arm))
        )
        best_bpb = arms[best_arm]["bpb"]["value"]
        comparisons = {
            arm: _bpb_comparison(arms[arm], arms[best_arm]) for arm in eligible
        }
        tied = [arm for arm in eligible if comparisons[arm]["within_combined_se"]]
        if best_arm not in tied:
            # best_arm is eligible and finite, so it always ties with itself;
            # never let an empty tie set reach max().
            tied = [best_arm]
        fastest = max(speed(arm) for arm in tied)
        speed_tie = [arm for arm in tied if speed(arm) == fastest] if len(tied) > 1 else []
        winner = max(tied, key=lambda arm: (speed(arm), -order.index(arm)))
        tie_broken = len(tied) > 1
        status = "DECIDED"
        reason = (
            f"best bpb among eligible arms: {best_arm} (bpb {best_bpb:.4f}); "
            f"winner {winner} (bpb {arms[winner]['bpb']['value']:.4f})"
        )
        if tie_broken:
            if len(speed_tie) > 1:
                reason += (
                    f"; {len(tied)}-way bpb tie within combined SE and equal "
                    f"train tok/s ({speed(winner):g}) - winner by arm order"
                )
            else:
                reason += (
                    f"; {len(tied)}-way bpb tie within combined SE broken by "
                    f"train tok/s"
                )
    else:
        winner = None
        status = "PENDING" if any(rows[arm]["pending"] for arm in order) else "NO_ELIGIBLE_ARM"
        reason = "no arm satisfies the decision constraints"

    rejected: dict[str, dict] = {}
    for arm in order:
        if arm == winner:
            continue
        if rows[arm]["eligible"]:
            if winner is not None and arm in tied:
                if speed(arm) == speed(winner):
                    why = (
                        f"tied on bpb and train tok/s ({speed(arm):g} tok/s); "
                        f"arm order picks {winner}"
                    )
                else:
                    why = (
                        f"tied on bpb, slower ({speed(arm):g} vs {speed(winner):g} tok/s)"
                    )
            else:
                why = (
                    f"higher bpb ({arms[arm]['bpb']['value']:.4f} vs "
                    f"{arms[winner]['bpb']['value']:.4f})"
                )
        else:
            why = "ineligible: " + "; ".join(rows[arm]["reasons"])
        rejected[arm] = {
            "bpb": arms[arm]["bpb"]["value"],
            "train_tok_s": arms[arm]["train_tok_s"]["value"],
            "eligible": rows[arm]["eligible"],
            "reasons": rows[arm]["reasons"],
            "why_not_winner": why,
        }

    return {
        "rule": DECISION_RULE,
        "constraints": {
            "min_inference_tok_s": min_inference_tok_s,
            "max_inference_p99_ms": max_inference_p99_ms,
        },
        "status": status,
        "reason": reason,
        "winner": winner,
        "winner_label": ARM_LABELS.get(winner) if winner else None,
        "tie_broken_by_speed": tie_broken,
        "tied_on_bpb": tied,
        "bpb_tie_break": {
            "rule": (
                "a bpb difference within the combined SE "
                "(sqrt(se_a^2 + se_b^2)) is not a bpb win; it falls through to "
                "the speed tie-break"
            ),
            "best_arm": best_arm,
            "best_bpb": best_bpb,
            "comparisons": comparisons,
            "tied_within_combined_se": tied,
            "speed_tie": speed_tie if len(speed_tie) > 1 else [],
        },
        "eligible": eligible,
        "rejected": rejected,
    }


#: Shape fields compared between the screening and seed-2 rerun entries.
RERUN_SHAPE_FIELDS = (
    "arm",
    "d_model",
    "n_layers",
    "n_heads",
    "head_dim",
    "d_ff",
    "window",
    "chunk",
    "seq_len",
    "batch_size",
    "vocab",
    "precision",
)


def _shape_differences(screening: dict, rerun: dict) -> list[str]:
    """Field-by-field differences between two recorded arm shapes.

    The locked fields are compared first (they are always part of the
    contract); any extra recorded key is compared too rather than ignored.
    """
    keys = [key for key in RERUN_SHAPE_FIELDS if key in screening or key in rerun]
    keys += sorted((set(screening) | set(rerun)) - set(keys))
    return [
        f"{key}: screening {screening.get(key)!r} != rerun {rerun.get(key)!r}"
        for key in keys
        if screening.get(key) != rerun.get(key)
    ]


def confirm_rerun(
    screening: dict,
    rerun: dict,
    *,
    expected_seed: int | None = None,
    fallback_tol: float = SEED2_BPB_TOL,
    allow_fallback_tol: bool = False,
) -> dict:
    """Compare the winner's seed-2 rerun with its screening number.

    CONFIRMED only when:

    * the rerun is the expected seed-2 rerun (``expected_seed``; a rerun that
      reuses the screening seed is not an independent rerun),
    * the rerun shape matches the screening shape (d_model, n_layers, per-arm
      n_heads/head_dim, seq_len, precision, ...),
    * the rerun still satisfies every decision constraint, and
    * its bpb is within 2 x combined SE of the screening bpb.

    A missing SE is PENDING - the 0.02 nats/byte §7.1 default is used only with
    the explicit ``allow_fallback_tol`` opt-in (recorded in the result and the
    artefact), never silently. A non-finite bpb on either side is
    NOT_CONFIRMED with its reason - never CONFIRMED, never a crash.
    """
    first_metric, second_metric = screening["bpb"], rerun["bpb"]
    first, second = first_metric["value"], second_metric["value"]
    screening_marker = _nonfinite_marker(first_metric)
    rerun_marker = _nonfinite_marker(second_metric)
    delta = abs(second - first) if (first is not None and second is not None) else None
    se_first = _finite_or_none(screening["bpb_se"]["value"])
    se_second = _finite_or_none(rerun["bpb_se"]["value"])

    hard: list[str] = []  # NOT_CONFIRMED
    pending: list[str] = []  # cannot decide yet

    # -- seed: the rerun must be the expected seed-N rerun, not a replay -----
    seed_check = {
        "expected_seed": expected_seed,
        "screening_seed": screening.get("seed"),
        "rerun_seed": rerun.get("seed"),
        "ok": None,
        "reason": None,
    }
    if expected_seed is None:
        seed_check["reason"] = "expected seed not supplied: seed identity not checked"
    else:
        rerun_seed = rerun.get("seed")
        screening_seed = screening.get("seed")
        if rerun_seed is None:
            seed_check["reason"] = (
                "rerun seed is not recorded; cannot verify the seed-2 rerun"
            )
            pending.append(seed_check["reason"])
        elif int(rerun_seed) != int(expected_seed):
            seed_check["reason"] = (
                f"rerun seed {int(rerun_seed)} != expected winner seed "
                f"{int(expected_seed)}"
            )
            hard.append(seed_check["reason"])
        elif screening_seed is not None and int(screening_seed) == int(rerun_seed):
            seed_check["reason"] = (
                f"screening and rerun both used seed {int(rerun_seed)}: "
                "not an independent rerun"
            )
            hard.append(seed_check["reason"])
        else:
            seed_check["ok"] = True

    # -- shape: the rerun must be the same arm at the same shape ------------
    shape_check = {
        "screening_shape": screening.get("shape"),
        "rerun_shape": rerun.get("shape"),
        "differences": [],
        "ok": None,
        "reason": None,
    }
    if screening.get("shape") is None or rerun.get("shape") is None:
        shape_check["reason"] = (
            "arm shape is not recorded on both entries; cannot verify "
            "screening/rerun compatibility"
        )
        pending.append(shape_check["reason"])
    else:
        differences = _shape_differences(screening["shape"], rerun["shape"])
        shape_check["differences"] = differences
        if differences:
            shape_check["reason"] = "rerun shape differs: " + "; ".join(differences)
            hard.append(shape_check["reason"])
        else:
            shape_check["ok"] = True

    # -- tolerance: SE-aware, or the explicit 0.02 opt-in -------------------
    if se_first is not None and se_second is not None:
        tol = 2.0 * math.hypot(se_first, se_second)
        tol_source = "2 x combined SE"
    elif allow_fallback_tol:
        tol = float(fallback_tol)
        tol_source = (
            f"explicit opt-in fallback {fallback_tol:g} nats/byte "
            "(§7.1 NO-REGRESSION default; --allow-seed2-fallback-tol)"
        )
    else:
        tol = None
        tol_source = (
            "unavailable: bpb_se missing (pass --allow-seed2-fallback-tol "
            "to use the 0.02 nats/byte default)"
        )
        pending.append(
            "bpb_se is missing on the screening and/or rerun entry; "
            "pass --allow-seed2-fallback-tol to use the 0.02 default"
        )

    # -- decision constraints + bpb move ------------------------------------
    constraints = arm_eligibility(rerun)
    if constraints["pending"]:
        pending.append("rerun constraints pending: " + "; ".join(constraints["reasons"]))
    elif not constraints["eligible"]:
        hard.append(
            "rerun fails the decision constraints: " + "; ".join(constraints["reasons"])
        )
    if screening_marker is not None:
        hard.append(f"screening bpb non-finite ({screening_marker})")
    if rerun_marker is not None:
        hard.append(f"rerun bpb non-finite ({rerun_marker})")
    if delta is None and screening_marker is None and rerun_marker is None:
        pending.append("bpb is not measured on both entries")
    if tol is not None and delta is not None and delta > tol:
        hard.append(f"bpb moved {delta:.4f} > tolerance {tol:.4f}")

    if hard:
        status = "NOT_CONFIRMED"
    elif pending:
        status = "PENDING"
    elif constraints["eligible"] and tol is not None and delta is not None and delta <= tol:
        status = "CONFIRMED"
    else:  # pragma: no cover - every branch above is covered by a list entry
        status = "NOT_CONFIRMED"
    return {
        "status": status,
        "confirmed": status == "CONFIRMED",
        "screening_bpb": first,
        "rerun_bpb": second,
        "bpb_delta": delta,
        "tolerance": tol,
        "tolerance_source": tol_source,
        "fallback_tolerance_allowed": bool(allow_fallback_tol),
        "seed_check": seed_check,
        "shape_check": shape_check,
        "constraints": constraints,
        "reasons": hard,
        "pending_reasons": pending,
    }


# ---------------------------------------------------------------------------
# one real arm run
# ---------------------------------------------------------------------------
def run_arm(cfg: PretrainConfig, data, sync_hook=None) -> tuple[dict, str | None]:
    """Run train_arm once; an arm failure is returned, not raised."""
    try:
        raw = pretrain.train_arm(cfg, data, sync_hook=sync_hook)
        return dict(raw or {}), None
    except Exception as exc:  # noqa: BLE001 - one arm must not lose the others' results
        return {}, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# --measure-inference: the MX150 floor without training on the MX150
# ---------------------------------------------------------------------------
def _torch_or_raise(what: str):
    if pretrain.torch is None:
        raise RuntimeError(
            f"{what} needs torch; install it or point TMT_TORCH_SITE at the "
            "offline CPU build"
        )
    return pretrain.torch


def measured_device() -> tuple[str, str, str]:
    """(device label, device name, torch device type) for a measurement.

    The label is evidence-based, not the requested string: only a CUDA device
    whose name contains "MX150" is labelled ``mx150`` (so a T4 run can never
    masquerade as the MX150 floor). The requested label is recorded apart.
    """
    torch = _torch_or_raise("--measure-inference")
    if torch.cuda.is_available():
        name = str(torch.cuda.get_device_name(0))
        lowered = name.lower()
        if "mx150" in lowered:
            label = MX150_DEVICE_LABEL
        elif "t4" in lowered:
            label = "t4"
        else:
            label = "cuda"
        return label, name, "cuda"
    return "cpu", platform.processor() or platform.machine() or "cpu", "cpu"


def _p99_nearest_rank(values) -> float:
    """Nearest-rank p99 of the per-token latencies (ms).

    Nearest rank: ``ordered[ceil(0.99 * n) - 1]``. With the default protocol
    (32 generated tokens x 3 repeats = 96 decode samples) ``ceil(0.99*96)=96``,
    so the p99 IS the maximum sample - there is no interpolation and no
    sample beyond the 96th. Prefill is not a sample here: it is timed
    separately and excluded from steady-state decode latency.
    """
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("no latency samples")
    rank = max(1, math.ceil(0.99 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def measure_arm_inference(arm: str, base: PretrainConfig, settings: BakeoffSettings) -> dict:
    """One arm's greedy decode: tok/s, per-token p99, peak VRAM.

    ``settings.decode_mode`` selects the loop:

    * ``naive_no_cache`` - one full ``ArmModel.forward`` over the growing ids
      per token (the original measurement; no prefill phase);
    * ``stateful_cache`` - prefill the prompt once per repeat
      (:func:`tmt3.core.decode.prefill`), then one-token steps carrying the
      per-layer cache (:func:`tmt3.core.decode.step`). Prefill is timed
      separately (``prefill_s`` / ``prefill_ms_mean``) and excluded from
      ``inference_tok_s`` and ``inference_p99_ms``, which cover generated
      decode steps only. ``prefill_sane`` records the sanity check
      (finite and > 0) instead of trusting the number.

    The arm is built at its locked shape (hybrid 10 heads, window/tmt0 8 at
    the default), so a floor can never be measured at another arm's shape.
    """
    torch = _torch_or_raise("--measure-inference")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decode_mode = settings.decode_mode
    record = {
        "status": "FAILED",
        "arm": arm,
        "label": ARM_LABELS.get(arm, arm),
        "error": None,
        "device": device.type,
        "decode_mode": decode_mode,
        "prompt_len": int(settings.inference_prompt_len),
        "prompt_seed": int(settings.inference_prompt_seed),
        "gen_tokens": int(settings.inference_gen_tokens),
        "repeats": int(settings.inference_repeats),
        "expected_decode_samples": (
            int(settings.inference_gen_tokens) * int(settings.inference_repeats)
        ),
        "generated_tokens": 0,
        "wall_s": None,
        "total_wall_s": None,
        "decode_s": None,
        "prefill_s": None,
        "prefill_ms_mean": None,
        "prefill_tok_s": None,
        "prefill_sane": None,
        "prefill_sanity_reason": None,
        "inference_tok_s": None,
        "inference_p99_ms": None,
        "vram_mb": None,
        "vram_mb_reason": None,
        "delta_kernel": None,
        "params": None,
        "build_s": None,
    }
    if device.type == "cuda":
        # Peak includes the weights: reset before the model is built.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        cfg = config_for_arm(settings, base, arm)
        # Fixed seed: the same weights are timed on every repeat/run.
        torch.manual_seed(int(settings.inference_prompt_seed))
        model = pretrain.ArmModel(cfg).to(device)
        model.eval()
        # Requested vs used delta kernel (hybrid only): a fallback is never
        # silent, and the injection policy can see it per arm.
        record["delta_kernel"] = pretrain._delta_kernel_report(model)
        generator = torch.Generator(device="cpu").manual_seed(
            int(settings.inference_prompt_seed)
        )
        vocab = int(model.frontend.vocab_size())
        prompt = torch.randint(
            0,
            vocab,
            (1, int(settings.inference_prompt_len)),
            generator=generator,
        ).to(device)
        latencies: list[float] = []
        generated = 0
        prefill_s = 0.0
        prefill_count = 0
        gen_started = time.perf_counter()
        with torch.no_grad():
            for _ in range(int(settings.inference_repeats)):
                if decode_mode == "stateful_cache":
                    # Prefill the prompt once per repeat; time it separately so
                    # inference_tok_s counts decode steps only.
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    prefill_started = time.perf_counter()
                    logits, state = decode.prefill(model, prompt)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    prefill_s += time.perf_counter() - prefill_started
                    prefill_count += 1
                    next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                    for _ in range(int(settings.inference_gen_tokens)):
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        token_started = time.perf_counter()
                        logits, state = decode.step(model, next_id, state)
                        next_id = torch.argmax(
                            logits[:, -1, :], dim=-1, keepdim=True
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        latencies.append(
                            (time.perf_counter() - token_started) * 1000.0
                        )
                        generated += 1
                else:  # naive_no_cache: the original growing-sequence loop
                    ids = prompt
                    for _ in range(int(settings.inference_gen_tokens)):
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        token_started = time.perf_counter()
                        logits = model(ids)
                        next_id = torch.argmax(
                            logits[:, -1, :], dim=-1, keepdim=True
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        latencies.append(
                            (time.perf_counter() - token_started) * 1000.0
                        )
                        ids = torch.cat([ids, next_id], dim=1)
                        generated += 1
        total_wall_s = time.perf_counter() - gen_started
        # The wall that inference_tok_s divides: decode steps only. In stateful
        # mode prefill is excluded (and reported separately); the naive loop
        # has no separate prefill, so its full loop wall is the decode wall.
        decode_s = (
            sum(latencies) / 1000.0
            if decode_mode == "stateful_cache"
            else total_wall_s
        )
        vram_mb, vram_reason = None, None
        if device.type == "cuda":
            vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        else:
            vram_reason = (
                "VRAM is only measurable on a CUDA device; this measurement ran on cpu"
            )
        # Prefill sanity: it is logged separately from the decode tok/s and p99,
        # so a zero/non-finite prefill must be visible, never divided around.
        prefill_sane = None
        prefill_sanity_reason = None
        if prefill_count:
            prefill_sane = bool(math.isfinite(prefill_s) and prefill_s > 0)
            if not prefill_sane:
                prefill_sanity_reason = (
                    f"prefill_s must be finite and > 0, got {prefill_s!r} "
                    f"over {prefill_count} repeat(s)"
                )
        record.update(
            {
                "status": "MEASURED",
                "generated_tokens": generated,
                "wall_s": decode_s,
                "total_wall_s": total_wall_s,
                "decode_s": decode_s,
                "prefill_s": prefill_s if prefill_count else None,
                "prefill_ms_mean": (
                    1000.0 * prefill_s / prefill_count if prefill_count else None
                ),
                "prefill_tok_s": (
                    prefill_count
                    * int(settings.inference_prompt_len)
                    / prefill_s
                    if prefill_s > 0
                    else None
                ),
                "prefill_sane": prefill_sane,
                "prefill_sanity_reason": prefill_sanity_reason,
                "inference_tok_s": (generated / decode_s) if decode_s > 0 else None,
                "inference_p99_ms": _p99_nearest_rank(latencies),
                "vram_mb": vram_mb,
                "vram_mb_reason": vram_reason,
                "params": int(sum(param.numel() for param in model.parameters())),
                "build_s": gen_started - started,
            }
        )
    except Exception as exc:  # noqa: BLE001 - one arm must not lose the others' numbers
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["build_s"] = time.perf_counter() - started
    return record


def measure_inference(settings: BakeoffSettings | None = None) -> dict:
    """Measure the MX150 inference floor: no training, no token budget.

    Builds ``ArmModel`` from :func:`base_config` for every selected arm on cuda
    when available else cpu, runs a fixed greedy decode loop in
    ``settings.decode_mode`` (``naive_no_cache``: one full forward per token;
    ``stateful_cache``: prompt prefill once per repeat, then cached one-token
    steps), and records tok/s, per-token p99 and peak VRAM. The artefact is
    written to ``settings.out`` (default ``results/bakeoff_mx150.json`` via the
    CLI) and fed back into the normal run with ``--mx150-results``.
    """
    settings = DEFAULT if settings is None else settings
    settings.validate()
    torch = _torch_or_raise("--measure-inference")
    # ArmModel eval runs without autocast: the measurement is FP32 whatever
    # training precision the settings carry (the CLI rejects fp16-amp here).
    base = base_config(replace(settings, precision="fp32"))
    label, device_name, device_type = measured_device()
    arms = {
        arm: measure_arm_inference(arm, base, settings) for arm in settings.arms
    }
    stateful = settings.decode_mode == "stateful_cache"
    artifact = {
        "tool": "run_bakeoff",
        "mode": "measure_inference",
        "date": _timestamp(),
        "host": platform.node(),
        "device": label,
        "device_name": device_name,
        "device_type": device_type,
        "requested_device": settings.device,
        "config": {
            "arms": list(settings.arms),
            "labels": {arm: ARM_LABELS.get(arm, arm) for arm in settings.arms},
            "d_model": int(settings.d_model),
            "n_layers": int(settings.n_layers),
            "d_ff": int(settings.d_ff),
            "window": int(settings.window),
            "chunk": int(settings.chunk),
            "vocab": settings.vocab,
            # Locked per arm: hybrid 10 heads / head_dim 64 at d_model 640,
            # window and tmt0 8 heads / head_dim 80. A dict is authoritative;
            # legacy artefacts recorded a single int for every arm.
            "n_heads": {arm: arm_n_heads(settings, arm) for arm in settings.arms},
            "head_dim": {arm: arm_head_dim(settings, arm) for arm in settings.arms},
            "arm_shapes": arm_shapes(settings),
            "seq_len": int(settings.seq_len),
            "decode_mode": settings.decode_mode,
            "decode_modes_available": list(DECODE_MODES),
            "prompt_len": int(settings.inference_prompt_len),
            "gen_tokens": int(settings.inference_gen_tokens),
            "repeats": int(settings.inference_repeats),
            "prompt_seed": int(settings.inference_prompt_seed),
            "precision": "fp32",
            "allow_fallback": bool(settings.allow_fallback),
            "delta_kernel": settings.delta_kernel,
            "torch": getattr(torch, "__version__", None),
        },
        "provenance": {
            "git_sha": git_sha(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "note": (
            f"greedy decode, decode_mode={settings.decode_mode!r}: "
            "inference_tok_s = generated decode tokens / decode wall; "
            + (
                "prefill is measured once per repeat and excluded from that "
                "wall and from inference_p99_ms (prefill_s total, "
                "prefill_ms_mean per repeat, prefill_tok_s = prompt tokens / "
                "prefill_s; prefill_sane checks finite and > 0); "
                if stateful
                else "this mode has no separate prefill phase (prefill_s=None); "
            )
            + "inference_p99_ms = nearest-rank p99 over decode steps only "
            "(32 generated tokens x 3 repeats = 96 samples: ceil(0.99*96)=96, "
            "so the p99 is the maximum sample); "
            "vram_mb = torch.cuda.max_memory_allocated (None with a reason on cpu)"
        ),
        "arms": arms,
    }
    if settings.write:
        write_artifact(artifact, settings.out)
    return artifact


# ---------------------------------------------------------------------------
# --mx150-results: inject the measured floor before decide()
# ---------------------------------------------------------------------------
def _mx150_heads(config: dict, arm: str):
    """Per-arm head count from the artefact config (int = legacy all arms)."""
    heads = config.get("n_heads")
    if isinstance(heads, dict):
        return heads.get(arm)
    return heads


def _mx150_head_dim(config: dict, arm: str):
    """Per-arm head width from the artefact config (int = legacy all arms)."""
    head_dim = config.get("head_dim")
    if isinstance(head_dim, dict):
        return head_dim.get(arm)
    return head_dim


def _mx150_arm_fallback(record: dict, config: dict, arm: str) -> tuple[bool, str | None]:
    """(did this arm's numbers come from a delta fallback?, where that is recorded).

    The rima exception is a recorded fact, not an assumption: an arm-level
    ``allow_fallback``/``delta_kernel`` report wins, else the artefact config's
    ``allow_fallback`` applies to the hybrid (delta) arm.
    """
    reasons: list[str] = []
    flagged = record.get("allow_fallback")
    if flagged is None and arm == "hybrid":
        flagged = config.get("allow_fallback")
    if flagged:
        reasons.append(f"allow_fallback={bool(flagged)}")
    kernel = record.get("delta_kernel")
    if isinstance(kernel, dict):
        requested, used = kernel.get("requested"), kernel.get("used")
        if requested not in (None, "reference") and used is not None and used != requested:
            reasons.append(f"delta kernel requested {requested!r} but used {used!r}")
    return bool(reasons), "; ".join(reasons) or None


def load_mx150_results(
    path,
    settings: BakeoffSettings | None = None,
    *,
    allow_fallback_hybrid: bool = False,
) -> dict:
    """Load and validate a ``--measure-inference`` artefact for injection.

    Locked contract: only a device ``"mx150"``, ``mode == "measure_inference"``
    artefact with ``decode_mode == "stateful_cache"`` and FP32 precision may
    satisfy the MX150 floor (a T4/cpu measurement or a naive no-cache loop must
    never do so). Each arm record must be ``MEASURED`` with finite positive
    inference_tok_s / inference_p99_ms / vram_mb; an arm that is absent, failed,
    pending or unusable is returned with a reason - it stays PENDING, never
    passes.

    With ``settings``, the artefact's config must match this bake-off's shape
    and protocol: d_model, n_layers, seq_len, prompt/gen/repeats (+ prompt
    seed), and the per-arm head count (hybrid 10 / head_dim 64, window and
    tmt0 8 / head_dim 80). A file-level mismatch raises with both values; a
    per-arm head mismatch only makes that arm unusable. A missing field is a
    stale pre-W-C15 artefact and is rejected, never guessed.

    The rima exception is explicit: rima has no FLA Triton kernel, so the
    hybrid floor was measured on the reference delta fallback
    (``allow_fallback: true``). Such a hybrid arm is accepted only when
    ``allow_fallback_hybrid`` is set; otherwise it is unusable with a reason
    naming ``--mx150-allow-fallback-hybrid``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MX150 results file does not exist: {path}")
    payload_bytes = path.read_bytes()
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"MX150 results file {path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"MX150 results file {path} must contain a JSON object")
    device = payload.get("device")
    if str(device).lower() != MX150_DEVICE_LABEL:
        raise ValueError(
            f"MX150 results file {path} records device {device!r}; only a "
            f"device {MX150_DEVICE_LABEL!r} measurement may satisfy the MX150 "
            "floor (a t4/cpu measurement must never do so)"
        )
    mode = payload.get("mode")
    if mode != MX150_REQUIRED_MODE:
        raise ValueError(
            f"MX150 results file {path} records mode {mode!r}; only a "
            f"{MX150_REQUIRED_MODE!r} artefact (--measure-inference) may satisfy "
            "the MX150 floor"
        )
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError(
            f"MX150 results file {path} has no 'config' object; it is a stale "
            "pre-W-C15/W-C17 artefact (shape, decode mode and precision are "
            "unrecorded)"
        )
    decode_mode = config.get("decode_mode")
    if decode_mode != MX150_REQUIRED_DECODE_MODE:
        raise ValueError(
            f"MX150 results file {path} records decode_mode {decode_mode!r}; "
            f"only {MX150_REQUIRED_DECODE_MODE!r} is accepted (prefill is "
            "excluded from steady-state decode tok/s and p99, so a naive "
            "no-cache loop is not comparable)"
        )
    precision = config.get("precision")
    canonical_precision = (
        DTYPE_ALIASES.get(str(precision).lower()) if precision is not None else None
    )
    if canonical_precision != "float32":
        raise ValueError(
            f"MX150 results file {path} records precision {precision!r}; the "
            "MX150 floor is FP32 (ArmModel eval, no autocast) - only "
            f"{MX150_REQUIRED_PRECISION!r} is accepted"
        )
    if settings is not None:
        expected_protocol = {
            "d_model": settings.d_model,
            "n_layers": settings.n_layers,
            "seq_len": settings.seq_len,
            "prompt_len": settings.inference_prompt_len,
            "gen_tokens": settings.inference_gen_tokens,
            "repeats": settings.inference_repeats,
            "prompt_seed": settings.inference_prompt_seed,
        }
        problems: list[str] = []
        for field in MX150_PROTOCOL_FIELDS:
            value = config.get(field)
            expected = expected_protocol[field]
            if value is None:
                problems.append(
                    f"config.{field} is missing (stale pre-W-C15/W-C17 artefact?)"
                )
            elif int(value) != int(expected):
                problems.append(f"config.{field}={value} != bake-off {field}={expected}")
        if problems:
            raise ValueError(
                f"MX150 results file {path} does not match this bake-off's shape/"
                "protocol: " + "; ".join(problems)
            )
    file_arms = payload.get("arms")
    if not isinstance(file_arms, dict) or not file_arms:
        raise ValueError(f"MX150 results file {path} has no 'arms' object")
    unknown = sorted(str(arm) for arm in file_arms if str(arm) not in BAKEOFF_ARMS)
    if unknown:
        raise ValueError(
            f"MX150 results file {path} has unknown arm(s) {unknown}; "
            f"known arms: {BAKEOFF_ARMS}"
        )
    usable: dict[str, dict] = {}
    unusable: dict[str, str] = {}
    fallback_hybrid_accepted = False
    for arm, record in file_arms.items():
        arm = str(arm)
        if not isinstance(record, dict):
            unusable[arm] = "the arm record is not a JSON object"
            continue
        status = record.get("status")
        if status != "MEASURED" or record.get("error"):
            detail = f"the file records status {status!r}"
            if record.get("error"):
                detail += f" ({record['error']})"
            unusable[arm] = detail + " - only a MEASURED arm may satisfy the floor"
            continue
        record_mode = record.get("decode_mode")
        if record_mode is not None and record_mode != MX150_REQUIRED_DECODE_MODE:
            unusable[arm] = (
                f"decode_mode {record_mode!r} != {MX150_REQUIRED_DECODE_MODE!r} "
                "(steady-state decode only)"
            )
            continue
        # -- per-arm shape: the locked head count ---------------------------
        if settings is not None:
            expected_heads = arm_n_heads(settings, arm)
            file_heads = _mx150_heads(config, arm)
            if file_heads is None:
                unusable[arm] = (
                    "config.n_heads does not record this arm's head count "
                    "(stale pre-W-C15 artefact)"
                )
                continue
            if int(file_heads) != expected_heads:
                unusable[arm] = (
                    f"config.n_heads={file_heads} != locked {arm} shape "
                    f"{expected_heads} heads "
                    f"(head_dim {int(settings.d_model) // expected_heads}); "
                    "the arm was measured at a different shape"
                )
                continue
            file_head_dim = _mx150_head_dim(config, arm)
            if (
                file_head_dim is not None
                and int(file_head_dim) != int(settings.d_model) // expected_heads
            ):
                unusable[arm] = (
                    f"config.head_dim={file_head_dim} inconsistent with "
                    f"d_model={settings.d_model} / n_heads={expected_heads}"
                )
                continue
        # -- fallback policy: rima's reference fallback is explicit ---------
        arm_fallback, fallback_source = _mx150_arm_fallback(record, config, arm)
        if arm == "hybrid" and arm_fallback:
            if not allow_fallback_hybrid:
                unusable[arm] = (
                    "the hybrid arm was measured with the reference delta "
                    f"fallback ({fallback_source}); rima has no FLA Triton "
                    "kernel, so pass --mx150-allow-fallback-hybrid to accept "
                    "this explicitly"
                )
                continue
            fallback_hybrid_accepted = True
        values: dict[str, float] = {}
        problems = []
        for field in MX150_FIELDS:
            value = record.get(field)
            if value is None:
                problems.append(f"{field} is missing")
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{field} is not a number ({value!r})")
                continue
            number = float(value)
            if not math.isfinite(number) or number <= 0:
                problems.append(f"{field} must be finite and > 0 (got {value!r})")
                continue
            values[field] = number
        if problems:
            unusable[arm] = "; ".join(problems)
        else:
            usable[arm] = values
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "host": payload.get("host"),
        "device": payload.get("device"),
        "date": payload.get("date"),
        "mode": mode,
        # Which decode loop produced these numbers (must be stateful_cache).
        "decode_mode": decode_mode,
        "precision": canonical_precision,
        "config": config,
        # The measuring commit (None when the artefact does not record it).
        "git_sha": (
            payload.get("provenance", {}).get("git_sha")
            if isinstance(payload.get("provenance"), dict)
            else None
        ),
        # The file's recorded fallback policy, kept apart from the injection
        # policy that accepted (or refused) it.
        "allow_fallback": bool(config.get("allow_fallback", False)),
        "allow_fallback_hybrid": bool(allow_fallback_hybrid),
        "fallback_hybrid_accepted": fallback_hybrid_accepted,
        "arms_in_file": sorted(str(arm) for arm in file_arms),
        "arms_usable": sorted(usable),
        "arms_unusable": unusable,
        "values": usable,
    }


def apply_mx150_results(screening: dict[str, dict], loaded: dict) -> dict:
    """Inject the three MX150 fields into normalized entries before ``decide()``.

    An arm absent from the file (or unusable in it) keeps PENDING MX150 fields
    with a reason naming the file - it can never silently pass. Returns the
    artefact's provenance block (path, sha256, host, device, date, coverage).
    """
    injected: list[str] = []
    pending: list[str] = []
    for arm, entry in screening.items():
        values = loaded["values"].get(arm)
        if values is None:
            pending.append(arm)
            reason = loaded["arms_unusable"].get(arm) or (
                f"arm {arm!r} is absent from {loaded['path']}"
            )
            for field in MX150_FIELDS:
                if entry[field]["status"] == "PENDING":
                    entry[field]["reason"] = (
                        f"MX150 results file unusable for this arm: {reason}"
                    )
            continue
        for field in MX150_FIELDS:
            entry[field] = _metric(values[field])
        injected.append(arm)
    return {
        "path": loaded["path"],
        "sha256": loaded["sha256"],
        "host": loaded["host"],
        "device": loaded["device"],
        "date": loaded["date"],
        "mode": loaded["mode"],
        "decode_mode": loaded.get("decode_mode"),
        "precision": loaded.get("precision"),
        "git_sha": loaded.get("git_sha"),
        # Recorded file policy vs the explicit injection policy that accepted it.
        "allow_fallback": loaded.get("allow_fallback"),
        "allow_fallback_hybrid": loaded.get("allow_fallback_hybrid"),
        "fallback_hybrid_accepted": loaded.get("fallback_hybrid_accepted"),
        "arms_in_file": loaded["arms_in_file"],
        "arms_injected": injected,
        "arms_pending": pending,
        "arms_unusable": loaded["arms_unusable"],
        "seed2_rerun_injected": None,
        "note": (
            "MX150 fields are injected into the screening entries before "
            "decide(); the same arm-level values apply to a seed-2 rerun"
        ),
    }


# ---------------------------------------------------------------------------
# matching (tokens/bytes)
# ---------------------------------------------------------------------------
def matching_report(entries: dict[str, dict]) -> dict:
    """Matched-budget audit: tokens (and bytes when reported) per arm."""
    tokens = {arm: entry["tokens"] for arm, entry in entries.items()}
    bytes_seen = {arm: entry["bytes_seen"]["value"] for arm, entry in entries.items()}
    guard = GUARD_ARM if GUARD_ARM in entries else None
    non_guard = {arm: tok for arm, tok in tokens.items() if arm != guard}
    tokens_matched = len(set(non_guard.values())) <= 1
    reported_bytes = {arm: value for arm, value in bytes_seen.items() if value is not None}
    bytes_matched = (
        len(set(reported_bytes.values())) <= 1 if len(reported_bytes) == len(bytes_seen) else None
    )
    return {
        "tokens": tokens,
        "tokens_matched_except_guard": tokens_matched,
        "bytes": bytes_seen,
        "bytes_matched": bytes_matched,
        "arm_c_capped": bool(guard and entries[guard]["tokens_capped"]),
        "note": (
            "all arms run at matched tokens; Arm C may run fewer tokens by the "
            "throughput guard (marked tokens_capped)"
        ),
    }


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def base_config(settings: BakeoffSettings, arm: str | None = None) -> PretrainConfig:
    """The shared PretrainConfig every arm is derived from (matched shape).

    ``arm`` selects the per-arm head count placed in ``extras["n_heads"]``
    (default: the first arm). Because the head count is arm-specific,
    :func:`config_for_arm` re-applies it whenever an arm-specific config is
    derived from this base.
    """
    arm = settings.arms[0] if arm is None else arm
    return PretrainConfig(
        arm=arm,
        d_model=settings.d_model,
        n_layers=settings.n_layers,
        d_ff=settings.d_ff,
        window=settings.window,
        chunk=settings.chunk,
        vocab=settings.vocab,
        batch_size=settings.batch_size,
        seq_len=settings.seq_len,
        seed=settings.screening_seed,
        precision=settings.precision,
        sync=settings.sync,
        out_dir=settings.run_dir,
        extras={
            "device": settings.device,
            "bakeoff": True,
            "n_heads": arm_n_heads(settings, arm),
            "delta_kernel": settings.delta_kernel,
            "allow_fallback": bool(settings.allow_fallback),
        },
    )


def config_for_arm(
    settings: BakeoffSettings, base: PretrainConfig, arm: str, **overrides
) -> PretrainConfig:
    """``base`` for one arm: per-arm n_heads extras plus explicit overrides.

    The head count is arm-specific (hybrid 10, window/tmt0 settings.n_heads),
    so it must never be inherited from whichever arm built the base config.
    """
    extras = dict(base.extras)
    extras["n_heads"] = arm_n_heads(settings, arm)
    return replace(base, arm=arm, extras=extras, **overrides)


def _open_sync_hook(settings: BakeoffSettings):
    """Open the checkpoint sync hook, refusing a silent local no-op.

    ``--sync`` with ``TMT_HUB_REMOTE`` resolving to the local backend would
    open a hook whose remote is ``None``: every checkpoint would stay PENDING
    and nothing would be mirrored. That is refused before any probe/training
    unless ``--allow-local-sync`` says the no-op is intended.
    """
    if not settings.sync:
        return None
    remote_kind = checkpoint_hub.remote_kind()
    if remote_kind == "local" and not settings.allow_local_sync:
        raise RuntimeError(
            "sync requested but TMT_HUB_REMOTE resolves to local; set "
            "TMT_HUB_REMOTE=hf or pass --allow-local-sync"
        )
    from tmt3.train import sync_hook

    return sync_hook.open_sync_hook(settings.run_dir)


def run_bakeoff(settings: BakeoffSettings | None = None) -> dict:
    """Probe -> guard -> screening -> decision -> seed-2 rerun; returns the artefact."""
    settings = DEFAULT if settings is None else settings
    settings.validate()
    base = base_config(settings)
    tokens_per_step = settings.tokens_per_step
    matched_steps = max(1, int(settings.tokens) // tokens_per_step)
    matched_tokens = matched_steps * tokens_per_step
    # Validate the MX150 results file BEFORE any training: a t4/cpu artefact,
    # a naive/old decode mode, a shape mismatch or an unknown arm must fail
    # fast, not after the GPU-hours are spent.
    mx150_loaded = None
    if settings.mx150_results is not None:
        mx150_loaded = load_mx150_results(
            settings.mx150_results,
            settings,
            allow_fallback_hybrid=settings.mx150_allow_fallback_hybrid,
        )

    hook = _open_sync_hook(settings)
    try:
        probes = probe_arms(settings, base, matched_steps, sync_hook=hook)
        guard = plan_budget(
            probes,
            matched_tokens,
            tokens_per_step,
            cap_ratio=settings.cap_ratio,
        )

        screening: dict[str, dict] = {}
        for arm in settings.arms:
            steps = guard["arm_c"]["steps"] if arm == GUARD_ARM else matched_steps
            cfg = config_for_arm(
                settings, base, arm, steps=steps, seed=settings.screening_seed
            )
            raw, error = run_arm(cfg, settings.data, hook)
            screening[arm] = normalize_metrics(
                raw,
                arm,
                tol=settings.parity_tol,
                dtype=settings.dtype,
                error=error,
                steps=steps,
                tokens=steps * tokens_per_step,
                tokens_capped=steps < matched_steps,
                device=settings.device,
                seed=cfg.seed,
                shape=arm_shape(settings, arm),
            )

        # The MX150 floor is measured on the rima host (--measure-inference)
        # and injected here, BEFORE decide(): a T4 run never trains on the
        # MX150, and PENDING fields never silently pass.
        mx150 = None
        if mx150_loaded is not None:
            mx150 = apply_mx150_results(screening, mx150_loaded)

        decision = decide(
            screening,
            min_inference_tok_s=settings.min_inference_tok_s,
            max_inference_p99_ms=settings.max_inference_p99_ms,
        )

        rerun = None
        if decision["winner"] is not None:
            winner = decision["winner"]
            steps = screening[winner]["steps"]
            cfg = config_for_arm(
                settings, base, winner, steps=steps, seed=settings.winner_seed
            )
            raw, error = run_arm(cfg, settings.data, hook)
            entry = normalize_metrics(
                raw,
                winner,
                tol=settings.parity_tol,
                dtype=settings.dtype,
                error=error,
                steps=steps,
                tokens=steps * tokens_per_step,
                tokens_capped=steps < matched_steps,
                device=settings.device,
                seed=cfg.seed,
                shape=arm_shape(settings, winner),
            )
            # The MX150 floor is an arm property measured once (--measure-inference):
            # the same injected values apply to the seed-2 rerun's constraint check,
            # otherwise a confirmed rerun is never more than PENDING.
            if mx150_loaded is not None and winner in mx150_loaded["values"]:
                for field in MX150_FIELDS:
                    entry[field] = _metric(mx150_loaded["values"][winner][field])
                mx150["seed2_rerun_injected"] = winner
            rerun = {
                "seed": settings.winner_seed,
                "arm": winner,
                "metrics": entry,
                # Locked: the rerun must be the expected seed-2 rerun at the
                # same shape; a missing SE is PENDING unless explicitly opted in.
                "confirmation": confirm_rerun(
                    screening[winner],
                    entry,
                    expected_seed=settings.winner_seed,
                    allow_fallback_tol=settings.allow_seed2_fallback_tol,
                ),
            }
    finally:
        if hook is not None:
            hook.drain_at_exit()

    decision_status = "PENDING"
    if decision["status"] == "DECIDED":
        if rerun is None:  # pragma: no cover - a winner always gets rerun
            decision_status = "PROVISIONAL"
        elif rerun["confirmation"]["status"] == "CONFIRMED":
            decision_status = "LOCKED"
        else:  # PENDING or NOT_CONFIRMED: the winner is not locked yet
            decision_status = "PROVISIONAL"

    matching = matching_report(screening)
    artifact = {
        "tool": "run_bakeoff",
        "plan": (
            "TMT-UNIFIED-PLAN.md §8 Phase 2 (substrate + speed bake-off) + "
            "§7.1 ruler 3 + §4.4 parity contracts; D1"
        ),
        "date": _timestamp(),
        "provenance": {
            "git_sha": git_sha(),
            "git_sha_available": git_sha() is not None,
            "host": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": settings.device,
            "mx150_host": MX150_SSH_HOST,
            "mx150_command": mx150_command(),
            "seeds": {
                "screening": settings.screening_seed,
                "winner_rerun": settings.winner_seed,
            },
            "arms": list(settings.arms),
            "labels": {arm: ARM_LABELS.get(arm, arm) for arm in settings.arms},
            "arm_shapes": arm_shapes(settings),
            "precision": settings.precision,
            "decode_mode": settings.decode_mode,
            "allow_fallback": bool(settings.allow_fallback),
            "mx150_allow_fallback_hybrid": bool(
                settings.mx150_allow_fallback_hybrid
            ),
            "allow_seed2_fallback_tol": bool(settings.allow_seed2_fallback_tol),
            "locked_contract": {
                "speed_tie_break_metric": SPEED_TIE_BREAK_METRIC,
                "tie_reference": "best_arm (single reference; no transitive chaining)",
                "decode_metric": (
                    "steady-state decode only; prefill logged separately and "
                    "sanity-checked"
                ),
                "p99_rank": (
                    "nearest-rank; 32 gen x 3 repeats = 96 samples -> the max sample"
                ),
            },
            "sync": {
                "requested": bool(settings.sync),
                "allow_local_sync": bool(settings.allow_local_sync),
                "remote_kind": checkpoint_hub.remote_kind() if settings.sync else None,
                "hook_opened": hook is not None,
            },
        },
        "parity_tolerances": {
            "rule": (
                "per check: train_arm.parity_tol override > "
                "BakeoffSettings.parity_tol override > dtype-aware default"
            ),
            "settings_override": settings.parity_tol,
            "settings_dtype": settings.dtype,
            "dtype_defaults": dict(PARITY_TOL_BY_DTYPE),
        },
        "budget": {
            "requested_tokens": int(settings.tokens),
            "matched_tokens": matched_tokens,
            "matched_steps": matched_steps,
            "tokens_per_step": tokens_per_step,
            "batch_size": settings.batch_size,
            "seq_len": settings.seq_len,
            "probe_steps": probes["_meta"]["probe_steps"],
            "probe_tokens_per_arm": probes["_meta"]["probe_tokens_per_arm"],
        },
        "data": data_block(settings),
        "throughput_guard": guard,
        "screening": {"seed": settings.screening_seed, "arms": screening},
        "matching": matching,
        "mx150_results": mx150,
        "decision": decision,
        "seed2_rerun": rerun,
        "decision_status": decision_status,
    }
    if settings.write:
        write_artifact(artifact, settings.out)
    return artifact


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------
def _fmt_metric(metric: dict, digits: int = 3) -> str:
    if metric["status"] == "NONFINITE":
        return f"NF({metric.get('raw_value', '?')})"
    if metric["status"] != "MEASURED":
        return "PENDING"
    return f"{metric['value']:.{digits}f}"


def _fmt_parity(entry: dict) -> str:
    parity = entry["parity"]
    if parity["status"] == "NOT_APPLICABLE":
        return "n/a"
    if parity["status"] == "PENDING":
        return "PENDING"
    if parity["status"] == "FAIL":
        return "FAIL"
    return "pass"


def _fmt_priced_parity(entry: dict) -> str:
    """Priced §4.4 checks (visible in the table: priced is not hidden)."""
    checks = entry.get("parity", {}).get("checks", {})
    priced = [
        (name, check)
        for name, check in checks.items()
        if check.get("priced") and not check.get("gated", True)
    ]
    if not priced:
        return "-"
    parts = []
    for name, check in priced:
        if check.get("value") is not None:
            parts.append(f"{name}={float(check['value']):.4g}")
        elif check.get("raw_value"):
            parts.append(f"{name}=NF({check['raw_value']})")
        else:
            parts.append(f"{name}=PENDING")
    return " ".join(parts)


def format_table(artifact: dict) -> str:
    """Compact one-line-per-arm table of the screening run."""
    entries = artifact["screening"]["arms"]
    constraints = artifact["decision"]["constraints"]
    header = (
        f"{'arm':<7} {'lbl':<4} {'tokens':>8} {'bpb':>9} {'se':>8} {'train':>10} "
        f"{'inf':>8} {'p99':>8} {'vram':>8}  {'parity':<7} eligible  priced (not gated)"
    )
    lines = [header]
    for arm, entry in entries.items():
        bpb = entry["bpb"]
        if bpb["status"] == "MEASURED":
            bpb_text = f"{bpb['value']:.4f}"
        elif bpb["status"] == "NONFINITE":
            bpb_text = f"NF({bpb.get('raw_value', '?')})"
        else:
            bpb_text = "PENDING"
        reasons = arm_eligibility(
            entry,
            min_inference_tok_s=constraints["min_inference_tok_s"],
            max_inference_p99_ms=constraints["max_inference_p99_ms"],
        )["reasons"]
        eligible = "yes" if not reasons else "no"
        lines.append(
            f"{arm:<7} {entry['label']:<4} {str(entry['tokens']):>8} {bpb_text:>9} "
            f"{_fmt_metric(entry['bpb_se'], 4):>8} {_fmt_metric(entry['train_tok_s'], 0):>10} "
            f"{_fmt_metric(entry['inference_tok_s'], 1):>8} "
            f"{_fmt_metric(entry['inference_p99_ms'], 1):>8} "
            f"{_fmt_metric(entry['vram_mb'], 0):>8}  {_fmt_parity(entry):<7} {eligible:<8} "
            f"{_fmt_priced_parity(entry)}"
        )
    return "\n".join(lines)


def format_inference_table(artifact: dict) -> str:
    """Compact table of the ``--measure-inference`` artefact."""
    header = (
        f"{'arm':<7} {'lbl':<4} {'device':<8} {'tok/s':>10} {'p99 ms':>9} "
        f"{'prefill s':>10} {'vram MB':>10} status"
    )
    lines = [header]
    for arm, record in artifact["arms"].items():
        tok_s = "-" if record["inference_tok_s"] is None else f"{record['inference_tok_s']:.2f}"
        p99 = "-" if record["inference_p99_ms"] is None else f"{record['inference_p99_ms']:.2f}"
        prefill = (
            "-" if record.get("prefill_s") is None else f"{record['prefill_s']:.3f}"
        )
        vram = "n/a" if record["vram_mb"] is None else f"{record['vram_mb']:.0f}"
        lines.append(
            f"{arm:<7} {record['label']:<4} {artifact['device']:<8} {tok_s:>10} "
            f"{p99:>9} {prefill:>10} {vram:>10} {record['status']}"
        )
    if artifact["device"] != MX150_DEVICE_LABEL:
        lines.append(
            f"NOTE: device {artifact['device']!r} - this file cannot satisfy the "
            "MX150 floor; measure on the rima host"
        )
    return "\n".join(lines)


def format_decision(artifact: dict) -> str:
    """Decision block: rule, winner, rejected alternatives, seed-2 confirmation."""
    decision = artifact["decision"]
    guard = artifact["throughput_guard"]
    lines = ["", "=== decision (unified plan §8 Phase 2) ==="]
    lines.append(f"rule: {decision['rule']}")
    mx150 = artifact.get("mx150_results")
    if mx150:
        lines.append(
            f"MX150 fields: injected from {mx150['path']} "
            f"(sha256 {mx150['sha256'][:12]}..., host {mx150['host']}, "
            f"device {mx150['device']}); injected {mx150['arms_injected']}, "
            f"still PENDING {mx150['arms_pending']}"
        )
        if mx150.get("fallback_hybrid_accepted"):
            lines.append(
                "MX150 fallback policy: hybrid reference fallback accepted "
                "explicitly (--mx150-allow-fallback-hybrid)"
            )
        if mx150.get("arms_unusable"):
            lines.append(f"MX150 unusable arms: {mx150['arms_unusable']}")
    if guard["status"] == "MEASURED":
        lines.append(
            f"throughput guard: cap {guard['cap_s']:.1f}s "
            f"({guard['cap_ratio']:g}x slowest other arm); "
            f"Arm C {'CAPPED' if guard['triggered'] else 'within cap'}: "
            f"{guard['arm_c']['tokens']}/{guard['matched_tokens']} tokens"
        )
    else:
        lines.append(f"throughput guard: {guard['status']} ({guard['reason']})")
    lines.append(
        f"SCREENING seed {artifact['screening']['seed']}: {decision['status']} - "
        f"{'winner ' + str(decision['winner']) if decision['winner'] else decision['reason']}"
    )
    for arm, rejected in decision["rejected"].items():
        label = ARM_LABELS.get(arm, arm)
        lines.append(f"  rejected {arm:<7} ({label}): {rejected['why_not_winner']}")
    rerun = artifact["seed2_rerun"]
    if rerun is None:
        lines.append("seed-2 rerun: none (no winner)")
    else:
        confirmation = rerun["confirmation"]
        tolerance = confirmation["tolerance"]
        tol_text = "unavailable" if tolerance is None else f"{tolerance:.4f}"
        lines.append(
            f"seed-2 rerun: {rerun['arm']} (seed {rerun['seed']}) "
            f"{confirmation['status']} "
            f"(bpb {confirmation['screening_bpb']} -> {confirmation['rerun_bpb']}, "
            f"delta {confirmation['bpb_delta']}, tol {tol_text})"
        )
        for reason in confirmation["reasons"]:
            lines.append(f"  {reason}")
        for reason in confirmation.get("pending_reasons", []):
            lines.append(f"  pending: {reason}")
    lines.append(f"DECISION STATUS: {artifact['decision_status']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="gate-sized budget")
    parser.add_argument("--tokens", type=int, default=None, help="matched token budget")
    parser.add_argument("--arms", nargs="+", default=None, choices=BAKEOFF_ARMS)
    parser.add_argument("--seeds", type=int, nargs=2, default=None,
                        metavar=("SCREENING", "WINNER"),
                        help="screening seed and winner rerun seed")
    parser.add_argument("--probe-steps", type=int, default=None)
    parser.add_argument("--cap-ratio", type=float, default=None,
                        help="Arm C wall-clock cap relative to the slowest other arm")
    parser.add_argument("--device", default=None,
                        help="recorded device label (cpu | t4 | mx150)")
    parser.add_argument(
        "--precision",
        choices=pretrain.PRECISIONS,
        default=None,
        help=(
            "training precision of every arm (default fp32); "
            "--measure-inference is fp32 only"
        ),
    )
    parser.add_argument(
        "--allow-fla-fallback",
        action="store_true",
        help=(
            "let the delta kernel fall back to the reference path when fla is "
            "unavailable (strict by default)"
        ),
    )
    parser.add_argument(
        "--data",
        action="extend",
        nargs="+",
        default=None,
        metavar="PATH",
        help="corpus path(s); a directory expands to its sorted file list",
    )
    parser.add_argument(
        "--measure-inference",
        action="store_true",
        help="greedy decode of every selected arm (no training)",
    )
    parser.add_argument(
        "--decode-mode",
        choices=DECODE_MODES,
        default=None,
        help=(
            "decode loop for --measure-inference: naive_no_cache (full forward "
            "per token, the default) or stateful_cache (prefill once, then "
            "cached one-token steps)"
        ),
    )
    parser.add_argument(
        "--gen-tokens",
        type=int,
        default=None,
        help="tokens to generate per repeat in --measure-inference mode",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="repeat count in --measure-inference mode",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=None,
        help="fixed random prompt length in --measure-inference mode",
    )
    parser.add_argument(
        "--mx150-results",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "measure-inference artefact to inject before decide(): device mx150, "
            "stateful_cache, FP32, shape matching this bake-off"
        ),
    )
    parser.add_argument(
        "--mx150-allow-fallback-hybrid",
        action="store_true",
        help=(
            "accept a hybrid MX150 arm measured on the reference delta fallback "
            "(allow_fallback: true; rima has no FLA Triton kernel). Recorded in "
            "the artefact provenance"
        ),
    )
    parser.add_argument(
        "--allow-seed2-fallback-tol",
        action="store_true",
        help=(
            "use the 0.02 nats/byte default for seed-2 confirmation when a bpb SE "
            "is missing (strict by default: a missing SE stays PENDING)"
        ),
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help=(
            "mirror checkpoints to the remote hub (a local TMT_HUB_REMOTE is "
            "refused unless --allow-local-sync)"
        ),
    )
    parser.add_argument(
        "--allow-local-sync",
        action="store_true",
        help="allow --sync when TMT_HUB_REMOTE resolves to local (a no-op mirror)",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="also print the full JSON")
    parser.add_argument("--no-write", action="store_true", help="do not write the artefact")
    args = parser.parse_args(argv)

    settings = QUICK if args.quick else DEFAULT
    overrides: dict = {}

    if args.measure_inference:
        # No training, no token budget: measure the inference floor only.
        if args.data:
            parser.error("--data is not used with --measure-inference (no training)")
        if args.mx150_results is not None:
            parser.error("--mx150-results is not used with --measure-inference")
        if args.mx150_allow_fallback_hybrid:
            parser.error(
                "--mx150-allow-fallback-hybrid only applies to --mx150-results "
                "injection"
            )
        if args.allow_seed2_fallback_tol:
            parser.error(
                "--allow-seed2-fallback-tol only applies to the seed-2 rerun "
                "(not --measure-inference)"
            )
        if args.arms:
            overrides["arms"] = tuple(args.arms)
        if args.device:
            overrides["device"] = args.device
        if args.gen_tokens is not None:
            overrides["inference_gen_tokens"] = args.gen_tokens
        if args.repeats is not None:
            overrides["inference_repeats"] = args.repeats
        if args.prompt_len is not None:
            overrides["inference_prompt_len"] = args.prompt_len
        if args.decode_mode is not None:
            overrides["decode_mode"] = args.decode_mode
        if args.precision is not None:
            if args.precision != "fp32":
                parser.error(
                    "--measure-inference is FP32 on the MX150 only "
                    "(ArmModel eval without autocast); "
                    f"--precision {args.precision} is not supported"
                )
            overrides["precision"] = args.precision
        if args.allow_fla_fallback:
            overrides["allow_fallback"] = True
        overrides["out"] = args.out if args.out is not None else DEFAULT_MX150_OUT
        if args.no_write:
            overrides["write"] = False
        settings = replace(settings, **overrides)
        artifact = measure_inference(settings)
        print(format_inference_table(artifact))
        if args.json:
            print(json.dumps(_jsonable(artifact), indent=2))
        if settings.write:
            print(f"\nwrote {settings.out}")
        all_measured = all(
            record["status"] == "MEASURED" for record in artifact["arms"].values()
        )
        return 0 if all_measured else 2

    if args.tokens is not None:
        overrides["tokens"] = args.tokens
    if args.arms:
        overrides["arms"] = tuple(args.arms)
    if args.seeds:
        overrides["screening_seed"], overrides["winner_seed"] = args.seeds
    if args.probe_steps is not None:
        overrides["probe_steps"] = args.probe_steps
    if args.cap_ratio is not None:
        overrides["cap_ratio"] = args.cap_ratio
    if args.device:
        overrides["device"] = args.device
    if args.precision is not None:
        overrides["precision"] = args.precision
    if args.decode_mode is not None:
        # The training run does not decode; the mode is recorded so the setting
        # is never silently dropped (it applies to --measure-inference).
        overrides["decode_mode"] = args.decode_mode
    if args.allow_fla_fallback:
        overrides["allow_fallback"] = True
    if args.data:
        try:
            files, provenance = resolve_data(args.data)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        overrides["data"] = files
        overrides["data_provenance"] = provenance
    if args.mx150_results is not None:
        if not args.mx150_results.is_file():
            parser.error(f"--mx150-results file does not exist: {args.mx150_results}")
        overrides["mx150_results"] = args.mx150_results
    if args.mx150_allow_fallback_hybrid:
        overrides["mx150_allow_fallback_hybrid"] = True
    if args.allow_seed2_fallback_tol:
        overrides["allow_seed2_fallback_tol"] = True
    if args.sync:
        overrides["sync"] = True
    if args.allow_local_sync:
        overrides["allow_local_sync"] = True
    if args.out is not None:
        overrides["out"] = args.out
    if args.no_write:
        overrides["write"] = False
    if overrides:
        settings = replace(settings, **overrides)

    artifact = run_bakeoff(settings)
    print(format_table(artifact))
    print(format_decision(artifact))
    if args.json:
        print(json.dumps(_jsonable(artifact), indent=2))
    if settings.write:
        print(f"\nwrote {settings.out}")
    return 0 if artifact["decision_status"] != "PENDING" else 2


if __name__ == "__main__":
    raise SystemExit(main())
