#!/usr/bin/env python
"""Bounded T4 probe for Phase B: one case per process, one JSON line out.

The case is built from the REAL Phase 3 substrate pieces - ``pretrain.ArmModel``
(window arm, d_model 640, 12 layers, d_ff 1280, window 512, chunk 64) with the
real parameter-role tagging and AdamW groups - and trained on synthetic uint8
random batches, so no corpus transfer is needed. fp16-amp is the T4 profile
(autocast + GradScaler), lr 3e-4, wd 0.1, grad clip 1.0.

Cases
    b8   micro-batch 8, n_heads 8 (head_dim 80), eager
    b8c  b8 + ``torch.compile`` (default mode, no max-autotune)
    b16  micro-batch 16, eager
    b32  micro-batch 32, eager
    h10  micro-batch 8, n_heads 10 (head_dim 64) - DIAGNOSTIC ONLY, not the
         locked 8/80 substrate

Measurement
    ``--warmup`` steps (5) are untimed; ``torch.cuda.reset_peak_memory_stats()``
    then ``--steps`` (20) fwd/bwd/optimizer steps are timed with
    ``torch.cuda.synchronize()`` around the timed region. ``compile_seconds``
    is the wall time from the ``torch.compile`` call through the first warmup
    step (0 when compile is off).

Output: exactly ONE JSON line on stdout::

    {"case": "b8", "status": "ok", "batch": 8, "tok_per_s": 1234.5,
     "step_s": 0.53, "peak_allocated_mib": 9000.0, "peak_reserved_mib": 9500.0,
     "compile_seconds": 0.0, "device": "Tesla T4", "torch": "2.x.y"}

On an OOM or any other error the line is
``{"case": ..., "status": "error", "message": ...}`` and the exit code is 1.

Usage (from the repo root; no network)::

    PYTHONPATH=src python tools/probe_phase3_t4.py --case b8
    PYTHONPATH=src python tools/probe_phase3_t4.py --case b8c --steps 20 --warmup 5
    PYTHONPATH=src python tools/probe_phase3_t4.py --case h10 --dry-run  # no CUDA
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tmt3.core import param_roles  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

#: Locked Phase 3 substrate (the probe varies only the micro-batch, n_heads for
#: the h10 diagnostic, and the compile switch).
SUBSTRATE = {
    "arm": "window",
    "d_model": 640,
    "n_layers": 12,
    "d_ff": 1280,
    "window": 512,
    "chunk": 64,
    "vocab": "byte",
}
LOCKED_HEADS = (8, 80)
DIAGNOSTIC_HEADS = (10, 64)

#: case -> (micro-batch, n_heads, head_dim, compile, diagnostic)
CASES = {
    "b8": (8, *LOCKED_HEADS, False, False),
    "b8c": (8, *LOCKED_HEADS, True, False),
    "b16": (16, *LOCKED_HEADS, False, False),
    "b32": (32, *LOCKED_HEADS, False, False),
    "h10": (8, *DIAGNOSTIC_HEADS, False, True),
}
CASE_CHOICES = tuple(CASES)

LOCKED_LR = 3e-4
LOCKED_WD = 0.1
LOCKED_GRAD_CLIP = 1.0


class ProbeError(RuntimeError):
    """The probe cannot run in this environment (no torch / no CUDA)."""


def case_spec(case: str) -> dict:
    """Resolved case mapping (pure: no torch, no CUDA - used by --dry-run)."""
    if case not in CASES:
        raise ProbeError(f"unknown case {case!r}; expected one of {CASE_CHOICES}")
    batch, n_heads, head_dim, compile_model, diagnostic = CASES[case]
    if SUBSTRATE["d_model"] % n_heads != 0:
        raise ProbeError(f"case {case}: d_model is not divisible by n_heads {n_heads}")
    if SUBSTRATE["d_model"] // n_heads != head_dim:
        raise ProbeError(
            f"case {case}: head_dim {SUBSTRATE['d_model'] // n_heads} != {head_dim}"
        )
    return {
        "case": case,
        "batch": batch,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "compile": compile_model,
        "diagnostic": diagnostic,
    }


def pretrain_config(case: str, *, seq_len: int, seed: int, steps: int) -> pretrain.PretrainConfig:
    """The locked-substrate trainer config for one probe case."""
    spec = case_spec(case)
    return pretrain.PretrainConfig(
        **SUBSTRATE,
        seq_len=int(seq_len),
        batch_size=int(spec["batch"]),
        lr=LOCKED_LR,
        wd=LOCKED_WD,
        steps=int(steps),
        seed=int(seed),
        precision="fp16-amp",
        out_dir="/tmp/phase3-probe",  # never trains a real run; no artefacts read
        extras={
            "n_heads": int(spec["n_heads"]),
            "grad_clip": LOCKED_GRAD_CLIP,
            "torch_compile": bool(spec["compile"]),
            "promote_every": 0,
        },
    )


def _batches(torch, *, batch: int, seq_len: int, count: int, seed: int, device):
    """``count`` pre-generated ``(x, y)`` long batches on the device.

    Generated from one seeded CPU generator and moved to the device before
    timing: the timed region is forward/backward/optimizer only, never data
    sampling or host-to-device copies.
    """
    generator = torch.Generator().manual_seed(int(seed))
    out = []
    for _ in range(count):
        ids = torch.randint(
            0, 256, (batch, seq_len + 1), generator=generator, dtype=torch.uint8
        )
        x = ids[:, :-1].long().to(device)
        y = ids[:, 1:].long().to(device)
        out.append((x, y))
    return out


def run_probe(args) -> dict:
    """Run one case and return its JSON record (raises on any failure)."""
    torch = pretrain.torch
    if torch is None:
        raise ProbeError("torch is not importable; set TMT_TORCH_SITE")
    if not torch.cuda.is_available():
        raise ProbeError("CUDA is not available: the T4 probe needs a GPU")
    spec = case_spec(args.case)
    device = torch.device("cuda")
    torch.manual_seed(int(args.seed))

    cfg = pretrain_config(args.case, seq_len=args.seq_len, seed=args.seed, steps=args.steps)
    model = pretrain.ArmModel(cfg).to(device)
    params_by_role = param_roles.tag_parameters(model)
    optimizer = param_roles.build_optimizer(params_by_role, lr=LOCKED_LR, wd=LOCKED_WD)
    scaler = torch.amp.GradScaler("cuda")
    batches = _batches(
        torch,
        batch=spec["batch"],
        seq_len=int(args.seq_len),
        count=int(args.warmup) + int(args.steps),
        seed=args.seed,
        device=device,
    )

    def step(x, y) -> float:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), LOCKED_GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return float(loss.detach())

    compile_seconds = 0.0
    started = time.perf_counter()
    if spec["compile"]:
        model = torch.compile(model)  # default mode: no max-autotune
    for index in range(int(args.warmup)):
        step(*batches[index])
        if index == 0 and spec["compile"]:
            compile_seconds = time.perf_counter() - started

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    timed_started = time.perf_counter()
    losses = [
        step(*batches[int(args.warmup) + index]) for index in range(int(args.steps))
    ]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - timed_started
    if not all(math.isfinite(value) for value in losses):
        raise ProbeError("a probe step produced a non-finite loss")

    tokens = int(args.steps) * spec["batch"] * int(args.seq_len)
    step_s = elapsed / int(args.steps)
    return {
        "case": args.case,
        "status": "ok",
        "batch": spec["batch"],
        "tok_per_s": tokens / elapsed if elapsed > 0 else None,
        "step_s": step_s,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "compile_seconds": round(compile_seconds, 3),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--case", choices=CASE_CHOICES, required=True, help="probe case")
    parser.add_argument("--steps", type=int, default=20, help="timed steps (default 20)")
    parser.add_argument(
        "--warmup", type=int, default=5, help="untimed warmup steps (default 5)"
    )
    parser.add_argument("--seq-len", type=int, default=1024, help="sequence length")
    parser.add_argument(
        "--vocab", choices=("byte",), default="byte", help="vocabulary (locked: byte)"
    )
    parser.add_argument("--seed", type=int, default=0, help="data/init seed")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the case mapping and print it; never touches CUDA",
    )
    return parser


def dry_run_payload(case: str) -> dict:
    """Case mapping without torch/CUDA (also validates the divisibility)."""
    spec = case_spec(case)
    return {
        "case": case,
        "status": "dry-run",
        "requires_cuda": True,
        **{key: value for key, value in spec.items() if key != "case"},
    }


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if int(args.steps) < 1 or int(args.warmup) < 0:
        parser.error("--steps must be >= 1 and --warmup >= 0")
    if CASES[args.case][3] and int(args.warmup) < 1:
        parser.error("--warmup must be >= 1 for a compiled case (compile time is warmup)")
    if args.dry_run:
        print(json.dumps(dry_run_payload(args.case), sort_keys=True))
        return 0
    try:
        # Library chatter (dynamo/inductor/torch) goes to stderr so stdout stays
        # exactly one JSON line.
        with contextlib.redirect_stdout(sys.stderr):
            result = run_probe(args)
    except BaseException as exc:  # noqa: BLE001 - one JSON error line, exit 1
        print(
            json.dumps(
                {
                    "case": args.case,
                    "status": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                },
                sort_keys=True,
            )
        )
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
