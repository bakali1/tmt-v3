#!/usr/bin/env python
"""Phase 4b T4 preflight: resident-stack torch.compile + Pascal-kernel gate.

Run this FIRST on a T4 session, before ``tools/phase4b_t4_run.sh``:

    TMT_TORCH_SITE=/path/to/torch/site-packages \
        python tools/phase4b_t4_preflight.py --device cuda

It builds the B0 K=4 resident-stack Adapter-MoE on the locked Phase 3
substrate, asserts the Pascal (MX150 / sm_61) kernel gate stays OFF even when
``TMT_MX150_KERNELS=1`` is forced - a T4 is sm_75, so FP16-AMP + torch.compile
must never select those kernels - compiles one forward+backward step with
``torch.compile(fullgraph=True)`` and prints one compact JSON verdict.

Local CPU check on the tiny substrate (no GPU needed):

    TMT_TORCH_SITE=/path/to/torch/site-packages \
        python tools/phase4b_t4_preflight.py --tiny-model

Exit status: 0 only when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.core import window_attn  # noqa: E402
from tmt3.moe import arms as moe_arms  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

SCHEMA = "tmt3.phase4b.t4_preflight.v1"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--tiny-model", action="store_true",
        help="use the tiny CPU substrate (fast local plumbing check)",
    )
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument(
        "--base-checkpoint", default=None,
        help="optional local Phase 3 checkpoint file to load before attaching",
    )
    return p


def _resolve_device(torch, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(requested)


def _kernel_gate(torch, device) -> tuple[bool, dict[str, bool]]:
    """The Pascal kernel gate must be OFF on this device, even when forced.

    ``TMT_MX150_KERNELS=1`` is set for the probe so the check is meaningful:
    on a T4 (sm_75) the gate must still refuse FP32, FP16-AMP and autocast.
    """
    previous = os.environ.get(window_attn.MX150_KERNELS_ENV)
    os.environ[window_attn.MX150_KERNELS_ENV] = "1"
    flags: dict[str, bool] = {}
    try:
        flags["forced_env_fp32"] = bool(
            window_attn.mx150_kernels_enabled(device, torch.float32)
        )
        flags["forced_env_fp16"] = bool(
            window_attn.mx150_kernels_enabled(device, torch.float16)
        )
        with torch.autocast(
            device_type=device.type, dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            flags["autocast_fp16"] = bool(
                window_attn.mx150_kernels_enabled(device, torch.float16)
            )
    finally:
        if previous is None:
            os.environ.pop(window_attn.MX150_KERNELS_ENV, None)
        else:
            os.environ[window_attn.MX150_KERNELS_ENV] = previous
    return (not any(flags.values())), flags


def _build(torch, args, device):
    substrate = cl_train.TINY_SUBSTRATE if args.tiny_model else cl_train.BASE_SUBSTRATE
    seq_len = int(args.seq_len if args.seq_len is not None else substrate["seq_len"])
    precision = "fp16-amp" if device.type == "cuda" else "fp32"
    cfg = cl_train.build_pretrain_config(
        substrate=substrate,
        seq_len=seq_len,
        batch_size=int(args.batch_size),
        precision=precision,
        seed=0,
        out_dir="runs/phase4b-preflight",
    )
    model = cl_train.build_model(cfg, device=device)
    if args.base_checkpoint:
        cl_train.load_base_weights(model, args.base_checkpoint, verify_sha=False)
    stack = moe_arms.build_arm_stack(model, "B0", seed=0)
    model.train()
    return substrate, seq_len, precision, model, stack


def _param_counts(model, stack) -> dict[str, int]:
    return {
        "base": int(
            sum(p.numel() for n, p in model.named_parameters() if not n.startswith("moe."))
        ),
        "expert_allocated": int(stack.expert_parameter_count()),
        "expert_per_unit": int(stack.expert_parameter_count() // max(1, stack.n_experts)),
        "router": int(stack.router.num_parameters()),
        "trainable": int(sum(p.numel() for p in stack.parameters() if p.requires_grad)),
    }


def _compile_step(torch, model, stack, device, *, batch: int, seq_len: int, precision: str):
    """One compiled forward+backward (+ optimizer) step on the resident stack."""
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (int(batch), int(seq_len)), device=device)
    targets = torch.randint(0, 256, (int(batch), int(seq_len)), device=device)
    labels = torch.arange(int(batch), device=device) % int(stack.n_experts)
    stack.prepare_batch(int(batch))
    stack.set_labels(labels)
    stack.set_step(0)
    optimizer, optimizer_report = moe_arms.build_moe_optimizer(stack, "B0")
    amp = bool(precision == "fp16-amp" and device.type == "cuda")

    result: dict[str, Any] = {
        "compiled_ok": False,
        "graph_breaks": None,
        "loss": None,
        "loss_finite": False,
        "grad_max_abs": 0.0,
        "compile_step_seconds": None,
        "optimizer_param_elements": int(optimizer_report["param_elements"]),
    }
    try:
        compiled = torch.compile(model, fullgraph=True)
        started = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = compiled(ids)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
        ) + stack.pop_aux_loss()
        loss.backward()
        grad_max = max(
            (
                float(p.grad.abs().max())
                for p in stack.parameters()
                if p.requires_grad and p.grad is not None
            ),
            default=0.0,
        )
        optimizer.step()
        elapsed = time.perf_counter() - started
        value = float(loss.detach().cpu())
        result.update(
            compiled_ok=True,
            graph_breaks=0,  # fullgraph=True: a graph break raises instead
            loss=value,
            loss_finite=bool(torch.isfinite(loss).item()),
            grad_max_abs=grad_max,
            compile_step_seconds=round(elapsed, 3),
        )
    except Exception as exc:  # noqa: BLE001 - the verdict carries the failure
        result["error"] = f"{type(exc).__name__}: {exc}".strip()[:2000]
    return result


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    verdict: dict[str, Any] = {
        "schema": SCHEMA,
        "ok": False,
        "tiny_model": bool(args.tiny_model),
        "device": None,
        "device_name": None,
        "compute_capability": None,
        "torch": None,
        "tmt_torch_site": os.environ.get("TMT_TORCH_SITE"),
        "precision": None,
        "kernels_off": False,
        "kernel_gate": {},
        "compiled_ok": False,
        "graph_breaks": None,
        "param_counts": {},
        "param_contract_ok": False,
    }
    try:
        torch = pretrain.torch
        if torch is None:
            raise RuntimeError(
                "torch is not importable; set TMT_TORCH_SITE to the offline torch site"
            )
        verdict["torch"] = str(torch.__version__)
        device = _resolve_device(torch, args.device)
        verdict["device"] = str(device)
        if device.type == "cuda":
            verdict["device_name"] = str(torch.cuda.get_device_name(device))
            verdict["compute_capability"] = [
                int(v) for v in torch.cuda.get_device_capability(device)
            ]

        kernels_off, kernel_flags = _kernel_gate(torch, device)
        verdict["kernels_off"] = bool(kernels_off)
        verdict["kernel_gate"] = kernel_flags

        substrate, seq_len, precision, model, stack = _build(torch, args, device)
        verdict["precision"] = precision
        counts = _param_counts(model, stack)
        verdict["param_counts"] = counts
        expected = moe_arms.expected_param_counts("B0", substrate)
        verdict["param_contract_ok"] = bool(
            counts["expert_allocated"] == expected["expert_allocated"]
            and counts["router"] == expected["router"]
            and counts["trainable"] == expected["trainable_initial"]
        )
        if not verdict["param_contract_ok"]:
            raise RuntimeError(
                f"parameter arithmetic drifted: {counts} vs expected {expected}"
            )

        step = _compile_step(
            torch, model, stack, device,
            batch=int(args.batch_size), seq_len=seq_len, precision=precision,
        )
        for key in (
            "compiled_ok", "graph_breaks", "loss", "loss_finite",
            "grad_max_abs", "compile_step_seconds",
        ):
            if key in step:
                verdict[key] = step[key]
        if not step["compiled_ok"]:
            raise RuntimeError(step.get("error", "torch.compile failed"))

        verdict["ok"] = bool(
            verdict["kernels_off"]
            and verdict["compiled_ok"]
            and verdict["graph_breaks"] == 0
            and verdict["param_contract_ok"]
            and verdict["loss_finite"]
            and verdict["grad_max_abs"] > 0.0
        )
        if not verdict["ok"]:
            verdict["error"] = "one or more preflight checks failed"
    except Exception as exc:  # noqa: BLE001 - always print a verdict
        verdict["ok"] = False
        verdict["error"] = f"{type(exc).__name__}: {exc}".strip()[:2000]
        if os.environ.get("TMT_PREFLIGHT_TRACEBACK") == "1":
            verdict["traceback"] = traceback.format_exc()

    print(json.dumps(verdict, sort_keys=True, separators=(",", ":")))
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
