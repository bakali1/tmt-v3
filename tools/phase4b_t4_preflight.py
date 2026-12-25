#!/usr/bin/env python
"""Phase 4b T4 preflight: resident-stack torch.compile + window fast-path check.

Run this FIRST on a T4 session, before ``tools/phase4b_t4_run.sh``:

    TMT_TORCH_SITE=/path/to/torch/site-packages \
        python tools/phase4b_t4_preflight.py --device cuda

It builds the selected (default B0) K=4 resident-stack Adapter-MoE on the locked
Phase 3 substrate, verifies the unified window-attention fast-path API (CUDA/Triton
availability, the bound Triton symbols and the dtype/capability selectors for
this device) - FP32 uses the efficient-window path and FP16-AMP on sm_75+
uses the fused/native path when Triton is available, while CPU runs the
pure-PyTorch fallback - compiles one forward+backward step with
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

SCHEMA = "tmt3.phase4b.t4_preflight.v2"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--tiny-model", action="store_true",
        help="use the tiny CPU substrate (fast local plumbing check)",
    )
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument(
        "--arm", default="B0",
        help=f"Phase 4b arm to build/compile (default B0; one of {', '.join(moe_arms.ALL_ARMS)})",
    )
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


def _fast_path_checks(torch, device) -> tuple[bool, dict[str, bool]]:
    """Verify the unified window-attention fast-path API for this device.

    The old Pascal-only opt-in gate was removed when main unified the MX150
    FP32 and T4 FP16-AMP optimization chains. Probe the live ``window_attn`` /
    ``_triton_window_attn`` symbols the forward pass guards on: on CUDA the
    Triton fast path must be bound and the dtype/capability selectors must pick
    the expected window kernel; on CPU they must stay on the pure-PyTorch
    fallback. Every check is computed, never skipped.
    """
    from tmt3.core import _triton_window_attn

    cuda = device.type == "cuda"
    triton_available = bool(_triton_window_attn.triton_available())
    triton_consistent = bool(
        triton_available
        == bool(
            getattr(_triton_window_attn, "_HAVE_TRITON", False)
            and torch.cuda.is_available()
        )
    )
    bound_qkv = getattr(window_attn, "_QKVBiasRoPELayout", None)
    impl_qkv = getattr(_triton_window_attn, "QKVBiasRoPELayout", None)
    qkv_bound = bool(
        bound_qkv is impl_qkv
        and ((not triton_available) or impl_qkv is not None)
    )
    window_bound = bool(window_attn._TRITON_WINDOW_AVAILABLE == triton_available)
    fused_linear_symbol = bool(hasattr(window_attn, "_FusedLinearBias"))

    capability = (
        tuple(int(v) for v in torch.cuda.get_device_capability(device))
        if cuda
        else None
    )
    aten_ops = bool(
        hasattr(torch.ops.aten, "_efficient_attention_forward")
        and hasattr(torch.ops.aten, "_efficient_attention_backward")
    )
    seq_len, window = 64, 64
    fp32_probe = torch.zeros(1, 1, 1, 64, device=device, dtype=torch.float32)
    fp16_probe = torch.zeros(1, 1, 1, 64, device=device, dtype=torch.float16)
    efficient = bool(
        window_attn._can_use_efficient_window(fp32_probe, seq_len, window)
    )
    native = bool(window_attn._can_use_native_window(fp16_probe, seq_len, window))
    expected_efficient = bool(cuda and aten_ops)
    expected_native = bool(
        cuda and aten_ops and capability is not None and capability >= (7, 5)
    )

    autocast_outside = bool(window_attn._autocast_active(torch))
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if cuda else torch.bfloat16,
    ):
        autocast_inside = bool(window_attn._autocast_active(torch))

    flags: dict[str, bool] = {
        "triton_availability_consistent": triton_consistent,
        "triton_ready_on_target": bool((not cuda) or triton_available),
        "window_triton_bound": window_bound,
        "qkv_rope_layout_bound": qkv_bound,
        "fused_linear_symbol": fused_linear_symbol,
        "efficient_window_selection": bool(efficient == expected_efficient),
        "native_window_selection": bool(native == expected_native),
        "autocast_guard": bool((not autocast_outside) and autocast_inside),
    }
    return all(flags.values()), flags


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
    stack = moe_arms.build_arm_stack(model, args.arm, seed=0)
    model.train()
    return substrate, seq_len, precision, model, stack


def _param_counts(model, stack) -> dict[str, int]:
    return {
        "base": int(
            sum(p.numel() for n, p in model.named_parameters() if not n.startswith("moe."))
        ),
        "expert_allocated": int(stack.expert_parameter_count()),
        "expert_active": int(stack.active_expert_parameter_count()),
        "expert_per_unit": int(stack.expert_parameter_count() // max(1, stack.n_experts)),
        "router": int(stack.router.num_parameters()),
        "trainable": int(sum(p.numel() for p in stack.parameters() if p.requires_grad)),
    }


def _compile_step(torch, model, stack, device, *, batch: int, seq_len: int, precision: str, arm: str = "B0"):
    """One compiled forward+backward (+ optimizer) step on the resident stack."""
    torch.manual_seed(0)
    ids = torch.randint(0, 256, (int(batch), int(seq_len)), device=device)
    targets = torch.randint(0, 256, (int(batch), int(seq_len)), device=device)
    labels = torch.arange(int(batch), device=device) % int(stack.n_experts)
    stack.prepare_batch(int(batch))
    stack.set_labels(labels)
    stack.set_step(0)
    optimizer, optimizer_report = moe_arms.build_moe_optimizer(stack, arm)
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
        "fast_path_ok": False,
        "fast_path_checks": {},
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

        fast_path_ok, fast_path_checks = _fast_path_checks(torch, device)
        verdict["fast_path_ok"] = bool(fast_path_ok)
        verdict["fast_path_checks"] = fast_path_checks

        substrate, seq_len, precision, model, stack = _build(torch, args, device)
        verdict["precision"] = precision
        counts = _param_counts(model, stack)
        verdict["param_counts"] = counts
        expected = moe_arms.expected_param_counts(args.arm, substrate)
        verdict["param_contract_ok"] = bool(
            counts["expert_allocated"] == expected["expert_allocated"]
            and counts["expert_active"] == expected["expert_active_initial"]
            and counts["router"] == expected["router"]
            # Resident upper bound: every allocated expert tensor is
            # trainable even before a spawn activates it.
            and counts["trainable"]
            == int(expected["expert_allocated"]) + int(expected["router"])
        )
        if not verdict["param_contract_ok"]:
            raise RuntimeError(
                f"parameter arithmetic drifted: {counts} vs expected {expected}"
            )

        step = _compile_step(
            torch, model, stack, device,
            batch=int(args.batch_size), seq_len=seq_len, precision=precision,
            arm=args.arm,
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
            verdict["fast_path_ok"]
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
