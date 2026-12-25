#!/usr/bin/env python
"""20-step T4 FP16-AMP --compile preflight for Path 3 bake-off arms.

Checks correctness, parity, GradScaler stability, graph breaks, VRAM fit, and
cached ArmLogprobs probe evaluation before launching a 100M/500M run.

IMPORTANT: ``tok/s`` is MEASURED and reported honestly, NEVER a rejection gate
for ``tmt0-50m`` or ``hybrid-49m``.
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
TOOLS_DIR = Path(__file__).resolve().parent
for _entry in (REPO_ROOT / "src", TOOLS_DIR):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import numpy as np  # noqa: E402
import run_phase3 as phase3  # noqa: E402
from tmt3.core import param_roles  # noqa: E402
from tmt3.train import pretrain  # noqa: E402


def _build_pretrain_cfg(preset: str, steps: int, seq_len: int, batch_size: int, seed: int):
    spec = phase3.PRESETS[preset]
    extras = {
        "n_heads": int(spec["substrate"]["n_heads"]),
        "grad_clip": phase3.LOCKED_GRAD_CLIP,
        "torch_compile": True,
        "promote_every": 0,
    }
    if spec["delta_kernel"] is not None:
        extras["delta_kernel"] = spec["delta_kernel"]
    return pretrain.PretrainConfig(
        arm=spec["substrate"]["arm"],
        d_model=spec["substrate"]["d_model"],
        n_layers=spec["substrate"]["n_layers"],
        d_ff=spec["substrate"]["d_ff"],
        window=spec["substrate"]["window"],
        chunk=spec["substrate"]["chunk"],
        vocab=spec["substrate"]["vocab"],
        seq_len=int(seq_len),
        batch_size=int(batch_size),
        lr=phase3.LOCKED_LR,
        wd=phase3.LOCKED_WD,
        steps=int(steps),
        seed=int(seed),
        precision=phase3.LOCKED_PRECISION,
        out_dir=f"/tmp/p3-preflight-{preset}",
        extras=extras,
    )


def _count_graph_breaks_and_recompiles() -> tuple[int | None, int | None]:
    torch = pretrain.torch
    try:
        import torch._dynamo.utils as dynamo_utils

        counters = dynamo_utils.counters
        graph_breaks = int(sum(counters.get("graph_break", {}).values()))
        rc = counters.get("recompiles")
        recompiles = int(sum(rc.values())) if isinstance(rc, dict) else None
        return graph_breaks, recompiles
    except Exception:  # noqa: BLE001
        return None, None


def run_preflight(args) -> dict:
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("torch is not importable")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if args.preset not in ("tmt0-50m", "hybrid-49m"):
        raise ValueError(f"unsupported preset {args.preset!r}")

    device = torch.device("cuda")
    torch.manual_seed(int(args.seed))
    cfg = _build_pretrain_cfg(
        args.preset, args.steps, args.seq_len, args.batch_size, args.seed
    )
    model = pretrain.ArmModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    delta_kernel = pretrain._delta_kernel_report(model)

    # 1. Parity report (exact trainer check, dtype-aware tol=1e-3 for fp16-amp)
    parity = pretrain._parity_report(model, cfg, device, use_amp=True)
    gated = [
        entry.get("pass") for entry in parity.values() if entry.get("gated", True)
    ]
    parity_pass = bool(gated) and all(outcome is True for outcome in gated)

    # 2. Quick ArmLogprobs eval-path smoke on CUDA under fp16-amp
    model.eval()
    eval_bytes = bytes((i * 37) % 256 for i in range(4096))
    adapter = phase3.ArmLogprobs(
        model, block=int(args.seq_len), device=device, amp=True
    )
    eval_lp = adapter.logprobs(eval_bytes)
    eval_ok = bool(
        eval_lp.shape == (len(eval_bytes), 256)
        and np.isfinite(eval_lp[1:]).all()
    )
    eval_nll = float(
        -eval_lp[np.arange(1, len(eval_bytes)), np.frombuffer(eval_bytes, dtype=np.uint8)[1:]].mean()
    )
    model.train()

    # 3. Reset dynamo counters, build optimizer/scaler, compile, run warmup + timed steps
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()

    params_by_role = param_roles.tag_parameters(model)
    optimizer = param_roles.build_optimizer(
        params_by_role, lr=phase3.LOCKED_LR, wd=phase3.LOCKED_WD
    )
    scaler = torch.amp.GradScaler("cuda")
    scale_start = float(scaler.get_scale())

    gen = torch.Generator().manual_seed(int(args.seed))
    total = int(args.warmup) + int(args.steps)
    batches = []
    for _ in range(total):
        ids = torch.randint(
            0, 256, (int(args.batch_size), int(args.seq_len) + 1),
            generator=gen, dtype=torch.uint8,
        )
        batches.append((ids[:, :-1].long().to(device), ids[:, 1:].long().to(device)))

    compiled = torch.compile(model)

    def one_step(x, y):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            logits = compiled(x)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
        scaler.scale(loss).backward()
        scale_before = float(scaler.get_scale())
        scaler.unscale_(optimizer)
        grads_ok = True
        for p in model.parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                grads_ok = False
                break
        torch.nn.utils.clip_grad_norm_(model.parameters(), phase3.LOCKED_GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        skipped = float(scaler.get_scale()) < scale_before
        return float(loss.detach()), skipped, grads_ok

    compile_s = 0.0
    t0 = time.perf_counter()
    warmup_losses = []
    warmup_skips = 0
    grads_all_finite = True
    for i in range(int(args.warmup)):
        loss_val, skipped, g_ok = one_step(*batches[i])
        warmup_losses.append(loss_val)
        warmup_skips += int(skipped)
        grads_all_finite = grads_all_finite and g_ok
        if i == 0:
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - t0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timed_t0 = time.perf_counter()
    losses = []
    overflow_skips = 0
    for i in range(int(args.steps)):
        loss_val, skipped, g_ok = one_step(*batches[int(args.warmup) + i])
        losses.append(loss_val)
        overflow_skips += int(skipped)
        grads_all_finite = grads_all_finite and g_ok
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - timed_t0

    graph_breaks, recompiles = _count_graph_breaks_and_recompiles()
    all_losses = warmup_losses + losses
    finite_losses = all(math.isfinite(v) for v in all_losses)
    total_skips = warmup_skips + overflow_skips
    tokens = int(args.steps) * int(args.batch_size) * int(args.seq_len)
    tok_per_s = tokens / elapsed if elapsed > 0 else None

    # Gates (USER RULE #1: tok/s is NEVER a rejection gate!)
    reasons = []
    if not parity_pass:
        reasons.append("parity_pass is False")
    if not finite_losses:
        reasons.append("non-finite loss")
    if not grads_all_finite:
        reasons.append("non-finite gradient")
    if total_skips > 0:
        reasons.append(f"overflow_skips={total_skips} > 0")
    if graph_breaks is not None and graph_breaks > 0:
        reasons.append(f"graph_breaks={graph_breaks} > 0")
    if not eval_ok:
        reasons.append("ArmLogprobs smoke failed")
    if args.preset == "hybrid-49m" and delta_kernel.get("used") != "reference":
        reasons.append(f"hybrid delta_kernel used={delta_kernel.get('used')!r} != 'reference'")

    return {
        "preset": args.preset,
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "params": n_params,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": getattr(__import__("triton"), "__version__", None),
        "precision": phase3.LOCKED_PRECISION,
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "warmup": int(args.warmup),
        "steps": int(args.steps),
        "compile_s": round(compile_s, 3),
        "step_s": elapsed / int(args.steps),
        "tok_per_s": tok_per_s,
        "tok_per_s_gate": "DISABLED (measured only, per user rule #1)",
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "scale_start": scale_start,
        "scale_end": float(scaler.get_scale()),
        "overflow_skips_warmup": warmup_skips,
        "overflow_skips_timed": overflow_skips,
        "overflow_skips": total_skips,
        "finite_losses": finite_losses,
        "grads_all_finite": grads_all_finite,
        "loss_first": all_losses[0] if all_losses else None,
        "loss_last": all_losses[-1] if all_losses else None,
        "graph_breaks": graph_breaks,
        "recompiles": recompiles,
        "parity_pass": parity_pass,
        "parity": pretrain._strict_json(parity),
        "delta_kernel": delta_kernel,
        "arm_logprobs_smoke": {
            "ok": eval_ok,
            "n_bytes": len(eval_bytes),
            "nll_nats_per_byte": eval_nll,
        },
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preset", choices=("tmt0-50m", "hybrid-49m"), required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = run_preflight(args)
    except BaseException as exc:  # noqa: BLE001
        result = {
            "preset": args.preset,
            "status": "ERROR",
            "message": f"{type(exc).__name__}: {exc}",
        }
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 1
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
