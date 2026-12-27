#!/usr/bin/env python3
"""Step 0 Paid T4 preflight gate (and --cpu-smoke local check).

Verifies that under fp16-amp + torch.compile(mode="default") on BASE_SUBSTRATE
(split_layer=6), BOTH uniform r=16 and mixed (32,16,16,16) experts deliver:
  - 100% nonzero grads on active qkv_q/qkv_k/qkv_v/o AND gate/up/down (_A/_B)
  - 100% nonzero Adam state (exp_avg/exp_avg_sq) across active tensors
  - 100% nonzero weight deltas across active tensors
  - ZERO `grad is None` on any active tensor (hard fail, exit 1)

Also probes `torch.compile(model, fullgraph=True)` on tiny and full models
inside try/except to report pass or the exact Dynamo graph-break reason.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SRC_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_phase35_upcycle as p35  # noqa: E402
import run_phase4_cl as phase4a  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402

QKV_O_KEYS = ("qkv_q", "qkv_k", "qkv_v", "o")
MLP_KEYS = ("gate", "up", "down")


def _classify_target(name: str) -> str:
    for k in QKV_O_KEYS:
        if f".{k}_" in name:
            return "qkv_o"
    for k in MLP_KEYS:
        if f".{k}_" in name:
            return "mlp"
    return "other"


def _filter_params(stack, *, suffix: str | None = None) -> dict[str, torch.nn.Parameter]:
    out: dict[str, torch.nn.Parameter] = {}
    for name, param in stack.named_parameters():
        if not param.requires_grad:
            continue
        if suffix is not None and not name.endswith(suffix):
            continue
        out[name] = param
    return out


def _grad_stats(params: dict[str, torch.nn.Parameter]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {
        "qkv_o": {"total": 0, "nonzero": 0, "zero": 0, "none": 0},
        "mlp": {"total": 0, "nonzero": 0, "zero": 0, "none": 0},
        "other": {"total": 0, "nonzero": 0, "zero": 0, "none": 0},
    }
    none_names: list[str] = []
    zero_names: list[str] = []
    for name, p in params.items():
        grp = _classify_target(name)
        counts[grp]["total"] += 1
        if p.grad is None:
            counts[grp]["none"] += 1
            none_names.append(name)
        elif float(p.grad.detach().abs().max().item()) > 0.0:
            counts[grp]["nonzero"] += 1
        else:
            counts[grp]["zero"] += 1
            zero_names.append(name)
    for k in ("qkv_o", "mlp", "other"):
        if counts[k]["total"] == 0:
            del counts[k]
    return {
        "counts": counts,
        "none_names": none_names,
        "zero_names": zero_names,
    }


def _adam_and_delta_stats(
    params: dict[str, torch.nn.Parameter],
    init_snap: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {
        "qkv_o": {"total": 0, "adam_nz": 0, "delta_nz": 0},
        "mlp": {"total": 0, "adam_nz": 0, "delta_nz": 0},
        "other": {"total": 0, "adam_nz": 0, "delta_nz": 0},
    }
    bad_adam: list[str] = []
    bad_delta: list[str] = []
    for name, p in params.items():
        grp = _classify_target(name)
        counts[grp]["total"] += 1
        st = optimizer.state.get(p, {})
        exp_avg = st.get("exp_avg")
        exp_sq = st.get("exp_avg_sq")
        has_adam = (
            exp_avg is not None
            and exp_sq is not None
            and float(exp_avg.detach().abs().max().item()) > 0.0
            and float(exp_sq.detach().abs().max().item()) > 0.0
        )
        if has_adam:
            counts[grp]["adam_nz"] += 1
        else:
            bad_adam.append(name)
        delta = float((p.detach().cpu() - init_snap[name]).abs().max().item())
        if delta > 0.0:
            counts[grp]["delta_nz"] += 1
        else:
            bad_delta.append(name)
    for k in ("qkv_o", "mlp", "other"):
        if counts[k]["total"] == 0:
            del counts[k]
    return {
        "counts": counts,
        "bad_adam": bad_adam,
        "bad_delta": bad_delta,
    }


def _build_case(
    *,
    substrate: dict[str, Any],
    split_layer: int,
    device: torch.device,
    batch_size: int,
    precision: str,
    expert_ranks: tuple[int, ...] | None = None,
    expert_alphas: tuple[float, ...] | None = None,
    seed: int = 0,
):
    pcfg = cl_train.build_pretrain_config(
        substrate=substrate,
        seq_len=int(substrate["seq_len"]),
        batch_size=batch_size,
        precision=precision,
        seed=seed,
        out_dir="/tmp/verify_t4",
    )
    model = cl_train.build_model(pcfg, device=device)
    cfg = moe_experts.ExpertConfig(
        n_experts=4,
        max_experts=4,
        rank=16,
        alpha=32.0,
        expert_ranks=expert_ranks,
        expert_alphas=expert_alphas,
        top_k=1,
        routing="proto",
        split_layer=split_layer,
        proto_layer=split_layer,
        sim_threshold=0.20,
        reserve_replay_slot=1,
        replay_sources=("fw_replay", "synth"),
    )
    stack = moe_experts.attach_adapter_moe(model, cfg)
    model.train()
    return model, stack, cfg


def _make_batch(seq_len: int, batch_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = rng.integers(32, 126, size=(batch_size, seq_len + 1), dtype=np.uint8)
    return raw[:, :-1].astype(np.int64), raw[:, 1:].astype(np.int64)


def _run_steps_for_slot(
    *,
    forward_model,
    stack,
    optimizer: torch.optim.Optimizer,
    scaler,
    use_amp: bool,
    device: torch.device,
    seq_len: int,
    batch_size: int,
    slot: int,
    n_steps: int,
    seed_base: int,
) -> tuple[list[float], int]:
    losses: list[float] = []
    overflow_skips = 0
    done = 0
    attempt = 0
    max_attempts = n_steps + 6
    while done < n_steps and attempt < max_attempts:
        inp, tgt = _make_batch(seq_len, batch_size, seed_base + attempt)
        attempt += 1
        optimizer.zero_grad(set_to_none=True)
        stack.router._proto_idx = torch.full(
            (batch_size, 1), int(slot), dtype=torch.long, device=device
        )
        stack.set_labels(torch.full((batch_size,), int(slot), dtype=torch.long))
        loss = p35._forward_loss(forward_model, inp, tgt, device, use_amp)
        if not bool(torch.isfinite(loss).item()):
            overflow_skips += 1
            continue
        if scaler is not None:
            scale_before = float(scaler.get_scale())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            if float(scaler.get_scale()) < scale_before:
                overflow_skips += 1
                continue
        else:
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
        done += 1
    return losses, overflow_skips


def _check_all_ok(grad_rep: dict[str, Any], ad_rep: dict[str, Any] | None = None) -> tuple[bool, str]:
    for grp, row in grad_rep["counts"].items():
        if row["none"] > 0 or row["nonzero"] != row["total"]:
            return False, f"grad mismatch in {grp}: {row} none={grad_rep['none_names'][:4]} zero={grad_rep['zero_names'][:4]}"
    if ad_rep is not None:
        for grp, row in ad_rep["counts"].items():
            if row["adam_nz"] != row["total"] or row["delta_nz"] != row["total"]:
                return False, f"adam/delta mismatch in {grp}: {row} bad_adam={ad_rep['bad_adam'][:4]} bad_delta={ad_rep['bad_delta'][:4]}"
    return True, "ok"


def _run_compile_case(
    name: str,
    *,
    substrate: dict[str, Any],
    split_layer: int,
    device: torch.device,
    batch_size: int,
    precision: str,
    do_compile: bool,
    expert_ranks: tuple[int, ...] | None = None,
    expert_alphas: tuple[float, ...] | None = None,
    n_steps: int = 3,
) -> dict[str, Any]:
    use_amp = bool(precision == "fp16-amp" and device.type == "cuda")
    if do_compile:
        torch._dynamo.reset()
    model, stack, cfg = _build_case(
        substrate=substrate,
        split_layer=split_layer,
        device=device,
        batch_size=batch_size,
        precision=precision,
        expert_ranks=expert_ranks,
        expert_alphas=expert_alphas,
    )
    all_params = _filter_params(stack)
    init_snap = {k: p.detach().cpu().clone() for k, p in all_params.items()}
    optimizer = torch.optim.AdamW(
        [{"params": list(all_params.values()), "lr": 1e-3, "weight_decay": 0.01}],
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    scaler = phase4a.torch_amp_grad_scaler() if use_amp else None
    forward_model = torch.compile(model, mode="default") if do_compile else model
    seq_len = int(substrate["seq_len"])

    if expert_ranks is None:
        losses, skips = _run_steps_for_slot(
            forward_model=forward_model, stack=stack, optimizer=optimizer,
            scaler=scaler, use_amp=use_amp, device=device, seq_len=seq_len,
            batch_size=batch_size, slot=0, n_steps=n_steps, seed_base=100,
        )
        grad_rep = _grad_stats(all_params)
        ad_rep = _adam_and_delta_stats(all_params, init_snap, optimizer)
        ok, reason = _check_all_ok(grad_rep, ad_rep)
        return {
            "name": name,
            "ok": ok,
            "reason": reason,
            "losses": losses,
            "overflow_skips": skips,
            "ranks": list(cfg.resolved_ranks),
            "alphas": list(cfg.resolved_alphas),
            "grads": grad_rep["counts"],
            "adam_delta": ad_rep["counts"],
        }

    # Mixed ranks: record _r32 grads right after step 3 BEFORE step 4 zeroes them!
    r32_params = _filter_params(stack, suffix="_r32")
    r16_params = _filter_params(stack, suffix="_r16")
    losses_s0, skips_s0 = _run_steps_for_slot(
        forward_model=forward_model, stack=stack, optimizer=optimizer,
        scaler=scaler, use_amp=use_amp, device=device, seq_len=seq_len,
        batch_size=batch_size, slot=0, n_steps=n_steps, seed_base=200,
    )
    r32_grad_rep = _grad_stats(r32_params)
    ok_r32, reason_r32 = _check_all_ok(r32_grad_rep)

    losses_s1, skips_s1 = _run_steps_for_slot(
        forward_model=forward_model, stack=stack, optimizer=optimizer,
        scaler=scaler, use_amp=use_amp, device=device, seq_len=seq_len,
        batch_size=batch_size, slot=1, n_steps=n_steps, seed_base=300,
    )
    r16_grad_rep = _grad_stats(r16_params)
    full_ad_rep = _adam_and_delta_stats(all_params, init_snap, optimizer)
    r32_ad_rep = _adam_and_delta_stats(r32_params, init_snap, optimizer)
    r16_ad_rep = _adam_and_delta_stats(r16_params, init_snap, optimizer)
    ok_r16, reason_r16 = _check_all_ok(r16_grad_rep, r16_ad_rep)
    ok_full_r32, reason_full_r32 = _check_all_ok(r32_grad_rep, r32_ad_rep)
    ok = ok_r32 and ok_r16 and ok_full_r32
    reason = "ok" if ok else f"r32={reason_r32}; r16={reason_r16}; r32_full={reason_full_r32}"
    return {
        "name": name,
        "ok": ok,
        "reason": reason,
        "losses_slot0": losses_s0,
        "losses_slot1": losses_s1,
        "overflow_skips": skips_s0 + skips_s1,
        "ranks": list(cfg.resolved_ranks),
        "alphas": list(cfg.resolved_alphas),
        "r32_grads_after_s0": r32_grad_rep["counts"],
        "r16_grads_after_s1": r16_grad_rep["counts"],
        "r32_adam_delta": r32_ad_rep["counts"],
        "r16_adam_delta": r16_ad_rep["counts"],
        "all_adam_delta": full_ad_rep["counts"],
    }


def _probe_fullgraph(
    name: str,
    *,
    substrate: dict[str, Any],
    split_layer: int,
    device: torch.device,
    batch_size: int,
    precision: str,
) -> dict[str, Any]:
    use_amp = bool(precision == "fp16-amp" and device.type == "cuda")
    try:
        torch._dynamo.reset()
        model, stack, _ = _build_case(
            substrate=substrate,
            split_layer=split_layer,
            device=device,
            batch_size=batch_size,
            precision=precision,
        )
        compiled = torch.compile(model, fullgraph=True)
        inp, tgt = _make_batch(int(substrate["seq_len"]), batch_size, 999)
        stack.router._proto_idx = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        loss = p35._forward_loss(compiled, inp, tgt, device, use_amp)
        loss.backward()
        return {"name": name, "passed": True, "loss": float(loss.detach().cpu().item())}
    except Exception as exc:  # noqa: BLE001 - diagnostic probe only
        return {
            "name": name,
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:600],
            "traceback_tail": traceback.format_exc()[-600:],
        }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="Run tiny CPU smoke test")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        device = torch.device("cpu")
        sub = cl_train.TINY_SUBSTRATE
        sl = 1
        bs = 2
        precision = "fp32"
        do_compile = False
        r1 = _run_compile_case(
            "cpu_smoke_r16", substrate=sub, split_layer=sl, device=device,
            batch_size=bs, precision=precision, do_compile=do_compile, n_steps=3,
        )
        r2 = _run_compile_case(
            "cpu_smoke_mixed", substrate=sub, split_layer=sl, device=device,
            batch_size=bs, precision=precision, do_compile=do_compile,
            expert_ranks=(32, 16, 16, 16), expert_alphas=(64.0, 32.0, 32.0, 32.0),
            n_steps=3,
        )
        report = {
            "mode": "cpu_smoke",
            "torch_version": torch.__version__,
            "cases": [r1, r2],
            "gate_passed": bool(r1["ok"] and r2["ok"]),
        }
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("verify_t4.py requires CUDA (or pass --cpu-smoke)")
        device = torch.device("cuda")
        sub = cl_train.BASE_SUBSTRATE
        sl = 6
        bs = 4
        precision = "fp16-amp"
        r1 = _run_compile_case(
            "full_fp16_compile_default_r16", substrate=sub, split_layer=sl,
            device=device, batch_size=bs, precision=precision, do_compile=True,
            n_steps=3,
        )
        r2 = _run_compile_case(
            "full_fp16_compile_default_mixed", substrate=sub, split_layer=sl,
            device=device, batch_size=bs, precision=precision, do_compile=True,
            expert_ranks=(32, 16, 16, 16), expert_alphas=(64.0, 32.0, 32.0, 32.0),
            n_steps=3,
        )
        p_tiny = _probe_fullgraph(
            "tiny_fp16_compile_fullgraph", substrate=cl_train.TINY_SUBSTRATE,
            split_layer=1, device=device, batch_size=2, precision=precision,
        )
        p_full = _probe_fullgraph(
            "full_fp16_compile_fullgraph", substrate=sub,
            split_layer=sl, device=device, batch_size=bs, precision=precision,
        )
        report = {
            "mode": "cuda_t4",
            "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "cases": [r1, r2],
            "fullgraph_probes": [p_tiny, p_full],
            "gate_passed": bool(r1["ok"] and r2["ok"]),
        }

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
