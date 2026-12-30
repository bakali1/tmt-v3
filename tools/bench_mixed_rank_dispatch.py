#!/usr/bin/env python
"""CPU-only parity + timing fixture for mixed-rank Adapter-MoE dispatch.

Scope: tiny synthetic ``ArmModel`` on CPU, single thread, FP32, deterministic
seeds.  This is a dispatch-overhead fixture, NOT a T4 training benchmark: it
cannot measure absolute GPU/runtime speedup for Arm 4 T2/T3.

The same script can exercise any checkout's ``src/tmt3`` via ``--source-root``
(e.g. a clean ``origin/main`` export) so before/after parity and timing are
produced by one harness:

  # baseline (clean base checkout)
  python tools/bench_mixed_rank_dispatch.py \
      --source-root /tmp/tmt-base \
      --parity-out /tmp/mixed_parity_base.pt | tee /tmp/bench_base.json

  # optimized branch, compared bit-for-bit against the base dump
  python tools/bench_mixed_rank_dispatch.py \
      --source-root . \
      --compare-parity /tmp/mixed_parity_base.pt | tee /tmp/bench_opt.json

Timing excludes batch construction and uses ``time.perf_counter`` around
zero_grad + forward + CE loss + backward.  ``--compile`` reports dynamo graph
break / unique-graph / steady-state recompile counters.  ``--check-frozen``
verifies locked-slot immutability and parameter ``data_ptr`` stability through
an AdamW step using the same protect/zero/restore contract as training.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _parse_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.replace(",", " ").split())


def _parse_floats(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.replace(",", " ").split())


def _counter_snapshot() -> dict[str, dict[str, int]]:
    import torch

    counters = torch._dynamo.utils.counters
    out: dict[str, dict[str, int]] = {}
    for key, value in counters.items():
        if hasattr(value, "items"):
            out[str(key)] = {str(k): int(v) for k, v in value.items()}
    return out


def _graph_break_total(snapshot: dict[str, dict[str, int]]) -> int:
    break_counter = snapshot.get("graph_break", {})
    return int(sum(break_counter.values()))


def _build(args):
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from tmt3.cl import train as cl_train
    from tmt3.moe import experts as moe_experts
    from tmt3.train import pretrain

    sub = dict(cl_train.TINY_SUBSTRATE)
    sub.update(
        {
            "d_model": int(args.d_model),
            "d_ff": int(args.d_ff),
            "n_layers": int(args.n_layers),
            "window": int(args.window),
            "chunk": int(args.chunk),
            "n_heads": int(args.n_heads),
            "seq_len": int(args.seq_len),
        }
    )
    pcfg = cl_train.build_pretrain_config(
        substrate=sub,
        seq_len=int(args.seq_len),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        out_dir="/tmp/tmt_bench_mixed_rank_dispatch",
        precision="fp32",
    )
    ranks = _parse_ints(args.ranks)
    if args.alphas:
        alphas = _parse_floats(args.alphas)
    else:
        base_scale = float(args.base_alpha) / float(args.base_rank)
        alphas = tuple(base_scale * float(rank) for rank in ranks)
    if len(alphas) != len(ranks):
        raise ValueError("--alphas length must match --ranks")
    torch.manual_seed(int(args.seed))
    model = pretrain.ArmModel(pcfg)
    cfg = moe_experts.ExpertConfig(
        n_experts=len(ranks),
        max_experts=len(ranks),
        rank=int(args.base_rank),
        alpha=float(args.base_alpha),
        expert_ranks=ranks,
        expert_alphas=alphas,
        routing="oracle",
        top_k=1,
        split_layer=int(args.split_layer),
        seed=int(args.seed),
    )
    stack = moe_experts.attach_adapter_moe(model, cfg)
    model.train()
    return model, stack, ranks, alphas


def _make_batches(args, count: int, seed: int):
    import torch

    generator = torch.Generator().manual_seed(int(seed))
    batches = []
    for _ in range(int(count)):
        ids = torch.randint(
            0,
            int(args.vocab),
            (int(args.batch_size), int(args.seq_len)),
            generator=generator,
        )
        targets = torch.randint(
            0,
            int(args.vocab),
            (int(args.batch_size), int(args.seq_len)),
            generator=generator,
        )
        batches.append((ids, targets))
    return batches


def _run_step(model, stack, ids, targets, route: int) -> float:
    import torch.nn.functional as F

    stack.set_label_policy(int(route))
    model.zero_grad(set_to_none=True)
    logits = model(ids)
    loss = F.cross_entropy(
        logits.reshape(-1, int(logits.shape[-1])), targets.reshape(-1)
    )
    loss.backward()
    return float(loss.detach())


def _parameter_specs(model):
    return [
        [
            str(name),
            list(param.shape),
            str(param.dtype),
            bool(param.requires_grad),
        ]
        for name, param in model.named_parameters()
    ]


def _capture_parity(model, stack, args, ranks, alphas):
    import torch
    import torch.nn.functional as F

    routes = _parse_ints(args.parity_routes)
    payload = {
        "source_root": str(args.source_root),
        "ranks": list(ranks),
        "alphas": list(alphas),
        "parameter_specs": _parameter_specs(model),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "expert_parameter_count": int(stack.expert_parameter_count()),
        "routes": {},
    }
    for route in routes:
        generator = torch.Generator().manual_seed(int(args.parity_seed))
        ids = torch.randint(
            0,
            int(args.vocab),
            (int(args.batch_size), int(args.seq_len)),
            generator=generator,
        )
        targets = torch.randint(
            0,
            int(args.vocab),
            (int(args.batch_size), int(args.seq_len)),
            generator=generator,
        )
        stack.set_label_policy(int(route))
        model.zero_grad(set_to_none=True)
        logits = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, int(logits.shape[-1])), targets.reshape(-1))
        loss.backward()
        grads = {}
        grad_none = []
        for name, param in model.named_parameters():
            if param.grad is None:
                grad_none.append(str(name))
            else:
                grads[str(name)] = param.grad.detach().clone()
        payload["routes"][str(int(route))] = {
            "loss": loss.detach().clone(),
            "logits": logits.detach().clone(),
            "grads": grads,
            "grad_none": sorted(grad_none),
        }
    return payload


def _tensor_max_abs_diff(left, right) -> float:
    if tuple(left.shape) != tuple(right.shape):
        return float("inf")
    if left.numel() == 0:
        return 0.0
    return float((left.detach().float() - right.detach().float()).abs().max().item())


def _compare_parity(reference, current) -> dict:
    report: dict = {
        "parameter_specs_equal": (
            reference.get("parameter_specs") == current.get("parameter_specs")
        ),
        "parameter_count_equal": (
            reference.get("parameter_count") == current.get("parameter_count")
        ),
        "expert_parameter_count_equal": (
            reference.get("expert_parameter_count")
            == current.get("expert_parameter_count")
        ),
        "route_keys_equal": (
            sorted(reference.get("routes", {}))
            == sorted(current.get("routes", {}))
        ),
        "routes": {},
    }
    worst_loss = 0.0
    worst_logits = 0.0
    worst_grad = 0.0
    missing = []
    extra = []
    mismatched_grads = []
    for route in sorted(set(reference.get("routes", {})) | set(current.get("routes", {}))):
        ref = reference.get("routes", {}).get(route)
        cur = current.get("routes", {}).get(route)
        if ref is None or cur is None:
            continue
        loss_diff = _tensor_max_abs_diff(ref["loss"], cur["loss"])
        logits_diff = _tensor_max_abs_diff(ref["logits"], cur["logits"])
        ref_grads = ref["grads"]
        cur_grads = cur["grads"]
        route_missing = sorted(set(ref_grads) - set(cur_grads))
        route_extra = sorted(set(cur_grads) - set(ref_grads))
        missing.extend(f"{route}:{name}" for name in route_missing)
        extra.extend(f"{route}:{name}" for name in route_extra)
        grad_diff = 0.0
        for name in sorted(set(ref_grads) & set(cur_grads)):
            diff = _tensor_max_abs_diff(ref_grads[name], cur_grads[name])
            if diff != 0.0:
                mismatched_grads.append({"route": route, "name": name, "max_abs_diff": diff})
            grad_diff = max(grad_diff, diff)
        route_report = {
            "loss_max_abs_diff": loss_diff,
            "logits_max_abs_diff": logits_diff,
            "grad_max_abs_diff": grad_diff,
            "grad_none_equal": sorted(ref.get("grad_none", [])) == sorted(cur.get("grad_none", [])),
            "missing_grads": route_missing,
            "extra_grads": route_extra,
        }
        report["routes"][route] = route_report
        worst_loss = max(worst_loss, loss_diff)
        worst_logits = max(worst_logits, logits_diff)
        worst_grad = max(worst_grad, grad_diff)
    report["loss_max_abs_diff"] = worst_loss
    report["logits_max_abs_diff"] = worst_logits
    report["grad_max_abs_diff"] = worst_grad
    report["missing_grads"] = missing
    report["extra_grads"] = extra
    report["grad_none_equal_all"] = all(
        entry.get("grad_none_equal", False) for entry in report["routes"].values()
    )
    report["bit_exact"] = bool(
        report["parameter_specs_equal"]
        and report["parameter_count_equal"]
        and report["expert_parameter_count_equal"]
        and report["route_keys_equal"]
        and not missing
        and not extra
        and not mismatched_grads
        and report["grad_none_equal_all"]
        and worst_loss == 0.0
        and worst_logits == 0.0
        and worst_grad == 0.0
    )
    report["mismatched_grads_sample"] = mismatched_grads[:10]
    return report


def _benchmark(args, ranks, alphas):
    import torch

    model, stack, ranks, alphas = _build(args)
    total_batches = int(args.warmup) + int(args.steps)
    batches = _make_batches(args, total_batches, int(args.seed) + 1000)
    result = {}
    for route in _parse_ints(args.timing_routes):
        for index in range(int(args.warmup)):
            ids, targets = batches[index]
            _run_step(model, stack, ids, targets, int(route))
        times = []
        last_loss = None
        for index in range(int(args.warmup), total_batches):
            ids, targets = batches[index]
            t0 = time.perf_counter()
            last_loss = _run_step(model, stack, ids, targets, int(route))
            times.append(time.perf_counter() - t0)
        ordered = sorted(times)
        result[str(int(route))] = {
            "times_s": times,
            "steps": len(times),
            "median_s": statistics.median(times),
            "mean_s": statistics.mean(times),
            "min_s": min(times),
            "max_s": max(times),
            "total_timed_s": sum(times),
            "last_loss": last_loss,
        }
    return result, {
        "ranks": list(ranks),
        "alphas": list(alphas),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "expert_parameter_count": int(stack.expert_parameter_count()),
        "mode": "cpu-single-thread-fp32-synthetic",
    }


def _compile_check(args, ranks, alphas):
    import torch
    import torch.nn.functional as F

    model, stack, ranks, alphas = _build(args)
    route = _parse_ints(args.timing_routes)[0]
    stack.set_label_policy(int(route))
    ids, targets = _make_batches(args, 1, int(args.seed) + 2000)[0]
    torch._dynamo.reset()
    compiled = torch.compile(model, mode=str(args.compile_mode))
    snapshots = []
    for _ in range(3):
        compiled.zero_grad(set_to_none=True)
        logits = compiled(ids)
        loss = F.cross_entropy(logits.reshape(-1, int(logits.shape[-1])), targets.reshape(-1))
        loss.backward()
        snapshots.append(_counter_snapshot())
    for _ in range(2):
        compiled.zero_grad(set_to_none=True)
        logits = compiled(ids)
        loss = F.cross_entropy(logits.reshape(-1, int(logits.shape[-1])), targets.reshape(-1))
        loss.backward()
    final = _counter_snapshot()
    steady = snapshots[-1]
    def _get(snap, section, key):
        return int(snap.get(section, {}).get(key, 0))
    return {
        "mode": str(args.compile_mode),
        "first_run_counters": snapshots[0],
        "third_run_counters": steady,
        "final_counters": final,
        "graph_breaks_total": _graph_break_total(final),
        "unique_graphs_total": _get(final, "stats", "unique_graphs"),
        "frames_total": _get(final, "frames", "total"),
        "frames_ok": _get(final, "frames", "ok"),
        "aot_autograd_total": _get(final, "aot_autograd", "total"),
        "aot_autograd_ok": _get(final, "aot_autograd", "ok"),
        "steady_state_new_unique_graphs": (
            _get(final, "stats", "unique_graphs")
            - _get(steady, "stats", "unique_graphs")
        ),
        "steady_state_new_frames": (
            _get(final, "frames", "total") - _get(steady, "frames", "total")
        ),
        "final_loss": float(loss.detach()),
    }


def _state_equal(left: dict, right: dict) -> bool:
    import torch

    if sorted(left) != sorted(right):
        return False
    return all(bool(torch.equal(left[key], right[key])) for key in left)


def _state_max_diff(left: dict, right: dict) -> float:
    worst = 0.0
    for key in sorted(set(left) & set(right)):
        worst = max(worst, _tensor_max_abs_diff(left[key], right[key]))
    return worst


def _frozen_check(args, ranks, alphas):
    import torch
    import torch.nn.functional as F

    model, stack, ranks, alphas = _build(args)
    frozen = _parse_ints(args.frozen_slots)
    unlocked = int(args.frozen_route)
    for expert in frozen:
        if not 0 <= expert < len(ranks):
            raise ValueError(f"frozen slot {expert} outside [0, {len(ranks)})")
        if expert == unlocked:
            raise ValueError("frozen slots must not include the unlocked route")
    # Non-zero adapter B so frozen-state immutability is non-trivial.
    with torch.no_grad():
        generator = torch.Generator().manual_seed(int(args.seed) + 3000)
        for name, param in stack.named_parameters():
            if "_B" in name:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
    pointers_before = {
        str(name): int(param.data_ptr())
        for name, param in model.named_parameters()
    }
    snapshots = {expert: stack.export_expert_state(expert) for expert in frozen}
    unlocked_before = stack.export_expert_state(unlocked)
    trainable = [
        param for name, param in model.named_parameters()
        if name.startswith("moe.") and param.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable, lr=float(args.frozen_lr), betas=(0.9, 0.95), weight_decay=0.01
    )
    batches = _make_batches(args, 1, int(args.seed) + 3001)
    ids, targets = batches[0]
    loss = None
    zeroed = 0
    for _ in range(2):
        stack.set_label_policy(unlocked)
        model.zero_grad(set_to_none=True)
        logits = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, int(logits.shape[-1])), targets.reshape(-1))
        loss.backward()
        zeroed = stack.zero_locked_grads(frozen)
        stack.protect_unselected(
            optimizer, selected={unlocked}, locked=set(frozen)
        )
        try:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
        finally:
            stack.restore_unselected(optimizer)
    frozen_report = {}
    all_bit_equal = True
    worst_diff = 0.0
    for expert in frozen:
        after = stack.export_expert_state(expert)
        equal = _state_equal(snapshots[expert], after)
        diff = _state_max_diff(snapshots[expert], after)
        frozen_report[str(expert)] = {"bit_equal": equal, "max_abs_diff": diff}
        all_bit_equal = all_bit_equal and equal
        worst_diff = max(worst_diff, diff)
    unlocked_after = stack.export_expert_state(unlocked)
    unlocked_changed = _state_max_diff(unlocked_before, unlocked_after) > 0.0
    pointers_after = {
        str(name): int(param.data_ptr())
        for name, param in model.named_parameters()
    }
    return {
        "frozen_slots": list(frozen),
        "unlocked_route": unlocked,
        "zeroed_grad_rows": int(zeroed),
        "frozen_states": frozen_report,
        "frozen_all_bit_equal": bool(all_bit_equal),
        "frozen_max_abs_diff": worst_diff,
        "unlocked_changed": bool(unlocked_changed),
        "data_ptr_unchanged": pointers_before == pointers_after,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "expert_parameter_count": int(stack.expert_parameter_count()),
        "final_loss": None if loss is None else float(loss.detach()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--ranks", default="32,16,16,16")
    parser.add_argument("--alphas", default="")
    parser.add_argument("--base-rank", type=int, default=16)
    parser.add_argument("--base-alpha", type=float, default=32.0)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--split-layer", type=int, default=2)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timing-routes", default="0,2")
    parser.add_argument("--parity-routes", default="0,1,2,3")
    parser.add_argument("--parity-seed", type=int, default=7)
    parser.add_argument("--parity-out", default="")
    parser.add_argument("--compare-parity", default="")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--check-frozen", action="store_true")
    parser.add_argument("--frozen-slots", default="0,1,3")
    parser.add_argument("--frozen-route", type=int, default=2)
    parser.add_argument("--frozen-lr", type=float, default=1e-3)
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args(argv)

    source_root = Path(args.source_root).resolve()
    src = str(source_root / "src")
    if src in sys.path:
        sys.path.remove(src)
    sys.path.insert(0, src)

    import torch  # noqa: F401  (imported after sys.path setup)

    payload_out: dict = {
        "source_root": str(source_root),
        "torch_version": getattr(torch, "__version__", "unknown"),
    }
    model, stack, ranks, alphas = _build(args)
    if args.parity_out or args.compare_parity:
        parity = _capture_parity(model, stack, args, ranks, alphas)
        payload_out["parity_summary"] = {
            "routes": sorted(parity["routes"]),
            "parameter_count": parity["parameter_count"],
            "expert_parameter_count": parity["expert_parameter_count"],
        }
        if args.parity_out:
            torch.save(parity, args.parity_out)
            payload_out["parity_out"] = str(args.parity_out)
        if args.compare_parity:
            reference = torch.load(
                args.compare_parity, map_location="cpu", weights_only=False
            )
            compare = _compare_parity(reference, parity)
            payload_out["parity_compare"] = compare

    if not args.no_benchmark:
        timings, metadata = _benchmark(args, ranks, alphas)
        payload_out["benchmark"] = timings
        payload_out["metadata"] = metadata
    if args.compile:
        payload_out["compile"] = _compile_check(args, ranks, alphas)
    if args.check_frozen:
        payload_out["frozen_check"] = _frozen_check(args, ranks, alphas)

    compare = payload_out.get("parity_compare")
    print(json.dumps(payload_out, indent=2, sort_keys=True))
    if compare is not None and not compare.get("bit_exact", False):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
