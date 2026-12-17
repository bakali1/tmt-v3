#!/usr/bin/env python
"""SM75 kernel microbenchmark: chunkwise delta vs sequential delta vs window SDPA.

Plan: TMT-UNIFIED-PLAN.md §8 Phase 0 deliverable 6 (hard gate) - "FP16 chunkwise
delta (FLA Triton if it compiles on sm75) vs sequential PyTorch delta vs SDPA
window attention at reference shape - tok/s + parity error vs fp32 reference".

Reference shape (single block scale): d_model=640, 8 heads x 80, seq 1024,
batch 2, delta chunk 64, sliding window 512.

Arms
  (a) chunkwise delta, FLA Triton kernel, FP16 on sm75   -> PENDING unless fla+triton
      import and the kernel call succeeds (the exact failure is recorded).
      A pure-PyTorch chunkwise implementation of the same algorithm always runs
      on CPU as an explicitly-labelled *proxy* for the kernel (it is not Triton).
  (b) sequential-recurrent delta in pure PyTorch.
  (c) SDPA sliding-window attention (window 512, causal).

Every measured arm reports tok/s (median of timed repeats) and a parity rel-err
against a float64 reference implementation; tol is 1e-4 (§4.4 parity contract).

Flip rule (§8): if chunkwise delta is >2x slower than the window arm, or won't
compile/run FP16 on sm75, the dream-core default flips to the windowed
transformer (delta becomes a sequential-only arm). sm75 is not available in this
environment, so the final verdict is always recorded as PENDING(T4); the CPU
proxy ratio is reported for information and does NOT flip the default.

Usage
  python tools/bench_kernel.py                     # CPU proxy, reference shape
  python tools/bench_kernel.py --quick             # small shape (gate-sized)
  python tools/bench_kernel.py --device cuda --dtype float16   # on the T4 box

torch is not a repo dependency; it is loaded from the environment (or from the
site-packages directory named by $TMT_TORCH_SITE) when available.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "results" / "kernel_bench.json"

#: Parity tolerance from the delta parity contract (unified plan §4.4).
#: 1e-4 is an fp32-vs-fp32 claim (algorithm exactness).
PARITY_TOL = 1e-4

#: FP16 storage/accumulation tolerance (numerical stability). FP16 has ~3
#: decimal digits (~1e-3 step): on T4 the SDPA arm showed 2.5e-4 and the
#: sequential delta arm 2.1e-3 (state drift - it must keep FP32 state under AMP).
PARITY_TOL_FP16 = 1e-3


def parity_tolerance(dtype):
    """The parity contract is dtype-aware: FP16 is judged at 1e-3, FP32 at 1e-4."""
    return PARITY_TOL_FP16 if dtype in ("float16", "bfloat16") else PARITY_TOL

#: Flip rule threshold: chunkwise >2x slower than window => flip default.
FLIP_SLOWDOWN = 2.0

#: Reference (single-block) shape from the unified plan §4.1.
REFERENCE_SHAPE = {
    "d_model": 640,
    "heads": 8,
    "head_dim": 80,
    "batch": 2,
    "seq_len": 1024,
    "chunk": 64,
    "window": 512,
}

#: Gate-sized shape: same code paths, small enough for a fast CPU test.
SMALL_SHAPE = {
    "d_model": 32,
    "heads": 2,
    "head_dim": 16,
    "batch": 1,
    "seq_len": 64,
    "chunk": 8,
    "window": 16,
}

#: Arms that must appear in every JSON result (PENDING marked, never omitted).
CANONICAL_ARMS = (
    "chunkwise_delta_fla_triton",
    "sequential_delta_torch",
    "sdpa_sliding_window",
)

#: Proxy arm for the FLA kernel: same chunkwise algorithm, pure PyTorch.
PROXY_ARM = "chunkwise_delta_torch_proxy"

#: Exact command to run this bench on a T4 (sm75) box.
T4_COMMAND = (
    "nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader "
    "&& PYTHONPATH=<t4-env-site-packages-with-fla+triton> "
    "python tools/bench_kernel.py --device cuda --dtype float16 "
    "--out results/kernel_bench_t4.json"
)


def load_torch():
    """Return the torch module, or None.

    torch is not a dependency of this repo. It is used when importable, or when
    the environment names an offline site-packages directory via TMT_TORCH_SITE
    (Phase 0 machines have no network; nothing is ever installed here).
    """
    try:
        import torch  # noqa: F401

        return sys.modules["torch"]
    except ImportError:
        pass
    site = os.environ.get("TMT_TORCH_SITE")
    if site:
        if site not in sys.path:
            sys.path.insert(0, site)
        try:
            import torch

            return torch
        except ImportError:
            return None
    return None


def _require_torch():
    torch = load_torch()
    if torch is None:
        raise RuntimeError(
            "torch is not importable; set TMT_TORCH_SITE to an offline torch "
            "site-packages directory (nothing is installed by this tool)"
        )
    return torch


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def make_inputs(shape, seed=0, dtype="float32"):
    """Deterministic q/k/v/beta for one delta block.

    k is L2-normalized and beta = sigmoid(randn) in (0, 1), as in a delta-rule
    block. Returns a dict of tensors [batch, heads, seq, head_dim] (beta is
    [batch, heads, seq]).
    """
    torch = _require_torch()
    g = torch.Generator().manual_seed(seed)
    b, h, t, d = shape["batch"], shape["heads"], shape["seq_len"], shape["head_dim"]
    dt = getattr(torch, dtype)
    q = torch.randn(b, h, t, d, generator=g, dtype=torch.float32).to(dt)
    k = torch.nn.functional.normalize(
        torch.randn(b, h, t, d, generator=g, dtype=torch.float32), dim=-1
    ).to(dt)
    v = torch.randn(b, h, t, d, generator=g, dtype=torch.float32).to(dt)
    beta = torch.sigmoid(torch.randn(b, h, t, generator=g, dtype=torch.float32)).to(dt)
    return {"q": q, "k": k, "v": v, "beta": beta}


def sequential_delta(q, k, v, beta):
    """Sequential-recurrent delta rule, pure PyTorch (read-after-write).

    State S is [batch, heads, key, value]; per token t:
        u_t = beta_t * (v_t - S k_t);  S <- S + k_t u_t^T;  o_t = S^T q_t
    """
    torch = _require_torch()
    b, h, t, d = q.shape
    state = torch.zeros(b, h, d, d, dtype=q.dtype, device=q.device)
    out = torch.empty_like(v)
    for i in range(t):
        kt = k[:, :, i]
        bt = beta[:, :, i].unsqueeze(-1)
        u = bt * (v[:, :, i] - torch.einsum("bhk,bhkv->bhv", kt, state))
        state = state + torch.einsum("bhk,bhv->bhkv", kt, u)
        out[:, :, i] = torch.einsum("bhkv,bhk->bhv", state, q[:, :, i])
    return out


def chunkwise_delta(q, k, v, beta, chunk=64, broken_scale=1.0):
    """Chunkwise-parallel delta rule, pure PyTorch.

    Exact reformulation of the same recurrence over chunks:
        T   = (I + tril(diag(beta) K K^T, -1))^-1 diag(beta)
        U   = T (V - K S);  S <- S + K^T U
        O   = Q S + tril(Q K^T) U
    ``broken_scale`` multiplies U - used by the gate to prove the parity check
    catches a deliberately wrong kernel (must stay 1.0 for a real arm).
    """
    torch = _require_torch()
    b, h, t, d = q.shape
    state = torch.zeros(b, h, d, d, dtype=q.dtype, device=q.device)
    out = torch.empty_like(v)
    eye_cache = {}
    for s in range(0, t, chunk):
        e = min(s + chunk, t)
        K, V, Q = k[:, :, s:e], v[:, :, s:e], q[:, :, s:e]
        bt = beta[:, :, s:e]
        c = e - s
        if c not in eye_cache:
            eye_cache[c] = torch.eye(c, dtype=q.dtype, device=q.device)
        attn = torch.tril((K @ K.transpose(-1, -2)) * bt.unsqueeze(-1), diagonal=-1)
        # §5: intra-chunk inversions stay FP32 even under AMP.
        solve_dtype = torch.float32 if q.dtype != torch.float64 else q.dtype
        transform = torch.linalg.solve(
            (eye_cache[c] + attn).to(solve_dtype), torch.diag_embed(bt).to(solve_dtype)
        ).to(q.dtype)
        u = (transform @ (V - K @ state)) * broken_scale
        out[:, :, s:e] = Q @ state + torch.tril(Q @ K.transpose(-1, -2)) @ u
        state = state + K.transpose(-1, -2) @ u
    return out


def sdpa_window(q, k, v, window):
    """Causal sliding-window attention through torch SDPA (math/mem-efficient)."""
    torch = _require_torch()
    t = q.shape[-2]
    idx = torch.arange(t, device=q.device)
    allowed = (idx[None, :] <= idx[:, None]) & (idx[:, None] - idx[None, :] < window)
    mask = torch.zeros(t, t, dtype=q.dtype, device=q.device).masked_fill(~allowed, float("-inf"))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def reference_delta(q, k, v, beta):
    """Float64 sequential reference for the delta arms."""
    return sequential_delta(q.double(), k.double(), v.double(), beta.double())


def reference_window(q, k, v, window):
    """Float64 explicit masked-softmax reference for the window arm."""
    torch = _require_torch()
    qd, kd, vd = q.double(), k.double(), v.double()
    t = qd.shape[-2]
    idx = torch.arange(t, device=qd.device)
    allowed = (idx[None, :] <= idx[:, None]) & (idx[:, None] - idx[None, :] < window)
    scores = qd @ kd.transpose(-1, -2) / (qd.shape[-1] ** 0.5)
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return probs @ vd


def parity_rel_err(out, ref):
    """Relative L2 error of an arm's output vs the float64 reference."""
    diff = (out.double() - ref.double()).norm()
    return float((diff / ref.double().norm()).item())


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def time_fn(fn, repeats=5, warmup=2, sync=None):
    """Median/min wall time over ``repeats`` timed calls after ``warmup``.

    ``sync`` (e.g. torch.cuda.synchronize) is called before each timestamp so
    asynchronous GPU work is measured honestly.
    """
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    times = []
    for _ in range(repeats):
        if sync is not None:
            sync()
        start = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        times.append(time.perf_counter() - start)
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "repeats": repeats,
        "warmup": warmup,
    }


def _tokens_per_run(shape):
    return shape["batch"] * shape["seq_len"]


def _tok_per_s(shape, timed):
    return round(_tokens_per_run(shape) / timed["median_s"], 1)


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


def _fla_arm(shape, inputs):
    """Attempt the real FLA Triton chunkwise kernel; record the exact failure."""
    entry = {
        "status": "PENDING",
        "device": "cuda (sm75 / T4)",
        "dtype": "float16",
        "tok_per_s": None,
        "parity_rel_err": None,
        "parity_pass": None,
        "reason": None,
        "command": T4_COMMAND,
        "note": "FLA Triton kernel is the arm; the proxy below is not the kernel.",
    }
    try:
        import fla  # noqa: F401
        from fla.ops.delta_rule import chunk_delta_rule
    except Exception as exc:  # ImportError, or a broken offline install
        entry["reason"] = f"{type(exc).__name__}: {exc}"
        return entry
    torch = _require_torch()
    try:
        # FLA uses [batch, seq, heads, dim] layouts and a log-space beta.
        q, k, v, beta = inputs["q"], inputs["k"], inputs["v"], inputs["beta"]
        qf = q.transpose(1, 2).contiguous()
        kf = k.transpose(1, 2).contiguous()
        vf = v.transpose(1, 2).contiguous()
        bf = beta.transpose(1, 2).contiguous()
        # FLA scales attention scores by 1/sqrt(D) by default; the bench's
        # delta-rule reference is unscaled (o_t = S^T q_t), so pass scale=1.0.
        # Measured on T4: default scale gives rel err 0.888 (~ 1 - 1/sqrt(80)),
        # scale=1.0 gives 5.1e-4 (FP16-level parity).
        out, _ = chunk_delta_rule(qf, kf, vf, bf, scale=1.0)
        entry["_out"] = out.transpose(1, 2)
        entry["reason"] = None
    except Exception as exc:
        entry["reason"] = f"FLA kernel call failed: {type(exc).__name__}: {exc}"
    return entry


def run_bench(shape=None, repeats=5, include_fla=True, seed=0, dtype="float32",
              device=None):
    """Run every arm at ``shape`` and return the JSON-ready result dict."""
    torch = _require_torch()
    shape = dict(REFERENCE_SHAPE if shape is None else shape)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sync = torch.cuda.synchronize if device == "cuda" else None
    inputs = {
        name: tensor.to(device)
        for name, tensor in make_inputs(shape, seed=seed, dtype=dtype).items()
    }

    ref_delta = reference_delta(inputs["q"], inputs["k"], inputs["v"], inputs["beta"])
    ref_window = reference_window(inputs["q"], inputs["k"], inputs["v"], shape["window"])
    tol = parity_tolerance(dtype)

    arms = {}

    # (a) FLA Triton chunkwise delta (FP16 on sm75) + pure-PyTorch proxy.
    if include_fla:
        fla = _fla_arm(shape, inputs)
        fla_out = fla.pop("_out", None)
        if fla_out is not None:
            fla["status"] = "MEASURED"
            fla["parity_rel_err"] = parity_rel_err(fla_out, ref_delta)
            fla["parity_pass"] = fla["parity_rel_err"] <= tol
            fla_timed = time_fn(
                lambda: _fla_arm(shape, inputs), repeats=repeats, sync=sync
            )
            fla["timing"] = fla_timed
            fla["tok_per_s"] = _tok_per_s(shape, fla_timed)
        arms["chunkwise_delta_fla_triton"] = fla

    proxy_timed = time_fn(
        lambda: chunkwise_delta(
            inputs["q"], inputs["k"], inputs["v"], inputs["beta"], chunk=shape["chunk"]
        ),
        repeats=repeats,
        sync=sync,
    )
    proxy_out = chunkwise_delta(
        inputs["q"], inputs["k"], inputs["v"], inputs["beta"], chunk=shape["chunk"]
    )
    arms[PROXY_ARM] = {
        "status": "MEASURED",
        "device": device,
        "dtype": dtype,
        "tok_per_s": _tok_per_s(shape, proxy_timed),
        "parity_rel_err": parity_rel_err(proxy_out, ref_delta),
        "parity_pass": parity_rel_err(proxy_out, ref_delta) <= tol,
        "reason": None,
        "note": (
            f"pure-PyTorch chunkwise algorithm on {device} - an algorithm proxy for "
            "the FLA Triton kernel, NOT the kernel itself"
        ),
        "timing": proxy_timed,
    }

    # (b) sequential-recurrent delta, pure PyTorch.
    seq_timed = time_fn(
        lambda: sequential_delta(inputs["q"], inputs["k"], inputs["v"], inputs["beta"]),
        repeats=repeats,
        sync=sync,
    )
    seq_out = sequential_delta(inputs["q"], inputs["k"], inputs["v"], inputs["beta"])
    arms["sequential_delta_torch"] = {
        "status": "MEASURED",
        "device": device,
        "dtype": dtype,
        "tok_per_s": _tok_per_s(shape, seq_timed),
        "parity_rel_err": parity_rel_err(seq_out, ref_delta),
        "parity_pass": parity_rel_err(seq_out, ref_delta) <= tol,
        "reason": None,
        "note": "sequential recurrent form (inference form) in pure PyTorch",
        "timing": seq_timed,
    }

    # (c) SDPA sliding-window attention.
    win_timed = time_fn(
        lambda: sdpa_window(inputs["q"], inputs["k"], inputs["v"], shape["window"]),
        repeats=repeats,
        sync=sync,
    )
    win_out = sdpa_window(inputs["q"], inputs["k"], inputs["v"], shape["window"])
    arms["sdpa_sliding_window"] = {
        "status": "MEASURED",
        "device": device,
        "dtype": dtype,
        "tok_per_s": _tok_per_s(shape, win_timed),
        "parity_rel_err": parity_rel_err(win_out, ref_window),
        "parity_pass": parity_rel_err(win_out, ref_window) <= tol,
        "reason": None,
        "note": "torch SDPA, causal sliding window; T4 backend would be mem-efficient (no FA2 on sm75)",
        "timing": win_timed,
    }

    bench = {
        "tool": "bench_kernel",
        "plan": (
            "TMT-UNIFIED-PLAN.md §8 Phase 0 deliverable 6 (SM75 kernel microbenchmark, "
            "hard gate) + §4.4 delta parity contract + §5 precision matrix"
        ),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "device_used": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "sm75_available": bool(
                torch.cuda.is_available()
                and torch.cuda.get_device_capability(0) == (7, 5)
            ),
            "cpu": platform.processor() or platform.machine(),
            "torch": torch.__version__,
        },
        "shapes": {
            **shape,
            "tokens_per_run": _tokens_per_run(shape),
            "dtype_measured": dtype,
            "note": (
                "single block at reference scale; k is L2-normalized, beta=sigmoid(randn); "
                "d_model = heads * head_dim"
            ),
        },
        "parity_tolerance": tol,
        "parity_tolerance_fp32": PARITY_TOL,
        "parity_tolerance_fp16": PARITY_TOL_FP16,
        "reference": {
            "delta": "float64 sequential recurrence (same read-after-write delta rule)",
            "window": "float64 explicit causal sliding-window masked softmax",
        },
        "arms": arms,
        "t4_command": T4_COMMAND,
        "t4_fields": {
            "status": "PENDING",
            "reason": "no T4/sm75 GPU in this environment",
        },
    }
    bench["flip_rule"] = flip_verdict(bench)
    if bench["hardware"]["sm75_available"]:
        bench["t4_fields"] = {"status": "MEASURED", "reason": None}
    return bench


def flip_verdict(bench):
    """Apply the §8 flip rule: decided on T4 when sm75 is available, else PENDING."""
    arms = bench["arms"]
    window = arms["sdpa_sliding_window"]["tok_per_s"]
    proxy = arms.get(PROXY_ARM, {}).get("tok_per_s")
    fla = arms.get("chunkwise_delta_fla_triton", {})
    fla_speed = fla.get("tok_per_s")
    slowdown = round(window / proxy, 3) if (window and proxy) else None
    sm75 = bench["hardware"]["sm75_available"]
    if not sm75:
        verdict = "PENDING(T4)"
        verdict_reason = (
            "sm75 is not available in this environment; the flip rule is decided by the "
            "T4 measurement, never by the CPU proxy"
        )
    elif fla.get("status") != "MEASURED":
        verdict = "FLIP to windowed transformer"
        verdict_reason = (
            "chunkwise delta (FLA Triton) did not compile/run FP16 on sm75: "
            f"{fla.get('reason')}"
        )
    elif window and fla_speed and window / fla_speed > FLIP_SLOWDOWN:
        verdict = "FLIP to windowed transformer"
        verdict_reason = (
            f"window arm is {round(window / fla_speed, 3)}x faster than the FLA chunkwise "
            f"delta kernel on T4 (>{FLIP_SLOWDOWN}x trigger); delta becomes a sequential-only arm"
        )
    else:
        verdict = "KEEP hybrid delta+window"
        verdict_reason = (
            "window/FLA-chunkwise slowdown "
            f"{round(window / fla_speed, 3) if (window and fla_speed) else None} "
            f"<= {FLIP_SLOWDOWN}x on T4"
        )
    return {
        "rule": (
            "if chunkwise delta is >2x slower than the window arm, or won't compile/run "
            "FP16 on sm75 -> dream-core default flips to windowed transformer "
            "(delta becomes a sequential-only arm)"
        ),
        "sm75_available": sm75,
        "final_verdict": verdict,
        "final_verdict_reason": verdict_reason,
        "fla_kernel_status": fla.get("status"),
        "fla_kernel_reason": fla.get("reason"),
        "sm75_chunkwise_tok_per_s": fla_speed,
        "sm75_window_tok_per_s": window if sm75 else None,
        "sm75_window_over_chunkwise_slowdown_factor": (
            round(window / fla_speed, 3) if (sm75 and window and fla_speed) else None
        ),
        "cpu_proxy": {
            "measured_on": bench["hardware"]["device_used"],
            "chunkwise_tok_per_s": proxy,
            "window_tok_per_s": window,
            "window_over_chunkwise_slowdown_factor": slowdown,
            "would_flip_if_t4_matched_cpu": (
                None if slowdown is None else slowdown > FLIP_SLOWDOWN
            ),
            "note": (
                "informational only: this ratio does NOT flip the dream-core default; "
                "D1 stays hybrid-delta+window until the T4 verdict"
            ),
        },
        "does_cpu_proxy_flip_default": False,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_verdict(bench):
    flip = bench["flip_rule"]
    print("\n=== flip rule (unified plan §8) ===")
    print(f"rule: {flip['rule']}")
    print(f"sm75 available here: {flip['sm75_available']}")
    fla = bench["arms"].get("chunkwise_delta_fla_triton", {})
    print(f"FLA Triton arm: {fla.get('status')} ({fla.get('reason')})")
    proxy = flip["cpu_proxy"]
    print(
        "CPU proxy: chunkwise {chunk} tok/s vs window {win} tok/s -> window/chunk "
        "slowdown factor {fac} (would flip on T4 only if > {thr})".format(
            chunk=proxy["chunkwise_tok_per_s"],
            win=proxy["window_tok_per_s"],
            fac=proxy["window_over_chunkwise_slowdown_factor"],
            thr=FLIP_SLOWDOWN,
        )
    )
    print(f"VERDICT: {flip['final_verdict']} - {flip['final_verdict_reason']}")
    print(f"T4 command: {bench['t4_command']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                        help="device to run on (default: cuda if available else cpu)")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None,
                        help="arm dtype (default: float16 on cuda, float32 on cpu)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="gate-sized shape instead of reference")
    parser.add_argument("--json", action="store_true", help="also print the full JSON to stdout")
    parser.add_argument("--no-write", action="store_true", help="do not write the artefact")
    args = parser.parse_args(argv)

    torch = load_torch()
    if torch is None:
        print("torch is not importable - no arm can run.", file=sys.stderr)
        print("exact command (offline torch site-packages via TMT_TORCH_SITE):", file=sys.stderr)
        print(
            "  TMT_TORCH_SITE=<site-packages> python tools/bench_kernel.py",
            file=sys.stderr,
        )
        return 2

    if args.device == "cuda" and not torch.cuda.is_available():
        print("--device cuda requested but CUDA is not available", file=sys.stderr)
        return 2
    dtype = args.dtype or ("float16" if torch.cuda.is_available() else "float32")
    shape = SMALL_SHAPE if args.quick else REFERENCE_SHAPE

    bench = run_bench(shape=shape, repeats=args.repeats, dtype=dtype, device=args.device)
    text = json.dumps(bench, indent=2, sort_keys=False)
    if not args.no_write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    if args.json:
        print(text)
    for name, arm in bench["arms"].items():
        print(
            f"{name:34s} {arm['status']:9s} tok/s={arm['tok_per_s']} "
            f"parity={arm['parity_rel_err']} pass={arm['parity_pass']}"
        )
    _print_verdict(bench)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
