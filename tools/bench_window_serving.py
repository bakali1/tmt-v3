#!/usr/bin/env python
"""Window arm serving benchmark: value-cache baseline vs ring-buffer decode.

Measures the FP32 stateful-cache decode path of the ``window`` arm at the
locked serving shape (d_model 640, 12 layers, window 512, 8 heads) with the
same protocol as ``run_bakeoff.py --measure-inference --decode-mode
stateful_cache``:

* prefill is timed separately and excluded from tok/s and p99;
* tok/s counts generated decode tokens only, p99 is the nearest-rank p99 of
  the per-token latencies (with 32 tokens x 3 repeats = 96 samples the p99 is
  the maximum sample, exactly like the bake-off);
* every step is wall-clocked around a device synchronize, so GPU async work is
  never hidden.

Two loops are compared on the same prompt and the same fed token sequence:

    baseline   tmt3.core.decode.prefill + step (immutable value KV cache:
               torch.cat + window mask every step)
    optimized  tmt3.core.decode.serving_prefill + serving_step (window layers
               append to a preallocated ring workspace, no per-step cat/copy)

Parity is the max abs logit difference of the optimized loop against the
baseline loop for the identical token stream (the fp32 §4.4 band is 1e-4).

Usage (offline CPU torch via TMT_TORCH_SITE, or any CUDA torch):

    python tools/bench_window_serving.py --mode both
    python tools/bench_window_serving.py --mode both --device cuda --json out.json

The tool is standalone: it writes nothing unless --json is passed and does not
touch the bake-off artefacts.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from tmt3.core import decode
from tmt3.train import pretrain


def _torch_or_raise():
    torch = decode.torch
    if torch is None:
        raise SystemExit(
            "torch is not importable; set TMT_TORCH_SITE to an offline torch "
            "site-packages or install torch"
        )
    return torch


def _p99_nearest_rank(values) -> float:
    """Nearest-rank p99, identical to run_bakeoff._p99_nearest_rank."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("no latency samples")
    rank = max(1, math.ceil(0.99 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _build_model(torch, args, device):
    cfg = pretrain.PretrainConfig(
        arm="window",
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        window=args.window,
        chunk=args.chunk,
        seq_len=max(args.prompt_len, args.window),
        batch_size=1,
        extras={"n_heads": args.n_heads},
    )
    torch.manual_seed(args.seed)
    model = pretrain.ArmModel(cfg).to(device)
    model.eval()
    return model


def _measure(torch, model, prompt, feed, args, device, mode: str) -> dict:
    """Run one decode loop; return timings and last-position logits.

    ``feed`` is the exact token sequence fed to the step loop (one [B, 1]
    tensor per generated token), so both modes see identical inputs; replaying
    a varied stream keeps the parity comparison meaningful (greedy on an
    untrained model repeats one token).
    """
    if mode == "baseline":
        prefill_fn, step_fn = decode.prefill, decode.step
    elif mode == "optimized":
        prefill_fn, step_fn = decode.serving_prefill, decode.serving_step
    else:  # pragma: no cover - argparse choices
        raise ValueError(mode)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    latencies: list[float] = []
    prefill_ms: list[float] = []
    prefill_logits = None
    step_logits = []
    with torch.no_grad():
        # Untimed warmup: first CUDA call pays context/kernel-load cost and
        # must never be billed to the prefill number.
        warm_logits, warm_state = prefill_fn(model, prompt)
        warm_id = torch.argmax(warm_logits[:, -1, :], dim=-1, keepdim=True)
        for _ in range(2):
            warm_logits, warm_state = step_fn(model, warm_id, warm_state)
            warm_id = torch.argmax(warm_logits[:, -1, :], dim=-1, keepdim=True)
        for repeat in range(args.repeats):
            sync()
            started = time.perf_counter()
            logits, state = prefill_fn(model, prompt)
            sync()
            prefill_ms.append((time.perf_counter() - started) * 1000.0)
            if repeat == 0:
                prefill_logits = logits[:, -1, :].detach().cpu()
            for index in range(args.gen_tokens):
                next_id = feed[index]
                sync()
                started = time.perf_counter()
                logits, state = step_fn(model, next_id, state)
                sync()
                latencies.append((time.perf_counter() - started) * 1000.0)
                if repeat == 0:
                    step_logits.append(logits[:, -1, :].detach().cpu())
    return {
        "mode": mode,
        "latencies": latencies,
        "prefill_ms": prefill_ms,
        "prompt_len": int(prompt.shape[1]),
        "prefill_logits": prefill_logits,
        "step_logits": step_logits,
    }


def _summarize(samples: dict) -> dict:
    """Aggregate raw latency/prefill samples into the reported metrics."""
    latencies = samples["latencies"]
    prefill_ms = samples["prefill_ms"]
    decode_s = sum(latencies) / 1000.0
    return {
        "mode": samples["mode"],
        "generated_tokens": len(latencies),
        "decode_s": decode_s,
        "inference_tok_s": len(latencies) / decode_s if decode_s > 0 else None,
        "inference_p99_ms": _p99_nearest_rank(latencies),
        "latency_ms_mean": sum(latencies) / len(latencies),
        "prefill_ms_mean": sum(prefill_ms) / len(prefill_ms),
        "prefill_tok_s": (
            1000.0 * samples["prompt_len"] / (sum(prefill_ms) / len(prefill_ms))
        ),
    }


def _max_abs_diff(a, b) -> float:
    return float((a - b).abs().max()) if a.numel() else 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark the window arm's stateful-cache serving decode: "
        "value-cache baseline vs ring-buffer optimized."
    )
    parser.add_argument("--mode", choices=("baseline", "optimized", "both"), default="both")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--d-model", type=int, default=640)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--d-ff", type=int, default=1280)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--prompt-len", type=int, default=16)
    parser.add_argument("--gen-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="interleaved measurement rounds (alternating mode order); "
        "latencies aggregate across rounds",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None, help="write the record here")
    args = parser.parse_args(argv)

    torch = _torch_or_raise()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    if args.repeats < 1 or args.gen_tokens < 1 or args.rounds < 1:
        raise SystemExit("--repeats, --gen-tokens and --rounds must be >= 1")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    model = _build_model(torch, args, device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    vocab = int(model.frontend.vocab_size())
    prompt = torch.randint(0, vocab, (1, args.prompt_len), generator=generator).to(device)

    modes = ("baseline", "optimized") if args.mode == "both" else (args.mode,)
    samples: dict[str, dict] = {}
    feed_generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    feed = [
        torch.randint(0, vocab, (1, 1), generator=feed_generator).to(device)
        for _ in range(args.gen_tokens)
    ]
    first_logits = {}
    # Interleaved rounds with alternating order: a shared machine's CPU
    # contention then hits both modes alike instead of whichever ran second.
    for round_index in range(args.rounds):
        order = modes if round_index % 2 == 0 else tuple(reversed(modes))
        for mode in order:
            record = _measure(torch, model, prompt, feed, args, device, mode)
            if mode not in first_logits:
                first_logits[mode] = record
            if mode not in samples:
                samples[mode] = {
                    "mode": mode,
                    "latencies": [],
                    "prefill_ms": [],
                    "prompt_len": record["prompt_len"],
                }
            samples[mode]["latencies"].extend(record["latencies"])
            samples[mode]["prefill_ms"].extend(record["prefill_ms"])
    records = {mode: _summarize(samples[mode]) for mode in modes}

    parity = {}
    if "baseline" in records and "optimized" in records:
        base, opt = first_logits["baseline"], first_logits["optimized"]
        parity = {
            "prefill_max_abs_diff": _max_abs_diff(
                base["prefill_logits"], opt["prefill_logits"]
            ),
            "step_max_abs_diff": max(
                _max_abs_diff(a, b)
                for a, b in zip(base["step_logits"], opt["step_logits"], strict=True)
            ),
            "tolerance": 1e-4,
        }
        parity["pass"] = bool(
            parity["prefill_max_abs_diff"] <= parity["tolerance"]
            and parity["step_max_abs_diff"] <= parity["tolerance"]
        )

    print(
        f"window serving: d_model={args.d_model} n_layers={args.n_layers} "
        f"window={args.window} heads={args.n_heads} prompt={args.prompt_len} "
        f"gen={args.gen_tokens} repeats={args.repeats} rounds={args.rounds} "
        f"device={device.type} dtype=float32"
    )
    header = (
        f"{'mode':<10}{'tok/s':>10}{'p99 ms':>10}{'mean ms':>10}"
        f"{'prefill ms':>12}{'prefill tok/s':>15}"
    )
    print(header)
    for mode in modes:
        record = records[mode]
        print(
            f"{mode:<10}{record['inference_tok_s']:>10.2f}"
            f"{record['inference_p99_ms']:>10.2f}{record['latency_ms_mean']:>10.2f}"
            f"{record['prefill_ms_mean']:>12.2f}{record['prefill_tok_s']:>15.1f}"
        )
    if "baseline" in records and "optimized" in records:
        speedup = (
            records["optimized"]["inference_tok_s"]
            / records["baseline"]["inference_tok_s"]
        )
        print(f"decode speedup: {speedup:.3f}x")
        print(
            f"parity: prefill max abs {parity['prefill_max_abs_diff']:.3e}, "
            f"step max abs {parity['step_max_abs_diff']:.3e} "
            f"(tol {parity['tolerance']:g}) -> {'PASS' if parity['pass'] else 'FAIL'}"
        )
    if device.type == "cuda":
        vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        print(f"peak vram: {vram_mb:.1f} MB")

    if args.json is not None:
        record = {
            "device": device.type,
            "dtype": "float32",
            "shape": {
                "d_model": args.d_model,
                "n_layers": args.n_layers,
                "d_ff": args.d_ff,
                "window": args.window,
                "n_heads": args.n_heads,
                "prompt_len": args.prompt_len,
                "gen_tokens": args.gen_tokens,
                "repeats": args.repeats,
            },
            "modes": {
                mode: {
                    key: value
                    for key, value in records[mode].items()
                    if key not in ("prefill_logits", "step_logits")
                }
                for mode in modes
            },
            "parity": parity or None,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
