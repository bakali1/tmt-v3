"""Benchmark order-8 n-gram baseline speedup and T0 -> after_T1 cache reuse.

Run on one CPU worker with the repository environment::

    PYTHONPATH=src python tools/bench_ce_ngram_cache.py

Measures:
  1. Legacy repeated-stage memo reuse (64 KiB train, 4 stages x 3 slices).
  2. Cold 21-slice x 20k scoring against 64 KiB and 1 MiB train bytes:
     ``3ff68a86`` reference ``order8_nll`` vs current single-pass frozen table
     cache, checking exact IEEE-754 float64 parity (``max_abs_diff == 0.0``).
  3. Warm ``T0`` -> ``after_T1`` cache round-trip via
     ``export_ngram_cache`` / ``import_ngram_cache`` verifying 0 underlying
     ``order8_nll`` calls and ``0.0`` parity delta.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

import numpy as np

from tmt3.eval import ce_ruler
from tmt3.eval.ngram import (
    MAX_ORDER,
    R,
    VOCAB,
    _MASK64,
    _clear_train_table_cache,
    order8_nll,
)


def _ref_order8_nll(
    data: bytes,
    train: bytes | None = None,
    adapt: bool | None = None,
) -> float:
    """Reference ``3ff68a86`` ``order8_nll`` implementation for benchmarking."""
    buf = bytes(data)
    if len(buf) < 2:
        return float("nan")
    if adapt is None:
        adapt = train is None
    if train is None and not adapt:
        raise ValueError("nothing to train on: train=None requires adapt=True")
    state: dict[str, Any] = {
        "uni": np.zeros(VOCAB, dtype=np.float64),
        "ctx": [None] + [{} for _ in range(MAX_ORDER)],
        "pair": [None] + [{} for _ in range(MAX_ORDER)],
        "n": 0,
    }

    def prob(sym: int, win: int) -> float:
        n = state["n"]
        p = (state["uni"][sym] + 1.0) / (n + VOCAB)
        for j in range(2, MAX_ORDER + 1):
            if n < j - 1:
                break
            c = (win << (64 - 8 * (j - 1))) & _MASK64
            n_ctx = state["ctx"][j].get(c, 0)
            if n_ctx:
                lam = 1.0 - R ** (j - 1)
                pair = state["pair"][j].get(c | (sym << (64 - 8 * j)), 0)
                p = (1.0 - lam) * p + lam * (pair / n_ctx)
        return p

    def update(sym: int, win: int) -> None:
        n = state["n"]
        for j in range(2, MAX_ORDER + 1):
            if n < j - 1:
                break
            c = (win << (64 - 8 * (j - 1))) & _MASK64
            ctx = state["ctx"][j]
            ctx[c] = ctx.get(c, 0) + 1
            pk = c | (sym << (64 - 8 * j))
            pair = state["pair"][j]
            pair[pk] = pair.get(pk, 0) + 1
        state["uni"][sym] += 1.0
        state["n"] = n + 1

    def run(chunk: bytes, *, score: bool, do_adapt: bool) -> tuple[float, int]:
        win = 0
        total = 0.0
        m = 0
        for i, sym in enumerate(chunk):
            sym = int(sym)
            if score and i > 0:
                p = prob(sym, win)
                total += -math.log(max(p, 1e-300))
                m += 1
            if (not score) or do_adapt:
                update(sym, win)
            win = ((win << 8) | sym) & _MASK64
        return total, m

    if train is not None:
        run(bytes(train), score=False, do_adapt=True)
    total, m = run(buf, score=True, do_adapt=adapt)
    return total / m


def _bench_repeated_stages() -> None:
    rng = np.random.default_rng(20261228)
    train = rng.integers(0, 256, size=65_536, dtype=np.uint8).tobytes()
    slices = [
        rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes()
        for _ in range(3)
    ]
    order8_nll(slices[0][:512], train=train[:512])

    def evaluate(use_cache: bool) -> tuple[list[list[float]], int, float]:
        calls = 0

        def counted_order8(data, *, train=None):
            nonlocal calls
            calls += 1
            return order8_nll(data, train=train)

        original = ce_ruler.order8_nll
        ce_ruler.order8_nll = counted_order8
        ce_ruler._clear_ngram_cache()
        scorer = ce_ruler._cached_ngram_nll if use_cache else (
            lambda data, frozen: ce_ruler.order8_nll(data, train=frozen)
        )
        t0 = time.perf_counter()
        try:
            values = [
                [scorer(data, train) / math.log(2.0) for data in slices]
                for _ in range(4)
            ]
        finally:
            elapsed = time.perf_counter() - t0
            ce_ruler.order8_nll = original
            ce_ruler._clear_ngram_cache()
        return values, calls, elapsed

    before, before_calls, before_s = evaluate(False)
    after, after_calls, after_s = evaluate(True)
    max_delta = max(
        abs(before[stage][idx] - after[stage][idx])
        for stage in range(4) for idx in range(3)
    )
    print("== repeated_stages (4x3, 64KiB train) ==")
    print("device=cpu stages=4 slices_per_stage=3 metric=frozen_order8_nll_bpb")
    print(f"slice_bytes=20000 train_bytes={len(train)}")
    print(f"before_seconds={before_s:.6f}")
    print(f"after_seconds={after_s:.6f}")
    print(f"speedup={before_s / after_s:.4f}x")
    print(f"max_abs_per_slice_ngram_bpb_delta={max_delta:.12g}")
    print(f"underlying_order8_nll_calls_before={before_calls}")
    print(f"underlying_order8_nll_calls_after={after_calls}")


def _bench_cold_and_warm(train_bytes: int, n_slices: int, *, ref_slices: int) -> None:
    rng = np.random.default_rng(20261229 + train_bytes)
    train = rng.integers(0, 256, size=train_bytes, dtype=np.uint8).tobytes()
    slices = [
        rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes()
        for _ in range(n_slices)
    ]

    # Reference 3ff68a86 timing (run on `ref_slices` and extrapolate if < n_slices).
    t0 = time.perf_counter()
    ref_vals = [_ref_order8_nll(s, train=train) for s in slices[:ref_slices]]
    ref_elapsed = time.perf_counter() - t0
    ref_est_total = ref_elapsed * (n_slices / ref_slices)

    # Cold new implementation (frozen table cache cleared).
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    t1 = time.perf_counter()
    after_vals = [ce_ruler._cached_ngram_nll(s, train) for s in slices]
    cold_s = time.perf_counter() - t1

    max_abs_diff = max(
        abs(ref_vals[i] - after_vals[i]) for i in range(ref_slices)
    )

    # Simulate warm T0 -> after_T1 persistence via export/import.
    exported = ce_ruler.export_ngram_cache(train)
    ce_ruler._clear_ngram_cache()
    _clear_train_table_cache()
    imported = ce_ruler.import_ngram_cache(
        exported, train_bytes=train, max_order=MAX_ORDER, r=R
    )
    calls = 0
    original = ce_ruler.order8_nll

    def counted_order8(data, *, train=None):
        nonlocal calls
        calls += 1
        return original(data, train=train)

    ce_ruler.order8_nll = counted_order8
    t2 = time.perf_counter()
    try:
        warm_vals = [ce_ruler._cached_ngram_nll(s, train) for s in slices]
    finally:
        warm_s = time.perf_counter() - t2
        ce_ruler.order8_nll = original
        ce_ruler._clear_ngram_cache()
        _clear_train_table_cache()

    warm_diff = max(abs(after_vals[i] - warm_vals[i]) for i in range(n_slices))
    tag = "exact" if ref_slices == n_slices else f"est_from_{ref_slices}"
    print(f"== cold_and_warm (train={train_bytes}B, slices={n_slices}x20k) ==")
    print(f"ref_3ff68a86_seconds({tag})={ref_est_total:.6f}")
    print(f"ref_3ff68a86_measured_seconds={ref_elapsed:.6f} (n={ref_slices})")
    print(f"after_cold_seconds={cold_s:.6f}")
    print(f"cold_speedup={ref_est_total / cold_s:.2f}x")
    print(f"parity_max_abs_diff={max_abs_diff:.12g}")
    print(f"warm_t0_imported_entries={imported}")
    print(f"after_t1_warm_seconds={warm_s:.6f}")
    print(f"after_t1_order8_nll_calls={calls}")
    print(f"after_t1_warm_max_abs_diff={warm_diff:.12g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-ref-1m",
        action="store_true",
        help="Run all 21 slices through the slow 3ff68a86 reference at 1 MiB.",
    )
    args = parser.parse_args()
    _bench_repeated_stages()
    _bench_cold_and_warm(65_536, 21, ref_slices=21)
    _bench_cold_and_warm(1_048_576, 21, ref_slices=21 if args.full_ref_1m else 2)


if __name__ == "__main__":
    main()
