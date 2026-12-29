"""Benchmark exact repeated-stage frozen order-8 n-gram score reuse.

Run on one CPU worker with the repository environment::

    PYTHONPATH=src python tools/bench_ce_ngram_cache.py

The fixture is deterministic local synthetic bytes. Four stages score three
20k slices against the same 64 KiB frozen training sample. The before path
calls order8_nll for every slice in every stage; the after path exercises the
bounded memo used by evaluate_ce. It prints each actual n-gram bpb value,
checks paired per-slice parity, and counts underlying order8_nll calls.
"""

from __future__ import annotations

import math
import time

import numpy as np

from tmt3.eval import ce_ruler
from tmt3.eval.ngram import order8_nll


def main() -> None:
    rng = np.random.default_rng(20261228)
    train = rng.integers(0, 256, size=65_536, dtype=np.uint8).tobytes()
    slices = [
        rng.integers(0, 256, size=20_001, dtype=np.uint8).tobytes()
        for _ in range(3)
    ]
    # Pay import/allocator warmup separately from the four measured stages.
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
    print("device=cpu stages=4 slices_per_stage=3 metric=frozen_order8_nll_bpb")
    print(f"slice_bytes=20000 train_bytes={len(train)}")
    print(f"before_seconds={before_s:.6f}")
    print(f"after_seconds={after_s:.6f}")
    print(f"speedup={before_s / after_s:.4f}x")
    print(f"max_abs_per_slice_ngram_bpb_delta={max_delta:.12g}")
    print(f"underlying_order8_nll_calls_before={before_calls}")
    print(f"underlying_order8_nll_calls_after={after_calls}")
    print(f"before_per_stage_slice_ngram_bpb={[[round(v, 9) for v in row] for row in before]}")
    print(f"after_per_stage_slice_ngram_bpb={[[round(v, 9) for v in row] for row in after]}")


if __name__ == "__main__":
    main()
