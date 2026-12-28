"""Benchmark exact repeated-stage CE and frozen order-8 baseline reuse.

Run on one CPU worker with the repository environment::

    PYTHONPATH=src python tools/bench_ce_ngram_cache.py

The fixture is deterministic local synthetic bytes. Four stages score three
20k slices against the same 64 KiB frozen training sample. The before path
calls order8_nll for every slice in every stage; the after path exercises the
bounded memo used by evaluate_ce. perf_counter covers complete evaluations.
"""

from __future__ import annotations

import math
import time

import numpy as np

from tmt3.eval import ce_ruler
from tmt3.eval.ngram import order8_nll


class UniformByteModel:
    def __init__(self):
        self.row = np.full(256, -math.log(256.0), dtype=np.float64)

    def logprobs(self, data: bytes) -> np.ndarray:
        return np.broadcast_to(self.row, (len(data), 256))


def main() -> None:
    rng = np.random.default_rng(20261228)
    train = rng.integers(0, 256, size=65_536, dtype=np.uint8).tobytes()
    heldout = rng.integers(
        0, 256, size=3 * (20_000 + 1) + 20_000, dtype=np.uint8
    ).tobytes()
    model = UniformByteModel()

    def evaluate(use_cache: bool) -> list[float]:
        if use_cache:
            scorer = ce_ruler._cached_ngram_nll
        else:
            scorer = lambda data, frozen: order8_nll(data, train=frozen)
        original = ce_ruler._cached_ngram_nll
        ce_ruler._cached_ngram_nll = scorer
        try:
            return [
                ce_ruler.evaluate_ce(
                    model, {"fixture": heldout}, train_data=train,
                    ngram_train=train,
                ).per_domain["fixture"] / math.log(2.0)
                for _ in range(4)
            ]
        finally:
            ce_ruler._cached_ngram_nll = original

    ce_ruler._clear_ngram_cache()
    t0 = time.perf_counter()
    before = evaluate(False)
    before_s = time.perf_counter() - t0
    ce_ruler._clear_ngram_cache()
    t0 = time.perf_counter()
    after = evaluate(True)
    after_s = time.perf_counter() - t0
    print("device=cpu precision=fp64_uniform_model stages=4 slices_per_stage=3")
    print(f"slice_bytes=20000 train_bytes={len(train)}")
    print(f"before_seconds={before_s:.6f}")
    print(f"after_seconds={after_s:.6f}")
    print(f"speedup={before_s / after_s:.4f}x")
    print(f"max_abs_per_slice_bpb_delta={max(abs(a - b) for a, b in zip(before, after)):.12g}")
    print(f"before_per_stage_bpb={[round(v, 9) for v in before]}")
    print(f"after_per_stage_bpb={[round(v, 9) for v in after]}")


if __name__ == "__main__":
    main()
