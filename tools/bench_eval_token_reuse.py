"""Reproducible microbenchmark for repeated active eval slice token staging.

Run with the repository's offline torch environment, e.g.::

    PYTHONPATH="$TMT_TORCH_SITE:$PYTHONPATH" python tools/bench_eval_token_reuse.py --device cpu
    flock /tmp/rima_mx150.lock env PYTHONPATH="$TMT_TORCH_SITE:$PYTHONPATH" \
      python tools/bench_eval_token_reuse.py --device cuda

The baseline method below is the pre-cache ArmLogprobs block loop. Both paths
run the same fixed-seed FP32 model and bytes, and report per-slice bpb parity
and perf_counter time for four repeated stages. No corpus or external data is
read.
"""

from __future__ import annotations

import argparse
import math
import time
import types

import numpy as np
import torch

from tmt3.cl.eval import ArmLogprobs
from tmt3.train import pretrain


def _baseline_logprobs_combined(self, combined: bytes) -> np.ndarray:
    """Original block-local conversion and transfer path, for comparison."""
    n = len(combined)
    out = np.full((n, self.vocab), -np.inf, dtype=np.float64)
    if n == 0:
        return out
    out[0] = -math.log(self.vocab)
    self._caches = [None] * len(self.model.blocks)
    carry = None
    buf = np.frombuffer(bytes(combined), dtype=np.uint8)
    for start in range(0, n, self.block):
        stop = min(start + self.block, n)
        ids = torch.from_numpy(buf[start:stop].astype(np.int64))[None]
        with torch.no_grad(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.amp,
        ):
            logits = self._forward(ids.to(self.device))
        logp = torch.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
        if carry is not None:
            out[start] = carry
        out[start + 1 : stop] = logp[: stop - start - 1]
        carry = logp[-1]
    return out


def _score(adapter: ArmLogprobs, data: bytes) -> float:
    lp = adapter.logprobs(data)
    target = np.frombuffer(data, dtype=np.uint8)
    positions = np.arange(1, len(data))
    return float(-lp[positions, target[1:]].mean() / math.log(2.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--slice-bytes", type=int, default=4_097)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(123)
    cfg = pretrain.PretrainConfig(
        arm="window", d_model=8, n_layers=1, d_ff=12, window=4,
        chunk=2, seq_len=512, batch_size=1, steps=1, precision="fp32",
        extras={"n_heads": 2},
    )
    model = pretrain.ArmModel(cfg).to(device).eval()
    data = bytes((i * 37 + 11) % 256 for i in range(args.slice_bytes))
    runs = {}
    scores = {}
    for name, baseline in (("before", True), ("after", False)):
        adapter = ArmLogprobs(model, block=512, device=device, amp=False)
        if baseline:
            adapter._logprobs_combined = types.MethodType(
                _baseline_logprobs_combined, adapter
            )
        # Warm separately; time all four identical stage evaluations below.
        _score(adapter, data)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        values = [_score(adapter, data) for _ in range(4)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        runs[name] = time.perf_counter() - t0
        scores[name] = values
    delta = max(abs(a - b) for a, b in zip(scores["before"], scores["after"]))
    speedup = runs["before"] / runs["after"]
    print(f"device={device.type} measured_stages=4 warmups=1 slice_bytes={len(data)} block=512")
    print(f"before_seconds={runs['before']:.6f}")
    print(f"after_seconds={runs['after']:.6f}")
    print(f"speedup={speedup:.4f}x")
    print(f"max_abs_per_slice_bpb_delta={delta:.12g}")
    print(f"before_per_slice_bpb={[round(v, 9) for v in scores['before']]}")
    print(f"after_per_slice_bpb={[round(v, 9) for v in scores['after']]}")


if __name__ == "__main__":
    main()
