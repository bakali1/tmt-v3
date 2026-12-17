"""Delta-rule linear layer, chunkwise-parallel training form (frozen interface).

Reference: unified plan §4.1 - state is a key->value matrix written by a
one-step online gradient (delta rule), consuming the PREVIOUS layer's output,
chunk 64, FP32 state/keys/inversions even under AMP.
Parity contract (§4.4): chunkwise-parallel vs sequential-recurrent outputs and
gradients, rel-err <= 1e-4 against an fp32 reference (fp16 runs are judged at
1e-3, see tools/bench_kernel.py).

Filled in Phase 2 Wave 1 (W-C1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class DeltaState:
    """Per-(batch, head) key->value matrix, FP32."""

    s: Any = None  # [B, H, K, V] float32


class DeltaBlock:
    def __init__(self, d_model: int = 640, n_heads: int = 8, chunk: int = 64) -> None:
        raise NotImplementedError

    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> DeltaState:
        raise NotImplementedError

    def chunkwise(self, x, state: DeltaState | None = None):
        """Training form (chunkwise-parallel). Returns (out, new_state)."""
        raise NotImplementedError

    def recurrent(self, x, state: DeltaState | None = None):
        """Inference form (sequential recurrence). Returns (out, new_state)."""
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError
