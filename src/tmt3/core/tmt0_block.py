"""Fixed-TMT0 block arm (frozen interface).

Reference: unified plan §4.1 alternatives + §1.1 - previous layer feeds state
(fixes the parallel-over-raw-embedding flaw), log-spaced multi-timescale decay
init (F2), decay logits wd-exempt (F3). Trace-vs-BPTT parity is reported split
within-layer / end-to-end (F7). Filled in Phase 2 Wave 1 (W-C3).
"""

from __future__ import annotations

from typing import Any

#: Log-spaced half-life init in bytes (F2: structure at init, never hoped for).
DEFAULT_HALFLIVES = (1, 2, 4, 8, 16, 32, 64, 128)


class TMT0Block:
    def __init__(self, d_model: int = 640, n_heads: int = 8, halflives=DEFAULT_HALFLIVES) -> None:
        raise NotImplementedError

    def forward(self, x, state: Any = None):
        """Returns (out, new_state)."""
        raise NotImplementedError

    def trace(self, x):
        """Trace-based forward for the trace-vs-BPTT parity contract."""
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError
