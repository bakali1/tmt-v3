"""Sliding-window attention layer (frozen interface).

Reference: unified plan §4.1 - window 512, SDPA (mem-efficient backend on T4;
FlashAttention-2 needs SM80+), bounded KV, RoPE. Filled in Phase 2 Wave 1 (W-C2).
"""

from __future__ import annotations

from typing import Any


class WindowAttention:
    def __init__(self, d_model: int = 640, n_heads: int = 8, window: int = 512) -> None:
        raise NotImplementedError

    def forward(self, x, kv_cache: Any = None):
        """Returns (out, new_kv_cache)."""
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError
