"""Sliding-window attention layer.

Reference: unified plan §4.1 - window 512, SDPA (mem-efficient backend on T4;
FlashAttention-2 needs SM80+), bounded KV, RoPE.

Causal sliding-window attention: a query at position ``p`` attends exactly to
the keys at positions ``p - window + 1 .. p`` (the window includes the query
itself). The KV cache keeps at most ``window`` of the most recent keys and
values - already RoPE-rotated, so truncation never re-rotates anything - and
therefore both packed-sequence training and incremental decoding run in
bounded memory with no future leakage.

torch is not a repo dependency: the module imports without it, and the layer
constructs only when torch is importable (or ``$TMT_TORCH_SITE`` points at an
offline torch site-packages).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# optional torch (same convention as train/tracer.py)
# ---------------------------------------------------------------------------
def _load_torch():
    """Import torch, falling back to the offline CPU build at $TMT_TORCH_SITE."""
    try:
        import torch  # noqa: F401  (re-imported below for the return value)
        return torch
    except ModuleNotFoundError:
        site = os.environ.get("TMT_TORCH_SITE")
        if not site:
            return None
        if site not in sys.path:
            sys.path.append(site)
        try:
            import torch
            return torch
        except ModuleNotFoundError:
            return None


#: The torch module (or None). Tests may monkeypatch this to simulate absence.
torch = _load_torch()


def _require_torch():
    if torch is None:
        raise RuntimeError(
            "WindowAttention needs torch; install it or point TMT_TORCH_SITE "
            "at the offline CPU build."
        )
    return torch


@dataclass
class WindowKVCache:
    """Bounded KV cache for :class:`WindowAttention`.

    ``k``/``v`` are ``[B, H, L, D]`` with ``L <= window``, holding the most
    recent already-rotated keys/values. ``pos`` is the absolute position of the
    next token to be fed (the RoPE offset), so it keeps counting past
    truncation.
    """

    k: Any
    v: Any
    pos: int = 0

    @property
    def length(self) -> int:
        """Number of cached key/value positions (never more than the window)."""
        if self.k is None:
            return 0
        return int(self.k.shape[2])


def _apply_rope(x, cos, sin):
    """Rotate interleaved (even, odd) pairs of ``x``.

    ``x`` is ``[B, H, T, D]``; ``cos``/``sin`` are ``[T, D // 2]`` in float32.
    The arithmetic stays in float32 even under AMP (unified plan §5), then
    casts back to the input dtype.
    """
    t = _require_torch()
    orig_dtype = x.dtype
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    rotated = t.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    return rotated.to(orig_dtype)


class WindowAttention:
    """Multi-head causal sliding-window attention with RoPE and bounded KV."""

    #: RoPE base frequency (kept here so the constructor signature stays frozen).
    rope_base = 10000.0

    def __init__(self, d_model: int = 640, n_heads: int = 8, window: int = 512) -> None:
        t = _require_torch()
        if n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {n_heads}")
        if d_model % n_heads:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        d_head = d_model // n_heads
        if d_head % 2:
            raise ValueError(f"head_dim must be even for RoPE, got {d_head}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.window = window

        self.qkv = t.nn.Linear(d_model, 3 * d_model)
        self.o = t.nn.Linear(d_model, d_model)
        t.nn.init.xavier_uniform_(self.qkv.weight)
        t.nn.init.zeros_(self.qkv.bias)
        t.nn.init.xavier_uniform_(self.o.weight)
        t.nn.init.zeros_(self.o.bias)

        # RoPE tables grow on demand (doubling); float32 always (plan §5).
        self._rope_cache: dict[str, tuple[Any, Any]] = {}

    # -- internals ---------------------------------------------------------
    def _rope_tables(self, n_pos: int, device: Any = None):
        """``(cos, sin)`` of shape ``[n_pos, d_head // 2]``, float32."""
        t = _require_torch()
        half = self.d_head // 2
        key = str(device)
        cached = self._rope_cache.get(key)
        if cached is None or cached[0].shape[0] < n_pos:
            size = max(n_pos, 64)
            if cached is not None:
                size = max(size, 2 * cached[0].shape[0])
            inv_freq = 1.0 / (
                self.rope_base
                ** (t.arange(0, half, device=device, dtype=t.float32) / half)
            )
            pos = t.arange(size, device=device, dtype=t.float32)
            angles = pos[:, None] * inv_freq[None, :]
            cached = (angles.cos(), angles.sin())
            self._rope_cache[key] = cached
        cos, sin = cached
        return cos[:n_pos], sin[:n_pos]

    def _window_mask(self, q_len: int, kv_len: int, prefix: int, device, dtype):
        """Additive ``[q_len, kv_len]`` mask: 0 allowed, -inf outside the window.

        ``prefix`` is the number of keys that predate this chunk. Query ``i``
        (absolute position ``prefix + i``) may attend to key ``j`` iff
        ``prefix + i - window + 1 <= j <= prefix + i``.
        """
        t = _require_torch()
        i = t.arange(q_len, device=device)[:, None]
        j = t.arange(kv_len, device=device)[None, :]
        lo = prefix + i - self.window + 1
        hi = prefix + i
        allowed = (j >= lo) & (j <= hi)
        mask = t.zeros(q_len, kv_len, device=device, dtype=dtype)
        return mask.masked_fill(~allowed, float("-inf"))

    # -- public interface --------------------------------------------------
    def forward(self, x, kv_cache: Any = None):
        """Returns (out, new_kv_cache).

        ``x`` is ``[B, T, d_model]``; ``kv_cache`` is a :class:`WindowKVCache`
        from a previous call (or None). The returned cache holds at most
        ``window`` tokens and is never the same object as the input cache.
        """
        t = _require_torch()
        if x.dim() != 3:
            raise ValueError(f"x must be [B, T, d_model], got shape {tuple(x.shape)}")
        b, seq, d = x.shape
        if d != self.d_model:
            raise ValueError(f"expected d_model={self.d_model}, got {d}")
        if seq < 1:
            raise ValueError("x must contain at least one token")
        h, dh = self.n_heads, self.d_head

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, seq, h, dh).transpose(1, 2)  # [B, H, T, D]
        k = k.view(b, seq, h, dh).transpose(1, 2)
        v = v.view(b, seq, h, dh).transpose(1, 2)

        if kv_cache is None:
            past_k = past_v = None
            offset = 0
        else:
            if not isinstance(kv_cache, WindowKVCache):
                raise TypeError(f"kv_cache must be a WindowKVCache, got {type(kv_cache)!r}")
            past_k, past_v = kv_cache.k, kv_cache.v
            offset = int(kv_cache.pos)
            if past_k is not None:
                if past_k.dim() != 4 or past_k.shape[:2] != (b, h) or past_k.shape[3] != dh:
                    raise ValueError(
                        "kv_cache shape mismatch: expected [B, H, L, "
                        f"{dh}] for B={b}, H={h}, got {tuple(past_k.shape)}"
                    )
                if past_v.shape != past_k.shape:
                    raise ValueError("kv_cache k and v shapes differ")

        cos, sin = self._rope_tables(offset + seq, device=x.device)
        q = _apply_rope(q, cos[offset:], sin[offset:])
        k = _apply_rope(k, cos[offset:], sin[offset:])

        if past_k is not None:
            k_all = t.cat((past_k, k), dim=2)
            v_all = t.cat((past_v, v), dim=2)
        else:
            k_all, v_all = k, v
        kv_len = k_all.shape[2]
        prefix = kv_len - seq

        if prefix == 0 and kv_len <= self.window:
            out = t.nn.functional.scaled_dot_product_attention(
                q, k_all, v_all, is_causal=True
            )
        else:
            mask = self._window_mask(seq, kv_len, prefix, x.device, q.dtype)
            out = t.nn.functional.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=mask
            )

        out = self.o(out.transpose(1, 2).reshape(b, seq, d))

        keep = min(kv_len, self.window)
        new_cache = WindowKVCache(
            k=k_all[:, :, kv_len - keep:],
            v=v_all[:, :, kv_len - keep:],
            pos=offset + seq,
        )
        return out, new_cache

    def parameters(self):
        """Trainable tensors, in a stable order: qkv weight/bias, o weight/bias."""
        return [*self.qkv.parameters(), *self.o.parameters()]
