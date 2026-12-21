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

Parameter roles (F3, ADR-0011): the qkv and output projections are role
``weight`` (nothing here is weight-decay sensitive - the KV cache is
activation, not a parameter). :meth:`WindowAttention.param_roles` returns the
full ``role -> [parameters]`` mapping; a parameter whose module has no
declared role is an error, never a silent ``weight`` default.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any

from tmt3.core.param_roles import ROLES
from tmt3.core.rope import (
    DEFAULT_ROPE_BASE,
    RoPE,
    apply_rope,
    apply_rope_complex,
    rope_tables,
)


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

    ``ring`` selects the two cache contracts:

    * ``ring=False`` (the default, and everything :meth:`WindowAttention.forward`
      returns): a VALUE cache. ``k``/``v`` are exactly the cached keys/values
      and are never mutated - every call returns a new cache.
    * ``ring=True``: a SERVING WORKSPACE built by :func:`ring_cache_from`.
      ``k``/``v`` are preallocated ``[B, H, capacity, D]`` buffers, token ``p``
      lives in slot ``p % capacity`` and :meth:`WindowAttention.forward_ring_`
      appends in place. This is what removes the per-step ``torch.cat`` and the
      repeated cache copies from the serving loop; it is mutable by design and
      the serving loop owns it (a value cache is never mutated).
    """

    k: Any
    v: Any
    pos: int = 0
    ring: bool = False

    @property
    def length(self) -> int:
        """Number of cached key/value positions (never more than the window)."""
        if self.k is None:
            return 0
        if self.ring:
            # A ring workspace is append-only from position 0, so the valid
            # entries are min(pos, capacity).
            return min(int(self.pos), int(self.k.shape[2]))
        return int(self.k.shape[2])

    @property
    def capacity(self) -> int:
        """Allocated slots (``k.shape[2]``); only meaningful for a ring cache."""
        if self.k is None:
            return 0
        return int(self.k.shape[2])


def ring_cache_from(cache: WindowKVCache, capacity: int) -> WindowKVCache:
    """Copy a value cache into a fresh preallocated ring workspace.

    The returned cache has ``[B, H, capacity, D]`` zeroed buffers with the
    cached tokens placed at their absolute slots (``slot = position %
    capacity``), so the serving loop can append in place without ever growing
    or reallocating. ``capacity`` is normally the layer's ``window``: a full
    buffer then holds exactly the window, and single-query attention over it
    needs no mask (key order does not matter without a causal mask).

    The input cache is not modified and not referenced by the result.
    """
    t = _require_torch()
    if not isinstance(cache, WindowKVCache):
        raise TypeError(f"cache must be a WindowKVCache, got {type(cache)!r}")
    if cache.ring:
        raise ValueError("ring_cache_from expects a value cache, got a ring cache")
    if cache.k is None:
        raise ValueError("cannot build a ring cache from an empty cache")
    capacity = int(capacity)
    if capacity < 1:
        raise ValueError(f"capacity must be >= 1, got {capacity}")
    k_src, v_src = cache.k, cache.v
    if k_src.dim() != 4 or v_src.shape != k_src.shape:
        raise ValueError(
            f"value cache must be [B, H, L, D] with matching v, got "
            f"{tuple(k_src.shape)} / {tuple(v_src.shape)}"
        )
    b, h, length, dh = (int(s) for s in k_src.shape)
    pos = int(cache.pos)
    keep = min(length, capacity)
    k = t.zeros(b, h, capacity, dh, device=k_src.device, dtype=k_src.dtype)
    v = t.zeros(b, h, capacity, dh, device=v_src.device, dtype=v_src.dtype)
    # Oldest kept source entry is absolute position pos - keep; it lives in
    # slot (pos - keep) % capacity and the following entries wrap from there.
    start = (pos - keep) % capacity
    first = min(keep, capacity - start)
    if first:
        k[:, :, start:start + first].copy_(k_src[:, :, length - keep:length - keep + first])
        v[:, :, start:start + first].copy_(v_src[:, :, length - keep:length - keep + first])
    if keep > first:
        k[:, :, :keep - first].copy_(k_src[:, :, length - keep + first:])
        v[:, :, :keep - first].copy_(v_src[:, :, length - keep + first:])
    return WindowKVCache(k=k, v=v, pos=pos, ring=True)


def _apply_rope(x, cos, sin):
    """Rotate interleaved (even, odd) pairs of ``x`` via the shared convention.

    ``x`` is ``[B, H, T, D]``; ``cos``/``sin`` are ``[T, D // 2]`` in float32.
    Delegates to :func:`tmt3.core.rope.apply_rope` (float32 arithmetic even
    under AMP, then casts back to the input dtype).
    """
    return apply_rope(x, cos, sin)


class WindowAttention:
    """Multi-head causal sliding-window attention with RoPE and bounded KV."""

    #: RoPE base frequency (kept here so the constructor signature stays frozen).
    rope_base = DEFAULT_ROPE_BASE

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
        #: The one shared RoPE convention (tmt3.core.rope): no local copy.
        self.rope = RoPE(d_head, self.rope_base)

        self.qkv = t.nn.Linear(d_model, 3 * d_model)
        self.o = t.nn.Linear(d_model, d_model)
        t.nn.init.xavier_uniform_(self.qkv.weight)
        t.nn.init.zeros_(self.qkv.bias)
        t.nn.init.xavier_uniform_(self.o.weight)
        t.nn.init.zeros_(self.o.bias)

        # RoPE tables grow on demand (doubling); float32 always (plan §5).
        self._rope_cache: dict[str, tuple[Any, Any]] = {}
        #: Serving-path complex rotation (cos + i sin) per device, same tables.
        self._rope_rot_cache: dict[str, Any] = {}

    # -- internals ---------------------------------------------------------
    def _rope_tables(self, n_pos: int, device: Any = None):
        """``(cos, sin)`` of shape ``[n_pos, d_head // 2]``, float32."""
        half = self.d_head // 2
        key = str(device)
        cached = self._rope_cache.get(key)
        if cached is None or cached[0].shape[0] < n_pos:
            size = max(n_pos, 64)
            if cached is not None:
                size = max(size, 2 * cached[0].shape[0])
            cached = rope_tables(size, half, self.rope_base, device=device)
            self._rope_cache[key] = cached
        cos, sin = cached
        return cos[:n_pos], sin[:n_pos]

    def _rope_rot(self, n_pos: int, device: Any = None):
        """``cos + i sin`` of shape ``[n_pos, d_head // 2]`` (complex64).

        Same tables as :meth:`_rope_tables`, cached as one complex rotation so
        the serving step pays a single complex multiply instead of the
        elementwise chain of :func:`~tmt3.core.rope.apply_rope`.
        """
        t = _require_torch()
        key = str(device)
        cached = self._rope_rot_cache.get(key)
        if cached is None or cached.shape[0] < n_pos:
            cos, sin = self._rope_tables(n_pos, device)
            cached = t.complex(cos, sin)
            self._rope_rot_cache[key] = cached
        return cached[:n_pos]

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

        if seq == 1:
            # One-token step: same tables, one complex multiply instead of the
            # elementwise chain (launch-bound at serving batch 1).
            rot = self._rope_rot(offset + 1, device=x.device)
            q = apply_rope_complex(q, rot[offset:])
            k = apply_rope_complex(k, rot[offset:])
        else:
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

        if seq == 1:
            # A single query is the newest token: every key is in its past, so
            # no causal mask is needed - only the window bound. Slice to the
            # last `window` keys (a view; exactly what the additive mask kept)
            # and skip building the [1, kv_len] mask tensor.
            if kv_len > self.window:
                k_all = k_all[:, :, kv_len - self.window:]
                v_all = v_all[:, :, kv_len - self.window:]
            out = t.nn.functional.scaled_dot_product_attention(q, k_all, v_all)
        elif prefix == 0 and kv_len <= self.window:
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

    def forward_ring_(self, x, cache: WindowKVCache):
        """One-token step that appends to a ring workspace IN PLACE.

        ``x`` is ``[B, 1, d_model]`` and ``cache`` is a ``ring=True`` cache from
        :func:`ring_cache_from` (capacity == ``window``). The new key/value is
        written to slot ``pos % capacity`` and the cache's ``pos`` advances; no
        tensor is grown, concatenated or reallocated. Returns ``out`` only -
        ``cache`` is the (mutated) next state.

        Attention needs no mask: with one query, every cached key is in its
        past, and a full buffer holds exactly the last ``window`` tokens, so
        the result equals the value-cache path up to kernel summation order.
        """
        t = _require_torch()
        if x.dim() != 3 or x.shape[1] != 1:
            raise ValueError(f"x must be [B, 1, d_model], got shape {tuple(x.shape)}")
        b, _, d = x.shape
        if d != self.d_model:
            raise ValueError(f"expected d_model={self.d_model}, got {d}")
        if not isinstance(cache, WindowKVCache) or not cache.ring:
            raise TypeError("forward_ring_ needs a ring WindowKVCache workspace")
        h, dh = self.n_heads, self.d_head
        capacity = cache.capacity
        if capacity != self.window:
            raise ValueError(
                f"ring capacity {capacity} != window {self.window}: a full buffer "
                "must hold exactly the window"
            )
        if (
            cache.k.dim() != 4
            or tuple(cache.k.shape[:2]) != (b, h)
            or cache.k.shape[2:] != (capacity, dh)
            or cache.v.shape != cache.k.shape
        ):
            raise ValueError(
                f"ring cache shape mismatch: expected [B, H, {capacity}, {dh}] "
                f"for B={b}, H={h}, got {tuple(cache.k.shape)}"
            )
        pos = int(cache.pos)

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, 1, h, dh).transpose(1, 2)  # [B, H, 1, D]
        k = k.view(b, 1, h, dh).transpose(1, 2)
        v = v.view(b, 1, h, dh).transpose(1, 2)

        rot = self._rope_rot(pos + 1, device=x.device)
        q = apply_rope_complex(q, rot[pos:])
        k = apply_rope_complex(k, rot[pos:])

        slot = pos % capacity
        cache.k[:, :, slot:slot + 1].copy_(k)
        cache.v[:, :, slot:slot + 1].copy_(v)
        used = min(pos + 1, capacity)
        if used == capacity:
            k_all, v_all = cache.k, cache.v
        else:
            k_all, v_all = cache.k[:, :, :used], cache.v[:, :, :used]

        out = t.nn.functional.scaled_dot_product_attention(q, k_all, v_all)
        out = self.o(out.transpose(1, 2).reshape(b, 1, d))
        cache.pos = pos + 1
        return out

    def parameters(self):
        """Trainable tensors, in a stable order: qkv weight/bias, o weight/bias."""
        return [*self.qkv.parameters(), *self.o.parameters()]

    def named_parameters(self) -> dict[str, Any]:
        """``name -> tensor`` view for the optimizer parameter-role API."""
        return {
            f"{mod}.{name}": p
            for mod in ("qkv", "o")
            for name, p in getattr(self, mod).named_parameters()
        }

    # -- parameter-role taxonomy (F3, ADR-0011) ----------------------------
    #: module attribute -> role. Every trainable module must appear here.
    PARAM_ROLE_TAGS = {"qkv": "weight", "o": "weight"}

    def param_roles(self) -> dict[str, list]:
        """role -> [parameters] covering EVERY parameter (ADR-0011).

        Roles come from :attr:`PARAM_ROLE_TAGS`. A parameter whose owning
        module is not declared there raises the named untagged-parameter
        error - there is no ``weight`` default. Every role of
        :data:`tmt3.core.param_roles.ROLES` is a key (empty list when unused).
        """
        roles = {role: [] for role in ROLES}
        for name, param in self.named_parameters().items():
            owner = name.split(".", 1)[0]
            role = self.PARAM_ROLE_TAGS.get(owner)
            if role not in roles:
                raise ValueError(
                    f"untagged parameter {name!r} of {type(self).__name__}: "
                    f"module {owner!r} has no role in PARAM_ROLE_TAGS; "
                    f"expected one of {ROLES}"
                )
            roles[role].append(param)
        return roles
