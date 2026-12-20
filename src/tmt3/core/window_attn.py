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

import math
import os
import sys
from dataclasses import dataclass
from typing import Any

from tmt3.core.param_roles import ROLES
from tmt3.core.rope import DEFAULT_ROPE_BASE, RoPE, apply_rope, rope_tables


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

# Resolve the optional Triton helper once at module load and bind the class
# object directly (not inside traced forward methods) so torch.compile guards
# see plain globals instead of tracing Python imports.
_TRITON_WINDOW_AVAILABLE = False
_QKVBiasRoPELayout = None
if torch is not None:
    try:
        from tmt3.core import _triton_window_attn as _triton_window_attn_impl

        _TRITON_WINDOW_AVAILABLE = bool(_triton_window_attn_impl.triton_available())
        _QKVBiasRoPELayout = _triton_window_attn_impl.QKVBiasRoPELayout
    except Exception:  # noqa: BLE001
        _TRITON_WINDOW_AVAILABLE = False
        _QKVBiasRoPELayout = None


def _require_torch():
    if torch is None:
        raise RuntimeError(
            "WindowAttention needs torch; install it or point TMT_TORCH_SITE "
            "at the offline CPU build."
        )
    return torch


def _autocast_active(t) -> bool:
    """True when a torch autocast context is active (CUDA or CPU)."""
    fn = getattr(t, "is_autocast_enabled", None)
    if fn is None:
        return False
    for args in ((), ("cuda",), ("cpu",)):
        try:
            if fn(*args):
                return True
        except Exception:  # noqa: BLE001 - older/newer signature mismatch
            continue
    return False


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
    """Rotate interleaved (even, odd) pairs of ``x`` via the shared convention.

    ``x`` is ``[B, H, T, D]``; ``cos``/``sin`` are ``[T, D // 2]`` in float32.
    Delegates to :func:`tmt3.core.rope.apply_rope` (float32 arithmetic even
    under AMP, then casts back to the input dtype).
    """
    return apply_rope(x, cos, sin)


if torch is not None:
    class _FusedLinearBias(torch.autograd.Function):
        """NN GEMM linear projection with bias, using the shared transpose."""

        @staticmethod
        def forward(ctx, x, weight, bias):
            from tmt3.core import _triton_tmt0

            lead = tuple(x.shape[:-1])
            k_dim = x.shape[-1]
            n_dim = weight.shape[0]
            x2 = x.contiguous().reshape(-1, k_dim)
            wt = _triton_tmt0.transpose_2d(weight.contiguous())
            if bias is None:
                y = torch.mm(x2, wt)
            else:
                y = torch.addmm(bias, x2, wt)
            ctx.save_for_backward(x2, weight)
            ctx.x_shape = tuple(x.shape)
            ctx.n = n_dim
            return y.reshape(*lead, n_dim)

        @staticmethod
        def backward(ctx, grad_out):
            x2, weight = ctx.saved_tensors
            n_dim = ctx.n
            go2 = grad_out.contiguous().reshape(-1, n_dim)
            gx = torch.mm(go2, weight) if ctx.needs_input_grad[0] else None
            gw = torch.mm(go2.t(), x2) if ctx.needs_input_grad[1] else None
            gb = go2.sum(dim=0) if ctx.needs_input_grad[2] else None
            if gx is not None:
                gx = gx.reshape(ctx.x_shape)
            return gx, gw, gb

    class _EfficientWindowAttention(torch.autograd.Function):
            """Sliding-window SDPA through PyTorch's memory-efficient kernels.

            Forward uses the natively windowed memory-efficient kernel.  On
            SM50/SM61 its backward kernel does not initialise ``grad_query`` for
            query blocks whose window misses the first key block, and its
            lower-right+window mask handling is inconsistent.  We therefore drive
            the same kernel in query blocks of 64 tokens:

            * query blocks wholly before ``window`` use the causal lower-right mask
              with the window parameter (no window truncation is active there);
            * later blocks use the lower-right causal mask without a window and a
              small additive bias that masks the lower window edge.

            Every block's window touches its first key block, so ``grad_query`` is
            fully written; ``grad_key``/``grad_value`` block contributions are
            summed into the full-sequence buffers.  This is exact (bitwise on the
            target shape) and avoids the uninitialised-gradient bug without any
            allocator assumptions.
            """

            @staticmethod
            def forward(ctx, q, k, v, window, scale):
                fn = getattr(torch.ops.aten, "_efficient_attention_forward", None)
                if fn is None:
                    raise RuntimeError("memory-efficient attention is unavailable")
                q = q.contiguous()
                k = k.contiguous()
                v = v.contiguous()
                out, lse, seed, offset, max_q, max_k = fn(
                    q,
                    k,
                    v,
                    bias=None,
                    cu_seqlens_q=None,
                    cu_seqlens_k=None,
                    max_seqlen_q=None,
                    max_seqlen_k=None,
                    dropout_p=0.0,
                    custom_mask_type=1,
                    compute_log_sumexp=True,
                    scale=float(scale),
                    window_size=int(window),
                )
                ctx.save_for_backward(q, k, v, out, lse, seed, offset)
                ctx.window = int(window)
                ctx.scale = float(scale)
                return out

            @staticmethod
            def backward(ctx, grad_out):
                fn = getattr(torch.ops.aten, "_efficient_attention_backward", None)
                if fn is None:
                    raise RuntimeError("memory-efficient attention backward is unavailable")
                q, k, v, out, lse, seed, offset = ctx.saved_tensors
                b, t, h, d = q.shape
                window = ctx.window
                scale = ctx.scale
                grad_out = grad_out.contiguous()
                dq = torch.empty_like(q)
                dk = torch.zeros_like(k)
                dv = torch.zeros_like(v)
                chunk = 64

                # Leading chunk: up to window + 64 query rows can share one call
                # with top-left causality.  Every query block in it is visited at
                # key_start == 0, so the kernel's direct store initialises all of
                # dQ; the kernel also sums its own dK/dV internally, avoiding
                # repeated cross-chunk accumulation.
                first_end = min(t, window + chunk)
                gq, gk, gv, _ = fn(
                    grad_out[:, :first_end],
                    q[:, :first_end],
                    k[:, :first_end],
                    v[:, :first_end],
                    None,
                    out[:, :first_end],
                    None,
                    None,
                    first_end,
                    first_end,
                    lse[:, :, :first_end],
                    0.0,
                    seed,
                    offset,
                    1,
                    False,
                    scale=scale,
                    window_size=window,
                )
                dq[:, :first_end].copy_(gq)
                dk[:, :first_end].add_(gk)
                dv[:, :first_end].add_(gv)

                # Remaining 64-row query blocks: shifted lower-right causality plus
                # a tiny additive bias for the lower window edge.  Each call has
                # one query block, so key_start == 0 again initialises all of dQ.
                lower_bias = None
                for t0 in range(first_end, t, chunk):
                    t1 = min(t, t0 + chunk)
                    q_len = t1 - t0
                    k0 = max(0, t0 - window)
                    kv_len = min(t, t1) - k0
                    if lower_bias is None:
                        q_idx = torch.arange(q_len, device=q.device)[:, None]
                        k_idx = torch.arange(kv_len, device=q.device)[None, :]
                        mask = torch.zeros(
                            q_len, kv_len, device=q.device, dtype=q.dtype
                        ).masked_fill(k_idx <= q_idx, float("-inf"))
                        lower_bias = mask.view(1, 1, q_len, kv_len).expand(
                            b, h, q_len, kv_len
                        )
                    gq, gk, gv, _ = fn(
                        grad_out[:, t0:t1],
                        q[:, t0:t1],
                        k[:, k0:k0 + kv_len],
                        v[:, k0:k0 + kv_len],
                        lower_bias,
                        out[:, t0:t1],
                        None,
                        None,
                        q_len,
                        kv_len,
                        lse[:, :, t0:t1],
                        0.0,
                        seed,
                        offset,
                        2,
                        False,
                        scale=scale,
                    )
                    dq[:, t0:t1].copy_(gq)
                    dk[:, k0:k0 + kv_len].add_(gk)
                    dv[:, k0:k0 + kv_len].add_(gv)
                return dq, dk, dv, None, None


    # The aten windowed-attention ops have no usable fake/meta implementation in
    # this torch (the Meta kernel predates ``window_size``), so ``torch.compile``
    # cannot trace a backward that calls them directly. These thin custom ops
    # carry their own fake implementations and autograd registration; the math is
    # exactly the aten kernel.
    def _ensure_window_ops():
        if hasattr(torch.ops.tmt3, "window_attn_fwd"):
            return

        @torch.library.custom_op("tmt3::window_attn_fwd", mutates_args=())
        def window_attn_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                            window: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
            out, lse, _seed, _offset, _mq, _mk = torch.ops.aten._efficient_attention_forward(
                q,
                k,
                v,
                bias=None,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=None,
                max_seqlen_k=None,
                dropout_p=0.0,
                custom_mask_type=1,
                compute_log_sumexp=True,
                scale=float(scale),
                window_size=int(window),
            )
            return out, lse

        @window_attn_fwd.register_fake
        def _window_attn_fwd_fake(q, k, v, window, scale):
            # q/k/v are canonical BMHK [B, T, H, D]; the kernel writes
            # contiguous BMHK output and [B, H, T] float32 logsumexp even when
            # the inputs are strided views.
            b, t, h, d = q.shape
            return q.new_empty((b, t, h, d)), q.new_empty((b, h, t), dtype=torch.float32)

        @torch.library.custom_op("tmt3::window_attn_bwd", mutates_args=())
        def window_attn_bwd(grad_out: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
                            v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
                            window: int, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            t = q.shape[1]
            # dropout_p == 0: the RNG state is unused (verified bitwise identical
            # gradients with zero seed/offset), so deterministic dummies suffice.
            seed = torch.zeros((), dtype=torch.int64, device=q.device)
            offset = torch.zeros((), dtype=torch.int64, device=q.device)
            gq, gk, gv, _gb = torch.ops.aten._efficient_attention_backward(
                grad_out,
                q,
                k,
                v,
                None,
                out,
                None,
                None,
                t,
                t,
                lse,
                0.0,
                seed,
                offset,
                1,
                False,
                scale=float(scale),
                window_size=int(window),
            )
            return gq, gk, gv

        @window_attn_bwd.register_fake
        def _window_attn_bwd_fake(grad_out, q, k, v, out, lse, window, scale):
            return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)

        def _window_attn_setup_context(ctx, inputs, output):
            q, k, v, window, scale = inputs
            out, lse = output
            ctx.save_for_backward(q, k, v, out, lse)
            ctx.window = int(window)
            ctx.scale = float(scale)

        def _window_attn_backward(ctx, grad_out, grad_lse):
            q, k, v, out, lse = ctx.saved_tensors
            gq, gk, gv = torch.ops.tmt3.window_attn_bwd(
                grad_out.contiguous(), q, k, v, out, lse, ctx.window, ctx.scale
            )
            return gq, gk, gv, None, None

        window_attn_fwd.register_autograd(_window_attn_backward, setup_context=_window_attn_setup_context)

    # Register the custom ops eagerly at import time. Doing this lazily from
    # inside the traced forward registers them while Dynamo is tracing, which
    # poisons guards / triggers recompilation on a fresh process and prevents
    # Inductor from fusing the surrounding residual/norm graph.
    _ensure_window_ops()

    def _native_window_attention(q, k, v, window, scale):
        """Exact sliding-window SDPA through the native windowed kernel.

        The memory-efficient CUTLASS kernel accepts ``window_size`` directly on
        CUDA fp16/bf16 (verified on sm_75/T4 forward AND backward, including the
        window boundary): query ``p`` attends exactly to keys
        ``p - window + 1 .. p``, the same mask the dense path builds. Using it
        avoids the dense ``T x T`` mask and the full ``T x T`` key/query product.
        """
        out, _lse = torch.ops.tmt3.window_attn_fwd(
            q, k, v, int(window), float(scale)
        )
        return out


def _can_use_native_window(x, seq_len: int, window: int) -> bool:
    """Whether the native windowed memory-efficient kernel can run this call.

    Restricted to half precision on CUDA: that is the configuration whose
    forward AND backward were verified exact on sm_75 (T4). The locked Pascal
    fp32 path (``_can_use_efficient_window``) is unchanged.
    """
    if torch is None or x is None:
        return False
    try:
        if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
            return False
        if seq_len <= 0 or window <= 0:
            return False
        if x.shape[-1] > 128 or x.shape[-1] % 8:
            return False
        if not (
            hasattr(torch.ops.aten, "_efficient_attention_forward")
            and hasattr(torch.ops.aten, "_efficient_attention_backward")
        ):
            return False
        major, minor = torch.cuda.get_device_capability(x.device)
        return (major, minor) >= (7, 5)
    except Exception:  # noqa: BLE001
        return False


def _can_use_efficient_window(x, seq_len: int, window: int) -> bool:
    """Whether the exact block-chunked memory-efficient path can run this call."""
    if torch is None or x is None:
        return False
    try:
        if not x.is_cuda or x.dtype != torch.float32:
            return False
        if seq_len <= 0 or seq_len % 64 or window <= 0 or window % 64:
            return False
        if x.shape[-1] > 128 or x.shape[-1] % 8:
            return False
        return (
            hasattr(torch.ops.aten, "_efficient_attention_forward")
            and hasattr(torch.ops.aten, "_efficient_attention_backward")
        )
    except Exception:  # noqa: BLE001
        return False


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

    # -- internals ---------------------------------------------------------
    def _linear(self, x, lin):
        """Linear projection using the fast NN GEMM path where available."""
        t = torch
        if (
            t is not None
            and x.is_cuda
            and x.dtype == t.float32
            and lin.weight.is_cuda
            and (lin.bias is None or lin.bias.is_cuda)
            and lin.weight.dtype == t.float32
            and not _autocast_active(t)
        ):
            try:
                from tmt3.core import _triton_tmt0

                if _triton_tmt0.triton_available():
                    return _FusedLinearBias.apply(x, lin.weight, lin.bias)
            except Exception:  # noqa: BLE001 - fall back to PyTorch Linear
                pass
        return lin(x)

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

        use_fast_layout = False
        use_amp_fused = False
        if (
            kv_cache is None
            and torch.is_grad_enabled()
            and _autocast_active(torch)
            and x.is_cuda
            and x.dtype == torch.float32
            and self.qkv.weight.is_cuda
            and self.qkv.bias is not None
            and self.qkv.bias.is_cuda
            and self.qkv.weight.dtype == torch.float32
            and dh <= 128
            and dh % 8 == 0
        ):
            try:
                major, minor = torch.cuda.get_device_capability(x.device)
                use_amp_fused = (
                    (major, minor) >= (7, 5)
                    and _TRITON_WINDOW_AVAILABLE
                    and _QKVBiasRoPELayout is not None
                )
            except Exception:  # noqa: BLE001
                use_amp_fused = False
        if (
            kv_cache is None
            and torch.is_grad_enabled()
            and not _autocast_active(torch)
            and x.is_cuda
            and x.dtype == torch.float32
            and self.qkv.weight.is_cuda
            and self.qkv.bias is not None
            and self.qkv.bias.is_cuda
            and self.qkv.weight.dtype == torch.float32
        ):
            try:
                use_fast_layout = (
                    _TRITON_WINDOW_AVAILABLE and _QKVBiasRoPELayout is not None
                )
            except Exception:  # noqa: BLE001
                use_fast_layout = False

        if use_fast_layout:
            qkv = _FusedLinearBias.apply(x, self.qkv.weight, None)
            cos, sin = self._rope_tables(seq, device=x.device)
            q, k, v = _QKVBiasRoPELayout.apply(qkv, self.qkv.bias, cos, sin)
        elif use_amp_fused:
            # FP16 AMP (T4/sm_75): one fused Triton pass applies the QKV bias,
            # exact fp32 interleaved RoPE and writes contiguous [B, T, H, D]
            # (the memory-efficient attention kernel's canonical BMHK layout).
            qkv = t.nn.functional.linear(x, self.qkv.weight, None)
            cos, sin = self._rope_tables(seq, device=x.device)
            q, k, v = _QKVBiasRoPELayout.apply(qkv, self.qkv.bias, cos, sin)
        else:
            q, k, v = self._linear(x, self.qkv).chunk(3, dim=-1)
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

        if use_amp_fused:
            # q/k/v are already RoPE-rotated and contiguous BMHK [B, T, H, D].
            scale = 1.0 / math.sqrt(dh)
            if _can_use_native_window(q, seq, self.window):
                out = _native_window_attention(q, k, v, self.window, scale)
                out = out.reshape(b, seq, d)
            else:
                mask = self._window_mask(seq, seq, 0, x.device, q.dtype)
                out = t.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=mask,
                    scale=scale,
                ).transpose(1, 2).reshape(b, seq, d)
            out = self._linear(out, self.o)
            keep = min(seq, self.window)
            new_cache = WindowKVCache(
                k=k[:, seq - keep:].transpose(1, 2),
                v=v[:, seq - keep:].transpose(1, 2),
                pos=seq,
            )
            return out, new_cache

        if use_fast_layout:
            # q/k/v are already RoPE-rotated and contiguous in [B, T, H, D].
            scale = 1.0 / math.sqrt(dh)
            if _can_use_efficient_window(q, seq, self.window):
                out = _EfficientWindowAttention.apply(q, k, v, self.window, scale)
            else:
                mask = self._window_mask(seq, seq, 0, x.device, q.dtype)
                out = t.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=mask,
                    scale=scale,
                ).transpose(1, 2)
            out = out.reshape(b, seq, d)
            out = self._linear(out, self.o)
            keep = min(seq, self.window)
            # View with the public [B, H, L, D] cache shape; no copy needed.
            new_cache = WindowKVCache(
                k=k[:, seq - keep:].transpose(1, 2),
                v=v[:, seq - keep:].transpose(1, 2),
                pos=seq,
            )
            return out, new_cache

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

        if prefix == 0 and _can_use_native_window(q, seq, self.window):
            # Exact windowed kernel in half precision (T4/sm_75 verified).
            # The kernel expects canonical BMHK [B,T,H,D]; passing contiguous
            # BMHK lets torch.compile fuse the transpose/copies with the
            # surrounding graph (a strided view was exact and copy-free but
            # measured ~15 ms/step slower end-to-end due to lost fusion).
            out = _native_window_attention(
                q.transpose(1, 2).contiguous(),
                k_all.transpose(1, 2).contiguous(),
                v_all.transpose(1, 2).contiguous(),
                self.window,
                1.0 / math.sqrt(dh),
            )
            out = out.reshape(b, seq, d)
        elif prefix == 0 and _can_use_efficient_window(q.transpose(1, 2).contiguous(), seq, self.window):
            # Fallback (e.g. cache-shaped layout): use the native kernel.
            out = _EfficientWindowAttention.apply(
                q.transpose(1, 2).contiguous(),
                k_all.transpose(1, 2).contiguous(),
                v_all.transpose(1, 2).contiguous(),
                self.window,
                1.0 / math.sqrt(dh),
            )
            out = out.reshape(b, seq, d)
        else:
            if prefix == 0 and kv_len <= self.window:
                out = t.nn.functional.scaled_dot_product_attention(
                    q, k_all, v_all, is_causal=True
                )
            else:
                mask = self._window_mask(seq, kv_len, prefix, x.device, q.dtype)
                out = t.nn.functional.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=mask
                )
            out = out.transpose(1, 2).reshape(b, seq, d)

        out = self._linear(out, self.o)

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
