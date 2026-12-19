"""Shared rotary position embedding (RoPE): one frozen convention for all blocks.

Reference: unified plan §4.1 (RoPE in the pinned reference shape) and §5
precision matrix (RoPE arithmetic stays FP32, even under AMP).

Convention (frozen; asserted by tests/test_assembly.py):
* interleaved pairs - the rotation mixes ``(x[2i], x[2i+1])`` with the same
  angle, GPT-NeoX style (not the rotate-half / HF-llama style);
* angle of pair ``i`` at position ``p``: ``p * base ** (-i / half_dim)`` with
  ``half_dim = head_dim // 2``;
* the ``(cos, sin)`` tables are always float32, whatever the activation dtype;
* the rotation arithmetic runs in float32 and the result is cast back to the
  input dtype.

Every block that rotates positions imports THIS module: a second local
implementation is convention drift the assembly gate refuses (a table that
differs by one ulp changes long-context attention silently).

torch is not a repo dependency: the module imports without it, and the
functions raise a clear error when called without torch (or without
``$TMT_TORCH_SITE`` pointing at an offline CPU site-packages).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any

#: The frozen default base frequency (plan §4.1 reference shape).
DEFAULT_ROPE_BASE = 10000.0


# ---------------------------------------------------------------------------
# optional torch (same convention as core/window_attn.py)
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
            "RoPE needs torch; install it or point TMT_TORCH_SITE at the offline "
            "CPU build."
        )
    return torch


# ---------------------------------------------------------------------------
# the frozen convention
# ---------------------------------------------------------------------------
def rope_tables(
    n_pos: int,
    half_dim: int,
    base: float = DEFAULT_ROPE_BASE,
    device: Any = None,
) -> tuple[Any, Any]:
    """``(cos, sin)`` of shape ``[n_pos, half_dim]``, float32, interleaved pairs.

    ``half_dim`` is ``head_dim // 2``. Position ``p`` and pair ``i`` get the
    angle ``p * base ** (-i / half_dim)``. The table is float32 by contract.
    """
    t = _require_torch()
    n_pos = int(n_pos)
    half_dim = int(half_dim)
    base = float(base)
    if n_pos < 1:
        raise ValueError(f"n_pos must be >= 1, got {n_pos}")
    if half_dim < 1:
        raise ValueError(f"half_dim must be >= 1, got {half_dim}")
    if not math.isfinite(base) or base <= 0:
        raise ValueError(f"base must be a positive finite number, got {base!r}")
    inv_freq = 1.0 / (
        base ** (t.arange(0, half_dim, device=device, dtype=t.float32) / half_dim)
    )
    pos = t.arange(n_pos, device=device, dtype=t.float32)
    angles = pos[:, None] * inv_freq[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate the interleaved ``(even, odd)`` pairs of ``x`` by ``(cos, sin)``.

    ``x`` is ``[..., T, D]`` with ``D`` even; ``cos``/``sin`` are
    ``[T, D // 2]``, float32. The arithmetic stays in float32 even under AMP
    (unified plan §5), then casts back to the input dtype.
    """
    t = _require_torch()
    if x.dim() < 2:
        raise ValueError(f"x must be [..., T, D], got shape {tuple(x.shape)}")
    d = int(x.shape[-1])
    if d % 2:
        raise ValueError(f"x last dim must be even for interleaved RoPE, got {d}")
    half = d // 2
    if tuple(cos.shape) != tuple(sin.shape):
        raise ValueError(f"cos/sin shapes differ: {tuple(cos.shape)} vs {tuple(sin.shape)}")
    if tuple(cos.shape) != (int(x.shape[-2]), half):
        raise ValueError(
            f"cos/sin must be [{x.shape[-2]}, {half}] for x {tuple(x.shape)}, "
            f"got {tuple(cos.shape)}"
        )
    orig_dtype = x.dtype
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    lead = (1,) * (x.dim() - 2)
    c = cos.reshape(lead + tuple(cos.shape))
    s = sin.reshape(lead + tuple(sin.shape))
    rotated = t.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    return rotated.to(orig_dtype)


def apply_rope_complex(x, rot):
    """Rotate interleaved pairs as one complex multiply (serving fast path).

    ``x`` is ``[..., T, D]`` and ``rot`` is the complex rotation
    ``cos + i sin`` of shape ``[T, D // 2]`` (complex64), i.e. exactly the
    tables :func:`rope_tables` builds. The arithmetic is the same rotation as
    :func:`apply_rope` - ``(x1 + i x2) * (c + i s)`` - expressed as one complex
    multiply kernel instead of the mul/mul/sub/mul/mul/add/stack chain, which
    matters for the one-token serving loop where every kernel launch is
    exposed. Float32 arithmetic, cast back to the input dtype.
    """
    t = _require_torch()
    if x.dim() < 2:
        raise ValueError(f"x must be [..., T, D], got shape {tuple(x.shape)}")
    d = int(x.shape[-1])
    if d % 2:
        raise ValueError(f"x last dim must be even for interleaved RoPE, got {d}")
    half = d // 2
    if tuple(rot.shape) != (int(x.shape[-2]), half):
        raise ValueError(
            f"rot must be [{x.shape[-2]}, {half}] for x {tuple(x.shape)}, "
            f"got {tuple(rot.shape)}"
        )
    orig_dtype = x.dtype
    xf = x.float()
    lead = (1,) * (x.dim() - 2)
    rotation = rot.reshape(lead + tuple(rot.shape))
    pairs = t.view_as_complex(xf.reshape(*xf.shape[:-1], half, 2))
    return t.view_as_real(pairs * rotation).flatten(-2).to(orig_dtype)


@dataclass(frozen=True)
class RoPE:
    """One frozen RoPE convention: ``head_dim`` pairs and a base frequency.

    Frozen on purpose - a block may cache tables, but the convention itself
    (interleaved pairs, float32, this base) cannot be mutated after creation.
    """

    head_dim: int
    base: float = DEFAULT_ROPE_BASE

    def __post_init__(self) -> None:
        head_dim = int(self.head_dim)
        if head_dim < 2 or head_dim % 2:
            raise ValueError(f"head_dim must be even and >= 2, got {self.head_dim!r}")
        base = float(self.base)
        if not math.isfinite(base) or base <= 0:
            raise ValueError(f"base must be a positive finite number, got {self.base!r}")

    @property
    def half_dim(self) -> int:
        return int(self.head_dim) // 2

    def tables(self, n_pos: int, device: Any = None) -> tuple[Any, Any]:
        """``(cos, sin)`` ``[n_pos, half_dim]`` float32 for this convention."""
        return rope_tables(n_pos, self.half_dim, self.base, device=device)

    def apply(self, x, cos=None, sin=None):
        """Rotate ``x``; tables are built from position 0 when not supplied."""
        if int(x.shape[-1]) != int(self.head_dim):
            raise ValueError(
                f"x last dim {x.shape[-1]} != head_dim {self.head_dim}"
            )
        if cos is None or sin is None:
            cos, sin = self.tables(x.shape[-2], device=x.device)
        return apply_rope(x, cos, sin)
