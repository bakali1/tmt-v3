"""Gate for the sliding-window attention layer (W-C2).

CPU-only and fast. torch is not a repo dependency: these tests run when torch
is importable (or ``$TMT_TORCH_SITE`` points at an offline torch site-packages)
and skip otherwise.

Covered:
- parity against a naive explicit masked-softmax reference (rel-err <= 1e-4 fp32)
- the window bound: query ``t`` attends exactly to ``t-511..t``
- the KV cache stays bounded and cached == uncached outputs
- causality: no future leakage
- parameters(): complete set, gradients flow
"""

from __future__ import annotations

import math

import pytest

from tmt3.core import window_attn
from tmt3.core.param_roles import ROLES, build_optimizer, tag_parameters
from tmt3.core.window_attn import WindowAttention
from tmt3.train.pretrain import _block_role_map

torch = window_attn.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)


# ---------------------------------------------------------------------------
# helpers: an independent, naive reference (explicit masks + softmax, fp64)
# ---------------------------------------------------------------------------
def _naive_rope(x, offset: int):
    """GPT-NeoX-style interleaved RoPE, float64, base 10000 (the documented default)."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float64) / half))
    pos = torch.arange(offset, offset + x.shape[-2], dtype=torch.float64)
    angles = pos[:, None] * inv_freq[None, :]
    cos, sin = angles.cos(), angles.sin()
    x1 = x[..., 0::2].double()
    x2 = x[..., 1::2].double()
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return out.to(x.dtype)


def _naive_forward(attn: WindowAttention, x, cache=None):
    """Reference forward: per-query explicit window mask, softmax, no SDPA.

    ``cache`` is the cache as it was BEFORE the call (a WindowKVCache or None).
    """
    b, seq, _ = x.shape
    h, dh = attn.n_heads, attn.d_head
    qkv = x @ attn.qkv.weight.t() + attn.qkv.bias
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(b, seq, h, dh).transpose(1, 2)
    k = k.view(b, seq, h, dh).transpose(1, 2)
    v = v.view(b, seq, h, dh).transpose(1, 2)

    offset = 0 if cache is None else cache.pos
    q = _naive_rope(q, offset)
    k = _naive_rope(k, offset)

    if cache is not None:
        k_all = torch.cat((cache.k, k), dim=2)
        v_all = torch.cat((cache.v, v), dim=2)
    else:
        k_all, v_all = k, v
    prefix = k_all.shape[2] - seq

    qd, kd, vd = q.double(), k_all.double(), v_all.double()
    out = torch.zeros(b, h, seq, dh, dtype=torch.float64)
    scale = 1.0 / math.sqrt(dh)
    for i in range(seq):
        lo = max(0, prefix + i - attn.window + 1)
        hi = prefix + i
        scores = torch.einsum(
            "bhd,bhsd->bhs", qd[:, :, i], kd[:, :, lo:hi + 1]
        ) * scale
        probs = torch.softmax(scores, dim=-1)
        out[:, :, i] = torch.einsum("bhs,bhsd->bhd", probs, vd[:, :, lo:hi + 1])
    out = out.to(x.dtype).transpose(1, 2).reshape(b, seq, h * dh)
    return out @ attn.o.weight.t() + attn.o.bias


def _rel_err(a, b) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


# ---------------------------------------------------------------------------
# parity with the naive masked-softmax reference
# ---------------------------------------------------------------------------
@requires_torch
@pytest.mark.parametrize("seq_len", [6, 13])
def test_matches_naive_masked_softmax(seq_len):
    torch.manual_seed(0)
    attn = WindowAttention(d_model=32, n_heads=4, window=6)
    x = torch.randn(2, seq_len, 32)

    out, cache = attn.forward(x)
    ref = _naive_forward(attn, x)

    assert out.shape == x.shape
    assert _rel_err(out, ref) <= 1e-4
    assert cache.length == min(seq_len, attn.window)
    assert cache.pos == seq_len


@requires_torch
def test_matches_naive_masked_softmax_through_kv_cache():
    torch.manual_seed(1)
    attn = WindowAttention(d_model=16, n_heads=2, window=4)
    x = torch.randn(1, 11, 16)

    cache = None
    for start in range(0, 11, 3):
        chunk = x[:, start:start + 3]
        prev = cache
        ref = _naive_forward(attn, chunk, prev)  # cache BEFORE the call
        prev_k = None if prev is None else prev.k.clone()
        out, cache = attn.forward(chunk, prev)
        assert _rel_err(out, ref) <= 1e-4
        assert cache.length <= attn.window
        if prev_k is not None:
            # the input cache is treated as immutable
            assert torch.equal(prev.k, prev_k)
    assert cache.pos == 11


# ---------------------------------------------------------------------------
# window bound: token t attends only to t-511..t
# ---------------------------------------------------------------------------
@requires_torch
def test_window_bound_is_exactly_the_last_512_tokens():
    torch.manual_seed(2)
    attn = WindowAttention(d_model=16, n_heads=2, window=512)
    x = torch.randn(1, 700, 16)
    base, _ = attn.forward(x)

    def perturbed(pos):
        y = x.clone()
        y[:, pos] += 1.0
        out, _ = attn.forward(y)
        return out

    # 600 positions back from t=600: outside the window -> no output change
    far = perturbed(0)
    assert torch.allclose(base[:, 512:], far[:, 512:], atol=1e-6, rtol=0)

    # exact boundary for query 512: position 1 is inside (512-511), 0 is not
    edge = perturbed(1)
    assert not torch.allclose(base[:, 512], edge[:, 512], atol=1e-6, rtol=0)
    assert torch.allclose(base[:, 512], far[:, 512], atol=1e-6, rtol=0)


# ---------------------------------------------------------------------------
# bounded KV cache + cached == uncached
# ---------------------------------------------------------------------------
@requires_torch
def test_kv_cache_bounded_across_long_sequence_and_matches_uncached():
    torch.manual_seed(3)
    attn = WindowAttention(d_model=16, n_heads=2, window=8)
    x = torch.randn(1, 60, 16)

    full, full_cache = attn.forward(x)
    assert full_cache.length == 8
    assert full_cache.pos == 60

    cache = None
    outs = []
    for start in range(0, 60, 7):
        out, cache = attn.forward(x[:, start:start + 7], cache)
        assert cache.length <= attn.window
        outs.append(out)
    assert cache.pos == 60
    chunked = torch.cat(outs, dim=1)
    assert torch.allclose(chunked, full, atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
# causality: no future leakage
# ---------------------------------------------------------------------------
@requires_torch
def test_causality_no_future_leakage():
    torch.manual_seed(4)
    attn = WindowAttention(d_model=16, n_heads=2, window=8)
    x = torch.randn(1, 12, 16)
    base, _ = attn.forward(x)

    y = x.clone()
    y[:, 7] += 1.0
    out, _ = attn.forward(y)

    assert torch.allclose(base[:, :7], out[:, :7], atol=1e-7, rtol=0)
    assert not torch.allclose(base[:, 7], out[:, 7])


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
@requires_torch
def test_parameters_are_complete_and_receive_gradients():
    attn = WindowAttention(d_model=16, n_heads=2, window=8)
    params = attn.parameters()
    assert len(params) == 4  # qkv weight/bias, o weight/bias
    assert sum(p.numel() for p in params) == 4 * 16 * 16 + 4 * 16

    x = torch.randn(1, 6, 16)
    out, _ = attn.forward(x)
    out.sum().backward()
    for p in params:
        assert p.grad is not None


# ---------------------------------------------------------------------------
# F3 / ADR-0011: complete parameter-role declaration (W-C10)
# ---------------------------------------------------------------------------
@requires_torch
def test_param_roles_cover_every_parameter():
    attn = WindowAttention(d_model=16, n_heads=2, window=8)
    roles = attn.param_roles()
    assert tuple(roles) == ROLES
    declared = [p for role in ROLES for p in roles[role]]
    assert len({id(p) for p in declared}) == len(declared)
    assert {id(p) for p in declared} == {id(p) for p in attn.parameters()}
    # qkv/o are ordinary weights; nothing in this layer is wd-sensitive.
    assert roles["weight"] and all(roles[r] == [] for r in ROLES if r != "weight")

    tagged = tag_parameters(attn)  # succeeds: every parameter is declared
    assert {id(p) for role in ROLES for p in tagged[role]} == {
        id(p) for p in attn.parameters()
    }
    # the trainer's bridge has nothing to default to "weight"
    _, defaulted = _block_role_map(attn)
    assert defaulted == []

    optimizer = build_optimizer(tagged, lr=1e-3, wd=0.1)
    groups = {group["role"]: group for group in optimizer.param_groups}
    assert set(groups) == {"weight"}
    assert groups["weight"]["weight_decay"] == 0.1


@requires_torch
def test_missing_role_declaration_raises_untagged_error(monkeypatch):
    attn = WindowAttention(d_model=16, n_heads=2, window=8)
    # Drop one entry from the role map: the next parameter of that module is
    # untagged and must be named in the error, never defaulted to "weight".
    monkeypatch.setattr(attn, "PARAM_ROLE_TAGS", {"qkv": "weight"})
    with pytest.raises(ValueError, match=r"untagged parameter 'o\.weight'"):
        attn.param_roles()


# ---------------------------------------------------------------------------
# Pascal (MX150 / sm_61) capability gate: strictly opt-in, FP32, no autocast
# ---------------------------------------------------------------------------
def _patch_capability(monkeypatch, capability):
    """CPU-only: fake the CUDA compute capability seen by the predicate."""
    monkeypatch.setattr(
        window_attn.torch.cuda,
        "get_device_capability",
        lambda *args, **kwargs: tuple(capability),
    )


@requires_torch
def test_mx150_flag_unset_disables_kernels(monkeypatch):
    monkeypatch.delenv("TMT_MX150_KERNELS", raising=False)
    _patch_capability(monkeypatch, (6, 1))
    assert not window_attn.mx150_kernels_enabled(
        device="cuda", dtype=window_attn.torch.float32
    )


@requires_torch
def test_mx150_flag_set_wrong_capability_disables_kernels(monkeypatch):
    monkeypatch.setenv("TMT_MX150_KERNELS", "1")
    _patch_capability(monkeypatch, (7, 5))  # T4 sm_75
    assert not window_attn.mx150_kernels_enabled(
        device="cuda", dtype=window_attn.torch.float32
    )


@requires_torch
def test_mx150_flag_set_fp16_disables_kernels(monkeypatch):
    monkeypatch.setenv("TMT_MX150_KERNELS", "1")
    _patch_capability(monkeypatch, (6, 1))
    assert not window_attn.mx150_kernels_enabled(
        device="cuda", dtype=window_attn.torch.float16
    )


@requires_torch
def test_mx150_flag_set_capability_and_fp32_enables_kernels(monkeypatch):
    monkeypatch.setenv("TMT_MX150_KERNELS", "1")
    _patch_capability(monkeypatch, (6, 1))
    assert window_attn.mx150_kernels_enabled(
        device="cuda", dtype=window_attn.torch.float32
    )


@requires_torch
def test_mx150_autocast_active_disables_kernels(monkeypatch):
    monkeypatch.setenv("TMT_MX150_KERNELS", "1")
    _patch_capability(monkeypatch, (6, 1))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert not window_attn.mx150_kernels_enabled(
            device="cuda", dtype=window_attn.torch.float32
        )
