"""Tests for Lane T2-C: fused QKV bias+RoPE+layout with additive LoRA hooks.

CUDA/Triton are unavailable on CPU, so ``_QKVBiasRoPELayout`` and
``_FusedLinearBias`` are stubbed with exact PyTorch autograd equivalents and
tensor ``is_cuda`` flags are simulated via a thin monkeypatch on
``torch.Tensor.is_cuda`` so we exercise the real dispatch logic, hook
classification, forward parity, and backward gradient parity.
"""

from __future__ import annotations

import copy
import functools
from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

from tmt3.core import rope as rope_mod
from tmt3.core import window_attn
from tmt3.core.window_attn import WindowAttention, WindowKVCache
from tmt3.moe.experts import ExpertConfig, ExpertStack


class _StubQKVBiasRoPELayout(torch.autograd.Function):
    """Exact CPU reference implementation of Triton ``QKVBiasRoPELayout``."""

    calls: int = 0

    @staticmethod
    def forward(ctx, qkv, bias, cos, sin):
        _StubQKVBiasRoPELayout.calls += 1
        b, seq, three_dm = qkv.shape
        dm = three_dm // 3
        half = cos.shape[1]
        d_head = 2 * half
        n_heads = dm // d_head
        qkv_b = qkv + bias
        q, k, v = qkv_b.chunk(3, dim=-1)
        q = q.view(b, seq, n_heads, d_head).transpose(1, 2)
        k = k.view(b, seq, n_heads, d_head).transpose(1, 2)
        v = v.view(b, seq, n_heads, d_head).transpose(1, 2)
        q = rope_mod.apply_rope(q, cos, sin).transpose(1, 2).contiguous()
        k = rope_mod.apply_rope(k, cos, sin).transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        ctx.save_for_backward(cos, sin)
        ctx.bias_dtype = bias.dtype
        ctx.shape_info = (b, seq, n_heads, d_head)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        b, seq, n_heads, d_head = ctx.shape_info
        c = cos[None, :, None, :]
        s = sin[None, :, None, :]

        def _inv_rope(g):
            ge, go = g[..., 0::2], g[..., 1::2]
            out = torch.empty_like(g)
            out[..., 0::2] = ge * c + go * s
            out[..., 1::2] = -ge * s + go * c
            return out

        gq = _inv_rope(dq.contiguous()).reshape(b, seq, n_heads * d_head)
        gk = _inv_rope(dk.contiguous()).reshape(b, seq, n_heads * d_head)
        gv = dv.contiguous().reshape(b, seq, n_heads * d_head)
        gqkv = torch.cat((gq, gk, gv), dim=-1)
        gb = gqkv.reshape(-1, gqkv.shape[-1]).sum(dim=0).to(ctx.bias_dtype)
        return gqkv, gb, None, None


class _StubFusedLinearBias(torch.autograd.Function):
    """Exact CPU reference spy for ``_FusedLinearBias``."""

    calls: int = 0
    bias_args: list[bool] = []

    @staticmethod
    def forward(ctx, x, weight, bias):
        _StubFusedLinearBias.calls += 1
        _StubFusedLinearBias.bias_args.append(bias is not None)
        out = F.linear(x, weight, bias)
        ctx.save_for_backward(x, weight, bias if bias is not None else torch.empty(0))
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, bias = ctx.saved_tensors
        g2 = grad_out.reshape(-1, weight.shape[0])
        x2 = x.reshape(-1, weight.shape[1])
        gx = (g2 @ weight).reshape(x.shape) if ctx.needs_input_grad[0] else None
        gw = g2.t() @ x2 if ctx.needs_input_grad[1] else None
        gb = g2.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return gx, gw, gb


@contextmanager
def _mock_fused_env(monkeypatch, *, amp: bool = False):
    """Enable the fused dispatch path on CPU with spy stubs."""
    _StubQKVBiasRoPELayout.calls = 0
    _StubFusedLinearBias.calls = 0
    _StubFusedLinearBias.bias_args = []

    monkeypatch.setattr(window_attn, "_TRITON_WINDOW_AVAILABLE", True)
    monkeypatch.setattr(window_attn, "_QKVBiasRoPELayout", _StubQKVBiasRoPELayout)
    monkeypatch.setattr(window_attn, "_FusedLinearBias", _StubFusedLinearBias)
    monkeypatch.setattr(window_attn, "_autocast_active", lambda _t: amp)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _dev=None: (7, 5)
    )
    # Simulate CUDA tensors on CPU so the CUDA-only dispatch predicates fire.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    yield


def _make_additive_qkv_hook(a, b, scale: float = 0.5):
    def hook(module, inputs, output):
        x = inputs[0]
        delta = F.linear(F.linear(x, a), b) * scale
        return output + delta.repeat(1, 1, 3)

    return window_attn.AdditiveQKVHook(hook, params=(a, b))


def _make_o_hook(a, b, scale: float = 0.5):
    def hook(module, inputs, output):
        x = inputs[0]
        delta = F.linear(F.linear(x, a), b) * scale
        return output + delta

    return hook


def _run_unfused(attn: WindowAttention, x: torch.Tensor):
    orig_flag = window_attn._TRITON_WINDOW_AVAILABLE
    orig_qkv = window_attn._QKVBiasRoPELayout
    window_attn._TRITON_WINDOW_AVAILABLE = False
    window_attn._QKVBiasRoPELayout = None
    try:
        out, cache = attn.forward(x)
    finally:
        window_attn._TRITON_WINDOW_AVAILABLE = orig_flag
        window_attn._QKVBiasRoPELayout = orig_qkv
    return out, cache


def test_qkv_and_o_additive_hooks_fwd_and_bwd_parity(monkeypatch):
    """(i) qkv + o additive LoRA hooks fuse qkv and match unfused fwd+bwd."""
    torch.manual_seed(0)
    d_model, n_heads, window, rank = 32, 4, 8, 4
    attn_ref = WindowAttention(d_model=d_model, n_heads=n_heads, window=window)
    attn_fused = WindowAttention(d_model=d_model, n_heads=n_heads, window=window)
    attn_fused.qkv.load_state_dict(copy.deepcopy(attn_ref.qkv.state_dict()))
    attn_fused.o.load_state_dict(copy.deepcopy(attn_ref.o.state_dict()))
    # Non-zero bias so any missing/double-applied bias is immediately caught.
    with torch.no_grad():
        attn_ref.qkv.bias.copy_(torch.randn_like(attn_ref.qkv.bias) * 0.1)
        attn_fused.qkv.bias.copy_(attn_ref.qkv.bias)

    a_q = torch.nn.Parameter(torch.randn(rank, d_model) * 0.1)
    b_q = torch.nn.Parameter(torch.randn(d_model, rank) * 0.1)
    a_o = torch.nn.Parameter(torch.randn(rank, d_model) * 0.1)
    b_o = torch.nn.Parameter(torch.randn(d_model, rank) * 0.1)
    a_q2 = torch.nn.Parameter(a_q.detach().clone())
    b_q2 = torch.nn.Parameter(b_q.detach().clone())
    a_o2 = torch.nn.Parameter(a_o.detach().clone())
    b_o2 = torch.nn.Parameter(b_o.detach().clone())

    attn_ref.qkv.register_forward_hook(_make_additive_qkv_hook(a_q, b_q))
    attn_ref.o.register_forward_hook(_make_o_hook(a_o, b_o))
    attn_fused.qkv.register_forward_hook(_make_additive_qkv_hook(a_q2, b_q2))
    attn_fused.o.register_forward_hook(_make_o_hook(a_o2, b_o2))

    x_ref = torch.randn(2, 6, d_model, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 6, d_model)

    out_ref, _ = _run_unfused(attn_ref, x_ref)
    out_ref.backward(grad_out)

    with _mock_fused_env(monkeypatch):
        out_fused, _ = attn_fused.forward(x_fused)
        out_fused.backward(grad_out)
        assert _StubQKVBiasRoPELayout.calls == 1
        assert _StubFusedLinearBias.calls == 1
        assert _StubFusedLinearBias.bias_args == [False]

    fwd_diff = (out_fused - out_ref).abs().max().item()
    assert fwd_diff < 1e-5, f"fwd diff {fwd_diff}"
    for name, pf, pr in (
        ("x", x_fused.grad, x_ref.grad),
        ("qkv.weight", attn_fused.qkv.weight.grad, attn_ref.qkv.weight.grad),
        ("qkv.bias", attn_fused.qkv.bias.grad, attn_ref.qkv.bias.grad),
        ("o.weight", attn_fused.o.weight.grad, attn_ref.o.weight.grad),
        ("a_q", a_q2.grad, a_q.grad),
        ("b_q", b_q2.grad, b_q.grad),
        ("a_o", a_o2.grad, a_o.grad),
        ("b_o", b_o2.grad, b_o.grad),
    ):
        assert pf is not None and pr is not None, f"missing grad for {name}"
        diff = (pf - pr).abs().max().item()
        assert diff < 1e-5, f"{name} grad diff {diff}"


def test_t2b_composition_frozen_base_and_detached_x_still_fuses(monkeypatch):
    """(ii) T2-B: x.requires_grad=False & frozen base + trainable LoRA hook fuses."""
    torch.manual_seed(1)
    d_model, n_heads, window, rank = 32, 4, 8, 4
    attn_ref = WindowAttention(d_model=d_model, n_heads=n_heads, window=window)
    attn_fused = WindowAttention(d_model=d_model, n_heads=n_heads, window=window)
    attn_fused.qkv.load_state_dict(copy.deepcopy(attn_ref.qkv.state_dict()))
    attn_fused.o.load_state_dict(copy.deepcopy(attn_ref.o.state_dict()))
    with torch.no_grad():
        attn_ref.qkv.bias.copy_(torch.randn_like(attn_ref.qkv.bias) * 0.2)
        attn_fused.qkv.bias.copy_(attn_ref.qkv.bias)

    for attn in (attn_ref, attn_fused):
        for p in (attn.qkv.weight, attn.qkv.bias, attn.o.weight, attn.o.bias):
            p.requires_grad_(False)

    a_ref = torch.nn.Parameter(torch.randn(rank, d_model) * 0.1)
    b_ref = torch.nn.Parameter(torch.randn(d_model, rank) * 0.1)
    a_fused = torch.nn.Parameter(a_ref.detach().clone())
    b_fused = torch.nn.Parameter(b_ref.detach().clone())

    attn_ref.qkv.register_forward_hook(_make_additive_qkv_hook(a_ref, b_ref))
    attn_fused.qkv.register_forward_hook(_make_additive_qkv_hook(a_fused, b_fused))

    x = torch.randn(2, 6, d_model, requires_grad=False)
    grad_out = torch.randn(2, 6, d_model)

    out_ref, _ = _run_unfused(attn_ref, x)
    assert out_ref.requires_grad
    out_ref.backward(grad_out)

    with _mock_fused_env(monkeypatch):
        out_fused, _ = attn_fused.forward(x)
        assert out_fused.requires_grad
        assert _StubQKVBiasRoPELayout.calls == 1
        # Neither x nor weight requires grad, so F.linear is used instead of _FusedLinearBias.
        assert _StubFusedLinearBias.calls == 0
        out_fused.backward(grad_out)

    assert (out_fused - out_ref).abs().max().item() < 1e-5
    assert (a_fused.grad - a_ref.grad).abs().max().item() < 1e-5
    assert (b_fused.grad - b_ref.grad).abs().max().item() < 1e-5
    assert attn_fused.qkv.weight.grad is None
    assert attn_fused.qkv.bias.grad is None


def test_unknown_and_pre_and_kwargs_hooks_fall_back_to_unfused(monkeypatch):
    """(iii) Any unknown, non-additive, pre-, or kwargs-hook disables fusion."""
    torch.manual_seed(2)
    x = torch.randn(1, 4, 32, requires_grad=True)

    # Unknown forward hook (even if additive, not marked/known)
    attn = WindowAttention(d_model=32, n_heads=4, window=8)
    attn.qkv.register_forward_hook(lambda m, i, o: o * 2.0)
    with _mock_fused_env(monkeypatch):
        out, _ = attn.forward(x)
        assert _StubQKVBiasRoPELayout.calls == 0
        assert out.shape == x.shape

    # Pre-hook alongside additive hook
    attn2 = WindowAttention(d_model=32, n_heads=4, window=8)
    a = torch.nn.Parameter(torch.randn(4, 32) * 0.1)
    b = torch.nn.Parameter(torch.randn(32, 4) * 0.1)
    attn2.qkv.register_forward_hook(_make_additive_qkv_hook(a, b))
    attn2.qkv.register_forward_pre_hook(lambda m, i: i)
    with _mock_fused_env(monkeypatch):
        attn2.forward(x)
        assert _StubQKVBiasRoPELayout.calls == 0

    # Kwargs forward hook
    attn3 = WindowAttention(d_model=32, n_heads=4, window=8)
    attn3.qkv.register_forward_hook(lambda m, i, kw, o: o, with_kwargs=True)
    with _mock_fused_env(monkeypatch):
        attn3.forward(x)
        assert _StubQKVBiasRoPELayout.calls == 0


def test_kv_cache_and_no_grad_fall_back_to_unfused(monkeypatch):
    """(iv) Preserves #34/#41/#80 decode and no_grad guards."""
    torch.manual_seed(3)
    attn = WindowAttention(d_model=32, n_heads=4, window=8)
    a = torch.nn.Parameter(torch.randn(4, 32) * 0.1)
    b = torch.nn.Parameter(torch.randn(32, 4) * 0.1)
    attn.qkv.register_forward_hook(_make_additive_qkv_hook(a, b))
    x = torch.randn(1, 4, 32, requires_grad=True)

    cache = WindowKVCache(k=None, v=None, pos=0, ring=False)
    with _mock_fused_env(monkeypatch):
        attn.forward(x, kv_cache=cache)
        assert _StubQKVBiasRoPELayout.calls == 0

    with _mock_fused_env(monkeypatch), torch.no_grad():
        attn.forward(x)
        assert _StubQKVBiasRoPELayout.calls == 0


def test_o_hook_does_not_disable_qkv_fusion_and_keeps_o_guard(monkeypatch):
    """(v) self.o hook still allows qkv fusion while bypassing _FusedLinearBias on self.o."""
    torch.manual_seed(4)
    attn = WindowAttention(d_model=32, n_heads=4, window=8)
    o_hook_calls = []

    def o_hook(module, inputs, output):
        o_hook_calls.append(1)
        return output

    attn.o.register_forward_hook(o_hook)
    x = torch.randn(1, 4, 32, requires_grad=True)

    with _mock_fused_env(monkeypatch):
        from tmt3.core import _triton_tmt0

        monkeypatch.setattr(_triton_tmt0, "triton_available", lambda: True)
        attn.forward(x)
        # qkv fused path ran once (with _FusedLinearBias bias=None).
        assert _StubQKVBiasRoPELayout.calls == 1
        assert _StubFusedLinearBias.calls == 1
        assert _StubFusedLinearBias.bias_args == [False]
        # self.o hook executed (not bypassed by _FusedLinearBias).
        assert len(o_hook_calls) == 1


class _TinyHolder(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block


class _TinyMLP(torch.nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.gate = torch.nn.Linear(d_model, d_model)
        self.up = torch.nn.Linear(d_model, d_model)
        self.down = torch.nn.Linear(d_model, d_model)


class _TinyFrontend(torch.nn.Module):
    def __init__(self, vocab: int, d_model: int):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, d_model)


class _TinyModel(torch.nn.Module):
    def __init__(self, n_layers: int = 2, d_model: int = 32, n_heads: int = 4):
        super().__init__()
        self.frontend = _TinyFrontend(64, d_model)
        self.norms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(d_model) for _ in range(n_layers)]
        )
        self.blocks = torch.nn.ModuleList()
        self.mlps = torch.nn.ModuleList()
        for _ in range(n_layers):
            wa = WindowAttention(d_model=d_model, n_heads=n_heads, window=8)
            mod = torch.nn.Module()
            mod.qkv = wa.qkv
            mod.o = wa.o
            mod._wa = wa
            self.blocks.append(_TinyHolder(mod))
            self.mlps.append(_TinyMLP(d_model))


@pytest.mark.parametrize("mixed_ranks", [False, True])
def test_expert_stack_real_hook_attachment_fuses_and_matches_unfused(
    monkeypatch, mixed_ranks: bool
):
    """(vi) Real ExpertStack hooks fuse on layer 1 (T2-B style) and match unfused."""
    torch.manual_seed(5 if not mixed_ranks else 6)
    d_model = 32
    model_ref = _TinyModel(n_layers=2, d_model=d_model, n_heads=4)
    with torch.no_grad():
        model_ref.blocks[1].block.qkv.bias.add_(0.05)
    model_fused = copy.deepcopy(model_ref)
    for m in (model_ref, model_fused):
        for p in m.parameters():
            p.requires_grad_(False)

    cfg = ExpertConfig(
        n_experts=2,
        top_k=1,
        rank=4,
        alpha=8.0,
        targets=("qkv_q", "qkv_k", "qkv_v", "o"),
        split_layer=1,
        expert_ranks=(4, 2) if mixed_ranks else None,
    )
    stack_ref = ExpertStack(model_ref, cfg)
    stack_fused = ExpertStack(model_fused, cfg)
    stack_fused.load_state_dict(stack_ref.state_dict())
    stack_ref.attach_hooks(model_ref)
    stack_fused.attach_hooks(model_fused)

    try:
        # Check classification metadata directly on the real attached hook.
        can_fuse, has_hooks, has_trainable = window_attn._classify_qkv_hooks(
            model_fused.blocks[1].block.qkv
        )
        assert (can_fuse, has_hooks, has_trainable) == (True, True, True)

        # Disabled adapters must report has_trainable=False.
        stack_fused._adapters_enabled = False
        can_fuse_d, has_hooks_d, has_trainable_d = window_attn._classify_qkv_hooks(
            model_fused.blocks[1].block.qkv
        )
        assert (can_fuse_d, has_hooks_d, has_trainable_d) == (True, True, False)
        stack_fused._adapters_enabled = True

        # Prime routing state via split_layer pre-hook, then run WindowAttention.forward.
        ids = torch.randint(0, 64, (2, 6))
        h_ref = model_ref.frontend.embedding(ids)
        h_ref = model_ref.norms[1](h_ref)
        h_fused = model_fused.frontend.embedding(ids)
        h_fused = model_fused.norms[1](h_fused)

        wa_ref = model_ref.blocks[1].block._wa
        wa_fused = model_fused.blocks[1].block._wa
        wa_ref.qkv = model_ref.blocks[1].block.qkv
        wa_ref.o = model_ref.blocks[1].block.o
        wa_fused.qkv = model_fused.blocks[1].block.qkv
        wa_fused.o = model_fused.blocks[1].block.o

        grad_out = torch.randn_like(h_ref)
        out_ref, _ = _run_unfused(wa_ref, h_ref)
        out_ref.backward(grad_out)

        with _mock_fused_env(monkeypatch):
            out_fused, _ = wa_fused.forward(h_fused)
            assert _StubQKVBiasRoPELayout.calls == 1
            out_fused.backward(grad_out)

        assert (out_fused - out_ref).abs().max().item() < 1e-5
        max_gdiff = 0.0
        for (nr, pr), (nf, pf) in zip(
            stack_ref.named_parameters(), stack_fused.named_parameters()
        ):
            assert nr == nf
            if pr.grad is None and pf.grad is None:
                continue
            assert pr.grad is not None and pf.grad is not None, f"grad mismatch {nr}"
            diff = (pf.grad - pr.grad).abs().max().item()
            if diff > max_gdiff:
                max_gdiff = diff
        assert max_gdiff < 1e-5, f"ExpertStack grad diff {max_gdiff}"
    finally:
        stack_ref.detach_hooks()
        stack_fused.detach_hooks()


def test_functools_wraps_non_additive_rejected_and_matches_unfused(monkeypatch):
    """P1 Hook safety: functools.wraps wrapper cannot spoof AdditiveQKVHook."""
    torch.manual_seed(7)
    d_model = 32
    model_ref = _TinyModel(n_layers=2, d_model=d_model, n_heads=4)
    with torch.no_grad():
        model_ref.blocks[1].block.qkv.bias.fill_(0.5)
    model_test = copy.deepcopy(model_ref)

    def _fake_qkv_hook(module, inputs, output):
        return output

    _fake_qkv_hook.__module__ = "tmt3.moe.experts"
    _fake_qkv_hook.__qualname__ = (
        "ExpertStack.attach_hooks.<locals>.qkv_delta_hook.<locals>.hook"
    )
    _fake_qkv_hook._tmt3_additive_qkv = True

    @functools.wraps(_fake_qkv_hook)
    def non_additive_wrapper(module, inputs, output):
        # Deliberately output-dependent (non-additive) transformation.
        return output * 1.5 + 0.25

    wa_ref = model_ref.blocks[1].block._wa
    wa_test = model_test.blocks[1].block._wa
    wa_ref.qkv = model_ref.blocks[1].block.qkv
    wa_test.qkv = model_test.blocks[1].block.qkv
    wa_ref.qkv.register_forward_hook(non_additive_wrapper)
    wa_test.qkv.register_forward_hook(non_additive_wrapper)

    x = torch.randn(2, 6, d_model, requires_grad=True)
    out_ref, _ = _run_unfused(wa_ref, x)

    with _mock_fused_env(monkeypatch):
        can_fuse, has_hooks, _ = window_attn._classify_qkv_hooks(wa_test.qkv)
        assert can_fuse is False and has_hooks is True
        out_test, _ = wa_test.forward(x)
        assert _StubQKVBiasRoPELayout.calls == 0

    assert (out_test - out_ref).abs().max().item() == 0.0


def test_pre_hook_only_is_not_bypassed(monkeypatch):
    """P1 Hook safety: _forward_pre_hooks runs on self.qkv and self.o even without _forward_hooks."""
    torch.manual_seed(8)
    attn = WindowAttention(d_model=32, n_heads=4, window=8)
    qkv_pre_calls = []
    o_pre_calls = []

    def qkv_pre(module, inputs):
        qkv_pre_calls.append(1)
        return (inputs[0] * 2.0,)

    def o_pre(module, inputs):
        o_pre_calls.append(1)
        return (inputs[0] * 0.5,)

    attn.qkv.register_forward_pre_hook(qkv_pre)
    attn.o.register_forward_pre_hook(o_pre)

    x = torch.randn(1, 4, 32, requires_grad=True)
    out_ref, _ = _run_unfused(attn, x)
    assert len(qkv_pre_calls) == 1
    assert len(o_pre_calls) == 1

    qkv_pre_calls.clear()
    o_pre_calls.clear()
    with _mock_fused_env(monkeypatch):
        from tmt3.core import _triton_tmt0

        monkeypatch.setattr(_triton_tmt0, "triton_available", lambda: True)
        out_fused, _ = attn.forward(x)
        assert _StubQKVBiasRoPELayout.calls == 0
        assert _StubFusedLinearBias.calls == 0
        assert len(qkv_pre_calls) == 1
        assert len(o_pre_calls) == 1

    assert (out_fused - out_ref).abs().max().item() == 0.0


@pytest.mark.parametrize("mixed_ranks", [False, True])
@pytest.mark.parametrize("amp", [False, True])
def test_torch_compile_fullgraph_real_expert_stack(monkeypatch, mixed_ranks: bool, amp: bool):
    """P1 Dynamo: torch.compile(fullgraph=True) succeeds with zero CellVariable/graph breaks."""
    torch.manual_seed(9 if not mixed_ranks else 10)
    d_model = 32
    model = _TinyModel(n_layers=2, d_model=d_model, n_heads=4)
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = ExpertConfig(
        n_experts=2,
        top_k=1,
        rank=4,
        alpha=8.0,
        targets=("qkv_q", "qkv_k", "qkv_v", "o"),
        split_layer=1,
        expert_ranks=(4, 2) if mixed_ranks else None,
    )
    stack = ExpertStack(model, cfg)
    stack.attach_hooks(model)
    try:
        ids = torch.randint(0, 64, (2, 6))
        h = model.norms[1](model.frontend.embedding(ids))
        wa = model.blocks[1].block._wa
        wa.qkv = model.blocks[1].block.qkv
        wa.o = model.blocks[1].block.o

        def _fn(inp):
            out, _ = wa.forward(inp)
            return out

        torch._dynamo.reset()
        with _mock_fused_env(monkeypatch, amp=amp):
            out_eager = _fn(h)
            assert _StubQKVBiasRoPELayout.calls == 1
            torch._dynamo.reset()
            exp = torch._dynamo.explain(_fn)(h)
            assert exp.graph_count == 1, f"expected 1 graph, got {exp.graph_count}"
            assert exp.break_reasons == [], f"unexpected graph breaks: {exp.break_reasons}"
            torch._dynamo.reset()
            compiled_fn = torch.compile(_fn, fullgraph=True)
            out = compiled_fn(h)
            assert out.shape == h.shape
            assert out.requires_grad
            assert torch.isfinite(out).all()
            assert (out - out_eager).abs().max().item() < 1e-5
    finally:
        stack.detach_hooks()
        torch._dynamo.reset()


def test_amp_fp16_cancelling_bias_no_overflow(monkeypatch):
    """P1 AMP FP16 overflow: qkv_no_bias + delta > 65504 with cancelling negative bias stays finite."""
    torch.manual_seed(11)
    d_model, n_heads, window = 16, 2, 4
    attn_ref = WindowAttention(d_model=d_model, n_heads=n_heads, window=window)
    attn_fused = WindowAttention(d_model=d_model, n_heads=n_heads, window=window)
    with torch.no_grad():
        attn_ref.qkv.weight.zero_()
        # Set projection so x @ W^T = +60000 in FP16 on row 0, col 0.
        attn_ref.qkv.weight[0, 0] = 60000.0
        attn_ref.qkv.bias.zero_()
        attn_ref.qkv.bias[0] = -10000.0
        attn_ref.o.weight.copy_(torch.eye(d_model))
        attn_ref.o.bias.zero_()
        attn_fused.qkv.load_state_dict(copy.deepcopy(attn_ref.qkv.state_dict()))
        attn_fused.o.load_state_dict(copy.deepcopy(attn_ref.o.state_dict()))

    a = torch.nn.Parameter(torch.zeros(1, d_model))
    b = torch.nn.Parameter(torch.zeros(3 * d_model, 1))
    with torch.no_grad():
        a[0, 0] = 1.0
        b[0, 0] = 9968.0

    def _make_overflow_hook(a_p, b_p):
        def hook(module, inputs, output):
            delta = F.linear(F.linear(inputs[0], a_p), b_p).to(output.dtype)
            return output + delta

        return window_attn.AdditiveQKVHook(hook, params=(a_p, b_p))

    attn_ref.qkv.register_forward_hook(_make_overflow_hook(a, b))
    attn_fused.qkv.register_forward_hook(_make_overflow_hook(a, b))

    # Simulate AMP FP16 linear output (qkv_no_bias = 60000, bias = -10000).
    # Unfused: (60000 - 10000) + 9968 = 59968 (finite FP16).
    # Buggy fused: (60000 + 9968) -> inf before -10000 bias!
    orig_linear = F.linear

    def _amp_fp16_linear(inp, weight, bias=None):
        if weight is attn_ref.qkv.weight or weight is attn_fused.qkv.weight:
            return orig_linear(
                inp.half(),
                weight.half(),
                bias.half() if bias is not None else None,
            )
        if inp.dtype != weight.dtype:
            inp = inp.to(weight.dtype)
        return orig_linear(inp, weight, bias)

    x = torch.zeros(1, 2, d_model, requires_grad=True)
    with torch.no_grad():
        x[0, 0, 0] = 1.0

    recorded_qkv_unfused = []
    recorded_qkv_fused = []

    def _spy_unfused(m, i, o):
        recorded_qkv_unfused.append(o.detach().clone())

    attn_ref.qkv.register_forward_hook(_spy_unfused)

    monkeypatch.setattr(F, "linear", _amp_fp16_linear)
    out_ref, _ = _run_unfused(attn_ref, x)
    assert torch.isfinite(recorded_qkv_unfused[0]).all()
    assert recorded_qkv_unfused[0][0, 0, 0].item() == pytest.approx(59968.0)

    # Patch _StubQKVBiasRoPELayout to return fp32-compatible tensors after verifying qkv is finite.
    class _SpyFP16QKVLayout(_StubQKVBiasRoPELayout):
        @staticmethod
        def forward(ctx, qkv, bias, cos, sin):
            assert torch.isfinite(qkv).all(), f"qkv overflowed to inf/nan: {qkv[0,0,0]}"
            recorded_qkv_fused.append((qkv + bias).detach().clone())
            return _StubQKVBiasRoPELayout.forward(ctx, qkv.float(), bias.float(), cos, sin)

    with _mock_fused_env(monkeypatch, amp=True):
        monkeypatch.setattr(window_attn, "_QKVBiasRoPELayout", _SpyFP16QKVLayout)
        out_fused, _ = attn_fused.forward(x)
        assert _SpyFP16QKVLayout.calls == 1

    assert torch.isfinite(recorded_qkv_fused[0]).all()
    assert recorded_qkv_fused[0][0, 0, 0].item() == pytest.approx(59968.0)
    assert torch.isfinite(out_fused).all()
    assert (out_fused - out_ref).abs().max().item() < 1e-3
