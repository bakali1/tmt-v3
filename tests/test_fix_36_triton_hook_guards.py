"""Regression tests for Issue #36: Triton FP32 fast-path forward hook guards.

Verifies that:
1. ``FrontEnd.logits`` bypasses ``FusedLinearNN`` when ``self.head`` has
   forward hooks attached so hooks execute and receive gradients; without
   hooks it remains eligible for the Triton fast path. (``self.embedding``
   is only weight-tied storage here and is not called by ``logits()``.)
2. ``DeltaBlock._linear`` bypasses ``FusedLinearNN`` when ``lin`` (any of
   ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``) has forward hooks attached
   so hooks execute and receive gradients; without hooks it remains eligible
   for the Triton fast path.
3. ``RMSNorm`` has no child ``nn.Module`` bypassed by ``FusedRMSNorm.apply``,
   so forward hooks registered on ``RMSNorm`` still execute and receive
   gradients while hitting the mocked CUDA+Triton ``FusedRMSNorm`` path.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tmt3.core import _triton_tmt0  # noqa: E402
from tmt3.core import delta_block, frontend  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


def _force_fake_cuda_fp32_triton(monkeypatch):
    """Simulate a CUDA FP32 + Triton-available environment on CPU tensors."""
    monkeypatch.setattr(_triton_tmt0, "triton_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: False)


@requires_torch
def test_frontend_logits_hook_guard_bypasses_triton(monkeypatch):
    torch.manual_seed(0)
    fe = frontend.FrontEnd(kind="byte", d_model=16)
    hidden = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)

    with torch.no_grad():
        base_out = fe.logits(hidden).clone()

    triton_calls: list[str] = []

    def _forbidden_linear(inp, weight):
        triton_calls.append("FusedLinearNN")
        raise AssertionError("FusedLinearNN must not bypass FrontEnd.head forward hooks")

    _force_fake_cuda_fp32_triton(monkeypatch)
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedLinearNN",
        types.SimpleNamespace(apply=_forbidden_linear),
        raising=False,
    )

    scale = torch.nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
    hook_hits: list[str] = []

    def _hook(_mod, _inp, out):
        hook_hits.append("head")
        return out + scale * out

    handle = fe.head.register_forward_hook(_hook)
    try:
        out = fe.logits(hidden)
        loss = out.pow(2).mean()
        loss.backward()
    finally:
        handle.remove()

    assert triton_calls == []
    assert hook_hits == ["head"]
    assert not torch.allclose(out.detach(), base_out)
    assert scale.grad is not None
    assert scale.grad.abs().sum().item() > 0.0


@requires_torch
def test_frontend_logits_triton_fast_path_eligible_without_hooks(monkeypatch):
    torch.manual_seed(1)
    fe = frontend.FrontEnd(kind="byte", d_model=16)
    hidden = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)

    monkeypatch.setattr(_triton_tmt0, "triton_available", lambda: False)
    eager_out = fe.logits(hidden)
    eager_out.pow(2).mean().backward()
    eager_grad = fe.embedding.weight.grad.detach().clone()
    fe.zero_grad(set_to_none=True)
    hidden.grad = None

    calls: list[str] = []

    def _spy_linear(inp, weight):
        calls.append("FusedLinearNN")
        return torch.nn.functional.linear(inp, weight)

    _force_fake_cuda_fp32_triton(monkeypatch)
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedLinearNN",
        types.SimpleNamespace(apply=_spy_linear),
        raising=False,
    )

    assert not getattr(fe.head, "_forward_hooks", None)
    fast_out = fe.logits(hidden)
    fast_out.pow(2).mean().backward()

    assert calls == ["FusedLinearNN"]
    assert torch.allclose(fast_out, eager_out, atol=1e-6, rtol=1e-6)
    assert fe.embedding.weight.grad is not None
    assert torch.allclose(fe.embedding.weight.grad, eager_grad, atol=1e-6, rtol=1e-6)


@requires_torch
@pytest.mark.parametrize("proj_name", ["q_proj", "k_proj", "v_proj", "o_proj"])
def test_delta_block_linear_hook_guard_bypasses_triton(monkeypatch, proj_name):
    torch.manual_seed(0)
    block = delta_block.DeltaBlock(d_model=16, n_heads=2)
    lin = getattr(block, proj_name)
    x = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)

    with torch.no_grad():
        base_out = block._linear(x, lin).clone()

    triton_calls: list[str] = []

    def _forbidden_linear(inp, weight):
        triton_calls.append("FusedLinearNN")
        raise AssertionError(f"FusedLinearNN must not bypass DeltaBlock.{proj_name} forward hooks")

    _force_fake_cuda_fp32_triton(monkeypatch)
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedLinearNN",
        types.SimpleNamespace(apply=_forbidden_linear),
        raising=False,
    )

    scale = torch.nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
    hook_hits: list[str] = []

    def _hook(_mod, _inp, out):
        hook_hits.append(proj_name)
        return out + scale * out

    handle = lin.register_forward_hook(_hook)
    try:
        out = block._linear(x, lin)
        loss = out.pow(2).mean()
        loss.backward()
    finally:
        handle.remove()

    assert triton_calls == []
    assert hook_hits == [proj_name]
    assert not torch.allclose(out.detach(), base_out)
    assert scale.grad is not None
    assert scale.grad.abs().sum().item() > 0.0


@requires_torch
@pytest.mark.parametrize("proj_name", ["q_proj", "k_proj", "v_proj", "o_proj"])
def test_delta_block_linear_triton_fast_path_eligible_without_hooks(monkeypatch, proj_name):
    torch.manual_seed(1)
    block = delta_block.DeltaBlock(d_model=16, n_heads=2)
    lin = getattr(block, proj_name)
    x = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)

    monkeypatch.setattr(_triton_tmt0, "triton_available", lambda: False)
    eager_out = block._linear(x, lin)
    eager_out.pow(2).mean().backward()
    eager_grad = lin.weight.grad.detach().clone()
    lin.zero_grad(set_to_none=True)
    x.grad = None

    calls: list[str] = []

    def _spy_linear(inp, weight):
        calls.append("FusedLinearNN")
        return torch.nn.functional.linear(inp, weight)

    _force_fake_cuda_fp32_triton(monkeypatch)
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedLinearNN",
        types.SimpleNamespace(apply=_spy_linear),
        raising=False,
    )

    assert not getattr(lin, "_forward_hooks", None)
    fast_out = block._linear(x, lin)
    fast_out.pow(2).mean().backward()

    assert calls == ["FusedLinearNN"]
    assert torch.allclose(fast_out, eager_out, atol=1e-6, rtol=1e-6)
    assert lin.weight.grad is not None
    assert torch.allclose(lin.weight.grad, eager_grad, atol=1e-6, rtol=1e-6)


@requires_torch
def test_rmsnorm_forward_hook_fires_with_triton_fast_path(monkeypatch):
    torch.manual_seed(0)
    norm = pretrain.RMSNorm(d_model=16)
    x = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)

    calls: list[str] = []

    def _spy_rmsnorm(inp, weight, eps):
        calls.append("FusedRMSNorm")
        scale = torch.rsqrt(inp.pow(2).mean(dim=-1, keepdim=True) + eps)
        return inp * scale * weight

    _force_fake_cuda_fp32_triton(monkeypatch)
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedRMSNorm",
        types.SimpleNamespace(apply=_spy_rmsnorm),
        raising=False,
    )

    scale = torch.nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
    hook_hits: list[str] = []

    def _hook(_mod, _inp, out):
        hook_hits.append("rmsnorm")
        return out + scale * out

    handle = norm.register_forward_hook(_hook)
    try:
        out = norm(x)
        loss = out.pow(2).mean()
        loss.backward()
    finally:
        handle.remove()

    assert calls == ["FusedRMSNorm"]
    assert hook_hits == ["rmsnorm"]
    assert scale.grad is not None
    assert scale.grad.abs().sum().item() > 0.0
