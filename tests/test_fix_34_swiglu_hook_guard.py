"""Regression tests for Issue #34: SwiGLU.forward Triton FP32 hook guard.

Verifies that:
1. When forward hooks (e.g. LoRA / AdapterMoE adapters) are attached to any of
   ``SwiGLU.gate``, ``SwiGLU.up``, or ``SwiGLU.down``, the CUDA+Triton FP32
   no-autocast fast path is bypassed so hooks execute and receive gradients.
2. When no forward hooks are attached, the Triton fast-path eligibility guard
   remains enabled so pretrain/decode throughput is unaffected.
3. On live CUDA+Triton hardware (e.g. MX150), ``AdapterMoE`` slot-0 LoRA
   parameters on both ``qkv/o`` and ``gate/up/down`` update under both FP32
   (no autocast) and FP16-AMP.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.core import _triton_tmt0  # noqa: E402
from tmt3.moe import arms as moe_arms  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


def _tiny_cfg(seed: int = 0):
    return cl_train.build_pretrain_config(
        substrate=cl_train.TINY_SUBSTRATE,
        seq_len=32,
        batch_size=4,
        seed=seed,
        out_dir="runs/test",
    )


def _force_fake_cuda_fp32_triton(monkeypatch):
    """Simulate a CUDA FP32 + Triton-available environment on CPU tensors."""
    monkeypatch.setattr(_triton_tmt0, "triton_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda: False)


@requires_torch
@pytest.mark.parametrize("hooked_names", [("gate",), ("up",), ("down",), ("gate", "up", "down")])
def test_swiglu_hook_guard_bypasses_triton_when_submodule_hooked(monkeypatch, hooked_names):
    torch.manual_seed(0)
    mlp = pretrain.SwiGLU(d_model=16, d_ff=32)
    x = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)

    # Reference output before attaching hooks.
    with torch.no_grad():
        base_out = mlp(x).clone()

    triton_calls: list[str] = []

    def _forbidden_linear(inp, weight):
        triton_calls.append("FusedLinearNN")
        raise AssertionError("FusedLinearNN must not bypass SwiGLU forward hooks")

    def _forbidden_silu_mul(gate, up):
        triton_calls.append("FusedSiLUMul")
        raise AssertionError("FusedSiLUMul must not bypass SwiGLU forward hooks")

    _force_fake_cuda_fp32_triton(monkeypatch)
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedLinearNN",
        types.SimpleNamespace(apply=_forbidden_linear),
        raising=False,
    )
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedSiLUMul",
        types.SimpleNamespace(apply=_forbidden_silu_mul),
        raising=False,
    )

    scales: dict[str, torch.nn.Parameter] = {}
    hook_hits: list[str] = []
    handles = []
    try:
        for name in hooked_names:
            module = getattr(mlp, name)
            param = torch.nn.Parameter(torch.full((1,), 0.25, dtype=torch.float32))
            scales[name] = param

            def _make_hook(mod_name: str, scale_param: torch.nn.Parameter):
                def _hook(_mod, _inp, out):
                    hook_hits.append(mod_name)
                    return out + scale_param * out

                return _hook

            handles.append(module.register_forward_hook(_make_hook(name, param)))

        out = mlp(x)
        loss = out.pow(2).mean()
        loss.backward()
    finally:
        for h in handles:
            h.remove()

    assert triton_calls == []
    assert sorted(hook_hits) == sorted(hooked_names)
    assert not torch.allclose(out.detach(), base_out)
    for name, param in scales.items():
        assert param.grad is not None, f"hook param for {name} received grad=None"
        assert param.grad.abs().sum().item() > 0.0, f"hook param for {name} received zero grad"


@requires_torch
def test_swiglu_triton_fast_path_remains_eligible_without_hooks(monkeypatch):
    torch.manual_seed(1)
    mlp = pretrain.SwiGLU(d_model=16, d_ff=32)
    x = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)

    # Eager reference (no hooks, Triton unavailable).
    monkeypatch.setattr(_triton_tmt0, "triton_available", lambda: False)
    eager_out = mlp(x)
    eager_loss = eager_out.pow(2).mean()
    eager_loss.backward()
    eager_grads = {
        name: getattr(mlp, name).weight.grad.detach().clone()
        for name in ("gate", "up", "down")
    }
    mlp.zero_grad(set_to_none=True)
    x.grad = None

    # No hooks attached + simulated CUDA FP32 + Triton available.
    calls: list[str] = []

    def _spy_linear(inp, weight):
        calls.append("FusedLinearNN")
        return torch.nn.functional.linear(inp, weight)

    def _spy_silu_mul(gate, up):
        calls.append("FusedSiLUMul")
        return torch.nn.functional.silu(gate) * up

    _force_fake_cuda_fp32_triton(monkeypatch)
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedLinearNN",
        types.SimpleNamespace(apply=_spy_linear),
        raising=False,
    )
    monkeypatch.setattr(
        _triton_tmt0,
        "FusedSiLUMul",
        types.SimpleNamespace(apply=_spy_silu_mul),
        raising=False,
    )

    assert not getattr(mlp.gate, "_forward_hooks", None)
    assert not getattr(mlp.up, "_forward_hooks", None)
    assert not getattr(mlp.down, "_forward_hooks", None)

    fast_out = mlp(x)
    fast_loss = fast_out.pow(2).mean()
    fast_loss.backward()

    assert calls == ["FusedLinearNN", "FusedLinearNN", "FusedSiLUMul", "FusedLinearNN"]
    assert torch.allclose(fast_out, eager_out, atol=1e-6, rtol=1e-6)
    for name in ("gate", "up", "down"):
        grad = getattr(mlp, name).weight.grad
        assert grad is not None
        assert torch.allclose(grad, eager_grads[name], atol=1e-6, rtol=1e-6)


@requires_torch
@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "fp16-amp"])
def test_swiglu_adapter_moe_updates_qkv_o_and_mlp_lora_on_cuda(amp: bool):
    if not torch.cuda.is_available() or not _triton_tmt0.triton_available():
        pytest.skip("requires CUDA + Triton")

    torch.manual_seed(0)
    cfg = _tiny_cfg(seed=0)
    model = pretrain.ArmModel(cfg).to("cuda")
    for p in model.parameters():
        p.requires_grad_(False)

    stack = moe_arms.build_arm_stack(model, "B2", seed=0)
    stack.set_label_policy(0)
    try:
        slot0_qkv_o = []
        slot0_mlp = []
        for layer_idx, block in enumerate(stack.blocks):
            for name, param in block.named_parameters():
                if not param.requires_grad:
                    continue
                full_name = f"blocks.{layer_idx}.{name}"
                if any(name.startswith(k) for k in ("qkv_", "o_")):
                    slot0_qkv_o.append((full_name, param))
                elif any(name.startswith(k) for k in ("gate_", "up_", "down_")):
                    slot0_mlp.append((full_name, param))

        assert len(slot0_qkv_o) == 16, f"expected 16 qkv/o params, got {len(slot0_qkv_o)}"
        assert len(slot0_mlp) == 12, f"expected 12 gate/up/down params, got {len(slot0_mlp)}"

        tracked = slot0_qkv_o + slot0_mlp
        before = {n: p.detach()[0].clone() for n, p in tracked}
        opt = torch.optim.AdamW([p for _, p in tracked], lr=1e-2)
        seen_grad: dict[str, bool] = {n: False for n, _ in tracked}
        seen_nonzero_grad: dict[str, bool] = {n: False for n, _ in tracked}

        vocab_size = model.frontend.embedding.num_embeddings
        ids = torch.randint(0, vocab_size, (2, 16), device="cuda")
        model.train()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            if amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(ids)
                    loss = logits.float().pow(2).mean()
            else:
                logits = model(ids)
                loss = logits.pow(2).mean()
            assert torch.isfinite(loss), f"non-finite loss (amp={amp}): {loss}"
            loss.backward()
            for n, p in tracked:
                if p.grad is not None:
                    assert torch.isfinite(p.grad[0]).all(), f"non-finite grad for {n} (amp={amp})"
                    seen_grad[n] = True
                    if p.grad[0].abs().sum().item() > 0.0:
                        seen_nonzero_grad[n] = True
            opt.step()

        for group_name, group in (("qkv/o", slot0_qkv_o), ("gate/up/down", slot0_mlp)):
            for n, p in group:
                assert torch.isfinite(p.detach()[0]).all(), f"non-finite weight for {n} (amp={amp})"
            grad_ok = sum(1 for n, _ in group if seen_grad[n])
            nonzero_ok = sum(1 for n, _ in group if seen_nonzero_grad[n])
            adam_ok = sum(1 for _, p in group if len(opt.state.get(p, {})) > 0)
            changed_ok = sum(
                1 for n, p in group if not torch.equal(p.detach()[0], before[n])
            )
            assert grad_ok == len(group), f"{group_name} grad ok {grad_ok}/{len(group)}"
            assert nonzero_ok == len(group), f"{group_name} nonzero grad {nonzero_ok}/{len(group)}"
            assert adam_ok == len(group), f"{group_name} adam ok {adam_ok}/{len(group)}"
            assert changed_ok == len(group), f"{group_name} changed {changed_ok}/{len(group)}"
    finally:
        stack.detach_hooks()
