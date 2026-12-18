"""Gate for the delta-rule block (W-C1).

CPU-only and fast. torch is not a repo dependency: these tests run when torch
is importable (or ``$TMT_TORCH_SITE`` points at an offline torch site-packages)
and skip otherwise.

Covered (unified plan §4.4 delta parity contract):
- chunkwise-parallel vs sequential-recurrent outputs and final state,
  rel-err <= 1e-4 in fp32, on random inputs
- gradient parity of both forms (x, initial state and every parameter),
  rel-err <= 1e-4
- the state stays float32 even when the inputs are float16
- causality: changing a future token never changes a past output
- the head_dim sweep value 64 (10 heads) passes parity too, and state carried
  across a split equals the full-sequence state
"""

from __future__ import annotations

import sys
import types

import pytest

from tmt3.core import delta_block
from tmt3.core.delta_block import DeltaBlock, DeltaState
from tmt3.core.param_roles import ROLES, build_optimizer, tag_parameters
from tmt3.train import pretrain
from tmt3.train.pretrain import _block_role_map

torch = delta_block.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)

D_MODEL = 640
CONFIGS = [
    {"d_model": D_MODEL, "n_heads": 8},               # head_dim 80 (reference)
    {"d_model": D_MODEL, "n_heads": 10},              # head_dim 64 (sweep value)
    {"d_model": D_MODEL, "n_heads": 10, "chunk": 16},  # many chunks, short tail
]
CONFIG_IDS = ["h8-d80", "h10-d64", "h10-d64-c16"]


def _rel_err(a, b) -> float:
    """Relative Frobenius error between two tensors."""
    a = a.detach().double()
    b = b.detach().double()
    return float((a - b).norm() / a.norm().clamp_min(1e-12))


def _grads(block, fn, x, weight, state_s=None):
    """Gradients of ``(fn(x, state) * weight).sum()`` w.r.t. x, state and params."""
    for p in block.parameters():
        p.grad = None
    x = x.clone().requires_grad_(True)
    state = None
    if state_s is not None:
        s = state_s.clone().requires_grad_(True)
        state = DeltaState(s=s)
    out, _ = fn(x, state)
    (out * weight).sum().backward()
    gs = None if state is None else state.s.grad.clone()
    return x.grad.clone(), [p.grad.clone() for p in block.parameters()], gs


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
@requires_torch
def test_init_state_shape_and_dtype():
    block = DeltaBlock(d_model=D_MODEL, n_heads=8)
    assert block.head_dim == 80

    state = block.init_state(3)
    assert tuple(state.s.shape) == (3, 8, 80, 80)
    assert state.s.dtype == torch.float32

    # The state is FP32 by contract even if a caller asks for a half dtype.
    state16 = block.init_state(2, dtype=torch.float16)
    assert state16.s.dtype == torch.float32

    assert DeltaState().s is None  # default state is the zero state


@requires_torch
@pytest.mark.parametrize("cfg", CONFIGS, ids=CONFIG_IDS)
def test_chunkwise_matches_recurrent(cfg):
    block = DeltaBlock(**cfg)
    torch.manual_seed(0)
    # T = 130: two full chunks + a short tail for chunk 64.
    x = torch.randn(2, 130, cfg["d_model"])

    out_c, state_c = block.chunkwise(x)
    out_r, state_r = block.recurrent(x)

    assert out_c.shape == out_r.shape == (2, 130, cfg["d_model"])
    assert _rel_err(out_c, out_r) <= 1e-4
    assert _rel_err(state_c.s, state_r.s) <= 1e-4


@requires_torch
@pytest.mark.parametrize("cfg", CONFIGS, ids=CONFIG_IDS)
def test_gradient_parity(cfg):
    block = DeltaBlock(**cfg)
    torch.manual_seed(1)
    b, seq = 2, 90
    h, dh = block.n_heads, block.head_dim
    x = torch.randn(b, seq, cfg["d_model"])
    weight = torch.randn(b, seq, cfg["d_model"])
    state0 = torch.randn(b, h, dh, dh)

    gx_c, gp_c, gs_c = _grads(block, block.chunkwise, x, weight, state0)
    gx_r, gp_r, gs_r = _grads(block, block.recurrent, x, weight, state0)

    assert _rel_err(gx_c, gx_r) <= 1e-4
    assert _rel_err(gs_c, gs_r) <= 1e-4
    assert len(gp_c) == len(gp_r) > 0
    for name, grad_c, grad_r in zip(
        block.named_parameters(), gp_c, gp_r
    ):
        assert grad_c is not None and grad_r is not None, name
        assert _rel_err(grad_c, grad_r) <= 1e-4, name


@requires_torch
@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[1]], ids=CONFIG_IDS[:2])
def test_state_stays_float32_under_fp16_inputs(cfg):
    block = DeltaBlock(**cfg)
    torch.manual_seed(2)
    x = torch.randn(2, 40, cfg["d_model"], dtype=torch.float16)

    out_c, state_c = block.chunkwise(x)
    out_r, state_r = block.recurrent(x)

    assert state_c.s.dtype == torch.float32
    assert state_r.s.dtype == torch.float32
    # Half-precision inputs feed the block; the core state is not demoted.
    assert out_c.shape == out_r.shape == (2, 40, cfg["d_model"])
    assert _rel_err(out_c.float(), out_r.float()) <= 1e-4


@requires_torch
@pytest.mark.parametrize("cfg", CONFIGS, ids=CONFIG_IDS)
@pytest.mark.parametrize("form", ["chunkwise", "recurrent"])
def test_causality(cfg, form):
    block = DeltaBlock(**cfg)
    torch.manual_seed(3)
    x = torch.randn(2, 130, cfg["d_model"])
    x2 = x.clone()
    t0 = 70  # inside the second chunk: exercises intra-chunk masking too
    x2[:, t0:] = torch.randn_like(x2[:, t0:])

    fn = getattr(block, form)
    out1, _ = fn(x)
    out2, _ = fn(x2)

    # Past outputs are unchanged by future tokens...
    assert torch.equal(out1[:, :t0], out2[:, :t0]) or torch.allclose(
        out1[:, :t0], out2[:, :t0], atol=1e-6, rtol=0
    )
    # ...and the future really did change (the test is not vacuous).
    assert not torch.allclose(out1[:, t0:], out2[:, t0:])


@requires_torch
def test_state_carry_matches_full_sequence():
    block = DeltaBlock(d_model=D_MODEL, n_heads=10, chunk=16)
    torch.manual_seed(4)
    x = torch.randn(2, 100, D_MODEL)

    out_full, state_full = block.chunkwise(x)
    out_a, state_a = block.chunkwise(x[:, :40])
    out_b, state_b = block.chunkwise(x[:, 40:], state_a)

    assert _rel_err(torch.cat((out_a, out_b), dim=1), out_full) <= 1e-4
    assert _rel_err(state_b.s, state_full.s) <= 1e-4


# ---------------------------------------------------------------------------
# kernel dispatch (D1 Arm B: compiled FLA Triton chunkwise, scale=1.0, FP32 state)
# ---------------------------------------------------------------------------
def _install_fake_fla(monkeypatch, calls, *, fail=None):
    """Put a fake ``fla`` package in sys.modules and record kernel calls."""

    def chunk_delta_rule(q, k, v, beta, scale=None, initial_state=None,
                         output_final_state=False, head_first=False,
                         use_initial_state=True):
        calls.append(
            {
                "q": q, "k": k, "v": v, "beta": beta,
                "scale": scale,
                "initial_state": initial_state,
                "output_final_state": output_final_state,
                "head_first": head_first,
                "use_initial_state": use_initial_state,
            }
        )
        if fail is not None:
            raise fail
        return torch.zeros_like(v), initial_state + 1.0

    fla = types.ModuleType("fla")
    ops = types.ModuleType("fla.ops")
    delta_rule = types.ModuleType("fla.ops.delta_rule")
    delta_rule.chunk_delta_rule = chunk_delta_rule
    fla.ops = ops
    ops.delta_rule = delta_rule
    for name, module in (
        ("fla", fla), ("fla.ops", ops), ("fla.ops.delta_rule", delta_rule)
    ):
        monkeypatch.setitem(sys.modules, name, module)


@requires_torch
def test_default_kernel_is_the_reference_path():
    block = DeltaBlock(d_model=64, n_heads=4)
    assert block.kernel == "reference"
    assert block.kernel_used == "reference"
    assert block.kernel_fallback_reason is None
    assert block.kernel_report() == {
        "requested": "reference", "used": "reference", "reason": None,
    }
    with pytest.raises(ValueError, match="kernel"):
        DeltaBlock(d_model=64, n_heads=4, kernel="triton")


@requires_torch
def test_default_kernel_numerics_are_bit_identical_to_reference():
    def make(**kwargs):
        torch.manual_seed(11)  # identical weights for every variant
        return DeltaBlock(d_model=64, n_heads=4, chunk=8, **kwargs)

    default = make()
    explicit = make(kernel="reference")
    fallback = make(kernel="fla")
    torch.manual_seed(99)
    x = torch.randn(2, 33, 64)

    out_default, state_default = default.chunkwise(x)
    out_explicit, state_explicit = explicit.chunkwise(x)
    out_fallback, state_fallback = fallback.chunkwise(x)

    # the requested-but-unavailable kernel is never silent...
    assert fallback.kernel == "fla"
    assert fallback.kernel_used == "reference"
    assert fallback.kernel_fallback_reason
    # ...and the default path is bit-identical to the explicit reference path
    assert torch.equal(out_default, out_explicit)
    assert torch.equal(state_default.s, state_explicit.s)
    # the fallback runs the same reference math, not a different approximation
    assert torch.equal(out_default, out_fallback)
    assert torch.equal(state_default.s, state_fallback.s)


@requires_torch
def test_fla_request_on_cpu_falls_back_with_a_recorded_reason():
    if torch.cuda.is_available():
        pytest.skip("a CUDA build would resolve fla instead of the CPU fallback")
    block = DeltaBlock(d_model=64, n_heads=4, chunk=8, kernel="fla")
    assert block.kernel == "fla"
    assert block.kernel_used == "reference"
    assert block.kernel_fallback_reason
    assert "CUDA" in block.kernel_fallback_reason


@requires_torch
def test_fla_missing_with_cuda_reports_the_import_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "fla.ops.delta_rule", None)
    block = DeltaBlock(d_model=32, n_heads=2, kernel="fla")
    assert block.kernel_used == "reference"
    assert "fla" in block.kernel_fallback_reason


@requires_torch
def test_fake_fla_kernel_is_called_with_scale_one_and_fp32_state(monkeypatch):
    calls: list = []
    _install_fake_fla(monkeypatch, calls)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    block = DeltaBlock(d_model=32, n_heads=2, chunk=8, kernel="fla")
    assert block.kernel_used == "fla"
    assert block.kernel_fallback_reason is None

    torch.manual_seed(0)
    x = torch.randn(2, 13, 32)
    out, state = block.chunkwise(x)

    assert len(calls) == 1
    call = calls[0]
    # scale=1.0 pins the block's unscaled convention (FLA defaults to 1/sqrt(D))
    assert call["scale"] == 1.0
    assert call["output_final_state"] is True
    # layout and carried state are pinned explicitly when the op exposes them
    assert call["head_first"] is False
    assert call["use_initial_state"] is True
    # FLA layout: [B, T, H, D] activations, [B, T, H] beta, [B, H, K, V] state
    q, k, v, beta, _ = block._project(x)
    assert torch.equal(call["q"], q.transpose(1, 2))
    assert torch.equal(call["k"], k.transpose(1, 2))
    assert torch.equal(call["v"], v.transpose(1, 2))
    assert torch.equal(call["beta"], beta.transpose(1, 2))
    assert call["initial_state"].dtype == torch.float32
    assert call["initial_state"].shape == (2, 2, 16, 16)

    # the block used the kernel's output (zeros -> zeros through the gated
    # o_proj) and its final state (initial + 1), not the reference result
    assert torch.equal(out, torch.zeros_like(out))
    assert torch.equal(state.s, call["initial_state"] + 1.0)
    assert state.s.dtype == torch.float32


@requires_torch
def test_failed_fla_call_falls_back_with_the_error_recorded(monkeypatch):
    calls: list = []
    _install_fake_fla(monkeypatch, calls, fail=RuntimeError("triton kernel unavailable"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    block = DeltaBlock(d_model=32, n_heads=2, chunk=8, kernel="fla")
    torch.manual_seed(5)
    x = torch.randn(2, 9, 32)
    out, _ = block.chunkwise(x)

    assert calls  # the kernel was attempted
    assert block.kernel_used == "reference"
    assert "triton kernel unavailable" in block.kernel_fallback_reason
    # the fallback is the real reference path: parity with the recurrence holds
    out_r, _ = block.recurrent(x)
    assert _rel_err(out, out_r) <= 1e-4


@requires_torch
def test_fla_request_without_fallback_raises_on_cpu():
    if torch.cuda.is_available():
        pytest.skip("a CUDA build would resolve fla instead of the CPU fallback")
    with pytest.raises(RuntimeError, match="CUDA") as excinfo:
        DeltaBlock(d_model=64, n_heads=4, chunk=8, kernel="fla", allow_fallback=False)
    # the reason is carried in the error, not just recorded on a fallback block
    assert "allow_fallback=False" in str(excinfo.value)


@requires_torch
@pytest.mark.parametrize("allow_fallback", [False, True])
def test_failed_fla_call_respects_allow_fallback(monkeypatch, allow_fallback):
    calls: list = []
    _install_fake_fla(monkeypatch, calls, fail=RuntimeError("triton kernel unavailable"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    block = DeltaBlock(
        d_model=32, n_heads=2, chunk=8, kernel="fla", allow_fallback=allow_fallback
    )
    assert block.kernel_used == "fla"
    torch.manual_seed(5)
    x = torch.randn(2, 9, 32)

    if allow_fallback:
        out, _ = block.chunkwise(x)
        assert calls  # the kernel was attempted
        assert block.kernel_used == "reference"
        assert "triton kernel unavailable" in block.kernel_fallback_reason
        # the fallback is the real reference path
        out_r, _ = block.recurrent(x)
        assert _rel_err(out, out_r) <= 1e-4
    else:
        with pytest.raises(RuntimeError, match="triton kernel unavailable") as excinfo:
            block.chunkwise(x)
        assert calls  # the kernel was attempted before the raise
        # no silent switch to the reference path, no recorded fallback
        assert block.kernel_used == "fla"
        assert block.kernel_fallback_reason is None
        assert isinstance(excinfo.value.__cause__, RuntimeError)


@requires_torch
def test_arm_model_propagates_allow_fallback():
    if torch.cuda.is_available():
        pytest.skip("a CUDA build could resolve fla instead of the CPU fallback")
    cfg = pretrain.PretrainConfig(
        arm="hybrid",
        d_model=32,
        n_layers=1,  # first hybrid layer is a delta block
        d_ff=64,
        window=8,
        chunk=8,
        seq_len=8,
        batch_size=1,
        extras={"n_heads": 2, "delta_kernel": "fla", "allow_fallback": False},
    )
    with pytest.raises(RuntimeError, match="CUDA"):
        pretrain.ArmModel(cfg)

    # default allow_fallback=True keeps the recorded fallback behaviour
    cfg.extras.pop("allow_fallback")
    model = pretrain.ArmModel(cfg)
    holder = model.blocks[0]
    assert holder.kind == "delta"
    report = holder.block.kernel_report()
    assert report["requested"] == "fla"
    assert report["used"] == "reference"
    assert "CUDA" in report["reason"]


@requires_torch
def test_parameters_complete_and_gradients_flow():
    block = DeltaBlock(d_model=D_MODEL, n_heads=8)
    params = block.parameters()
    named = block.named_parameters()

    assert len(params) == len(named)
    expected = 4 * D_MODEL**2 + 2 * (D_MODEL * 8 + 8)
    assert sum(p.numel() for p in params) == expected
    assert all(p.requires_grad for p in params)

    x = torch.randn(2, 20, D_MODEL)
    out, _ = block.chunkwise(x)
    out.sum().backward()
    assert all(p.grad is not None for p in params)


# ---------------------------------------------------------------------------
# F3 / ADR-0011: complete parameter-role declaration (W-C10)
# ---------------------------------------------------------------------------
def _declared_roles_cover_every_parameter(block):
    """Every parameter is explicitly declared exactly once - nothing defaults."""
    roles = block.param_roles()
    assert tuple(roles) == ROLES
    declared = [p for role in ROLES for p in roles[role]]
    assert len({id(p) for p in declared}) == len(declared)
    assert {id(p) for p in declared} == {id(p) for p in block.parameters()}

    # the frozen tagger agrees...
    tagged = tag_parameters(block)
    assert {id(p) for role in ROLES for p in tagged[role]} == {
        id(p) for p in block.parameters()
    }
    # ...and the trainer's bridge has nothing to default to "weight".
    bridged, defaulted = _block_role_map(block)
    assert defaulted == []
    for role in ROLES:
        assert [id(p) for p in bridged[role]] == [id(p) for p in roles[role]]
    return roles


@requires_torch
def test_param_roles_cover_every_parameter():
    block = DeltaBlock(d_model=D_MODEL, n_heads=8)
    roles = _declared_roles_cover_every_parameter(block)

    for lin in (block.q_proj, block.k_proj, block.v_proj, block.o_proj):
        for p in lin.parameters():
            assert any(p is q for q in roles["weight"])
    for lin in (block.beta_proj, block.gate_proj):
        for p in lin.parameters():
            assert any(p is q for q in roles["gate"])
    # the delta state is activation, not a parameter; nothing else is tagged
    assert roles["memory"] == [] and roles["decay"] == [] and roles["router"] == []


@requires_torch
def test_beta_and_gate_projections_are_wd_exempt():
    block = DeltaBlock(d_model=D_MODEL, n_heads=8)
    optimizer = build_optimizer(tag_parameters(block), lr=1e-3, wd=0.1)
    groups = {group["role"]: group for group in optimizer.param_groups}

    assert groups["weight"]["weight_decay"] == 0.1  # ordinary projections decay
    assert groups["gate"]["weight_decay"] == 0.0  # F3: wd on write/gate is the eroder
    gate_ids = {id(p) for p in groups["gate"]["params"]}
    weight_ids = {id(p) for p in groups["weight"]["params"]}
    for p in (*block.beta_proj.parameters(), *block.gate_proj.parameters()):
        assert id(p) in gate_ids
        assert id(p) not in weight_ids
    for p in (
        *block.q_proj.parameters(),
        *block.k_proj.parameters(),
        *block.v_proj.parameters(),
        *block.o_proj.parameters(),
    ):
        assert id(p) in weight_ids


@requires_torch
def test_missing_role_declaration_raises_untagged_error(monkeypatch):
    block = DeltaBlock(d_model=16, n_heads=2)
    # Drop one entry from the role map: the next parameter of that module is
    # untagged and must be named in the error, never defaulted to "weight".
    tags = {k: v for k, v in DeltaBlock.PARAM_ROLE_TAGS.items() if k != "beta_proj"}
    monkeypatch.setattr(block, "PARAM_ROLE_TAGS", tags)
    with pytest.raises(ValueError, match=r"untagged parameter 'beta_proj\.weight'"):
        block.param_roles()
