"""Hypothesis property-based fuzz tests for core/, formats/, consolidate/sync.py and moe/serving.py.

CPU-only, small tensor shapes, fast deterministic sweeps
(``@settings(max_examples=25, deadline=None)``). torch is not a repo
dependency: the module imports without it, so the torch-dependent tests
skip with a reason when it is not importable (offline CPU build via
``$TMT_TORCH_SITE``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

torch = pytest.importorskip("torch")

from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.consolidate import sync  # noqa: E402
from tmt3.core import decode as decode_mod  # noqa: E402
from tmt3.core.delta_block import DeltaBlock  # noqa: E402
from tmt3.core.rope import RoPE, apply_rope, rope_tables  # noqa: E402
from tmt3.core.tmt0_block import TMT0Block, half_life_grid, halflife_logits  # noqa: E402
from tmt3.core.window_attn import WindowAttention, WindowKVCache, ring_cache_from  # noqa: E402
from tmt3.formats import expert_package, lifelog  # noqa: E402
from tmt3.moe import arms as moe_arms_mod  # noqa: E402
from tmt3.moe import serving as moe_serving  # noqa: E402
from tmt3.train import pretrain  # noqa: E402


# ---------------------------------------------------------------------------
# strategies (tiny, CPU-only)
# ---------------------------------------------------------------------------
seq_len_st = st.integers(min_value=1, max_value=10)
window_st = st.integers(min_value=1, max_value=6)
chunk_choices = st.sampled_from([1, 2, 4, 8])
head_dim_choices = st.sampled_from([2, 4, 6, 8])
offset_st = st.integers(min_value=0, max_value=3)
d_model_choices = st.sampled_from([8, 16, 32])
n_heads_choices = st.sampled_from([1, 2, 4, 8])


# ---------------------------------------------------------------------------
# small shared helpers
# ---------------------------------------------------------------------------
def _rel_err(a, b) -> float:
    a = a.detach().double()
    b = b.detach().double()
    denom = b.norm().clamp_min(1e-12)
    return float((a - b).norm() / denom)


def _rope_manual(x, cos, sin):
    """Independent per-position interleaved rotation (mirrors the frozen convention)."""
    xf = x.float()
    out = torch.empty_like(xf)
    T = x.shape[-2]
    for i in range(T):
        xi = xf[..., i, :]
        c = cos[i]
        s = sin[i]
        x1 = xi[..., 0::2]
        x2 = xi[..., 1::2]
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        rotated = torch.stack((y1, y2), dim=-1).flatten(-2)
        out[..., i, :] = rotated
    return out.to(x.dtype)


# ---------------------------------------------------------------------------
# rope
# ---------------------------------------------------------------------------
@settings(max_examples=25, deadline=None)
@given(head_dim=head_dim_choices, T=seq_len_st)
def test_rope_apply_shape_dtype_norm_and_determinism(head_dim, T):
    x = torch.randn(1, T, head_dim)
    cos, sin = rope_tables(T, head_dim // 2)
    assert tuple(cos.shape) == (T, head_dim // 2)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    y = apply_rope(x, cos, sin)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    # rotation preserves the norm of every position
    for i in range(T):
        assert torch.allclose(y[:, i].norm(), x[:, i].norm(), rtol=1e-4, atol=1e-5)
    # matches the independent manual rotation
    assert torch.allclose(y, _rope_manual(x, cos, sin), atol=1e-5)
    # deterministic
    y2 = apply_rope(x, cos, sin)
    assert torch.equal(y, y2)


@settings(max_examples=25, deadline=None)
@given(head_dim=head_dim_choices, T=seq_len_st, offset=offset_st)
def test_rope_offset_tables_match_manual_rotation(head_dim, T, offset):
    x = torch.randn(1, T, head_dim)
    n_pos = offset + T
    cos_full, sin_full = rope_tables(n_pos, head_dim // 2)
    cos = cos_full[offset:offset + T]
    sin = sin_full[offset:offset + T]
    y = apply_rope(x, cos, sin)
    assert torch.allclose(y, _rope_manual(x, cos, sin), atol=1e-5)


@settings(max_examples=25, deadline=None)
@given(n_pos=seq_len_st, half_dim=st.integers(min_value=1, max_value=4))
def test_rope_tables_contract(n_pos, half_dim):
    cos, sin = rope_tables(n_pos, half_dim)
    assert tuple(cos.shape) == (n_pos, half_dim)
    assert tuple(sin.shape) == (n_pos, half_dim)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    # cos^2 + sin^2 == 1 per position
    assert torch.allclose(cos * cos + sin * sin, torch.ones_like(cos), atol=1e-4)
    # angle of pair i at position p: p * base ** (-i / half_dim)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(half_dim, dtype=torch.float32) / half_dim))
    pos = torch.arange(n_pos, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]
    assert torch.allclose(cos, angles.cos(), atol=1e-4)
    assert torch.allclose(sin, angles.sin(), atol=1e-4)


def test_rope_invalid_arguments():
    with pytest.raises(ValueError):
        rope_tables(0, 2)
    with pytest.raises(ValueError):
        rope_tables(4, 0)
    with pytest.raises(ValueError):
        rope_tables(4, 2, base=0.0)
    with pytest.raises(ValueError):
        RoPE(head_dim=3)
    x = torch.randn(2, 3, 3)  # odd last dim
    with pytest.raises(ValueError):
        apply_rope(x, torch.zeros(3, 1), torch.zeros(3, 1))
    with pytest.raises(ValueError):
        apply_rope(torch.randn(2, 3, 4), torch.zeros(3, 2), torch.zeros(4, 2))


# ---------------------------------------------------------------------------
# window attention
# ---------------------------------------------------------------------------
def _mk_attn(window, d_model=16, n_heads=2):
    return WindowAttention(d_model=d_model, n_heads=n_heads, window=window)


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, window=window_st)
def test_window_attention_forward_contract(seq_len, window):
    attn = _mk_attn(window)
    x = torch.randn(1, seq_len, attn.d_model)
    out, cache = attn.forward(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert isinstance(cache, WindowKVCache)
    assert cache.pos == seq_len
    assert cache.length <= min(seq_len, window)


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, window=window_st, p=st.integers(min_value=1, max_value=9))
def test_window_causality_and_window_bound(seq_len, window, p):
    if not (1 <= p < seq_len):
        return
    attn = _mk_attn(window)
    x = torch.randn(1, seq_len, attn.d_model)
    base, _ = attn.forward(x)
    y = x.clone()
    y[:, p] += 1.0
    out, _ = attn.forward(y)
    # changing token p never changes earlier outputs (causality)
    assert torch.allclose(base[:, :p], out[:, :p], atol=1e-5, rtol=1e-5)
    # and never changes outputs at positions whose window excludes p
    if p + window < seq_len:
        assert torch.allclose(base[:, p + window:], out[:, p + window:], atol=1e-5, rtol=1e-5)


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, window=window_st)
def test_window_kv_cache_chunked_matches_full(seq_len, window):
    attn = _mk_attn(window)
    x = torch.randn(1, seq_len, attn.d_model)
    full, full_cache = attn.forward(x)
    assert full_cache.length <= window
    cache = None
    outs = []
    for t in range(seq_len):
        o, cache = attn.forward(x[:, t:t + 1], cache)
        outs.append(o)
    chunked = torch.cat(outs, dim=1)
    assert torch.allclose(chunked, full, atol=1e-4, rtol=1e-4)
    assert cache.pos == seq_len
    assert cache.length <= window


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, window=window_st)
def test_window_zero_input_and_grad_finiteness(seq_len, window):
    attn = _mk_attn(window)
    x = torch.zeros(1, seq_len, attn.d_model)
    out, _ = attn.forward(x)
    assert torch.isfinite(out).all()
    # zero input through the projections: outputs stay zero (qkv bias is 0)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)

    torch.manual_seed(0)
    x = torch.randn(1, seq_len, attn.d_model, requires_grad=True)
    out, _ = attn.forward(x)
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for p in attn.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


@settings(max_examples=25, deadline=None)
@given(window=window_st, T=st.integers(min_value=1, max_value=8))
def test_ring_cache_matches_value_path(window, T):
    attn = _mk_attn(window)
    x = torch.randn(1, T, attn.d_model)
    out_full, cache = attn.forward(x)
    out0, cache0 = attn.forward(x[:, :1])
    ring = ring_cache_from(cache0, capacity=attn.window)
    assert ring.ring is True
    assert ring.capacity == attn.window
    assert ring.k.shape[2] == attn.window
    assert ring.k.data_ptr() != cache0.k.data_ptr()
    outs = [out0]
    for t in range(1, T):
        o = attn.forward_ring_(x[:, t:t + 1], ring)
        outs.append(o)
    assert ring.pos == T
    assert torch.allclose(torch.cat(outs, dim=1), out_full, atol=1e-4, rtol=1e-4)


def test_forward_ring_validation():
    attn = _mk_attn(4)
    x = torch.randn(1, 3, attn.d_model)
    _, cache0 = attn.forward(x[:, :1])
    # capacity != window
    with pytest.raises(ValueError):
        attn.forward_ring_(x[:, :1], ring_cache_from(cache0, capacity=2))
    # a value cache is not a ring workspace
    with pytest.raises(TypeError):
        attn.forward_ring_(x[:, :1], cache0)
    # multi-token x
    ring_ok = ring_cache_from(cache0, capacity=attn.window)
    with pytest.raises(ValueError):
        attn.forward_ring_(x[:, :2], ring_ok)
    with pytest.raises(ValueError):
        ring_cache_from(cache0, capacity=0)


# ---------------------------------------------------------------------------
# delta block
# ---------------------------------------------------------------------------
def _mk_delta_block(chunk):
    return DeltaBlock(d_model=16, n_heads=2, chunk=chunk)


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, chunk=chunk_choices)
def test_delta_block_forward_contract(seq_len, chunk):
    block = _mk_delta_block(chunk)
    x = torch.randn(1, seq_len, block.d_model)
    out_c, state_c = block.chunkwise(x)
    out_r, state_r = block.recurrent(x)
    for out in (out_c, out_r):
        assert out.shape == x.shape
        assert torch.isfinite(out).all()
    assert tuple(state_c.s.shape) == (1, block.n_heads, block.head_dim, block.head_dim)
    assert state_c.s.dtype == torch.float32
    assert state_c.pos == seq_len
    assert state_r.pos == seq_len
    # chunkwise and recurrent agree
    assert _rel_err(out_c, out_r) <= 1e-4
    assert _rel_err(state_c.s, state_r.s) <= 1e-4


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, chunk=chunk_choices)
def test_delta_block_zero_input_is_stable(seq_len, chunk):
    block = _mk_delta_block(chunk)
    x = torch.zeros(1, seq_len, block.d_model)
    out, state = block.chunkwise(x)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)
    assert torch.count_nonzero(state.s) == 0


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, chunk=chunk_choices)
def test_delta_block_causality(seq_len, chunk):
    block = _mk_delta_block(chunk)
    torch.manual_seed(0)
    x = torch.randn(1, seq_len, block.d_model)
    x2 = x.clone()
    t0 = seq_len // 2
    x2[:, t0:] += 1.0
    out1, _ = block.chunkwise(x)
    out2, _ = block.chunkwise(x2)
    assert torch.allclose(out1[:, :t0], out2[:, :t0], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(out1[:, t0:], out2[:, t0:])


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, chunk=chunk_choices)
def test_delta_block_backward_grads_finite(seq_len, chunk):
    block = _mk_delta_block(chunk)
    x = torch.randn(1, seq_len, block.d_model, requires_grad=True)
    out, _ = block.chunkwise(x)
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for p in block.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_delta_block_kernel_report_and_validation():
    block = _mk_delta_block(4)
    assert block.kernel == "reference"
    assert block.kernel_used == "reference"
    report = block.kernel_report()
    assert report == {"requested": "reference", "used": "reference", "reason": None}
    # a requested FLA kernel on a CPU box records the fallback, never raises
    block_fla = DeltaBlock(d_model=16, n_heads=2, chunk=4, kernel="fla")
    assert block_fla.kernel_used == "reference"
    assert block_fla.kernel_fallback_reason is not None
    with pytest.raises(RuntimeError):
        DeltaBlock(d_model=16, n_heads=2, chunk=4, kernel="fla", allow_fallback=False)


# ---------------------------------------------------------------------------
# tmt0 block
# ---------------------------------------------------------------------------
def _mk_tmt0_block(d_model=16, n_heads=2):
    return TMT0Block(d_model=d_model, n_heads=n_heads)


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, d_model=d_model_choices, n_heads=n_heads_choices)
def test_tmt0_block_forward_contract(seq_len, d_model, n_heads):
    if d_model % n_heads:
        return
    block = _mk_tmt0_block(d_model, n_heads)
    x = torch.randn(1, seq_len, d_model)
    out, state = block.forward(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert tuple(state.s.shape) == (1, d_model)
    assert torch.isfinite(state.s).all()
    assert state.s.dtype == torch.float32


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, d_model=d_model_choices)
def test_tmt0_block_zero_input_is_stable(seq_len, d_model):
    block = _mk_tmt0_block(d_model)
    x = torch.zeros(1, seq_len, d_model)
    out, state = block.forward(x)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)
    assert torch.count_nonzero(state.s) == 0


@settings(max_examples=25, deadline=None)
@given(d_model=d_model_choices)
def test_tmt0_half_life_helpers(d_model):
    grid = half_life_grid(d_model)
    assert len(grid) == d_model
    assert all(h > 0 for h in grid)
    logits = halflife_logits(d_model)
    assert tuple(logits.shape) == (d_model,)
    assert torch.isfinite(logits).all()
    sigma = torch.tensor([0.5 ** (1.0 / h) for h in grid])
    a = torch.sigmoid(logits)
    assert torch.allclose(a, sigma, atol=1e-5)
    block = _mk_tmt0_block(d_model)
    hl = block.half_lives()
    assert tuple(hl.shape) == (d_model,)
    for h, h0 in zip(grid, hl.tolist()):
        assert abs(h - h0) <= 1e-3 * max(h, 1e-9)


@settings(max_examples=25, deadline=None)
@given(seq_len=seq_len_st, d_model=st.just(16))
def test_tmt0_block_trace_contract(seq_len, d_model):
    block = _mk_tmt0_block(d_model)
    x = torch.randn(1, seq_len, d_model)
    out, _ = block.forward(x)
    tr = block.trace(x)
    assert tr.out.shape == out.shape
    assert len(tr.decaytrace) == seq_len
    assert tuple(tr.a.shape) == (d_model,)
    assert torch.isfinite(tr.out).all()
    assert torch.allclose(tr.out, out, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# decode (stateful prefill/step + greedy)
# ---------------------------------------------------------------------------
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 4
D_FF = 64
WINDOW = 4
CHUNK = 4
ARMS = ["window", "hybrid", "tmt0"]


def _cfg(arm: str, **overrides):
    values = dict(
        arm=arm,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        window=WINDOW,
        chunk=CHUNK,
        seq_len=16,
        batch_size=1,
        extras={"n_heads": N_HEADS},
    )
    values.update(overrides)
    return pretrain.PretrainConfig(**values)


def _model(arm: str, seed: int = 0, **overrides):
    torch.manual_seed(seed)
    return pretrain.ArmModel(_cfg(arm, **overrides)).eval()


@pytest.mark.parametrize("arm", ARMS)
def test_decode_prefill_contract(arm):
    model = _model(arm)
    ids = torch.randint(0, 256, (1, 6))
    with torch.no_grad():
        logits, state = decode_mod.prefill(model, ids)
    assert logits.shape == (1, 6, 256)
    assert torch.isfinite(logits).all()
    assert state.pos == 6
    assert len(state) == len(model.blocks)


@pytest.mark.parametrize("arm", ARMS)
def test_decode_prefill_determinism(arm):
    model = _model(arm)
    ids = torch.randint(0, 256, (1, 5))
    with torch.no_grad():
        logits1, state1 = decode_mod.prefill(model, ids)
        logits2, state2 = decode_mod.prefill(model, ids)
    assert torch.equal(logits1, logits2)
    assert state1.pos == state2.pos


@pytest.mark.parametrize("arm", ARMS)
def test_decode_greedy_decode(arm):
    model = _model(arm, seed=1)
    ids = torch.randint(0, 256, (1, 5))
    with torch.no_grad():
        cached = decode_mod.greedy_decode(model, ids, 0)
    assert torch.equal(cached, ids)
    with torch.no_grad():
        cached = decode_mod.greedy_decode(model, ids, 3)
    assert cached.shape == (1, 8)
    # greedy == argmax of the last-position logits of the naive loop
    naive = ids
    with torch.no_grad():
        for _ in range(3):
            logits = model(naive)
            naive = torch.cat(
                (naive, torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)), dim=1
            )
    assert torch.equal(cached, naive)
    with pytest.raises(ValueError):
        decode_mod.greedy_decode(model, ids, -1)


@pytest.mark.parametrize("arm", ARMS)
def test_decode_step_contract(arm):
    model = _model(arm)
    ids = torch.randint(0, 256, (1, 5))
    with torch.no_grad():
        logits, state = decode_mod.prefill(model, ids)
        step_logits, state = decode_mod.step(model, ids[:, :1], state)
    assert step_logits.shape == (1, 1, 256)
    assert torch.isfinite(step_logits).all()
    assert state.pos == 6


@pytest.mark.parametrize("arm", ARMS)
def test_decode_input_validation(arm):
    model = _model(arm)
    with pytest.raises(TypeError):
        decode_mod.prefill(model, "not a tensor")
    with pytest.raises(ValueError):
        decode_mod.prefill(model, torch.zeros(5, dtype=torch.long))
    with pytest.raises(ValueError):
        decode_mod.prefill(model, torch.zeros(1, 0, dtype=torch.long))


# ---------------------------------------------------------------------------
# formats
# ---------------------------------------------------------------------------
def _slot(**overrides):
    values = dict(
        slot_id=7,
        episode_id="ep-0001",
        chunk_idx=0,
        key_vector=[0.25] * 384,
        payload_raw_text="the quick brown fox",
        provenance={"source": "chat", "stream_hash": "stream-abc", "step": 12},
        trust_tier="T1",
        role="user",
        created_at_step=12,
        encoder_version_hash="enc-sha256-abc",
    )
    values.update(overrides)
    return lifelog.SlotRecord(**values)


def _event(**overrides):
    values = dict(step=3, kind="wake", payload={"n_slots": 2})
    values.update(overrides)
    return lifelog.LifeLogRecord(**values)


def _card():
    return expert_package.ValidationCard(
        acquire=0.90,
        retain_core=0.91,
        retain_store=0.88,
        retain_experts=0.93,
        no_regression=True,
        speed_deltas={"train_tok_s": 1.5, "p99_ms": -2.0},
    )


def _package():
    return expert_package.ExpertPackage(
        expert_id="expert-0001",
        adapter_weights_path="runs/experts/expert-0001/adapter.npz",
        router_centroid=[0.5] * 384,
        encoder_version_hash="enc-sha256-abc",
        core_version_hash="core-v1-abc",
        stream_hash="stream-abc",
        tiers_used=["T2"],
        validation_card=_card(),
        parent_id=None,
    )


@settings(max_examples=25, deadline=None)
@given(
    slot_id=st.integers(min_value=0, max_value=1000),
    chunk_idx=st.integers(min_value=0, max_value=5),
    episode_id=st.text(min_size=1, max_size=8, alphabet="abc XYZ-"),
    payload=st.text(min_size=0, max_size=10, alphabet="abc XYZ-_ .,!?"),
    trust_tier=st.sampled_from(["T1", "T2", "T3"]),
    role=st.sampled_from(["user", "external"]),
)
def test_slot_record_hypothesis_roundtrip(slot_id, chunk_idx, episode_id, payload, trust_tier, role):
    record = _slot(
        slot_id=slot_id,
        chunk_idx=chunk_idx,
        episode_id=episode_id,
        payload_raw_text=payload,
        trust_tier=trust_tier,
        role=role,
    )
    text = record.to_json()
    assert "\n" not in text
    assert record.to_json() == text  # deterministic
    restored = lifelog.SlotRecord.from_json(text)
    assert restored == record
    assert restored.is_retrievable is True


def test_slot_record_rejects_malformed_and_truncated():
    good = _slot()
    with pytest.raises(lifelog.LifeLogFormatError):
        lifelog.SlotRecord.from_json("{not json")
    with pytest.raises(lifelog.LifeLogFormatError):
        lifelog.SlotRecord.from_json("")
    with pytest.raises(lifelog.LifeLogFormatError):
        lifelog.SlotRecord.from_json(good.to_json()[:-5])
    data = good.to_dict()
    del data["key_vector"]
    with pytest.raises(lifelog.MissingFieldError):
        lifelog.SlotRecord.from_dict(data)
    data = good.to_dict()
    data["trustTier"] = "T1"
    with pytest.raises(lifelog.UnknownFieldError):
        lifelog.SlotRecord.from_dict(data)
    data = good.to_dict()
    data["format_version"] = 999
    with pytest.raises(lifelog.FormatVersionError):
        lifelog.SlotRecord.from_dict(data)


def test_life_log_and_expert_package_roundtrip_and_errors():
    event = _event(kind="promote", payload={"expert_id": "e1", "ok": True})
    text = event.to_json()
    assert "\n" not in text
    restored = lifelog.LifeLogRecord.from_json(text)
    assert restored == event

    package = _package()
    text = package.to_json()
    assert "\n" not in text
    restored = expert_package.ExpertPackage.from_json(text)
    assert restored == package

    data = package.to_dict()
    del data["adapter_weights_path"]
    with pytest.raises(expert_package.MissingFieldError):
        expert_package.ExpertPackage.from_dict(data)
    data = package.to_dict()
    data["extra"] = 1
    with pytest.raises(expert_package.UnknownFieldError):
        expert_package.ExpertPackage.from_dict(data)
    data = package.to_dict()
    data["format_version"] = 999
    with pytest.raises(expert_package.FormatVersionError):
        expert_package.ExpertPackage.from_dict(data)
    with pytest.raises(expert_package.ExpertPackageError):
        expert_package.ExpertPackage.from_json("{oops")
    data = package.to_dict()
    data["router_centroid"] = [0.0] * 383
    with pytest.raises(expert_package.PackageValidationError):
        expert_package.ExpertPackage.from_dict(data)


# ---------------------------------------------------------------------------
# consolidate/sync (pure policy + queue invariants)
# ---------------------------------------------------------------------------
def _expected_promoted(retain, no_regression, retain_required=True, threshold=0.9):
    if retain is None:
        return (not retain_required) and (no_regression is not False)
    if no_regression is not True:
        return False
    return retain >= threshold


@settings(max_examples=25, deadline=None)
@given(retain=st.sampled_from([None, 0.5, 0.9, 0.95]),
       no_regression=st.sampled_from([None, True, False]))
def test_sync_policy_promoted_matrix(retain, no_regression):
    policy = sync.SyncPolicy()
    assert policy.promoted(retain=retain, no_regression=no_regression) == (
        _expected_promoted(retain, no_regression)
    )
    strict = sync.SyncPolicy(retain_required=False)
    assert strict.promoted(retain=None, no_regression=no_regression) == (
        _expected_promoted(None, no_regression, retain_required=False)
    )


@settings(max_examples=25, deadline=None)
@given(retain=st.sampled_from([None, 0.5, 0.95]),
       no_regression=st.sampled_from([None, True, False]),
       is_final=st.booleans())
def test_sync_policy_select(retain, no_regression, is_final):
    policy = sync.SyncPolicy()
    manifest = hub.Manifest(tag="t", sha256="a" * 64, size_bytes=1)
    card = {}
    if retain is not None:
        card["retain"] = retain
    if no_regression is not None:
        card["no_regression"] = no_regression
    expected = policy.select(manifest, card, is_final=is_final)
    if is_final:
        assert expected is policy.upload_final
    else:
        assert expected == policy.promoted(retain=card.get("retain"),
                                             no_regression=card.get("no_regression"))
    with pytest.raises(TypeError):
        policy.select({"tag": "t"}, None)


@settings(max_examples=25, deadline=None)
@given(attempts=st.integers(min_value=0, max_value=6))
def test_sync_backoff_delay(attempts):
    policy = sync.SyncQueue("unused-sync-backoff.jsonl")
    exponent = max(attempts - 1, 0)
    expected = min(policy.backoff_base_s * (2 ** exponent), policy.backoff_max_s)
    assert policy.backoff_delay(attempts) == expected


def test_sync_queue_idempotent_and_rebalance(tmp_path):
    path = tmp_path / "runs" / "run-42" / "sync_queue.jsonl"
    policy = sync.SyncPolicy(keep_last_n=1)
    q = sync.SyncQueue(path, policy=policy)
    m1 = hub.Manifest(tag="a", sha256="a" * 64, size_bytes=1)
    m2 = hub.Manifest(tag="b", sha256="b" * 64, size_bytes=1)
    q.enqueue(m1)
    q.enqueue(m2)
    entries = q.entries()
    assert [e.state for e in entries] == ["ARCHIVED", "HELD"]
    # idempotent per sha256
    assert q.enqueue(m1) == q.entry(m1.sha256)
    assert len(q.entries()) == 2
    # a promoted, passing entry is PENDING
    q2 = sync.SyncQueue(tmp_path / "q2.jsonl")
    m3 = hub.Manifest(tag="c", sha256="c" * 64, size_bytes=1)
    q2.enqueue(m3, promoted=True, retain=0.95, no_regression=True)
    assert q2.entry(m3.sha256).state == sync.PENDING


def test_sync_queue_torn_line_replay(tmp_path):
    path = tmp_path / "q.jsonl"
    q = sync.SyncQueue(path)
    m = hub.Manifest(tag="a", sha256="a" * 64, size_bytes=1)
    q.enqueue(m)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"seq": 1, "man')
    q2 = sync.SyncQueue(path)
    assert q2.entry(m.sha256) is not None


# ---------------------------------------------------------------------------
# moe serving
# ---------------------------------------------------------------------------
def _window_model(seed: int = 0, n_layers: int = 1):
    return _model(
        "window", seed=seed, n_layers=n_layers, window=4, chunk=4, seq_len=16
    )


def _random_expert_state(stack, expert: int, *, seed: int, scale: float = 0.05):
    generator = torch.Generator().manual_seed(int(seed))
    return {
        name: torch.randn(tensor.shape, generator=generator) * scale
        for name, tensor in stack.export_expert_state(expert).items()
    }


def test_infer_pretrain_config_rejects_non_window_arm():
    model = _model("hybrid")
    with pytest.raises(ValueError):
        moe_serving.infer_pretrain_config(model)


def test_merge_adapter_for_serving_parity_and_base_frozen():
    model = _window_model(seed=1)
    stack = moe_arms_mod.build_arm_stack(model, "B2", seed=0)
    n_experts = int(stack.n_experts)
    expert = 0
    stack.hotswap_expert_(expert, _random_expert_state(stack, expert, seed=1))
    stack.activate_expert(expert)
    stack.set_label_policy(expert)
    base_snapshot = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("moe.")
    }
    ids = torch.randint(0, 256, (1, 5))
    with torch.no_grad():
        hooked = model(ids)
    served = moe_serving.merge_adapter_for_serving(model, expert)
    assert served.model is not model
    with torch.no_grad():
        merged = served(ids)
    assert torch.allclose(hooked, merged, atol=1e-4, rtol=1e-4)
    for name, param in model.named_parameters():
        if not name.startswith("moe."):
            assert torch.equal(param.detach(), base_snapshot[name]), name
    # out-of-range expert index
    with pytest.raises(IndexError):
        moe_serving.merge_adapter_for_serving(model, n_experts)
    # an inactive expert cannot be served
    inactive = [e for e in range(n_experts) if float(stack.active_mask[e].item()) == 0.0]
    if inactive:
        with pytest.raises(ValueError):
            moe_serving.merge_adapter_for_serving(model, inactive[0])


def test_restore_serving_state_proto_roundtrip():
    model = _window_model(seed=0)
    stack = moe_arms_mod.build_arm_stack(model, "B2_PROTO_V2", seed=0)
    names = [
        "proto_centroids", "proto_counts", "proto_filled",
        "proto_locked", "proto_probation",
    ]
    for name in names:
        assert hasattr(stack.router, name)
    proto_state = {name: getattr(stack.router, name).detach().clone() for name in names}
    report = moe_serving.restore_serving_state(stack, proto_state=proto_state)
    assert report["proto_restored"] == names
    for name in names:
        assert torch.equal(getattr(stack.router, name), proto_state[name])
