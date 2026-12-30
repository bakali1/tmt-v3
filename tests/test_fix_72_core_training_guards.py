"""Regression tests for Issue #72: Wave-2 core/training safety guards.

Covers:
- W2-09: ``WindowAttention.forward`` rejects ``ring=True`` caches with ``ValueError``.
- W2-11: ``PretrainedConfig`` preserves and validates explicit ``head_dim``.
- W2-12: ``_restore_resume_checkpoint`` validates optimizer state keys/shapes
  and rejects negative / out-of-range / non-integer ``data_order`` indices.
- W2-16: ``_FusedLinearBias.backward`` wraps backward GEMMs in ``_autocast_off``
  (including CUDA FP16 autocast parity when CUDA is available).
"""

from __future__ import annotations

import types
from contextlib import nullcontext

import numpy as np
import pytest

from tmt3.core import pretrained, window_attn
from tmt3.train import pretrain

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; run on a torch-backed host",
)


# ---------------------------------------------------------------------------
# W2-09: WindowAttention.forward rejects ring=True KV caches
# ---------------------------------------------------------------------------


@requires_torch
def test_w2_09_window_attention_forward_rejects_ring_cache():
    attn = window_attn.WindowAttention(d_model=16, n_heads=2, window=4)
    cache = window_attn.WindowKVCache(k=None, v=None, pos=0, ring=True)
    x = torch.randn(1, 2, 16)
    with pytest.raises(ValueError, match="ring caches"):
        attn.forward(x, kv_cache=cache)


@requires_torch
def test_w2_09_window_attention_forward_allows_non_ring_cache():
    attn = window_attn.WindowAttention(d_model=16, n_heads=2, window=4)
    cache = window_attn.WindowKVCache(k=None, v=None, pos=0, ring=False)
    x = torch.randn(1, 2, 16)
    out, new_cache = attn.forward(x, kv_cache=cache)
    assert out.shape == (1, 2, 16)
    assert isinstance(new_cache, window_attn.WindowKVCache) and not new_cache.ring


# ---------------------------------------------------------------------------
# W2-16: _FusedLinearBias.backward wraps backward GEMMs in _autocast_off
# ---------------------------------------------------------------------------


@requires_torch
def test_w2_16_fused_linear_bias_backward_calls_autocast_off(monkeypatch):
    from tmt3.core import _triton_tmt0

    seen_devices = []

    def _spy_autocast_off(device):
        seen_devices.append(device)
        return nullcontext()

    monkeypatch.setattr(_triton_tmt0, "transpose_2d", lambda w: w.t(), raising=False)
    monkeypatch.setattr(window_attn, "_autocast_off", _spy_autocast_off)
    x = torch.randn(2, 3, 8, requires_grad=True)
    weight = torch.randn(5, 8, requires_grad=True)
    bias = torch.randn(5, requires_grad=True)
    out = window_attn._FusedLinearBias.apply(x, weight, bias)
    out.pow(2).mean().backward()

    assert len(seen_devices) == 1
    assert seen_devices[0] == x.device
    assert x.grad is not None and weight.grad is not None and bias.grad is not None


@requires_torch
@pytest.mark.skipif(
    torch is None or not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_w2_16_fused_linear_bias_backward_cuda_fp16_autocast():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16, device="cuda", dtype=torch.float32, requires_grad=True)
    weight = torch.randn(12, 16, device="cuda", dtype=torch.float32, requires_grad=True)
    bias = torch.randn(12, device="cuda", dtype=torch.float32, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        out = window_attn._FusedLinearBias.apply(x, weight, bias)
        loss = out.float().pow(2).mean()
    loss.backward()

    assert torch.isfinite(out).all()
    assert x.grad is not None and x.grad.dtype == torch.float32
    assert weight.grad is not None and weight.grad.dtype == torch.float32
    assert bias.grad is not None and bias.grad.dtype == torch.float32
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(weight.grad).all()
    assert torch.isfinite(bias.grad).all()


# ---------------------------------------------------------------------------
# W2-11: PretrainedConfig preserves and validates explicit head_dim
# ---------------------------------------------------------------------------


@requires_torch
def test_w2_11_pretrained_config_explicit_head_dim_roundtrip():
    raw = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 24,
    }
    cfg = pretrained.PretrainedConfig.from_dict(raw)
    assert cfg.head_dim == 24
    assert cfg.to_dict()["head_dim"] == 24


@requires_torch
def test_w2_11_pretrained_config_omitted_head_dim_fallback():
    raw = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
    }
    cfg = pretrained.PretrainedConfig.from_dict(raw)
    assert cfg.head_dim == 16
    assert "head_dim" not in cfg.to_dict()


@requires_torch
def test_w2_11_pretrained_config_rejects_explicit_none_head_dim():
    raw = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": None,
    }
    with pytest.raises(ValueError, match="head_dim"):
        pretrained.PretrainedConfig.from_dict(raw)


@requires_torch
@pytest.mark.parametrize("bad_head_dim", [0, -8, True, False, 16.0, "16"])
def test_w2_11_pretrained_config_rejects_invalid_head_dim(bad_head_dim):
    raw = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": bad_head_dim,
    }
    with pytest.raises(ValueError, match="head_dim"):
        pretrained.PretrainedConfig.from_dict(raw)


# ---------------------------------------------------------------------------
# W2-12: _restore_resume_checkpoint validation
# ---------------------------------------------------------------------------


def _make_dummy_resume_env():
    model = torch.nn.Linear(4, 3, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    order = [0, 1, 2]
    base_opt = {
        "weight.step": np.array(1.0, dtype=np.float32),
        "weight.exp_avg": np.zeros((3, 4), dtype=np.float32),
        "weight.exp_avg_sq": np.zeros((3, 4), dtype=np.float32),
    }
    base_params = {"weight": model.weight.detach().cpu().numpy().copy()}
    return model, optimizer, rng, order, base_params, base_opt


def _fake_payload(params, optimizer, extra):
    return types.SimpleNamespace(
        params=params,
        optimizer=optimizer,
        extra_state=extra,
        step=1,
        stream_pos=0,
        rng_state=np.random.default_rng(0).bit_generator.state,
    )


@requires_torch
def test_w2_12_restore_resume_rejects_bad_optimizer_state(monkeypatch):
    model, optimizer, rng, order, params, base_opt = _make_dummy_resume_env()

    cases = [
        # unknown parameter
        {**base_opt, "missing.step": np.array(1.0, dtype=np.float32)},
        # unknown state key
        {**base_opt, "weight.bogus": np.zeros((3, 4), dtype=np.float32)},
        # non-scalar step
        {**base_opt, "weight.step": np.array([1.0, 2.0], dtype=np.float32)},
        # mismatched moment shape
        {**base_opt, "weight.exp_avg": np.zeros((2, 4), dtype=np.float32)},
        # missing required state key
        {"weight.step": np.array(1.0, dtype=np.float32)},
    ]
    for bad_opt in cases:
        payload = _fake_payload(params, bad_opt, {"data_order": [0, 1, 2]})
        with pytest.raises(ValueError, match="resume optimizer state"):
            pretrain._restore_resume_checkpoint(
                payload, model=model, optimizer=optimizer, scaler=None, rng=rng, order=order, n_train=3
            )


@requires_torch
@pytest.mark.parametrize(
    "bad_order",
    [
        [-1, 0, 1],
        [0, 3, 1],
        [True, 0, 1],
        [0, "1", 2],
        "012",
        42,
    ],
)
def test_w2_12_restore_resume_rejects_bad_data_order(bad_order):
    model, optimizer, rng, order, params, base_opt = _make_dummy_resume_env()
    payload = _fake_payload(params, base_opt, {"data_order": bad_order})
    with pytest.raises(ValueError, match="data_order"):
        pretrain._restore_resume_checkpoint(
            payload, model=model, optimizer=optimizer, scaler=None, rng=rng, order=order, n_train=3
        )


def _seed_optimizer_state(optimizer, param, shape):
    optimizer.state[param] = {
        "step": torch.tensor(7.0, dtype=torch.float32),
        "exp_avg": torch.ones(shape, dtype=torch.float32),
        "exp_avg_sq": torch.full(shape, 2.0, dtype=torch.float32),
    }


def _snapshot_optimizer_state(optimizer):
    return {
        param: {key: value.detach().clone() for key, value in state.items()}
        for param, state in optimizer.state.items()
    }


def _assert_optimizer_state_equal(optimizer, snapshot):
    assert set(optimizer.state) == set(snapshot)
    for param, expected in snapshot.items():
        actual = optimizer.state[param]
        assert set(actual) == set(expected)
        for key, value in expected.items():
            assert torch.equal(actual[key], value)


@requires_torch
@pytest.mark.parametrize("bad_order", [[-1], [3], [False], ["1"]])
def test_w2_12_invalid_data_order_leaves_optimizer_state_unchanged(bad_order):
    model, optimizer, rng, order, params, base_opt = _make_dummy_resume_env()
    _seed_optimizer_state(optimizer, model.weight, (3, 4))
    before = _snapshot_optimizer_state(optimizer)
    weight_before = model.weight.detach().clone()
    payload = _fake_payload(params, base_opt, {"data_order": bad_order})
    with pytest.raises(ValueError, match="data_order"):
        pretrain._restore_resume_checkpoint(
            payload, model=model, optimizer=optimizer, scaler=None, rng=rng, order=order, n_train=3
        )
    _assert_optimizer_state_equal(optimizer, before)
    assert torch.equal(model.weight.detach(), weight_before)
    assert order == [0, 1, 2]


@requires_torch
@pytest.mark.parametrize(
    "bad_opt_update",
    [
        {"weight.exp_avg_sq": "bad"},
        {"weight.exp_avg": "bad"},
        {"weight.exp_avg_sq": np.array("bad", dtype=object)},
    ],
    ids=["string-sq", "string-avg", "object-sq"],
)
def test_w2_12_invalid_optimizer_dtype_leaves_state_unchanged(bad_opt_update):
    model, optimizer, rng, order, params, base_opt = _make_dummy_resume_env()
    bad_opt = {**base_opt, **bad_opt_update}
    _seed_optimizer_state(optimizer, model.weight, (3, 4))
    before = _snapshot_optimizer_state(optimizer)
    payload = _fake_payload(params, bad_opt, {"data_order": [0, 1, 2]})
    with pytest.raises((ValueError, TypeError), match="resume optimizer state"):
        pretrain._restore_resume_checkpoint(
            payload, model=model, optimizer=optimizer, scaler=None, rng=rng, order=order, n_train=3
        )
    _assert_optimizer_state_equal(optimizer, before)


@requires_torch
def test_w2_12_missing_bias_optimizer_state_rejected():
    model = torch.nn.Linear(4, 3, bias=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    order = [0, 1, 2]
    params = {
        name: param.detach().cpu().numpy().copy()
        for name, param in model.named_parameters()
    }
    opt_state = {
        "weight.step": np.array(1.0, dtype=np.float32),
        "weight.exp_avg": np.zeros((3, 4), dtype=np.float32),
        "weight.exp_avg_sq": np.zeros((3, 4), dtype=np.float32),
    }
    payload = _fake_payload(params, opt_state, {"data_order": [0, 1, 2]})
    with pytest.raises(ValueError, match="resume optimizer state"):
        pretrain._restore_resume_checkpoint(
            payload, model=model, optimizer=optimizer, scaler=None, rng=rng, order=order, n_train=3
        )
    assert optimizer.state == {}


@requires_torch
@pytest.mark.parametrize(
    "make_bad_order",
    [
        lambda: {0: 0, 1: 1},
        lambda: {0, 1},
        lambda: (index for index in (0, 1)),
        lambda: iter([0, 1]),
    ],
    ids=["dict", "set", "generator", "iterator"],
)
def test_w2_12_rejects_non_sequence_data_order(make_bad_order):
    model, optimizer, rng, order, params, base_opt = _make_dummy_resume_env()
    _seed_optimizer_state(optimizer, model.weight, (3, 4))
    before = _snapshot_optimizer_state(optimizer)
    payload = _fake_payload(params, base_opt, {"data_order": make_bad_order()})
    with pytest.raises(ValueError, match="data_order"):
        pretrain._restore_resume_checkpoint(
            payload, model=model, optimizer=optimizer, scaler=None, rng=rng, order=order, n_train=3
        )
    _assert_optimizer_state_equal(optimizer, before)
