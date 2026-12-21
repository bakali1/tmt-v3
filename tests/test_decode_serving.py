"""Gate for the ring-buffer serving decode path (window layers).

CPU-only, tiny dims, fast (like tests/test_decode.py). Covers:

- logit parity of serving_prefill/serving_step against the immutable
  prefill/step reference across the ring wrap boundary (fp32 1e-4 band);
- the ring workspace holds exactly the last ``window`` tokens at their
  absolute slots after wrapping (slot = position % window), matching the
  reference value cache;
- the workspace is preallocated and reused: constant tensors/shape/data_ptr
  across steps, capacity never grows (bounded memory, no per-step alloc);
- ring_cache_from copies (never aliases) the value cache, and places a
  truncated prompt at its absolute slots;
- forward_ring_ validation (value cache, capacity mismatch, multi-token x);
- decode entry points run under torch.inference_mode.
"""

from __future__ import annotations

import pytest

from tmt3.core import decode
from tmt3.core.window_attn import WindowKVCache, ring_cache_from
from tmt3.train import pretrain

torch = decode.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)

#: fp32 §4.4 logit band.
LOGIT_TOL = 1e-4

D_MODEL = 32
N_HEADS = 4
N_LAYERS = 4
D_FF = 64
WINDOW = 4
CHUNK = 4


def _cfg(arm: str, **overrides) -> pretrain.PretrainConfig:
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


def _max_abs(a, b) -> float:
    return float((a - b).abs().max())


def _window_layers(model, state):
    return [
        (holder, layer)
        for holder, layer in zip(model.blocks, state.layers)
        if holder.kind == "window"
    ]


@requires_torch
@pytest.mark.parametrize("arm", ["window", "hybrid"])
def test_serving_matches_reference_prefill_and_steps_across_wrap(arm):
    """Same logits as prefill/step while the ring wraps several times."""
    model = _model(arm)
    prompt_len, steps = 9, 7  # window=4: the ring wraps repeatedly
    ids = torch.randint(0, 256, (2, prompt_len))
    tail = torch.randint(0, 256, (2, steps))

    with torch.no_grad():
        ref_logits, ref_state = decode.prefill(model, ids)
        srv_logits, srv_state = decode.serving_prefill(model, ids)
        assert _max_abs(ref_logits, srv_logits) == 0.0  # prefill is shared
        worst = 0.0
        for t in range(steps):
            token = tail[:, t:t + 1]
            ref_logits, ref_state = decode.step(model, token, ref_state)
            srv_logits, srv_state = decode.serving_step(model, token, srv_state)
            worst = max(worst, _max_abs(ref_logits, srv_logits))
            assert srv_state.pos == ref_state.pos == prompt_len + t + 1
    assert worst <= LOGIT_TOL, f"serving parity {worst:.3e} > {LOGIT_TOL:g}"


@requires_torch
def test_ring_workspace_holds_the_last_window_at_absolute_slots():
    model = _model("window")
    prompt_len, steps = 9, 10
    ids = torch.randint(0, 256, (1, prompt_len))
    tail = torch.randint(0, 256, (1, steps))
    total = prompt_len + steps

    with torch.no_grad():
        _, ref_state = decode.prefill(model, ids)
        _, srv_state = decode.serving_prefill(model, ids)
        for t in range(steps):
            token = tail[:, t:t + 1]
            _, ref_state = decode.step(model, token, ref_state)
            _, srv_state = decode.serving_step(model, token, srv_state)

    for index, (holder, ring) in enumerate(_window_layers(model, srv_state)):
        ref = _window_layers(model, ref_state)[index][1]
        assert ring.ring and ring.capacity == WINDOW
        assert ring.length == WINDOW and ring.pos == total
        assert ref.length == WINDOW
        # The value cache is chronological; the ring slot of absolute
        # position p is p % WINDOW.
        for j in range(WINDOW):
            slot = (total - WINDOW + j) % WINDOW
            assert torch.allclose(ring.k[:, :, slot], ref.k[:, :, j], atol=1e-6, rtol=0)
            assert torch.allclose(ring.v[:, :, slot], ref.v[:, :, j], atol=1e-6, rtol=0)


@requires_torch
def test_ring_workspace_is_preallocated_reused_and_bounded():
    model = _model("window")
    ids = torch.randint(0, 256, (1, 7))
    with torch.no_grad():
        _, state = decode.serving_prefill(model, ids)
        workspace = _window_layers(model, state)[0][1]
        layout = (workspace.k.data_ptr(), workspace.v.data_ptr(), tuple(workspace.k.shape))
        for t in range(3 * WINDOW + 2):
            token = torch.randint(0, 256, (1, 1))
            _, state = decode.serving_step(model, token, state)
            ring = _window_layers(model, state)[0][1]
            # same workspace object, same storage, same shape: no cat, no alloc
            assert ring is workspace
            assert (ring.k.data_ptr(), ring.v.data_ptr(), tuple(ring.k.shape)) == layout
            assert ring.length <= WINDOW and ring.pos == 7 + t + 1


@requires_torch
def test_ring_cache_from_copies_and_never_aliases_the_value_cache():
    torch.manual_seed(0)
    cache = WindowKVCache(
        k=torch.randn(1, 2, 3, 4), v=torch.randn(1, 2, 3, 4), pos=3
    )
    before_k, before_v = cache.k.clone(), cache.v.clone()
    ring = ring_cache_from(cache, capacity=WINDOW)

    assert ring.ring and ring.capacity == WINDOW and ring.pos == 3
    assert ring.length == 3
    assert ring.k.data_ptr() != cache.k.data_ptr()
    assert ring.v.data_ptr() != cache.v.data_ptr()
    # Un-wrapped prefix: source j sits at slot j (exact copy, zero padding).
    assert torch.equal(ring.k[:, :, :3], cache.k)
    assert torch.equal(ring.v[:, :, :3], cache.v)
    assert torch.count_nonzero(ring.k[:, :, 3]) == 0
    # No aliasing: writing the workspace never reaches the value cache.
    ring.k[:, :, 1] += 1.0
    ring.v[:, :, 1] += 1.0
    assert torch.equal(cache.k, before_k) and torch.equal(cache.v, before_v)


@requires_torch
def test_ring_cache_from_rotates_a_full_truncated_prefix():
    """prompt > window: the kept last window lands at absolute slots."""
    model = _model("window")
    prompt_len = 3 * WINDOW + 1  # 13 > window
    ids = torch.randint(0, 256, (1, prompt_len))
    with torch.no_grad():
        _, value_state = decode.prefill(model, ids)
        _, srv_state = decode.serving_prefill(model, ids)
    for index, (holder, ring) in enumerate(_window_layers(model, srv_state)):
        value = _window_layers(model, value_state)[index][1]
        assert ring.length == value.length == WINDOW and ring.pos == prompt_len
        for j in range(WINDOW):
            slot = (prompt_len - WINDOW + j) % WINDOW
            assert torch.equal(ring.k[:, :, slot], value.k[:, :, j])
            assert torch.equal(ring.v[:, :, slot], value.v[:, :, j])

    # ... and the next step still matches the reference after the rotation.
    token = torch.randint(0, 256, (1, 1))
    with torch.no_grad():
        ref_logits, _ = decode.step(model, token, value_state)
        srv_logits, _ = decode.serving_step(model, token, srv_state)
    assert _max_abs(ref_logits, srv_logits) <= LOGIT_TOL


@requires_torch
def test_forward_ring_validation():
    model = _model("window")
    block = model.blocks[0].block
    x = torch.randn(1, 1, D_MODEL)
    value = WindowKVCache(k=torch.zeros(1, N_HEADS, WINDOW, D_MODEL // N_HEADS),
                          v=torch.zeros(1, N_HEADS, WINDOW, D_MODEL // N_HEADS))
    with pytest.raises(TypeError, match="ring"):
        block.forward_ring_(x, value)
    too_big = ring_cache_from(
        WindowKVCache(k=torch.zeros(1, N_HEADS, 1, D_MODEL // N_HEADS),
                      v=torch.zeros(1, N_HEADS, 1, D_MODEL // N_HEADS), pos=1),
        capacity=WINDOW + 1,
    )
    with pytest.raises(ValueError, match="capacity"):
        block.forward_ring_(x, too_big)
    ring = ring_cache_from(
        WindowKVCache(k=torch.zeros(1, N_HEADS, 1, D_MODEL // N_HEADS),
                      v=torch.zeros(1, N_HEADS, 1, D_MODEL // N_HEADS), pos=1),
        capacity=WINDOW,
    )
    with pytest.raises(ValueError, match=r"\[B, 1, d_model\]"):
        block.forward_ring_(torch.randn(1, 2, D_MODEL), ring)


@requires_torch
def test_decode_entry_points_run_under_inference_mode():
    model = _model("window")
    ids = torch.randint(0, 256, (1, 5))
    with torch.no_grad():
        logits, state = decode.prefill(model, ids)
        assert logits.is_inference()
        logits, state = decode.step(model, ids[:, :1], state)
        assert logits.is_inference()
        logits, state = decode.serving_prefill(model, ids)
        assert logits.is_inference()
        logits, _ = decode.serving_step(model, ids[:, :1], state)
        assert logits.is_inference()
