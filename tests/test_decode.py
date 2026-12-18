"""Gate for stateful (KV-cached) greedy decode (W-C17).

CPU-only, tiny dims, fast. The helper in :mod:`tmt3.core.decode` walks the SAME
``ArmModel`` layers as the training forward while carrying per-layer state;
torch is optional like everywhere else, so these tests skip with a reason when
it is not importable (offline CPU build via ``TMT_TORCH_SITE``).

Covered:
- exact logits equivalence on all three arms: stateful prefill + token-by-token
  cached steps vs the full ``ArmModel.forward`` over the growing ids
  (max abs <= 1e-4 in fp32), prefill included;
- per-arm state mapping and carry: hybrid DeltaState crosses chunks and matches
  a full chunkwise pass, the window KV cache stays bounded (and equals the
  full-forward cache), TMT0State carries the trace across steps;
- state is activation, never weights/parameters, and an input state is never
  mutated;
- greedy decode through the cache picks the same tokens as the naive loop;
- shape validation of prefill/step.
"""

from __future__ import annotations

import sys
import types

import pytest

from tmt3.core import decode
from tmt3.core.decode import DecodeState
from tmt3.core.delta_block import DeltaState
from tmt3.core.tmt0_block import TMT0State
from tmt3.core.window_attn import WindowKVCache
from tmt3.train import pretrain

torch = decode.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)

#: Logit equivalence tolerance: the fp32 §4.4 band.
LOGIT_TOL = 1e-4

#: Small CPU shape: 4 layers so hybrid is Δ Δ Δ W (delta AND window layers),
#: window/chunk smaller than the prompt so the cache is exercised.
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


def _rel_err(a, b) -> float:
    a = a.detach().double()
    b = b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _state_tensors(state: DecodeState) -> list:
    return [
        value
        for layer in state.layers
        for value in vars(layer).values()
        if isinstance(value, torch.Tensor)
    ]


_MISSING = object()


def _install_strict_fp16_fla(monkeypatch, calls):
    """Fake FLA op that refuses anything but FP16 activations + an FP32 state.

    Mirrors the kernel's dtype contract (FLA rejects float32 chunk delta
    kernels): an upcast q/k/v/beta fails the call, and the carried state must
    stay FP32. The decode test assembles the delta block with
    ``allow_fallback=False``, so a violation surfaces as an error instead of a
    recorded fallback.
    """

    def chunk_delta_rule(q, k, v, beta, scale=None, initial_state=_MISSING,
                         output_final_state=_MISSING, head_first=_MISSING,
                         use_initial_state=_MISSING):
        call = {"q": q, "k": k, "v": v, "beta": beta, "scale": scale}
        for name, value in (
            ("initial_state", initial_state),
            ("output_final_state", output_final_state),
            ("head_first", head_first),
            ("use_initial_state", use_initial_state),
        ):
            if value is not _MISSING:
                call[name] = value
        calls.append(call)
        for name in ("q", "k", "v", "beta"):
            assert call[name].dtype == torch.float16, (
                f"{name} reached FLA as {call[name].dtype}, expected float16"
            )
        if "initial_state" in call:
            assert call["initial_state"].dtype == torch.float32
        final_state = None
        if call.get("output_final_state"):
            final_state = call["initial_state"] + 1.0
        return torch.zeros_like(v), final_state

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


def _layer_inputs(model, ids) -> list:
    """The exact [B, T, d_model] input every block sees in one full forward."""
    inputs = []
    with torch.no_grad():
        x = model.frontend.embed(ids)
        for index in range(len(model.blocks)):
            hidden = model.norms[index](x)
            inputs.append(hidden)
            x = x + model.blocks[index](hidden)
            x = x + model.mlps[index](model.mlp_norms[index](x))
    return inputs


# ---------------------------------------------------------------------------
# logits equivalence: prefill + cached steps == full ArmModel.forward
# ---------------------------------------------------------------------------
@requires_torch
@pytest.mark.parametrize("arm", ["window", "hybrid", "tmt0"])
def test_prefill_then_steps_match_full_forward(arm):
    model = _model(arm)
    prompt_len, steps = 9, 4  # > chunk and > window: cross-chunk + truncation
    ids = torch.randint(0, 256, (2, prompt_len))
    tail = torch.randint(0, 256, (2, steps))
    full = torch.cat((ids, tail), dim=1)

    with torch.no_grad():
        full_logits = model(full)
        logits, state = decode.prefill(model, ids)

        # Prefill covers every prompt position exactly like the full forward.
        assert logits.shape == (2, prompt_len, 256)
        assert _max_abs(logits, full_logits[:, :prompt_len]) <= LOGIT_TOL
        assert state.pos == prompt_len
        assert len(state) == len(model.blocks)

        # Every one-token step matches the corresponding full-forward position.
        for t in range(steps):
            logits, state = decode.step(model, full[:, prompt_len + t:prompt_len + t + 1], state)
            assert logits.shape == (2, 1, 256)
            assert _max_abs(logits[:, -1], full_logits[:, prompt_len + t]) <= LOGIT_TOL
            assert state.pos == prompt_len + t + 1


@requires_torch
@pytest.mark.parametrize("arm", ["window", "hybrid", "tmt0"])
def test_greedy_decode_matches_the_naive_loop(arm):
    model = _model(arm, seed=1)
    ids = torch.randint(0, 256, (1, 7))
    new_tokens = 4

    with torch.no_grad():
        cached = decode.greedy_decode(model, ids, new_tokens)
        naive = ids
        for _ in range(new_tokens):
            logits = model(naive)
            naive = torch.cat(
                (naive, torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)), dim=1
            )

    assert cached.shape == naive.shape == (1, 7 + new_tokens)
    assert torch.equal(cached, naive)


# ---------------------------------------------------------------------------
# per-arm state carry
# ---------------------------------------------------------------------------
@requires_torch
def test_hybrid_delta_state_carries_across_chunks():
    model = _model("hybrid")
    prompt_len, steps = 10, 3  # 10 tokens span 3 chunks of 4
    ids = torch.randint(0, 256, (1, prompt_len))
    tail = torch.randint(0, 256, (1, steps))
    full = torch.cat((ids, tail), dim=1)

    with torch.no_grad():
        _, state = decode.prefill(model, ids)
        delta_states = [
            layer for holder, layer in zip(model.blocks, state.layers)
            if holder.kind == "delta"
        ]
        assert delta_states and all(isinstance(s, DeltaState) for s in delta_states)
        assert all(s.pos == prompt_len for s in delta_states)
        before = [s.s.clone() for s in delta_states]

        for t in range(steps):
            _, state = decode.step(model, full[:, prompt_len + t:prompt_len + t + 1], state)
            carried = [
                layer for holder, layer in zip(model.blocks, state.layers)
                if holder.kind == "delta"
            ]
            assert all(s.pos == prompt_len + t + 1 for s in carried)
            # the recurrence wrote the state, it was not reset per token
            assert any(
                not torch.equal(old, new.s) for old, new in zip(before, carried)
            )
            before = [s.s.clone() for s in carried]

        # carried token-by-token == one chunkwise pass over the whole sequence
        inputs = _layer_inputs(model, full)
        for index, (holder, layer) in enumerate(zip(model.blocks, state.layers)):
            if holder.kind != "delta":
                continue
            _, full_state = holder.block.chunkwise(inputs[index])
            assert _rel_err(layer.s, full_state.s) <= LOGIT_TOL


@requires_torch
def test_window_kv_cache_is_bounded_and_matches_full_forward():
    model = _model("window")
    prompt_len, steps = 9, 6  # far past the window of 4
    ids = torch.randint(0, 256, (1, prompt_len))
    tail = torch.randint(0, 256, (1, steps))
    full = torch.cat((ids, tail), dim=1)

    with torch.no_grad():
        inputs = _layer_inputs(model, full)
        _, full_cache = model.blocks[0].block.forward(inputs[0])
        _, state = decode.prefill(model, ids)
        for t in range(steps):
            _, state = decode.step(model, full[:, prompt_len + t:prompt_len + t + 1], state)
            for layer in state.layers:
                assert isinstance(layer, WindowKVCache)
                assert layer.length <= WINDOW  # bounded, never the whole prefix
                assert layer.pos == prompt_len + t + 1
        carried = state.layers[0]
        assert carried.length == WINDOW
        assert torch.allclose(carried.k, full_cache.k, atol=1e-6, rtol=0)
        assert torch.allclose(carried.v, full_cache.v, atol=1e-6, rtol=0)


@requires_torch
def test_tmt0_state_carries_token_by_token():
    model = _model("tmt0")
    prompt_len, steps = 5, 4
    ids = torch.randint(0, 256, (1, prompt_len))
    tail = torch.randint(0, 256, (1, steps))
    full = torch.cat((ids, tail), dim=1)

    with torch.no_grad():
        _, state = decode.prefill(model, ids)
        assert all(isinstance(layer, TMT0State) for layer in state.layers)
        before = [layer.s.clone() for layer in state.layers]
        for t in range(steps):
            _, state = decode.step(model, full[:, prompt_len + t:prompt_len + t + 1], state)
            assert all(
                not torch.equal(old, new.s) for old, new in zip(before, state.layers)
            )
            before = [layer.s.clone() for layer in state.layers]

        # carried trace == the state of one full forward over the whole sequence
        inputs = _layer_inputs(model, full)
        for index, (holder, layer) in enumerate(zip(model.blocks, state.layers)):
            _, full_state = holder.block.forward(inputs[index])
            # The block's own recurrence is bitwise exact for identical inputs.
            # The gap comes from the shared MLP/RMSNorm GEMMs rounding
            # differently on [B,T,D] vs token-by-token [B,1,D] inputs (~5e-7),
            # accumulated into the state: ~1 FP32 ULP at |s| ~ 17 (measured
            # worst 1.9e-6 over 100 draws). 1e-5 is ~5 ULP of headroom, while a
            # mis-carried state is off by O(1), not by an ULP.
            assert torch.allclose(layer.s, full_state.s, atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
# half-precision prefill/step: the FLA activity never upcasts
# ---------------------------------------------------------------------------
@requires_torch
def test_half_precision_prefill_and_step_keep_fla_activations_fp16(monkeypatch):
    """Half ArmModel, delta kernel 'fla', outside autocast: prefill calls FLA
    with FP16 activations and an FP32 state; logits stay finite."""
    calls: list = []
    _install_strict_fp16_fla(monkeypatch, calls)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    model = _model(
        "hybrid",
        n_layers=1,  # the first hybrid layer is a delta block
        extras={
            "n_heads": N_HEADS,
            "delta_kernel": "fla",
            "allow_fallback": False,
        },
    ).half()
    holder = model.blocks[0]
    assert holder.kind == "delta"
    # The delta core's projection/state math is FP32 by contract (like AMP's
    # FP32 master weights); the rest of the arm is half, so decode hands the
    # block half-precision activations outside autocast.
    delta = holder.block
    for module in (
        delta.q_proj, delta.k_proj, delta.v_proj, delta.o_proj,
        delta.beta_proj, delta.gate_proj,
    ):
        module.float()

    ids = torch.randint(0, 256, (1, 6))
    with torch.no_grad():
        logits, state = decode.prefill(model, ids)

    assert len(calls) == 1  # prefill is the only FLA call
    assert calls[0]["initial_state"].dtype == torch.float32
    assert calls[0]["output_final_state"] is True
    assert torch.isfinite(logits).all()
    delta_state = state.layers[0]
    assert isinstance(delta_state, DeltaState)
    assert delta_state.s.dtype == torch.float32
    assert delta_state.pos == ids.shape[1]

    with torch.no_grad():
        step_logits, next_state = decode.step(model, ids[:, :1], state)

    assert len(calls) == 1  # the one-token step uses the recurrence, not FLA
    assert next_state.pos == ids.shape[1] + 1
    assert torch.isfinite(step_logits).all()


# ---------------------------------------------------------------------------
# state is activation, never weights; input state is immutable
# ---------------------------------------------------------------------------
@requires_torch
@pytest.mark.parametrize("arm", ["window", "hybrid", "tmt0"])
def test_state_is_activation_never_parameters(arm):
    model = _model(arm)
    ids = torch.randint(0, 256, (1, 6))
    with torch.no_grad():
        _, state = decode.prefill(model, ids)
        _, state = decode.step(model, ids[:, :1], state)

    tensors = _state_tensors(state)
    assert tensors
    param_ids = {id(param) for param in model.parameters()}
    assert all(id(tensor) not in param_ids for tensor in tensors)
    assert all(not isinstance(tensor, torch.nn.Parameter) for tensor in tensors)


@requires_torch
@pytest.mark.parametrize("arm", ["window", "hybrid", "tmt0"])
def test_step_does_not_mutate_the_input_state(arm):
    model = _model(arm)
    ids = torch.randint(0, 256, (1, 6))
    with torch.no_grad():
        _, state = decode.prefill(model, ids)
        before = [tensor.clone() for tensor in _state_tensors(state)]
        _, _ = decode.step(model, ids[:, :1], state)
        after = _state_tensors(state)

    assert len(before) == len(after)
    assert all(torch.equal(old, new) for old, new in zip(before, after))


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
@requires_torch
def test_prefill_rejects_an_empty_prompt():
    model = _model("window")
    with pytest.raises(ValueError, match="at least one token"):
        decode.prefill(model, torch.zeros(1, 0, dtype=torch.long))


@requires_torch
def test_step_requires_one_token_and_a_matching_state():
    model = _model("window")
    ids = torch.randint(0, 256, (1, 4))
    with torch.no_grad():
        _, state = decode.prefill(model, ids)
        with pytest.raises(ValueError, match="exactly one token"):
            decode.step(model, ids[:, :2], state)
        with pytest.raises(TypeError, match="DecodeState"):
            decode.step(model, ids[:, :1], state.layers)
        with pytest.raises(ValueError, match="layers"):
            decode.step(model, ids[:, :1], DecodeState(layers=[], pos=state.pos))
